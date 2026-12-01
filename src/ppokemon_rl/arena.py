"""Vectorized battle arena powered by `ppk_py.VecEnv`.

`Arena` runs `n` battles in parallel across Rust worker threads (with the GIL released),
using pre-bound zero-copy buffers (`VecEnv.bind` + `step_bound`), integer R06 action rows
(zero choice strings), R13 per-slot panic isolation, R15 fused `same_step` autoresets, and
optional R16 built-in Rust baseline opponents (`random`, `max_base_power`, `simple_heuristics`).
"""

import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import ppk_py
import torch

from .actions import COMPONENTS, REQUEST_STATE, TEAM_PREVIEW, encode_vec_rows
from .agent import Agent, choice_logits, pad_flat_choices
from .auxiliary import FieldNames
from .engine import random_seed
from .features import OBS_LEN
from .samples import SampleWriter
from .structured import StructuredBuffers, StructuredObs

SIDES = (0, 1)
MAX_ROWS_PER_SIDE = 600  # team preview max is 360; 600 leaves margin for wide move turns
BUILTIN_OPPONENTS = {"random", "max_base_power", "simple_heuristics", "greedy_damage"}
OPPONENT_ALIASES = {"maxbp": "max_base_power", "heuristic": "simple_heuristics"}


def normalize_builtin_opponent(name: str | None) -> str | None:
    if name is None:
        return None
    resolved = OPPONENT_ALIASES.get(name, name)
    return resolved if resolved in BUILTIN_OPPONENTS else None


class RandomPlayer:
    """Picks a uniformly random legal choice (for Python-side pairings and tests)."""

    needs_obs = False
    needs_structured = False

    def __init__(self, rng: random.Random):
        self.rng = rng

    def act_vec(self, obs: np.ndarray, flat_comps: np.ndarray, offsets: np.ndarray,
                slots: np.ndarray) -> tuple[np.ndarray, dict]:
        counts = offsets[slots + 1] - offsets[slots]
        idx = np.array([self.rng.randrange(int(c)) for c in counts], dtype=np.int32)
        return idx, {}


class PolicyPlayer:
    """Samples from the agent's policy (or takes its most likely choice, `greedy`)."""

    needs_obs = True

    def __init__(self, agent: torch.nn.Module, device: str | torch.device, greedy: bool = False,
                 amp: bool = False, loops: int | None = None):
        self.agent, self.device, self.greedy = agent, torch.device(device), greedy
        self.amp = amp and self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.needs_structured = bool(getattr(agent, "needs_structured", False))
        self.loops = loops

    def _forward(self, obs_t):
        if self.needs_structured and self.loops is not None:
            return self.agent(obs_t, loops=self.loops)
        return self.agent(obs_t)

    @torch.no_grad()
    def act_vec(self, obs: np.ndarray | StructuredObs, flat_comps: np.ndarray, offsets: np.ndarray,
                slots: np.ndarray) -> tuple[np.ndarray, dict]:
        """Choose an action index per slot in `slots` (indices into `0..2n-1`).

        `obs` is `[len(slots), OBS_LEN]` or a `StructuredObs` of length `len(slots)`.
        Returns `(idx, extra)` where `extra` carries `logp` and `value` arrays of length `len(slots)`.
        """
        comps, n = pad_flat_choices(flat_comps, offsets, slots)
        obs_t = obs.to(self.device) if isinstance(obs, StructuredObs) else torch.from_numpy(np.ascontiguousarray(obs)).to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            logits, value, pair = self._forward(obs_t)
        logits, value, pair = logits.float(), value.float(), pair.float()
        scores = choice_logits(
            logits,
            torch.from_numpy(comps).to(self.device),
            torch.from_numpy(n).to(self.device),
            pair,
            self.agent.pair_emb,
        )
        logp = torch.log_softmax(scores, 1)
        idx = scores.argmax(1) if self.greedy else torch.multinomial(logp.exp(), 1).squeeze(1)
        chosen_logp = logp.gather(1, idx.unsqueeze(1)).squeeze(1)
        return idx.cpu().numpy().astype(np.int32), {
            "logp": chosen_logp.cpu().numpy(),
            "value": value.cpu().numpy(),
        }

    @torch.no_grad()
    def act_single(self, obs: np.ndarray | StructuredObs, comps: np.ndarray) -> tuple[int, float, float]:
        """Single-decision convenience helper (used by `showdown_bench.py`)."""
        if isinstance(obs, StructuredObs):
            obs_t = StructuredObs.stack([obs]).to(self.device)
        else:
            obs_t = torch.from_numpy(np.ascontiguousarray(obs[None])).to(self.device)
        comps_t = torch.from_numpy(np.ascontiguousarray(comps[None])).to(self.device)
        n_t = torch.tensor([len(comps)], dtype=torch.long, device=self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            logits, value, pair = self._forward(obs_t)
        logits, value, pair = logits.float(), value.float(), pair.float()
        scores = choice_logits(logits, comps_t, n_t, pair, self.agent.pair_emb)
        logp = torch.log_softmax(scores, 1)
        idx = int(scores.argmax(1).item() if self.greedy else torch.multinomial(logp.exp(), 1).item())
        return idx, float(logp[0, idx].item()), float(value[0].item())

    @torch.no_grad()
    def values(self, obs: np.ndarray | StructuredObs) -> np.ndarray:
        obs_t = obs.to(self.device) if isinstance(obs, StructuredObs) else torch.from_numpy(np.ascontiguousarray(obs)).to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            value = self._forward(obs_t)[1]
        return value.float().cpu().numpy()


Player = RandomPlayer | PolicyPlayer


@dataclass
class RoundDecisions:
    """All decisions one player made in a round."""

    slots: np.ndarray  # [B] indices into 0..2n-1 (battle = slot // 2, side = slot % 2)
    obs: np.ndarray  # [B, OBS_LEN] pre-step observations (owned copy)
    comps: list[np.ndarray]  # length B, each [L_k, 4] int16 view into this round's flat_comps
    actions: np.ndarray  # [B] int32 chosen indices
    extra: dict  # "logp", "value" (for PolicyPlayer)
    struct: StructuredObs | None = None  # R17 structured observations when player.needs_structured


@dataclass
class Finished:
    battle: int
    players: tuple[Player | str, Player | str]
    winner: int | None  # winning side (0 or 1); None for a tie, decision limit or panic
    reason: str  # "end", "limit" or "panic"
    turn: int
    last_obs: tuple[np.ndarray | None, np.ndarray | None]


class Arena:
    """`n` concurrent battles in a `ppk_py.VecEnv`.

    Supports two execution modes:
    - External pairing (`builtin_opponent=None`): `pairing(k)` assigns `(p1, p2)` players
      (self-play, checkpoint league, or checkpoint vs checkpoint).
    - Built-in Rust opponent (`builtin_opponent` in `BUILTIN_OPPONENTS` or a `{name: weight}`
      mixture): the opponent runs inside Rust in `VecEnv` with `side_randomize=True`, and
      `learner` drives the external side.

    When `total` is None (training), battles auto-reset continuously (using `autoreset="same_step"`
    unless `samples` is recording replayable battles, in which case finished battles are saved
    before `reset_done_*`). When `total` is set (evaluation), no new battles start past `total`,
    eliminating short-battle bias.
    """

    def __init__(
        self,
        n: int,
        pairing: Callable[[int], tuple[Player, Player]] | None,
        rng: random.Random,
        max_decisions: int = 400,
        total: int | None = None,
        samples: SampleWriter | None = None,
        panic_log: Path | None = None,
        *,
        team_pool: ppk_py.TeamPool | None = None,
        species_overrides: list[dict | None] | dict | None = None,
        builtin_opponent: str | dict | None = None,
        learner: Player | None = None,
        threads: int | None = None,
        fast_rng: bool = True,
        spin_us: int = 0,
    ):
        self.n = n
        self.pairing = pairing
        self.rng = rng
        self.max_decisions = max_decisions
        self.total = total
        self.samples = samples
        self.panic_log = panic_log
        self.team_pool = team_pool
        self.builtin_opponent = builtin_opponent
        self.learner = learner
        self.field = FieldNames()

        if builtin_opponent is not None and learner is None:
            raise ValueError("Arena with builtin_opponent requires learner=")
        if builtin_opponent is None and pairing is None:
            raise ValueError("Arena without builtin_opponent requires pairing=")

        # Only record choices when SampleWriter is actually active and the battle is replayable
        # (sodium PRNG and no species_overrides).
        want_record = (
            samples is not None
            and samples.folder is not None
            and not fast_rng
            and species_overrides is None
        )
        self._fast_rng = fast_rng
        self._record = want_record
        self._same_step = (total is None) and (not want_record)
        autoreset = "same_step" if self._same_step else "off"
        master = random_seed(rng)

        common = dict(
            species_overrides=species_overrides,
            threads=threads if (threads and threads > 0) else None,
            record=want_record,
            fast_rng=fast_rng,
            autoreset=autoreset,
            reset_fast_rng=fast_rng,
            spin_us=spin_us,
            opponent=builtin_opponent if builtin_opponent is not None else "external",
            side_randomize=builtin_opponent is not None,
            observe_builtin=False,
        )
        if team_pool is not None:
            self.venv = ppk_py.VecEnv.from_pool(n, team_pool, master, **common)
        else:
            self.venv = ppk_py.VecEnv.from_random(n, master, fast=True, **common)

        # Pre-allocated C-contiguous buffers bound once to the VecEnv (R15 zero-copy path).
        self.obs = np.zeros((2 * n, OBS_LEN), dtype=np.float32)
        self.final_obs = np.zeros((2 * n, OBS_LEN), dtype=np.float32)
        self.rows = np.zeros((2 * n * MAX_ROWS_PER_SIDE, COMPONENTS), dtype=np.int16)
        self.offsets = np.zeros(2 * n + 1, dtype=np.int32)
        self.ended = np.zeros(n, dtype=np.uint8)
        self.winners = np.zeros(n, dtype=np.int8)
        self.turns = np.zeros(n, dtype=np.int32)
        self.venv.bind(
            obs=self.obs,
            rows=self.rows,
            offsets=self.offsets,
            ended=self.ended,
            winners=self.winners,
            turns=self.turns,
            final_obs=self.final_obs if self._same_step else None,
        )
        self.actions = np.full(n if builtin_opponent is not None else 2 * n, -1, dtype=np.int32)

        self.slot_rounds = np.zeros(n, dtype=np.int32)
        self.slot_active = np.ones(n, dtype=bool)
        self.started = 0
        self.players: list[tuple[Player | str, Player | str] | None] = [None] * n
        self._bot_sides = np.frombuffer(self.venv.builtin_sides(), dtype=np.uint8).copy()
        for i in range(n):
            if total is not None and self.started >= total:
                self.slot_active[i] = False
            else:
                self._assign_players(i)
                self.started += 1

        self.venv.observe_into(self.obs)
        self.total_rows = self.venv.legal_actions_into(self.rows, self.offsets)
        self.field.learn_batch(self.venv, self.obs)

        self._struct_bufs: StructuredBuffers | None = None
        self._struct_obs: StructuredObs | None = None
        if self._any_player_needs_structured():
            self._ensure_structured()

    def _any_player_needs_structured(self) -> bool:
        if self.learner is not None and getattr(self.learner, "needs_structured", False):
            return True
        for pair in self.players:
            if pair is not None and any(getattr(p, "needs_structured", False) for p in pair):
                return True
        return False

    def _ensure_structured(self) -> StructuredObs:
        if self._struct_bufs is None:
            self._struct_bufs = StructuredBuffers(self.n)
        if self._struct_obs is None:
            self._struct_obs = self._struct_bufs.observe(self.venv, self.obs)
        return self._struct_obs

    def _assign_players(self, i: int) -> None:
        if self.builtin_opponent is not None:
            label = self.builtin_opponent if isinstance(self.builtin_opponent, str) else "builtin"
            self.players[i] = (label, self.learner) if self._bot_sides[i] == 0 else (self.learner, label)
        else:
            self.players[i] = self.pairing(self.started)

    @property
    def running(self) -> bool:
        return bool(self.slot_active.any())

    def observe(self, battle: int, side: int) -> np.ndarray:
        """Current observation of `(battle, side)` (already filled by the last step)."""
        return self.obs[2 * battle + side].copy()

    def observe_structured(self, keys: list[tuple[int, int]]) -> StructuredObs:
        """Current R17 structured observations for a list of `(battle, side)` pairs."""
        slots = np.array([2 * b + s for b, s in keys], dtype=np.int64)
        return self._ensure_structured().slice_rows(slots)

    def round(self) -> tuple[dict[Player, RoundDecisions], list[Finished]]:
        """Run one parallel decision round across all active battles."""
        counts = self.offsets[1:] - self.offsets[:-1]
        active_mask = counts > 0
        # Ignore slots that finished past `total` (in bounded eval runs).
        slot_battle_active = np.repeat(self.slot_active, 2)
        live_slots = np.flatnonzero(active_mask & slot_battle_active)

        flat_comps = encode_vec_rows(self.rows, self.offsets, self.obs[:, REQUEST_STATE] == TEAM_PREVIEW)
        obs_snap = self.obs[live_slots].copy() if len(live_slots) else np.empty((0, OBS_LEN), dtype=np.float32)

        self.actions.fill(-1)
        # Slots past `total` that hit max_decisions stay un-ended in Rust; feed RANDOM_ACTION
        # until the remaining active slots finish.
        if not self.slot_active.all():
            inactive_unended = np.flatnonzero(~self.slot_active & (self.ended == 0))
            if len(inactive_unended):
                if self.builtin_opponent is not None:
                    self.actions[inactive_unended] = ppk_py.RANDOM_ACTION
                else:
                    self.actions[2 * inactive_unended] = ppk_py.RANDOM_ACTION
                    self.actions[2 * inactive_unended + 1] = ppk_py.RANDOM_ACTION

        acted: dict[Player, RoundDecisions] = {}
        if len(live_slots):
            if self.builtin_opponent is not None:
                if getattr(self.learner, "needs_structured", False):
                    s_snap = self._ensure_structured().slice_rows(live_slots)
                    idx, extra = self.learner.act_vec(s_snap, flat_comps, self.offsets, live_slots)
                else:
                    s_snap = None
                    idx, extra = self.learner.act_vec(obs_snap, flat_comps, self.offsets, live_slots)
                self.actions[live_slots // 2] = idx
                comps = [flat_comps[self.offsets[s]:self.offsets[s + 1]] for s in live_slots]
                acted[self.learner] = RoundDecisions(live_slots, obs_snap, comps, idx, extra, s_snap)
            else:
                # Group live slots by player (usually just 1 group in self-play, or learner + snapshots in league).
                groups: dict[Player, list[int]] = {}
                for pos, s in enumerate(live_slots):
                    player = self.players[int(s) // 2][int(s) % 2]
                    groups.setdefault(player, []).append(pos)

                pools: dict = {}
                for player, pos_list in groups.items():
                    pool = getattr(player, "pool", None)
                    pos_arr = np.array(pos_list, dtype=np.int64)
                    sl = live_slots[pos_arr]
                    if pool is None:
                        if getattr(player, "needs_structured", False):
                            s_slice = self._ensure_structured().slice_rows(sl)
                            idx, extra = player.act_vec(s_slice, flat_comps, self.offsets, sl)
                        else:
                            s_slice = None
                            idx, extra = player.act_vec(obs_snap[pos_arr], flat_comps, self.offsets, sl)
                        self.actions[sl] = idx
                        comps = [flat_comps[self.offsets[s]:self.offsets[s + 1]] for s in sl]
                        acted[player] = RoundDecisions(sl, obs_snap[pos_arr], comps, idx, extra, s_slice)
                    else:
                        pools.setdefault(pool, {})[player] = (pos_arr, sl)

                for pool, group in pools.items():
                    asked = {p: sl for p, (_, sl) in group.items()}
                    pool_obs = self._ensure_structured() if getattr(pool, "needs_structured", False) else self.obs
                    picks = pool.act_vec(pool_obs, flat_comps, self.offsets, asked)
                    for p, (pos_arr, sl) in group.items():
                        idx = picks[p]
                        self.actions[sl] = idx
                        comps = [flat_comps[self.offsets[s]:self.offsets[s + 1]] for s in sl]
                        acted[p] = RoundDecisions(sl, obs_snap[pos_arr], comps, idx, {})

        prev_bot_sides = self._bot_sides.copy()
        was_running = self.slot_active & (self.ended == 0 if not self._same_step else True)

        self.total_rows = self.venv.step_bound(self.actions)
        self.slot_rounds[was_running] += 1

        errors = self.venv.take_errors()
        panicked = set()
        for slot, turn, msg in errors:
            panicked.add(slot)
            self._log_panic(slot, turn, msg)

        if self.builtin_opponent is not None:
            self._bot_sides = np.frombuffer(self.venv.builtin_sides(), dtype=np.uint8).copy()

        term_buf = self.final_obs if self._same_step else self.obs
        finished: list[Finished] = []
        done_slots = np.flatnonzero((self.ended != 0) & self.slot_active)
        for i_np in done_slots:
            i = int(i_np)
            is_panic = i in panicked
            w_raw = int(self.winners[i])
            winner = None if (is_panic or w_raw < 0) else w_raw
            reason = "panic" if is_panic else "end"
            if is_panic:
                last_obs = (None, None)
            elif self.builtin_opponent is not None:
                ext = int(1 - prev_bot_sides[i])
                last_obs = (term_buf[2 * i].copy(), None) if ext == 0 else (None, term_buf[2 * i + 1].copy())
            else:
                last_obs = (term_buf[2 * i].copy(), term_buf[2 * i + 1].copy())
            finished.append(Finished(i, self.players[i], winner, reason, int(self.turns[i]), last_obs))
            if not is_panic and self._record and self.samples is not None:
                self.samples.maybe_save(self.venv.env(i))
            self.slot_rounds[i] = 0

        # Handle decision-limit stalls (rare battles exceeding max_decisions without ending).
        stalled = np.flatnonzero((self.ended == 0) & self.slot_active & (self.slot_rounds >= self.max_decisions))
        for i_np in stalled:
            i = int(i_np)
            if self.builtin_opponent is not None:
                ext = int(1 - prev_bot_sides[i])
                last_obs = (self.obs[2 * i].copy(), None) if ext == 0 else (None, self.obs[2 * i + 1].copy())
            else:
                last_obs = (self.obs[2 * i].copy(), self.obs[2 * i + 1].copy())
            finished.append(Finished(i, self.players[i], None, "limit", int(self.turns[i]), last_obs))
            self.slot_rounds[i] = 0

        # Re-assign players / reset ended or stalled slots as needed.
        need_refresh = False
        if self._same_step:
            for i_np in done_slots:
                i = int(i_np)
                self._assign_players(i)
                self.started += 1
            for i_np in stalled:
                i = int(i_np)
                self._reset_single(i)
                self._assign_players(i)
                self.started += 1
                need_refresh = True
        else:
            # Manual reset path (`total` bounded eval or recordable sampling run).
            to_reset_done: list[int] = []
            for i_np in done_slots:
                i = int(i_np)
                if self.total is not None and self.started + len(to_reset_done) >= self.total:
                    self.slot_active[i] = False
                    self.players[i] = None
                else:
                    to_reset_done.append(i)
            if to_reset_done:
                if len(to_reset_done) == len(np.flatnonzero(self.ended != 0)):
                    # All ended slots in VecEnv need resetting: use parallel Rust reset.
                    self._reset_all_ended(len(to_reset_done))
                else:
                    for i in to_reset_done:
                        self._reset_single(i)
                if self.builtin_opponent is not None:
                    self._bot_sides = np.frombuffer(self.venv.builtin_sides(), dtype=np.uint8).copy()
                for i in to_reset_done:
                    self.ended[i] = 0
                    self._assign_players(i)
                    self.started += 1
                need_refresh = True

            for i_np in stalled:
                i = int(i_np)
                if self.total is not None and self.started >= self.total:
                    self.slot_active[i] = False
                    self.players[i] = None
                else:
                    self._reset_single(i)
                    if self.builtin_opponent is not None:
                        self._bot_sides = np.frombuffer(self.venv.builtin_sides(), dtype=np.uint8).copy()
                    self._assign_players(i)
                    self.started += 1
                    need_refresh = True

        if need_refresh and self.running:
            self.venv.observe_into(self.obs)
            self.total_rows = self.venv.legal_actions_into(self.rows, self.offsets)

        if self.running:
            self.field.learn_batch(self.venv, self.obs)
            if self._struct_bufs is not None:
                self._struct_obs = self._struct_bufs.observe(self.venv, self.obs)
            else:
                self._struct_obs = None
        else:
            self._struct_obs = None
        return acted, finished

    def _reset_all_ended(self, count: int) -> None:
        seed = random_seed(self.rng)
        if self.team_pool is not None:
            pool_len = len(self.team_pool)
            p1 = [self.rng.randrange(pool_len) for _ in range(count)]
            p2 = [self.rng.randrange(pool_len) for _ in range(count)]
            self.venv.reset_done_pool(self.team_pool, seed, p1, p2, fast_rng=self._fast_rng)
        else:
            self.venv.reset_done_random(seed, fast=True, fast_rng=self._fast_rng)

    def _reset_single(self, i: int) -> None:
        bseed = f"fast,{self.rng.getrandbits(64):016x}" if self._fast_rng else random_seed(self.rng)
        if self.team_pool is not None:
            pool_len = len(self.team_pool)
            t1 = self.team_pool.team(self.rng.randrange(pool_len))
            t2 = self.team_pool.team(self.rng.randrange(pool_len))
        else:
            t1 = ppk_py.random_team(random_seed(self.rng), fast=True)
            t2 = ppk_py.random_team(random_seed(self.rng), fast=True)
        self.venv.reset(i, bseed, t1, t2)

    def _log_panic(self, slot: int, turn: int, message: str) -> None:
        if self.panic_log is None:
            return
        try:
            seed = self.venv.env(slot).seed
        except Exception:
            seed = None
        with open(self.panic_log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"slot": slot, "turn": turn, "panic": message, "seed": seed}) + "\n")
