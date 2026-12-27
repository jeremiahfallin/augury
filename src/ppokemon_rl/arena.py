"""Vectorized battle arena powered by `ppk_py.VecEnv`.

`Arena` runs `n` battles in parallel across Rust worker threads (with the GIL released),
using pre-bound zero-copy buffers (`VecEnv.bind` + `step_bound`), integer R06 action rows
(zero choice strings), R13 per-slot panic isolation, R15 fused `same_step` autoresets, and
optional R16 built-in Rust baseline opponents (`random`, `max_base_power`, `simple_heuristics`).
"""

import json
import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import ppk_py
import torch

from .actions import COMPONENTS, NULL, PREVIEW, REQUEST_STATE, TEAM_PREVIEW, encode_vec_rows
from .agent import choice_logits, pad_flat_choices
from .auxiliary import FieldNames
from .cts import CTSTargets, VecCTSTracker
from .engine import random_seed
from .features import OBS_LEN
from .midgame import MidgameStarts
from .move_style import merge_move_style_dicts
from .samples import SampleWriter
from .structured import StructuredBuffers, StructuredObs, inject_world_stats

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
                 amp: bool = False, loops: int | None = None,
                 bring_model: torch.nn.Module | None = None, bring_mode: str = "marginal",
                 bring_temp: float = 0.25, bring_rng: random.Random | None = None,
                 archetype: str | None = None,
                 forward_model: torch.nn.Module | None = None):
        self.agent, self.device, self.greedy = agent, torch.device(device), greedy
        self._fwd = agent if forward_model is None else forward_model
        self.amp = amp and self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.bring_model = bring_model.eval() if bring_model is not None else None
        self.bring_mode = str(bring_mode)
        self.bring_temp = float(bring_temp)
        self.bring_rng = bring_rng
        self.archetype = archetype
        self.needs_structured = bool(getattr(agent, "needs_structured", False))
        if self.bring_model is not None and not self.needs_structured:
            raise ValueError("PolicyPlayer with bring_model requires a structured-obs Transformer agent.")
        self.loops = loops

    def _forward(self, obs_t):
        inp = obs_t.as_tuple() if (self._fwd is not self.agent and isinstance(obs_t, StructuredObs)) else obs_t
        if self.needs_structured and self.loops is not None:
            return self._fwd(inp, loops=self.loops)
        return self._fwd(inp)

    @torch.no_grad()
    def act_vec(self, obs: np.ndarray | StructuredObs, flat_comps: np.ndarray, offsets: np.ndarray,
                slots: np.ndarray) -> tuple[np.ndarray, dict]:
        """Choose an action index per slot in `slots` (indices into `0..2n-1`).

        `obs` is `[len(slots), OBS_LEN]` or a `StructuredObs` of length `len(slots)`.
        Returns `(idx, extra)` where `extra` carries `logp` and `value` arrays of length `len(slots)`.
        """
        comps, n = pad_flat_choices(flat_comps, offsets, slots)
        tp_rows = np.empty(0, dtype=np.int64)
        tp_idx = tp_logp = tp_val = tp_ok = None
        if self.bring_model is not None and isinstance(obs, StructuredObs) and comps.shape[1] > 0:
            is_tp = (
                (n > 1)
                & (comps[:, 0, 0] >= PREVIEW)
                & (comps[:, 0, 0] < NULL)
                & (comps[:, 0, 3] >= PREVIEW)
                & (comps[:, 0, 3] < NULL)
            )
            if is_tp.any():
                tp_rows = np.flatnonzero(is_tp)
                tp_idx, tp_logp, tp_val, tp_ok = self.bring_model.choose_preview_batch(
                    obs.slice_rows(tp_rows),
                    comps[tp_rows],
                    n[tp_rows],
                    mode=self.bring_mode,
                    temp=self.bring_temp,
                    greedy=self.greedy,
                    rng=self.bring_rng,
                    amp=self.amp,
                )
                if len(tp_rows) == len(slots) and tp_ok.all():
                    return tp_idx, {"logp": tp_logp, "value": tp_val}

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
        idx_np = idx.cpu().numpy().astype(np.int32)
        logp_np = chosen_logp.cpu().numpy()
        val_np = value.cpu().numpy()
        if len(tp_rows) > 0 and tp_ok is not None and tp_ok.any():
            hit = tp_rows[tp_ok]
            idx_np[hit] = tp_idx[tp_ok]
            logp_np[hit] = tp_logp[tp_ok]
            val_np[hit] = tp_val[tp_ok]
        return idx_np, {"logp": logp_np, "value": val_np}

    @torch.no_grad()
    def act_single(self, obs: np.ndarray | StructuredObs, comps: np.ndarray) -> tuple[int, float, float]:
        """Single-decision convenience helper (used by `showdown_bench.py`)."""
        if (
            self.bring_model is not None
            and isinstance(obs, StructuredObs)
            and len(comps) > 1
            and PREVIEW <= int(comps[0, 0]) < NULL
            and PREVIEW <= int(comps[0, 3]) < NULL
        ):
            res = self.bring_model.choose_preview_result(
                obs,
                comps,
                mode=self.bring_mode,
                temp=self.bring_temp,
                greedy=self.greedy,
                rng=self.bring_rng,
                amp=self.amp,
            )
            if res is not None:
                idx, probs, val = res
                return idx, float(math.log(max(float(probs[idx]), 1e-12))), val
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
    cts_gt: CTSTargets | None = None  # unmasked CTS ground-truth targets aligned with `struct`
    team_arch: list[str | None] | None = None  # pre-step team archetype per decision when tracked
    priv_struct: StructuredObs | None = None  # omniscient (unmasked + foe live stats) obs for asymmetric critic


@dataclass
class Finished:
    battle: int
    players: tuple[Player | str, Player | str]
    winner: int | None  # winning side (0 or 1); None for a tie, decision limit or panic
    reason: str  # "end", "limit" or "panic"
    turn: int
    last_obs: tuple[np.ndarray | None, np.ndarray | None]
    pair_id: int | None = None
    midgame: bool = False  # it was restarted from the middle of an earlier game (midgame.py)
    midgame_rare: bool = False  # restarted from a tagged rare or lost-game position


def summarize_match(
    wins: int,
    losses: int,
    draws: int,
    panics: int = 0,
    pair_scores: dict[int, list[float]] | None = None,
    *,
    paired: bool = False,
) -> dict:
    """Summarize a match's outcomes, computing paired 95% CI when every battle belongs to a 2-leg pair."""
    battles = wins + losses + draws
    p = (wins + 0.5 * draws) / battles if battles > 0 else float("nan")
    pair_wins = pair_splits = pair_losses = 0
    means: list[float] = []
    if pair_scores:
        for scores in pair_scores.values():
            if len(scores) == 2:
                m = 0.5 * (scores[0] + scores[1])
                means.append(m)
                if m > 0.5:
                    pair_wins += 1
                elif m < 0.5:
                    pair_losses += 1
                else:
                    pair_splits += 1
    n_pairs = len(means)
    if n_pairs >= 2 and 2 * n_pairs == battles:
        mean_s = sum(means) / n_pairs
        var_s = sum((x - mean_s) ** 2 for x in means) / (n_pairs - 1)
        ci95 = 1.96 * math.sqrt(var_s / n_pairs)
    elif battles > 0:
        ci95 = 1.96 * math.sqrt(p * (1.0 - p) / battles)
    else:
        ci95 = float("nan")
    out: dict = {
        "battles": battles,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "panics": panics,
        "win_rate": p,
        "ci95": ci95,
        "paired": bool(paired and n_pairs > 0),
    }
    if n_pairs > 0:
        out |= {
            "pairs": n_pairs,
            "pair_wins": pair_wins,
            "pair_splits": pair_splits,
            "pair_losses": pair_losses,
        }
    return out


def split_paired_battles(battles: int, workers: int, paired: bool = True) -> list[int]:
    """Split `battles` across up to `workers` shards, keeping every shard even when `paired=True`
    (except at most one leftover battle if `battles` is odd) and dropping empty shards."""
    if battles <= 0:
        return []
    w = max(1, int(workers))
    if w == 1:
        return [battles]
    if paired and battles >= 2:
        pairs, rem = divmod(battles, 2)
        w = min(w, pairs)
        base, extra = divmod(pairs, w)
        shards = [2 * (base + (1 if i < extra else 0)) for i in range(w)]
        if rem:
            shards[0] += rem
        return shards
    w = min(w, battles)
    base, extra = divmod(battles, w)
    return [base + (1 if i < extra else 0) for i in range(w)]


def strip_cli_flags(argv: list[str], value_flags: set[str]) -> list[str]:
    """Return a copy of `argv` with every `--flag value` and `--flag=value` in `value_flags` removed."""
    out: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok in value_flags:
            i += 2
            continue
        if "=" in tok and tok.split("=", 1)[0] in value_flags:
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def merge_match_results(results: list[dict], *, wall_seconds: float | None = None) -> dict:
    """Merge per-worker match summary dicts into one combined summary with exact paired CI95."""
    wins = sum(int(r.get("wins", 0)) for r in results)
    losses = sum(int(r.get("losses", 0)) for r in results)
    draws = sum(int(r.get("draws", 0)) for r in results)
    panics = sum(int(r.get("panics", 0)) for r in results)
    battles = wins + losses + draws
    p = (wins + 0.5 * draws) / battles if battles > 0 else float("nan")

    all_means: list[float] = []
    have_all_means = bool(results) and all("_pair_means" in r for r in results)
    if have_all_means:
        for r in results:
            all_means.extend(float(x) for x in r["_pair_means"])

    if have_all_means and all_means:
        n_pairs = len(all_means)
        pair_wins = sum(1 for m in all_means if m > 0.5)
        pair_losses = sum(1 for m in all_means if m < 0.5)
        pair_splits = n_pairs - pair_wins - pair_losses
        if n_pairs >= 2 and 2 * n_pairs == battles:
            mean_s = sum(all_means) / n_pairs
            var_s = sum((x - mean_s) ** 2 for x in all_means) / (n_pairs - 1)
            ci95 = 1.96 * math.sqrt(var_s / n_pairs)
        elif battles > 0:
            ci95 = 1.96 * math.sqrt(p * (1.0 - p) / battles)
        else:
            ci95 = float("nan")
    else:
        n_pairs = sum(int(r.get("pairs", 0)) for r in results)
        pair_wins = sum(int(r.get("pair_wins", 0)) for r in results)
        pair_splits = sum(int(r.get("pair_splits", 0)) for r in results)
        pair_losses = sum(int(r.get("pair_losses", 0)) for r in results)
        ci95 = 1.96 * math.sqrt(p * (1.0 - p) / battles) if battles > 0 else float("nan")

    out: dict = {
        "battles": battles,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "panics": panics,
        "win_rate": p,
        "ci95": ci95,
        "paired": bool(n_pairs > 0 and all(r.get("paired", False) for r in results)),
    }
    if n_pairs > 0:
        out |= {
            "pairs": n_pairs,
            "pair_wins": pair_wins,
            "pair_splits": pair_splits,
            "pair_losses": pair_losses,
        }
    if any("decisions" in r for r in results):
        total_dec = sum(int(r.get("decisions", 0)) for r in results)
        total_ms = sum(float(r.get("avg_ms_per_decision", 0.0)) * int(r.get("decisions", 0)) for r in results)
        total_leaves = sum(float(r.get("avg_leaves_per_decision", 0.0)) * int(r.get("decisions", 0)) for r in results)
        out |= {
            "decisions": total_dec,
            "avg_ms_per_decision": round(total_ms / max(total_dec, 1), 2),
            "avg_leaves_per_decision": round(total_leaves / max(total_dec, 1), 1),
        }
    merged_style = merge_move_style_dicts([r.get("move_style") for r in results])
    if merged_style is not None:
        out["move_style"] = merged_style
    if wall_seconds is not None:
        out["seconds"] = round(wall_seconds, 1)
    elif any("seconds" in r for r in results):
        out["seconds"] = round(max(float(r.get("seconds", 0.0)) for r in results), 1)
    return out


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
    eliminating short-battle bias. With `paired_matchups=True`, each drawn team pair `(T1, T2)` is
    played twice with bots and `p1`/`p2` seats swapped so both sides play both halves of every
    matchup.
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
        paired_matchups: bool = False,
        cts: bool = False,
        cts_players: set | None = None,
        team_slices: dict[str | None, tuple[int, int]] | None = None,
        team_archetypes: list[str | None] | None = None,
        paired_asymmetric: bool = False,
        builtin_archetype: str | None = None,
        player_archetypes: dict | None = None,
        capture_omniscient: bool = False,
        capture_structured: bool = False,
        midgame_frac: float = 0.0,
        midgame_rare_frac: float = 0.75,
    ):
        if builtin_opponent is not None and learner is None:
            raise ValueError("Arena with builtin_opponent requires learner=")
        if builtin_opponent is None and pairing is None:
            raise ValueError("Arena without builtin_opponent requires pairing=")
        if paired_matchups and (total is None or total < 1):
            raise ValueError("Arena with paired_matchups=True requires total >= 1")
        if team_slices is not None:
            if team_pool is None:
                raise ValueError("Arena with team_slices requires team_pool=")
            if not paired_asymmetric and None not in team_slices:
                raise ValueError("Arena with team_slices requires a default `None` slice")
            for k, (lo, hi) in team_slices.items():
                if lo < 0 or hi <= lo or hi > len(team_pool):
                    raise ValueError(f"Invalid team_slices[{k!r}] = {(lo, hi)} for pool len {len(team_pool)}")
        if paired_asymmetric and (not paired_matchups or team_slices is None or "a" not in team_slices or "b" not in team_slices):
            raise ValueError("Arena with paired_asymmetric=True requires paired_matchups=True and team_slices with 'a' and 'b'")

        self._paired = bool(paired_matchups)
        self._paired_asymmetric = bool(paired_asymmetric)
        self._team_slices = dict(team_slices) if team_slices is not None else None
        self._team_archetypes = list(team_archetypes) if team_archetypes is not None else None
        self._builtin_archetype = builtin_archetype
        self._player_archetypes = dict(player_archetypes) if player_archetypes is not None else None
        self._paired_pool: ppk_py.TeamPool | None = None
        self._matchups: list[tuple[int, int]] = []
        self._n_pairs = 0
        self._next_pair = 0
        self._pending_leg1: list[tuple[int, int, int] | None] = []
        self._scheduled: list[tuple[int, int, int]] = []
        self._sched_pos = 0

        if self._paired:
            assert total is not None
            self._n_pairs = total // 2
            has_odd = (total % 2 == 1)
            total_matchups = self._n_pairs + (1 if has_odd else 0)
            n = min(n, total_matchups if builtin_opponent is not None else total)
            if isinstance(species_overrides, list) and len(species_overrides) > n:
                species_overrides = species_overrides[:n]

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
        self._slot_archetypes: list[tuple[str | None, str | None]] = [(None, None)] * n

        # Only record choices when SampleWriter is actually active and the battle is replayable
        # (sodium PRNG and no species_overrides).
        want_record = (
            samples is not None
            and samples.folder is not None
            and not fast_rng
            and species_overrides is None
        )
        if midgame_frac > 0 and (total is not None or builtin_opponent is not None or want_record):
            raise ValueError("midgame_frac needs a training Arena (no total=) with Python players and no recorded samples")
        self._fast_rng = fast_rng
        self._record = want_record
        # Per-side archetype team slices require Python-side reset_done_pool dispatch.
        self._same_step = (total is None) and (not want_record) and (self._team_slices is None)
        autoreset = "same_step" if self._same_step else "off"

        pre_assigned = False
        self.slot_active = np.ones(n, dtype=bool)
        self.started = 0
        self.players: list[tuple[Player | str, Player | str] | None] = [None] * n

        if self._paired:
            assert total is not None
            has_odd = (total % 2 == 1)
            total_matchups = self._n_pairs + (1 if has_odd else 0)
            if self._paired_asymmetric:
                assert team_pool is not None and self._team_slices is not None
                self._paired_pool = team_pool
                lo_a, hi_a = self._team_slices["a"]
                lo_b, hi_b = self._team_slices["b"]
                self._matchups = [
                    (rng.randrange(lo_a, hi_a), rng.randrange(lo_b, hi_b))
                    for _ in range(total_matchups)
                ]
            elif team_pool is not None:
                self._paired_pool = team_pool
                pool_len = len(team_pool)
                self._matchups = [
                    (rng.randrange(pool_len), rng.randrange(pool_len))
                    for _ in range(total_matchups)
                ]
            else:
                rand_teams = [
                    ppk_py.random_team(random_seed(rng), fast=True)
                    for _ in range(2 * total_matchups)
                ]
                self._paired_pool = ppk_py.TeamPool(rand_teams)
                self._matchups = [(2 * m, 2 * m + 1) for m in range(total_matchups)]

            init_items: list[tuple[int, int, int]] = []
            if builtin_opponent is not None:
                # Each slot runs leg 0 (`bot` = p1, `learner` = p2) then resets to
                # leg 1 (`learner` = p1, `bot` = p2) as `side_randomize` flips installs%2.
                self._pending_leg1 = [None] * n
                for i in range(n):
                    m = self._next_pair
                    self._next_pair += 1
                    ia, ib = self._matchups[m]
                    if self._paired_asymmetric:
                        # Leg 0: bot=p1 gets ib, learner=p2 gets ia; Leg 1: learner=p1 gets ia, bot=p2 gets ib.
                        init_items.append((m, ib, ia))
                        if m < self._n_pairs:
                            self._pending_leg1[i] = (m, ia, ib)
                    else:
                        init_items.append((m, ia, ib))
                        if m < self._n_pairs:
                            self._pending_leg1[i] = (m, ia, ib)
            else:
                # Symmetric: battles (2m, 2m+1) share (T1, T2) while alternating (a, b) <-> (b, a).
                # Asymmetric: battle 2m is (a on ia, b on ib), battle 2m+1 is (b on ib, a on ia).
                for m in range(self._n_pairs):
                    ia, ib = self._matchups[m]
                    self._scheduled.append((m, ia, ib))
                    self._scheduled.append((m, ib, ia) if self._paired_asymmetric else (m, ia, ib))
                if has_odd:
                    ia, ib = self._matchups[self._n_pairs]
                    self._scheduled.append((self._n_pairs, ia, ib))
                self._sched_pos = n
                init_items = self._scheduled[:n]

            init_seeds = [self._battle_seed() for _ in range(n)]
            init_t1 = [self._paired_pool.team(i1) for _, i1, _ in init_items]
            init_t2 = [self._paired_pool.team(i2) for _, _, i2 in init_items]
            for i, (_, i1, i2) in enumerate(init_items):
                self._slot_archetypes[i] = (self._team_arch(i1), self._team_arch(i2))
            self.venv = ppk_py.VecEnv(
                n, init_seeds, init_t1, init_t2,
                species_overrides=species_overrides,
                threads=threads if (threads and threads > 0) else None,
                record=want_record,
                autoreset=autoreset,
                reset_pool=self._paired_pool,
                reset_fast_rng=fast_rng,
                spin_us=spin_us,
                opponent=builtin_opponent if builtin_opponent is not None else "external",
                side_randomize=builtin_opponent is not None,
                observe_builtin=False,
            )
            self._slot_pair_id: list[int | None] = [item[0] for item in init_items]
        elif self._team_slices is not None:
            assert team_pool is not None
            init_seeds = [self._battle_seed() for _ in range(n)]
            init_t1 = []
            init_t2 = []
            if builtin_opponent is None:
                pre_assigned = True
                for i in range(n):
                    if total is not None and self.started >= total:
                        self.slot_active[i] = False
                        i1, a1 = self._draw_for_arch(None)
                        i2, a2 = self._draw_for_arch(None)
                    else:
                        self._assign_players(i)
                        self.started += 1
                        p0, p1 = self.players[i]
                        i1, a1 = self._draw_for_player(p0)
                        i2, a2 = self._draw_for_player(p1)
                    self._slot_archetypes[i] = (a1, a2)
                    init_t1.append(team_pool.team(i1))
                    init_t2.append(team_pool.team(i2))
            else:
                # Builtin starts on side 0 (p1) when VecEnv initializes with side_randomize=True.
                learner_arch = self._player_arch(learner)
                for i in range(n):
                    i1, a1 = self._draw_for_arch(self._builtin_archetype)
                    i2, a2 = self._draw_for_arch(learner_arch)
                    self._slot_archetypes[i] = (a1, a2)
                    init_t1.append(team_pool.team(i1))
                    init_t2.append(team_pool.team(i2))
            self.venv = ppk_py.VecEnv(
                n, init_seeds, init_t1, init_t2,
                species_overrides=species_overrides,
                threads=threads if (threads and threads > 0) else None,
                record=want_record,
                autoreset=autoreset,
                reset_pool=team_pool,
                reset_fast_rng=fast_rng,
                spin_us=spin_us,
                opponent=builtin_opponent if builtin_opponent is not None else "external",
                side_randomize=builtin_opponent is not None,
                observe_builtin=False,
            )
            self._slot_pair_id = [None] * n
        else:
            master = random_seed(rng)
            common = {
                "species_overrides": species_overrides,
                "threads": threads if (threads and threads > 0) else None,
                "record": want_record,
                "fast_rng": fast_rng,
                "autoreset": autoreset,
                "reset_fast_rng": fast_rng,
                "spin_us": spin_us,
                "opponent": builtin_opponent if builtin_opponent is not None else "external",
                "side_randomize": builtin_opponent is not None,
                "observe_builtin": False,
            }
            if team_pool is not None:
                self.venv = ppk_py.VecEnv.from_pool(n, team_pool, master, **common)
            else:
                self.venv = ppk_py.VecEnv.from_random(n, master, fast=True, **common)
            self._slot_pair_id = [None] * n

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
        self._bot_sides = np.frombuffer(self.venv.builtin_sides(), dtype=np.uint8).copy()
        if not pre_assigned:
            for i in range(n):
                if total is not None and self.started >= total:
                    self.slot_active[i] = False
                else:
                    self._assign_players(i)
                    self.started += 1

        self.venv.observe_into(self.obs)
        self.total_rows = self.venv.legal_actions_into(self.rows, self.offsets)
        self.field.learn_batch(self.venv, self.obs)

        self.midgame = (
            MidgameStarts(self.venv, self._slot_archetypes, midgame_frac, rng, rare_frac=midgame_rare_frac)
            if midgame_frac > 0
            else None
        )

        self._struct_bufs: StructuredBuffers | None = None
        self._struct_obs: StructuredObs | None = None
        self._priv_struct_obs: StructuredObs | None = None
        self._capture_omniscient = bool(capture_omniscient)
        self._capture_structured = bool(capture_structured)
        self._cts_all = bool(cts)
        self._cts_players: set = set(cts_players) if cts_players else set()
        self._cts_tracker: VecCTSTracker | None = (
            VecCTSTracker(n) if (self._cts_all or self._cts_players) else None
        )
        self._cts_targets: CTSTargets | None = None
        self.timings: dict[str, float] = {"sim_s": 0.0, "encode_s": 0.0, "learner_s": 0.0, "league_s": 0.0}
        if self._any_player_needs_structured():
            self._ensure_structured()

    def reset_timings(self) -> None:
        for k in self.timings:
            self.timings[k] = 0.0

    def _any_player_needs_structured(self) -> bool:
        if self._capture_structured or self._capture_omniscient:
            return True
        if self.learner is not None and getattr(self.learner, "needs_structured", False):
            return True
        for pair in self.players:
            if pair is not None and any(getattr(p, "needs_structured", False) for p in pair):
                return True
        return False

    def _sync_cts_side_mask(self) -> None:
        if self._cts_tracker is None:
            return
        mask = self._cts_tracker.side_mask
        mask.fill(False)
        for i in range(self.n):
            if not self.slot_active[i] or self.players[i] is None:
                continue
            p0, p1 = self.players[i]
            if self._cts_all:
                mask[2 * i] = not isinstance(p0, str)
                mask[2 * i + 1] = not isinstance(p1, str)
            else:
                mask[2 * i] = p0 in self._cts_players
                mask[2 * i + 1] = p1 in self._cts_players

    def _refresh_structured(self) -> StructuredObs:
        if self._struct_bufs is None:
            self._struct_bufs = StructuredBuffers(self.n)
        raw = self._struct_bufs.observe(self.venv, self.obs)
        if self._capture_omniscient:
            if self.builtin_opponent is None:
                opp_idx = np.arange(2 * self.n, dtype=np.int64) ^ 1
                raw_opp = StructuredObs(
                    raw.field[opp_idx], raw.mon_ids[opp_idx], raw.mon_feats[opp_idx],
                    raw.history[opp_idx], raw.extra[opp_idx],
                )
                self._priv_struct_obs = inject_world_stats(raw, raw_opp)
            else:
                self._priv_struct_obs = raw
        else:
            self._priv_struct_obs = None
        if self._cts_tracker is not None:
            self._sync_cts_side_mask()
            masked, targets = self._cts_tracker.update_and_mask(raw, self.obs)
            self._struct_obs = masked
            self._cts_targets = targets
        else:
            self._struct_obs = raw
            self._cts_targets = None
        return self._struct_obs

    def _ensure_structured(self) -> StructuredObs:
        if self._struct_obs is None:
            return self._refresh_structured()
        return self._struct_obs

    def _player_arch(self, player: Player | str | None) -> str | None:
        if player is None:
            return None
        if isinstance(player, str):
            return self._builtin_archetype
        if self._player_archetypes is not None and player in self._player_archetypes:
            return self._player_archetypes[player]
        return getattr(player, "archetype", None)

    def _team_arch(self, idx: int, fallback: str | None = None) -> str | None:
        if self._team_archetypes is not None and 0 <= idx < len(self._team_archetypes):
            return self._team_archetypes[idx]
        return fallback

    def _draw_for_arch(self, arch: str | None) -> tuple[int, str | None]:
        assert self._team_slices is not None
        lo, hi = self._team_slices.get(arch, self._team_slices[None])
        idx = self.rng.randrange(lo, hi)
        return idx, self._team_arch(idx, fallback=arch)

    def _draw_for_player(self, player: Player | str | None) -> tuple[int, str | None]:
        return self._draw_for_arch(self._player_arch(player))

    def slot_archetype(self, battle: int, side: int) -> str | None:
        """Archetype tag of the team currently piloted by `(battle, side)` (or `None`)."""
        return self._slot_archetypes[battle][side]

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

    def observe_priv_structured(self, keys: list[tuple[int, int]]) -> StructuredObs | None:
        """Current omniscient R17 structured observations when `capture_omniscient=True`."""
        self._ensure_structured()
        if self._priv_struct_obs is None:
            return None
        slots = np.array([2 * b + s for b, s in keys], dtype=np.int64)
        return self._priv_struct_obs.slice_rows(slots)

    def round(self) -> tuple[dict[Player, RoundDecisions], list[Finished]]:
        """Run one parallel decision round across all active battles."""
        t_enc0 = time.perf_counter()
        counts = self.offsets[1:] - self.offsets[:-1]
        active_mask = counts > 0
        # Ignore slots that finished past `total` (in bounded eval runs) or replay an earlier game.
        asked = self.slot_active if self.midgame is None else self.slot_active & ~self.midgame.replaying
        slot_battle_active = np.repeat(asked, 2)
        live_slots = np.flatnonzero(active_mask & slot_battle_active)

        flat_comps = encode_vec_rows(self.rows, self.offsets, self.obs[:, REQUEST_STATE] == TEAM_PREVIEW)
        obs_snap = self.obs[live_slots].copy() if len(live_slots) else np.empty((0, OBS_LEN), dtype=np.float32)
        self.timings["encode_s"] += time.perf_counter() - t_enc0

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
                learner_struct = bool(getattr(self.learner, "needs_structured", False))
                if learner_struct or self._capture_structured:
                    s_snap = self._ensure_structured().slice_rows(live_slots)
                    p_snap = (
                        self._priv_struct_obs.slice_rows(live_slots)
                        if self._priv_struct_obs is not None
                        else None
                    )
                    c_snap = self._cts_targets.slice_rows(live_slots) if self._cts_targets is not None else None
                else:
                    s_snap = None
                    p_snap = None
                    c_snap = None
                t_inf = time.perf_counter()
                idx, extra = self.learner.act_vec(
                    s_snap if learner_struct else obs_snap, flat_comps, self.offsets, live_slots
                )
                self.timings["learner_s"] += time.perf_counter() - t_inf
                self.actions[live_slots // 2] = idx
                comps = [flat_comps[self.offsets[s]:self.offsets[s + 1]] for s in live_slots]
                t_arch = (
                    [self._slot_archetypes[int(s) >> 1][int(s) & 1] for s in live_slots]
                    if (self._team_slices is not None or self._team_archetypes is not None)
                    else None
                )
                acted[self.learner] = RoundDecisions(
                    live_slots, obs_snap, comps, idx, extra, s_snap, c_snap, team_arch=t_arch, priv_struct=p_snap,
                )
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
                        player_struct = bool(getattr(player, "needs_structured", False))
                        if player_struct or self._capture_structured:
                            s_slice = self._ensure_structured().slice_rows(sl)
                            p_slice = (
                                self._priv_struct_obs.slice_rows(sl)
                                if self._priv_struct_obs is not None
                                else None
                            )
                            c_slice = self._cts_targets.slice_rows(sl) if self._cts_targets is not None else None
                        else:
                            s_slice = None
                            p_slice = None
                            c_slice = None
                        t_inf = time.perf_counter()
                        idx, extra = player.act_vec(
                            s_slice if player_struct else obs_snap[pos_arr], flat_comps, self.offsets, sl
                        )
                        self.timings["learner_s"] += time.perf_counter() - t_inf
                        self.actions[sl] = idx
                        comps = [flat_comps[self.offsets[s]:self.offsets[s + 1]] for s in sl]
                        t_arch = (
                            [self._slot_archetypes[int(s) >> 1][int(s) & 1] for s in sl]
                            if (self._team_slices is not None or self._team_archetypes is not None)
                            else None
                        )
                        acted[player] = RoundDecisions(
                            sl, obs_snap[pos_arr], comps, idx, extra, s_slice, c_slice,
                            team_arch=t_arch, priv_struct=p_slice,
                        )
                    else:
                        pools.setdefault(pool, {})[player] = (pos_arr, sl)

                for pool, group in pools.items():
                    asked = {p: sl for p, (_, sl) in group.items()}
                    pool_obs = self._ensure_structured() if getattr(pool, "needs_structured", False) else self.obs
                    t_lg = time.perf_counter()
                    picks = pool.act_vec(pool_obs, flat_comps, self.offsets, asked)
                    self.timings["league_s"] += time.perf_counter() - t_lg
                    for p, (pos_arr, sl) in group.items():
                        idx = picks[p]
                        self.actions[sl] = idx
                        comps = [flat_comps[self.offsets[s]:self.offsets[s + 1]] for s in sl]
                        acted[p] = RoundDecisions(sl, obs_snap[pos_arr], comps, idx, {})

        prev_bot_sides = self._bot_sides.copy()
        was_running = self.slot_active & (self.ended == 0 if not self._same_step else True)

        t_sim = time.perf_counter()
        if self.midgame is not None:
            self.midgame.before_step(self.actions)
        self.total_rows = self.venv.step_bound(self.actions)
        if self.midgame is not None:
            self.midgame.after_step(self.obs)
        self.timings["sim_s"] += time.perf_counter() - t_sim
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
            finished.append(Finished(
                i, self.players[i], winner, reason, int(self.turns[i]), last_obs,
                pair_id=self._slot_pair_id[i],
                midgame=self.midgame is not None and bool(self.midgame.midgame[i]),
                midgame_rare=self.midgame is not None and bool(self.midgame.midgame_rare[i]),
            ))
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
            finished.append(Finished(
                i, self.players[i], None, "limit", int(self.turns[i]), last_obs,
                pair_id=self._slot_pair_id[i],
                midgame=self.midgame is not None and bool(self.midgame.midgame[i]),
                midgame_rare=self.midgame is not None and bool(self.midgame.midgame_rare[i]),
            ))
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
            # Manual reset path (`total` bounded eval, recordable sampling, or per-side archetype slices).
            to_reset_done: list[tuple[int, tuple[int, int, int] | None]] = []
            for i_np in done_slots:
                i = int(i_np)
                if self._paired:
                    nxt = self._next_paired_assignment(i)
                    if nxt is None:
                        self.slot_active[i] = False
                        self.players[i] = None
                        self._slot_pair_id[i] = None
                        self._slot_archetypes[i] = (None, None)
                    else:
                        to_reset_done.append((i, nxt))
                elif self.total is not None and self.started + len(to_reset_done) >= self.total:
                    self.slot_active[i] = False
                    self.players[i] = None
                    self._slot_archetypes[i] = (None, None)
                else:
                    to_reset_done.append((i, None))
            if to_reset_done:
                if self._paired:
                    assert self._paired_pool is not None
                    if len(to_reset_done) == len(np.flatnonzero(self.ended != 0)):
                        p1 = [nxt[1] for _, nxt in to_reset_done if nxt is not None]
                        p2 = [nxt[2] for _, nxt in to_reset_done if nxt is not None]
                        self.venv.reset_done_pool(
                            self._paired_pool, random_seed(self.rng), p1, p2, fast_rng=self._fast_rng,
                        )
                    else:
                        for i, nxt in to_reset_done:
                            assert nxt is not None
                            self._reset_single_pool(i, nxt[1], nxt[2])
                    if self.builtin_opponent is not None:
                        self._bot_sides = np.frombuffer(self.venv.builtin_sides(), dtype=np.uint8).copy()
                    for i, nxt in to_reset_done:
                        assert nxt is not None
                        self.ended[i] = 0
                        self._slot_pair_id[i] = nxt[0]
                        self._slot_archetypes[i] = (self._team_arch(nxt[1]), self._team_arch(nxt[2]))
                        self._assign_players(i)
                        self.started += 1
                elif self._team_slices is not None:
                    assert self.team_pool is not None
                    p1_idx: list[int] = []
                    p2_idx: list[int] = []
                    if self.builtin_opponent is None:
                        for i, _ in to_reset_done:
                            self._assign_players(i)
                            self.started += 1
                            p0, p1 = self.players[i]
                            i1, a1 = self._draw_for_player(p0)
                            i2, a2 = self._draw_for_player(p1)
                            p1_idx.append(i1)
                            p2_idx.append(i2)
                            self._slot_archetypes[i] = (a1, a2)
                    else:
                        learner_arch = self._player_arch(self.learner)
                        for i, _ in to_reset_done:
                            next_bot_side = 1 - int(self._bot_sides[i])
                            if next_bot_side == 0:
                                i1, a1 = self._draw_for_arch(self._builtin_archetype)
                                i2, a2 = self._draw_for_arch(learner_arch)
                            else:
                                i1, a1 = self._draw_for_arch(learner_arch)
                                i2, a2 = self._draw_for_arch(self._builtin_archetype)
                            p1_idx.append(i1)
                            p2_idx.append(i2)
                            self._slot_archetypes[i] = (a1, a2)
                    if len(to_reset_done) == len(np.flatnonzero(self.ended != 0)):
                        self.venv.reset_done_pool(
                            self.team_pool, random_seed(self.rng), p1_idx, p2_idx, fast_rng=self._fast_rng,
                        )
                    else:
                        for (i, _), i1, i2 in zip(to_reset_done, p1_idx, p2_idx):
                            self.venv.reset(i, self._battle_seed(), self.team_pool.team(i1), self.team_pool.team(i2))
                    if self.builtin_opponent is not None:
                        self._bot_sides = np.frombuffer(self.venv.builtin_sides(), dtype=np.uint8).copy()
                    for i, _ in to_reset_done:
                        self.ended[i] = 0
                        self._slot_pair_id[i] = None
                        if self.builtin_opponent is not None:
                            self._assign_players(i)
                            self.started += 1
                else:
                    if len(to_reset_done) == len(np.flatnonzero(self.ended != 0)):
                        self._reset_all_ended(len(to_reset_done))
                    else:
                        for i, _ in to_reset_done:
                            self._reset_single(i)
                    if self.builtin_opponent is not None:
                        self._bot_sides = np.frombuffer(self.venv.builtin_sides(), dtype=np.uint8).copy()
                    for i, _ in to_reset_done:
                        self.ended[i] = 0
                        self._slot_pair_id[i] = None
                        self._assign_players(i)
                        self.started += 1
                need_refresh = True

            for i_np in stalled:
                i = int(i_np)
                if self._paired:
                    nxt = self._next_paired_assignment(i)
                    if nxt is None:
                        self.slot_active[i] = False
                        self.players[i] = None
                        self._slot_pair_id[i] = None
                        self._slot_archetypes[i] = (None, None)
                    else:
                        self._reset_single_pool(i, nxt[1], nxt[2])
                        if self.builtin_opponent is not None:
                            self._bot_sides = np.frombuffer(self.venv.builtin_sides(), dtype=np.uint8).copy()
                        self._slot_pair_id[i] = nxt[0]
                        self._slot_archetypes[i] = (self._team_arch(nxt[1]), self._team_arch(nxt[2]))
                        self._assign_players(i)
                        self.started += 1
                        need_refresh = True
                elif self.total is not None and self.started >= self.total:
                    self.slot_active[i] = False
                    self.players[i] = None
                    self._slot_archetypes[i] = (None, None)
                elif self._team_slices is not None:
                    assert self.team_pool is not None
                    if self.builtin_opponent is None:
                        self._assign_players(i)
                        self.started += 1
                        p0, p1 = self.players[i]
                        i1, a1 = self._draw_for_player(p0)
                        i2, a2 = self._draw_for_player(p1)
                        self._slot_archetypes[i] = (a1, a2)
                        self.venv.reset(i, self._battle_seed(), self.team_pool.team(i1), self.team_pool.team(i2))
                    else:
                        next_bot_side = 1 - int(self._bot_sides[i])
                        learner_arch = self._player_arch(self.learner)
                        if next_bot_side == 0:
                            i1, a1 = self._draw_for_arch(self._builtin_archetype)
                            i2, a2 = self._draw_for_arch(learner_arch)
                        else:
                            i1, a1 = self._draw_for_arch(learner_arch)
                            i2, a2 = self._draw_for_arch(self._builtin_archetype)
                        self._slot_archetypes[i] = (a1, a2)
                        self.venv.reset(i, self._battle_seed(), self.team_pool.team(i1), self.team_pool.team(i2))
                        self._bot_sides = np.frombuffer(self.venv.builtin_sides(), dtype=np.uint8).copy()
                        self._assign_players(i)
                        self.started += 1
                    need_refresh = True
                else:
                    self._reset_single(i)
                    if self.builtin_opponent is not None:
                        self._bot_sides = np.frombuffer(self.venv.builtin_sides(), dtype=np.uint8).copy()
                    self._assign_players(i)
                    self.started += 1
                    need_refresh = True

        if self.midgame is not None:
            for f in finished:
                p0, p1 = self.players[f.battle]
                learner_lost = (
                    self.learner is not None
                    and f.winner is not None
                    and f.players[0] is not f.players[1]
                    and f.players[1 - f.winner] is self.learner
                )
                self._slot_archetypes[f.battle] = self.midgame.next_game(
                    f.battle, f.reason == "end", self._slot_archetypes[f.battle],
                    (self._player_arch(p0), self._player_arch(p1)),
                    learner_lost=learner_lost,
                )
                need_refresh |= bool(self.midgame.midgame[f.battle])

        if self._cts_tracker is not None:
            if len(done_slots):
                self._cts_tracker.reset_envs(done_slots)
            if len(stalled):
                self._cts_tracker.reset_envs(stalled)

        if need_refresh and self.running:
            t_enc1 = time.perf_counter()
            self.venv.observe_into(self.obs)
            self.total_rows = self.venv.legal_actions_into(self.rows, self.offsets)
            self.timings["encode_s"] += time.perf_counter() - t_enc1

        if self.running:
            t_enc2 = time.perf_counter()
            self.field.learn_batch(self.venv, self.obs)
            if self._struct_bufs is not None:
                self._refresh_structured()
            else:
                self._struct_obs = None
                self._cts_targets = None
            self.timings["encode_s"] += time.perf_counter() - t_enc2
        else:
            self._struct_obs = None
            self._cts_targets = None
        return acted, finished

    def _battle_seed(self) -> str:
        return f"fast,{self.rng.getrandbits(64):016x}" if self._fast_rng else random_seed(self.rng)

    def _next_paired_assignment(self, i: int) -> tuple[int, int, int] | None:
        if self.builtin_opponent is not None:
            pending = self._pending_leg1[i]
            if pending is not None:
                self._pending_leg1[i] = None
                return pending
            if self._next_pair < len(self._matchups):
                m = self._next_pair
                self._next_pair += 1
                ia, ib = self._matchups[m]
                if self._paired_asymmetric:
                    next_bot_side = 1 - int(self._bot_sides[i])
                    if next_bot_side == 0:
                        if m < self._n_pairs:
                            self._pending_leg1[i] = (m, ia, ib)
                        return (m, ib, ia)
                    if m < self._n_pairs:
                        self._pending_leg1[i] = (m, ib, ia)
                    return (m, ia, ib)
                if m < self._n_pairs:
                    self._pending_leg1[i] = (m, ia, ib)
                return (m, ia, ib)
            return None
        if self._sched_pos < len(self._scheduled):
            item = self._scheduled[self._sched_pos]
            self._sched_pos += 1
            return item
        return None

    def _reset_single_pool(self, i: int, i1: int, i2: int) -> None:
        assert self._paired_pool is not None
        self.venv.reset(i, self._battle_seed(), self._paired_pool.team(i1), self._paired_pool.team(i2))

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
        bseed = self._battle_seed()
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
