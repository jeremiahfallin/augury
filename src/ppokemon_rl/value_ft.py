"""Search-backed & off-policy value head calibration (`ppk-value-ft`).

Fine-tunes a trained `LoopedEntityTransformer`'s value head (or full critic) on three
complementary streams designed to eliminate 1-ply search value-head Goodharting:

1. **Stream A — Fast Off-Policy `VecEnv` (`source=0`):**
   Vectorized battles against archived exploiters, cross-architecture / historical checkpoints,
   Rust `simple_heuristics` & `max_base_power`, and exploratory-perturbed self-play (injecting
   random legal moves on a fraction of turns so off-policy states get ground-truth outcomes).
2. **Stream B — Search-Backed Trajectories (`source=1`):**
   Full `MatrixSearcher` games against search, exploiters, `simple_heuristics`, and perturbed
   raw policy using Nessie123's 3-target composite (`w_z * z + w_search * v_search + w_td * v_td`).
3. **Stream C — Exact Search-Child Multi-Rollout MC-R (`source=2`):**
   Samples actual `(my_cand, opp_cand)` child states queried inside `MatrixSearcher`'s payoff
   matrix and rolls each child out `R` independent reseeded times (`fast,<hex>`) under the strong
   base policy, producing low-variance unbiased win-expectation labels `z_mc in [-1, 1]` directly
   on the off-policy leaf states where 1-ply search previously drifted.

Supports three fine-tuning modes on a strict battle-ID train/val split:
- `head`: freeze trunk + policy, fine-tune `value_head` only (0% policy drift).
- `trunk-kl`: unfreeze full model with frozen-reference policy logit+pair+aux preservation loss
  (single drop-in checkpoint).
- `critic-only`: unfreeze full 3.74M-param Transformer purely for `V_hat` (used alongside the
  untouched policy via `MatrixSearcher(..., value_agent=critic)` / `--search-value-ckpt`).
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import random
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import ppk_py
import torch
import torch.nn.functional as F

from .actions import COMPONENTS, TEAM_PREVIEW, encode_env_actions, encode_vec_rows
from .agent import choice_logits, load_agent, make_agent, pad_flat_choices, save_agent
from .arena import PolicyPlayer, normalize_builtin_opponent
from .belief import SpreadBeliefTracker
from .cts import SingleEnvCTSTracker, VecCTSTracker
from .cts_belief import load_belief_model
from .engine import engine_commit, random_seed
from .features import OBS_LEN, REQUEST_STATE, check_engine
from .search import MAX_ROWS_PER_SIDE, MatrixSearcher, SearchConfig
from .structured import (
    EXTRA_DIM,
    FIELD_DIM,
    HISTORY_LEN,
    MON_FEATS,
    MON_IDS,
    MON_ROWS,
    StructuredBuffers,
    StructuredObs,
    check_structured_engine,
    inject_world_stats,
    observe_env_structured,
)
from .teams import build_team_pool
from .transformer import frozen_inference_tables
from .value_loss import (
    VALID_VALUE_LOSSES,
    compute_static_bce,
    compute_value_loss,
    default_value_loss_for_mode,
    value_mode_for_loss,
)

SRC_OFFPOLICY = 0
SRC_SEARCH_TRAJ = 1
SRC_CHILD_MC = 2
SOURCE_NAMES = {
    SRC_OFFPOLICY: "offpol",
    SRC_SEARCH_TRAJ: "search_traj",
    SRC_CHILD_MC: "child_mc",
}


class SampleBuffer:
    """Accumulates paired `(p0, p1)` `StructuredObs` samples with value targets and battle IDs."""

    def __init__(self) -> None:
        self.field: list[np.ndarray] = []
        self.mon_ids: list[np.ndarray] = []
        self.mon_feats: list[np.ndarray] = []
        self.history: list[np.ndarray] = []
        self.extra: list[np.ndarray] = []
        self.target: list[float] = []
        self.z_outcome: list[float] = []
        self.v_search: list[float] = []
        self.weight: list[float] = []
        self.source: list[int] = []
        self.battle_id: list[int] = []
        self.pair_idx: list[int] = []

    def __len__(self) -> int:
        return len(self.target)

    def add_pair(
        self,
        obs0: StructuredObs,
        obs1: StructuredObs,
        *,
        target0: float,
        target1: float,
        z0: float,
        z1: float,
        v_search0: float = float("nan"),
        v_search1: float = float("nan"),
        weight: float = 1.0,
        source: int = SRC_OFFPOLICY,
        battle_id: int = 0,
    ) -> None:
        idx0 = len(self.target)
        idx1 = idx0 + 1
        for obs, tgt, z, vs, p_idx in (
            (obs0, target0, z0, v_search0, idx1),
            (obs1, target1, z1, v_search1, idx0),
        ):
            self.field.append(np.asarray(obs.field, dtype=np.float32).reshape(FIELD_DIM))
            self.mon_ids.append(np.asarray(obs.mon_ids, dtype=np.int16).reshape(MON_ROWS, MON_IDS))
            self.mon_feats.append(np.asarray(obs.mon_feats, dtype=np.float32).reshape(MON_ROWS, MON_FEATS))
            self.history.append(np.asarray(obs.history, dtype=np.int16).reshape(HISTORY_LEN, 5))
            self.extra.append(np.asarray(obs.extra, dtype=np.float32).reshape(EXTRA_DIM))
            self.target.append(float(np.clip(tgt, -1.0, 1.0)))
            self.z_outcome.append(float(np.clip(z, -1.0, 1.0)))
            self.v_search.append(float(vs))
            self.weight.append(float(weight))
            self.source.append(int(source))
            self.battle_id.append(int(battle_id))
            self.pair_idx.append(int(p_idx))

    def to_dict(self) -> dict[str, np.ndarray]:
        n = len(self.target)
        if n == 0:
            return {
                "field": np.zeros((0, FIELD_DIM), dtype=np.float32),
                "mon_ids": np.zeros((0, MON_ROWS, MON_IDS), dtype=np.int16),
                "mon_feats": np.zeros((0, MON_ROWS, MON_FEATS), dtype=np.float32),
                "history": np.zeros((0, HISTORY_LEN, 5), dtype=np.int16),
                "extra": np.zeros((0, EXTRA_DIM), dtype=np.float32),
                "target": np.zeros(0, dtype=np.float32),
                "z_outcome": np.zeros(0, dtype=np.float32),
                "v_search": np.zeros(0, dtype=np.float32),
                "weight": np.zeros(0, dtype=np.float32),
                "source": np.zeros(0, dtype=np.uint8),
                "battle_id": np.zeros(0, dtype=np.int32),
                "pair_idx": np.zeros(0, dtype=np.int32),
            }
        return {
            "field": np.stack(self.field, axis=0),
            "mon_ids": np.stack(self.mon_ids, axis=0),
            "mon_feats": np.stack(self.mon_feats, axis=0),
            "history": np.stack(self.history, axis=0),
            "extra": np.stack(self.extra, axis=0),
            "target": np.asarray(self.target, dtype=np.float32),
            "z_outcome": np.asarray(self.z_outcome, dtype=np.float32),
            "v_search": np.asarray(self.v_search, dtype=np.float32),
            "weight": np.asarray(self.weight, dtype=np.float32),
            "source": np.asarray(self.source, dtype=np.uint8),
            "battle_id": np.asarray(self.battle_id, dtype=np.int32),
            "pair_idx": np.asarray(self.pair_idx, dtype=np.int32),
        }


def _copy_row(s_all: StructuredObs, idx: int) -> StructuredObs:
    """Copy a single row out of reusable `StructuredBuffers` so future steps don't overwrite it."""
    return StructuredObs(
        s_all.field[idx].copy(),
        s_all.mon_ids[idx].copy(),
        s_all.mon_feats[idx].copy(),
        s_all.history[idx].copy(),
        s_all.extra[idx].copy(),
    )


def _td_lambda_returns(values: list[float], z: float, lam: float = 0.85) -> list[float]:
    """Compute backward TD(lambda) targets anchored at terminal outcome `z`."""
    t_len = len(values)
    out = [0.0] * t_len
    g = z
    for t in range(t_len - 1, -1, -1):
        out[t] = g
        v_cur = float(np.clip(values[t], -0.98, 0.98))
        g = (1.0 - lam) * v_cur + lam * g
    return out


@torch.no_grad()
def _sample_actions_vec(
    agent: torch.nn.Module,
    obs_flat: np.ndarray,
    s_all: StructuredObs | None,
    flat_comps: np.ndarray,
    offsets: np.ndarray,
    side_rows: np.ndarray,
    device: torch.device,
    *,
    temp: float = 1.0,
    perturb_prob: float = 0.0,
    amp: bool = True,
    loops: int | None = None,
    rng: random.Random | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate `agent` on `side_rows`, returning `(chosen_idx [M], values [M])`."""
    m = len(side_rows)
    if m == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)

    needs_struct = bool(getattr(agent, "needs_structured", False))
    if needs_struct:
        assert s_all is not None
        obs_t: torch.Tensor | StructuredObs = s_all.slice_rows(side_rows).to(device)
    else:
        obs_t = torch.from_numpy(np.ascontiguousarray(obs_flat[side_rows])).to(device)

    use_amp = bool(amp and device.type == "cuda" and torch.cuda.is_bf16_supported())
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        if needs_struct:
            logits, vals, pair = agent(obs_t, loops=loops)
        else:
            logits, vals, pair = agent(obs_t)
    logits, vals, pair = logits.float(), vals.float(), pair.float()

    comps, n = pad_flat_choices(flat_comps, offsets, side_rows)
    scores = choice_logits(
        logits,
        torch.from_numpy(comps).to(device),
        torch.from_numpy(n).to(device),
        pair,
        agent.pair_emb,
    )
    if temp != 1.0 and temp > 0.0:
        scores = scores / temp
    probs = torch.softmax(scores, dim=1)
    picks = torch.multinomial(probs, 1).squeeze(1).cpu().numpy().astype(np.int32)

    if perturb_prob > 0.0:
        r = rng or random
        for k in range(m):
            nk = int(n[k])
            if nk > 1 and r.random() < perturb_prob:
                picks[k] = r.randrange(nk)
    return picks, vals.cpu().numpy().astype(np.float32)


def collect_offpolicy_vec(
    buf: SampleBuffer,
    agent: torch.nn.Module,
    opponent: torch.nn.Module | str,
    *,
    battles: int,
    team_pool: ppk_py.TeamPool | None,
    device: torch.device,
    rng: random.Random,
    next_battle_id: int,
    envs: int = 64,
    threads: int = 8,
    temp_me: float = 1.0,
    temp_opp: float = 1.0,
    perturb_me: float = 0.0,
    perturb_opp: float = 0.0,
    max_turns_per_battle: int = 8,
    td_lambda: float = 0.85,
    z_weight: float = 0.6,
    weight: float = 1.0,
    amp: bool = True,
    loops: int | None = None,
    max_steps: int = 12000,
    cts: bool = False,
) -> tuple[int, int]:
    """Stream A: fast parallel `VecEnv` collector for off-policy / exploiter / heuristic / perturbed
    battles. Records paired `(p0, p1)` Move-turn `StructuredObs` with `z` + `TD(λ)` targets.

    When `cts=True`, maintains a `VecCTSTracker` across both sides of every battle so all recorded
    observations and CTS policy inputs stay strictly zero-leakage CTS-masked.

    Returns `(battles_collected, updated_next_battle_id)`.
    """
    if battles <= 0:
        return 0, next_battle_id
    n_envs = max(1, min(envs, battles))
    builtin = normalize_builtin_opponent(opponent) if isinstance(opponent, str) else None
    opp_is_cts = bool(cts if opponent is agent else getattr(opponent, "cts", False))
    master = random_seed(rng)
    common = {
        "threads": threads or None,
        "record": False,
        "fast_rng": True,
        "autoreset": "same_step",
        "opponent": builtin,
        "side_randomize": bool(builtin is not None),
        "observe_builtin": bool(builtin is not None),
    }
    venv = (
        ppk_py.VecEnv.from_pool(n_envs, team_pool, master, **common)
        if team_pool is not None
        else ppk_py.VecEnv.from_random(n_envs, master, fast=True, **common)
    )
    obs = np.zeros((2 * n_envs, OBS_LEN), dtype=np.float32)
    rows = np.zeros((2 * n_envs * MAX_ROWS_PER_SIDE, COMPONENTS), dtype=np.int16)
    offsets = np.zeros(2 * n_envs + 1, dtype=np.int32)
    ended = np.zeros(n_envs, dtype=np.uint8)
    winners = np.zeros(n_envs, dtype=np.int8)
    turns = np.zeros(n_envs, dtype=np.int32)
    venv.bind(obs=obs, rows=rows, offsets=offsets, ended=ended, winners=winners, turns=turns)
    sbuf = StructuredBuffers(n_envs)
    cts_vec = VecCTSTracker(n_envs) if (cts or opp_is_cts) else None

    # Initial observations & legal actions before step 0
    venv.observe_into(obs)
    venv.legal_actions_into(rows, offsets)

    ep_buf: list[list[tuple[StructuredObs, StructuredObs, float, float]]] = [[] for _ in range(n_envs)]
    done_battles = 0
    bid = next_battle_id
    step = 0

    with ExitStack() as stack:
        stack.enter_context(frozen_inference_tables(agent, amp=amp))
        if isinstance(opponent, torch.nn.Module) and opponent is not agent:
            stack.enter_context(frozen_inference_tables(opponent, amp=amp))
        while done_battles < battles and step < max_steps:
            step += 1
            s_raw = sbuf.observe(venv, obs)
            s_cts = cts_vec.update_and_mask(s_raw, obs)[0] if cts_vec is not None else s_raw
            s_rec = s_cts if cts else s_raw
            s_opp = s_cts if opp_is_cts else s_raw
            counts = np.diff(offsets)
            is_preview = obs[:, REQUEST_STATE] == TEAM_PREVIEW
            flat_comps = encode_vec_rows(rows, offsets, is_preview)

            # Evaluate our agent's value on all Move-turn slots for TD(λ) bootstrap + action selection
            req0 = obs[0::2, REQUEST_STATE]
            req1 = obs[1::2, REQUEST_STATE]
            both_move = (req0 == 3.0) & (req1 == 3.0)

            if builtin is not None:
                bot_sides = np.frombuffer(venv.builtin_sides(), dtype=np.uint8)
                my_sides = 1 - bot_sides
                my_rows = 2 * np.arange(n_envs, dtype=np.int64) + my_sides
                active_mask = counts[my_rows] > 0
                act_rows = my_rows[active_mask]
                picks, vals_me = _sample_actions_vec(
                    agent, obs, s_rec, flat_comps, offsets, act_rows, device,
                    temp=temp_me, perturb_prob=perturb_me, amp=amp, loops=loops, rng=rng,
                )
                val_map = np.zeros(2 * n_envs, dtype=np.float32)
                val_map[act_rows] = vals_me
                # Estimate opponent-side value as -v_me for TD bootstrap on Move turns
                if both_move.any():
                    mv_slots = np.where(both_move)[0]
                    for i in mv_slots:
                        s_me = int(my_sides[i])
                        v_m = float(val_map[2 * i + s_me])
                        v0 = v_m if s_me == 0 else -v_m
                        ep_buf[i].append((_copy_row(s_rec, 2 * i), _copy_row(s_rec, 2 * i + 1), v0, -v0))
                actions = np.full(n_envs, -1, dtype=np.int32)
                actions[active_mask] = picks
            else:
                assert isinstance(opponent, torch.nn.Module)
                # Seat assignment: even slots have agent on p0, odd slots have agent on p1
                my_sides = (np.arange(n_envs, dtype=np.int64) & 1)
                opp_sides = 1 - my_sides
                my_rows = 2 * np.arange(n_envs, dtype=np.int64) + my_sides
                opp_rows = 2 * np.arange(n_envs, dtype=np.int64) + opp_sides

                my_act_mask = counts[my_rows] > 0
                opp_act_mask = counts[opp_rows] > 0
                my_act_rows = my_rows[my_act_mask]
                opp_act_rows = opp_rows[opp_act_mask]

                my_picks, vals_me = _sample_actions_vec(
                    agent, obs, s_rec, flat_comps, offsets, my_act_rows, device,
                    temp=temp_me, perturb_prob=perturb_me, amp=amp, loops=loops, rng=rng,
                )
                opp_picks, _ = _sample_actions_vec(
                    opponent, obs, s_opp, flat_comps, offsets, opp_act_rows, device,
                    temp=temp_opp, perturb_prob=perturb_opp, amp=amp, loops=loops, rng=rng,
                )

                val_map = np.zeros(2 * n_envs, dtype=np.float32)
                val_map[my_act_rows] = vals_me
                if both_move.any():
                    mv_slots = np.where(both_move)[0]
                    for i in mv_slots:
                        s_me = int(my_sides[i])
                        v_m = float(val_map[2 * i + s_me])
                        v0 = v_m if s_me == 0 else -v_m
                        ep_buf[i].append((_copy_row(s_rec, 2 * i), _copy_row(s_rec, 2 * i + 1), v0, -v0))

                actions = np.full(2 * n_envs, -1, dtype=np.int32)
                actions[my_act_rows] = my_picks
                actions[opp_act_rows] = opp_picks

            venv.step_bound(actions)
            failed = np.frombuffer(venv.failed(), dtype=np.uint8)
            if failed.any():
                venv.take_errors()

            done_slots = np.where(ended != 0)[0]
            if cts_vec is not None and len(done_slots) > 0:
                cts_vec.reset_envs(done_slots)
            for i in done_slots:
                ep = ep_buf[i]
                ep_buf[i] = []
                if failed[i] or not ep or done_battles >= battles:
                    continue
                w = int(winners[i])
                z0 = 1.0 if w == 0 else (-1.0 if w == 1 else 0.0)
                z1 = -z0
                v0_list = [x[2] for x in ep]
                td0 = _td_lambda_returns(v0_list, z0, lam=td_lambda)
                # Subsample uniformly if battle exceeded max_turns_per_battle
                indices = list(range(len(ep)))
                if len(indices) > max_turns_per_battle:
                    indices = sorted(rng.sample(indices, max_turns_per_battle))
                for k in indices:
                    o0, o1, _, _ = ep[k]
                    t0 = z_weight * z0 + (1.0 - z_weight) * td0[k]
                    buf.add_pair(
                        o0, o1,
                        target0=t0, target1=-t0,
                        z0=z0, z1=z1,
                        weight=weight, source=SRC_OFFPOLICY, battle_id=bid,
                    )
                bid += 1
                done_battles += 1

    return done_battles, bid


class MCRolloutLabeler:
    """Labels arbitrary mid-battle `ppk_py.Env` positions via `R` parallel reseeded rollouts
    under a fast neural `agent` inside one persistent `ppk_py.VecEnv(R)`."""

    def __init__(
        self,
        agent: torch.nn.Module,
        device: torch.device,
        *,
        rollouts: int = 32,
        threads: int = 8,
        amp: bool = True,
        loops: int | None = None,
        rng: random.Random | None = None,
        cts: bool = False,
    ):
        self.agent = agent.eval()
        self.device = device
        self.rollouts = max(2, rollouts)
        self.threads = threads
        self.amp = amp
        self.loops = loops
        self.rng = rng or random.Random(1)
        self.cts = bool(cts)
        self._venv: ppk_py.VecEnv | None = None
        self._obs: np.ndarray | None = None
        self._rows: np.ndarray | None = None
        self._offsets: np.ndarray | None = None
        self._ended: np.ndarray | None = None
        self._winners: np.ndarray | None = None
        self._turns: np.ndarray | None = None
        self._sbuf: StructuredBuffers | None = None
        self._cts_vec: VecCTSTracker | None = None

    def _ensure(self, env: ppk_py.Env) -> ppk_py.VecEnv:
        if self._venv is not None:
            return self._venv
        r = self.rollouts
        venv = ppk_py.VecEnv.from_env(env, r, threads=self.threads or None)
        obs = np.zeros((2 * r, OBS_LEN), dtype=np.float32)
        rows = np.zeros((2 * r * MAX_ROWS_PER_SIDE, COMPONENTS), dtype=np.int16)
        offsets = np.zeros(2 * r + 1, dtype=np.int32)
        ended = np.zeros(r, dtype=np.uint8)
        winners = np.zeros(r, dtype=np.int8)
        turns = np.zeros(r, dtype=np.int32)
        venv.bind(obs=obs, rows=rows, offsets=offsets, ended=ended, winners=winners, turns=turns)
        self._venv = venv
        self._obs = obs
        self._rows = rows
        self._offsets = offsets
        self._ended = ended
        self._winners = winners
        self._turns = turns
        self._sbuf = StructuredBuffers(r) if getattr(self.agent, "needs_structured", False) else None
        self._cts_vec = VecCTSTracker(r) if (self.cts and self._sbuf is not None) else None
        return venv

    def label(
        self,
        env: ppk_py.Env,
        *,
        max_steps: int = 120,
        cts0: SingleEnvCTSTracker | None = None,
        cts1: SingleEnvCTSTracker | None = None,
    ) -> float:
        """Roll `env` out `self.rollouts` times with independent `fast,<hex>` seeds.
        Returns unbiased expected outcome for side 0 (`p1`) in `[-1, 1]`."""
        venv = self._ensure(env)
        assert self._obs is not None and self._rows is not None and self._offsets is not None
        assert self._ended is not None and self._winners is not None
        r = self.rollouts

        venv.fork_from(env, seeds=random_seed(self.rng), fast_rng=True)
        venv.observe_into(self._obs)
        venv.legal_actions_into(self._rows, self._offsets)

        if self._cts_vec is not None:
            if cts0 is not None:
                self._cts_vec.seed_from_single(cts0, cts1, side=0)
                if cts1 is None:
                    self._cts_vec.rev_item[1::2] = 0
                    self._cts_vec.rev_ability[1::2] = 0
                    self._cts_vec.rev_moves[1::2] = 0
                    self._cts_vec.rev_move_cnt[1::2] = 0
                    self._cts_vec.last_turn[1::2] = -1
                    self._cts_vec.side_mask[1::2] = True
            else:
                self._cts_vec.reset_envs(list(range(r)))
                self._cts_vec.side_mask[:] = True

        done_mask = np.zeros(r, dtype=bool)
        outcomes = np.zeros(r, dtype=np.float32)

        with frozen_inference_tables(self.agent, amp=self.amp):
            for _ in range(max_steps):
                counts = np.diff(self._offsets)
                alive_rows = np.where((np.repeat(~done_mask, 2)) & (counts > 0))[0]
                if len(alive_rows) == 0:
                    break
                s_all = self._sbuf.observe(venv, self._obs) if self._sbuf is not None else None
                if s_all is not None and self._cts_vec is not None:
                    s_all, _ = self._cts_vec.update_and_mask(s_all, self._obs)
                is_preview = self._obs[:, REQUEST_STATE] == TEAM_PREVIEW
                flat_comps = encode_vec_rows(self._rows, self._offsets, is_preview)

                # Skip GPU forward for rows with only 1 legal choice (forced single switch/pass)
                multi_rows = alive_rows[counts[alive_rows] > 1]
                actions = np.full(2 * r, -1, dtype=np.int32)
                actions[alive_rows] = 0
                if len(multi_rows) > 0:
                    picks, _ = _sample_actions_vec(
                        self.agent, self._obs, s_all, flat_comps, self._offsets, multi_rows,
                        self.device, temp=1.0, amp=self.amp, loops=self.loops, rng=self.rng,
                    )
                    actions[multi_rows] = picks
                venv.step_bound(actions)
                failed = np.frombuffer(venv.failed(), dtype=np.uint8)
                if failed.any():
                    venv.take_errors()
                newly = (~done_mask) & ((self._ended != 0) | (failed != 0))
                if newly.any():
                    w = self._winners[newly]
                    f = failed[newly]
                    outcomes[newly] = np.where(f != 0, 0.0, np.where(w == 0, 1.0, np.where(w == 1, -1.0, 0.0)))
                    done_mask[newly] = True
                if done_mask.all():
                    break

        return float(outcomes.mean())


def _step_to_next_move(
    env: ppk_py.Env,
    c0: str | None,
    c1: str | None,
    policy: PolicyPlayer,
    *,
    max_switches: int = 3,
    cts_pair: tuple[SingleEnvCTSTracker, SingleEnvCTSTracker] | None = None,
) -> ppk_py.Env | None:
    """Clone `env`, step by `(c0, c1)`, resolve up to `max_switches` greedy `forceSwitch`es,
    and return the resulting Move-turn `Env` (or `None` if battle ended/panicked)."""
    child = env.clone()
    try:
        child.step(c0, c1)
        for _ in range(max_switches):
            if child.done:
                return None
            r0, r1 = child.request_state(0), child.request_state(1)
            if r0 == "move" and r1 == "move":
                return child
            ch0 = child.legal_choices(0)
            ch1 = child.legal_choices(1)
            a0 = a1 = None
            o0_cts = cts_pair[0].observe(child, 0) if cts_pair is not None else None
            o1_cts = cts_pair[1].observe(child, 1) if cts_pair is not None else None
            if ch0:
                if len(ch0) == 1:
                    a0 = ch0[0]
                else:
                    o0 = np.frombuffer(child.observation_array(0), dtype=np.float32).copy()
                    c0_arr = encode_env_actions(child, 0, o0)
                    o0_in = (o0_cts if o0_cts is not None else observe_env_structured(child, 0, o0)) if policy.needs_structured else o0
                    a0 = ch0[policy.act_single(o0_in, c0_arr)[0]]
            if ch1:
                if len(ch1) == 1:
                    a1 = ch1[0]
                else:
                    o1 = np.frombuffer(child.observation_array(1), dtype=np.float32).copy()
                    c1_arr = encode_env_actions(child, 1, o1)
                    o1_in = (o1_cts if o1_cts is not None else observe_env_structured(child, 1, o1)) if policy.needs_structured else o1
                    a1 = ch1[policy.act_single(o1_in, c1_arr)[0]]
            child.step(a0, a1)
    except Exception:
        return None
    if not child.done and child.request_state(0) == "move" and child.request_state(1) == "move":
        return child
    return None


def _observe_pair(env: ppk_py.Env) -> tuple[StructuredObs, StructuredObs]:
    f0 = np.frombuffer(env.observation_array(0), dtype=np.float32).copy()
    f1 = np.frombuffer(env.observation_array(1), dtype=np.float32).copy()
    return observe_env_structured(env, 0, f0), observe_env_structured(env, 1, f1)


def collect_offpolicy_mc(
    buf: SampleBuffer,
    base_player: PolicyPlayer,
    mc_labeler: MCRolloutLabeler,
    *,
    positions: int,
    team_pool: ppk_py.TeamPool | None,
    opp_players: list[PolicyPlayer],
    rng: random.Random,
    next_battle_id: int,
    samples_per_battle: int = 4,
    weight: float = 3.0,
    max_decisions: int = 120,
    spread_aug_prob: float = 0.0,
    cts: bool = False,
    verbose: bool = True,
) -> tuple[int, int]:
    """Stream C2: generate diverse off-policy & tactical child states from heuristics,
    max_base_power, exploiters, cross-arch checkpoints, and exploratory perturbations —
    DISCARDING the biased weak-opponent / random-continuation game outcome and labeling
    every sampled state with unbiased symmetric strong-play `MC-R` rollouts!

    Returns `(pairs_labeled, updated_next_battle_id)`.
    """
    if positions <= 0:
        return 0, next_battle_id

    greedy_player = PolicyPlayer(base_player.agent, base_player.device, greedy=True,
                                 amp=base_player.amp, loops=base_player.loops)
    bid = next_battle_id
    labeled = 0
    battles_run = 0
    t0 = time.perf_counter()

    opp_kinds = ["heuristic", "maxbp", "perturbed"]
    opp_weights = [0.40, 0.20, 0.40]
    if opp_players:
        opp_kinds = ["heuristic", "maxbp", "ckpt", "perturbed"]
        opp_weights = [0.30, 0.15, 0.30, 0.25]

    while labeled < positions:
        kind = rng.choices(opp_kinds, weights=opp_weights, k=1)[0]
        cur_bid = bid
        bid += 1
        battles_run += 1

        host = None
        if kind in ("heuristic", "maxbp"):
            bname = "simple_heuristics" if kind == "heuristic" else "max_base_power"
            common = {
                "threads": 1, "record": False, "fast_rng": True, "autoreset": "off",
                "opponent": bname, "side_randomize": True, "observe_builtin": False,
            }
            host = (
                ppk_py.VecEnv.from_pool(1, team_pool, random_seed(rng), **common)
                if team_pool is not None
                else ppk_py.VecEnv.from_random(1, random_seed(rng), fast=True, **common)
            )
            opp_side = int(host.builtin_sides()[0])
            my_side = 1 - opp_side
            env = host.env(0)
        else:
            if team_pool is not None:
                t1 = team_pool.team(rng.randrange(len(team_pool)))
                t2 = team_pool.team(rng.randrange(len(team_pool)))
            else:
                t1 = ppk_py.random_team(random_seed(rng), fast=True)
                t2 = ppk_py.random_team(random_seed(rng), fast=True)
            env = ppk_py.Env(random_seed(rng), t1, t2)
            my_side = battles_run % 2
            opp_side = 1 - my_side

        opp_ckpt = rng.choice(opp_players) if (kind == "ckpt" and opp_players) else base_player
        opp_uses_cts = bool(cts if opp_ckpt is base_player else getattr(opp_ckpt.agent, "cts", False))
        candidates: list[tuple[
            ppk_py.Env,
            list[dict[str, Any]] | None,
            list[dict[str, Any]] | None,
            SingleEnvCTSTracker | None,
            SingleEnvCTSTracker | None,
        ]] = []
        tr0 = SpreadBeliefTracker() if spread_aug_prob > 0.0 else None
        tr1 = SpreadBeliefTracker() if spread_aug_prob > 0.0 else None
        cts0 = SingleEnvCTSTracker() if cts else None
        cts1 = SingleEnvCTSTracker() if cts else None

        for _ in range(max_decisions):
            if host is not None:
                if int(host.ended()[0]):
                    break
                env = host.env(0)
            elif env.done:
                break

            s_cts_step: tuple[StructuredObs, StructuredObs] | None = None
            if cts0 is not None and cts1 is not None:
                s_cts_step = (cts0.observe(env, 0), cts1.observe(env, 1))
            if tr0 is not None and tr1 is not None:
                tr0.observe(env, 0, cts_tracker=cts0)
                tr1.observe(env, 1, cts_tracker=cts1)

            both_move = env.request_state(0) == "move" and env.request_state(1) == "move"
            my_choices = env.legal_choices(my_side)
            opp_choices = env.legal_choices(opp_side)

            if both_move and rng.random() < 0.65:
                c0_snap = cts0.snapshot() if cts0 is not None else None
                c1_snap = cts1.snapshot() if cts1 is not None else None
                if tr0 is not None and tr1 is not None and rng.random() < spread_aug_prob:
                    candidates.append((env.clone(), tr1.sample_posterior(rng), tr0.sample_posterior(rng), c0_snap, c1_snap))
                else:
                    candidates.append((env.clone(), None, None, c0_snap, c1_snap))

            # Pick actions to advance this off-policy state generator battle
            idx_me = -1
            c_me: str | None = None
            c_opp: str | None = None
            if my_choices:
                if kind == "perturbed" and len(my_choices) > 1 and rng.random() < 0.25:
                    idx_me = rng.randrange(len(my_choices))
                else:
                    o_f = np.frombuffer(env.observation_array(my_side), dtype=np.float32).copy()
                    o_c = encode_env_actions(env, my_side, o_f)
                    if base_player.needs_structured:
                        o_in = s_cts_step[my_side] if s_cts_step is not None else observe_env_structured(env, my_side, o_f)
                    else:
                        o_in = o_f
                    idx_me = base_player.act_single(o_in, o_c)[0]
                c_me = my_choices[idx_me]

            if host is None and opp_choices:
                if kind == "perturbed" and len(opp_choices) > 1 and rng.random() < 0.30:
                    c_opp = rng.choice(opp_choices)
                else:
                    o_f = np.frombuffer(env.observation_array(opp_side), dtype=np.float32).copy()
                    o_c = encode_env_actions(env, opp_side, o_f)
                    if opp_ckpt.needs_structured:
                        o_in = (
                            s_cts_step[opp_side]
                            if (opp_uses_cts and s_cts_step is not None)
                            else observe_env_structured(env, opp_side, o_f)
                        )
                    else:
                        o_in = o_f
                    c_opp = opp_choices[opp_ckpt.act_single(o_in, o_c)[0]]

            # Also occasionally branch one off-policy (exploratory_me, opp) 1-ply child state!
            if both_move and my_choices and opp_choices and rng.random() < 0.30:
                alt_me = rng.choice(my_choices)
                alt_opp = c_opp if c_opp is not None else rng.choice(opp_choices)
                cc0, cc1 = (alt_me, alt_opp) if my_side == 0 else (alt_opp, alt_me)
                ch_cts = (cts0.snapshot(), cts1.snapshot()) if (cts0 is not None and cts1 is not None) else None
                ch = _step_to_next_move(env, cc0, cc1, greedy_player, cts_pair=ch_cts)
                if ch is not None:
                    c0_ch = ch_cts[0] if ch_cts is not None else None
                    c1_ch = ch_cts[1] if ch_cts is not None else None
                    if tr0 is not None and tr1 is not None and rng.random() < spread_aug_prob:
                        candidates.append((ch, tr1.sample_posterior(rng), tr0.sample_posterior(rng), c0_ch, c1_ch))
                    else:
                        candidates.append((ch, None, None, c0_ch, c1_ch))

            try:
                if host is not None:
                    host.step(np.array([idx_me], dtype=np.int32))
                else:
                    env.step(c_me, c_opp) if my_side == 0 else env.step(c_opp, c_me)
            except Exception:
                break

        if host is not None and int(host.failed()[0]):
            host.take_errors()

        if not candidates:
            continue
        k_take = min(len(candidates), samples_per_battle, positions - labeled)
        picked = rng.sample(candidates, k_take)
        for st_env, sp0, sp1, c_tr0, c_tr1 in picked:
            if sp0 is not None and sp1 is not None:
                st_env.set_spreads(0, sp0)
                st_env.set_spreads(1, sp1)
            if c_tr0 is not None and c_tr1 is not None:
                co0 = c_tr0.observe(st_env, 0)
                co1 = c_tr1.observe(st_env, 1)
                z_mc0 = mc_labeler.label(st_env, cts0=c_tr0, cts1=c_tr1)
            else:
                co0, co1 = _observe_pair(st_env)
                z_mc0 = mc_labeler.label(st_env)
            buf.add_pair(
                co0, co1,
                target0=z_mc0, target1=-z_mc0,
                z0=z_mc0, z1=-z_mc0,
                weight=weight, source=SRC_CHILD_MC, battle_id=cur_bid,
            )
            labeled += 1

        if verbose and (labeled % max(1, positions // 10) < k_take or labeled >= positions):
            dt = time.perf_counter() - t0
            print(
                f"  [offpol-mc {labeled}/{positions}] battles={battles_run} "
                f"({labeled / max(dt, 1e-3):.1f} pos/s, {dt:.1f}s)",
                flush=True,
            )

    return labeled, bid


def collect_search_and_child_mc(
    buf: SampleBuffer,
    searcher: MatrixSearcher,
    base_player: PolicyPlayer,
    mc_labeler: MCRolloutLabeler | None,
    *,
    battles: int,
    team_pool: ppk_py.TeamPool | None,
    opp_players: list[PolicyPlayer],
    rng: random.Random,
    next_battle_id: int,
    children_per_battle: int = 3,
    td_lambda: float = 0.80,
    w_z: float = 0.4,
    w_search: float = 0.3,
    w_td: float = 0.3,
    traj_weight: float = 2.0,
    child_weight: float = 3.0,
    max_decisions: int = 300,
    verbose: bool = True,
) -> tuple[int, int, int]:
    """Stream B (search-backed trajectories) + Stream C (exact search-child MC-R labeling).

    Rotates opponents across search self-play and archived exploiters/checkpoints (or exploratory
    raw policy when no opponent checkpoints are provided) so `V_hat` calibrates across strong
    search trajectories and off-policy opponent lines without weak-opponent bias.

    Returns `(battles_done, child_pairs_labeled, updated_next_battle_id)`.
    """
    if battles <= 0:
        return 0, 0, next_battle_id

    greedy_player = PolicyPlayer(base_player.agent, base_player.device, greedy=True,
                                 amp=base_player.amp, loops=base_player.loops)
    bid = next_battle_id
    done_battles = 0
    child_pairs = 0
    t0 = time.perf_counter()

    # Opponent schedule: pure strong symmetric opponents (search vs search + search vs exploiters/ckpts)
    # so Stream B ground-truth `z` has zero weak-opponent bias!
    if opp_players:
        opp_kinds = ["search", "ckpt"]
        opp_weights = [0.50, 0.50]
    else:
        opp_kinds = ["search", "raw_perturbed"]
        opp_weights = [0.60, 0.40]

    for b in range(battles):
        kind = rng.choices(opp_kinds, weights=opp_weights, k=1)[0]
        my_side = b % 2
        opp_side = 1 - my_side
        cur_bid = bid
        bid += 1

        if team_pool is not None:
            t1 = team_pool.team(rng.randrange(len(team_pool)))
            t2 = team_pool.team(rng.randrange(len(team_pool)))
        else:
            t1 = ppk_py.random_team(random_seed(rng), fast=True)
            t2 = ppk_py.random_team(random_seed(rng), fast=True)
        env = ppk_py.Env(random_seed(rng), t1, t2)

        opp_ckpt = rng.choice(opp_players) if (kind == "ckpt" and opp_players) else base_player
        use_cts = bool(searcher.cfg.cts)
        opp_uses_cts = bool(use_cts if opp_ckpt is base_player else getattr(opp_ckpt.agent, "cts", False))
        cts0 = SingleEnvCTSTracker() if use_cts else None
        cts1 = SingleEnvCTSTracker() if use_cts else None
        traj: list[tuple[StructuredObs, StructuredObs, float]] = []  # (o0, o1, v_search_for_p0)
        child_budget = children_per_battle if mc_labeler is not None else 0
        panicked = False

        for _ in range(max_decisions):
            if env.done:
                break

            s_cts_step: tuple[StructuredObs, StructuredObs] | None = None
            if cts0 is not None and cts1 is not None:
                s_cts_step = (cts0.observe(env, 0), cts1.observe(env, 1))

            my_choices = env.legal_choices(my_side)
            opp_choices = env.legal_choices(opp_side)
            both_move = env.request_state(0) == "move" and env.request_state(1) == "move"

            c_me: str | None = None
            c_opp: str | None = None
            res_me = None

            if my_choices:
                res_me = searcher.decide(env, my_side, my_choices)
                c_me = res_me.choice
                if both_move and res_me.leaves > 0:
                    o0, o1 = s_cts_step if s_cts_step is not None else _observe_pair(env)
                    v_raw = res_me.raw_value if res_me.raw_value is not None else res_me.value
                    v_s0 = float(np.clip(v_raw, -0.98, 0.98)) * (1.0 if my_side == 0 else -1.0)
                    traj.append((o0, o1, v_s0))

            if opp_choices:
                if kind == "search":
                    res_opp = searcher.decide(env, opp_side, opp_choices)
                    c_opp = res_opp.choice
                else:
                    if kind == "raw_perturbed" and len(opp_choices) > 1 and rng.random() < 0.12:
                        c_opp = rng.choice(opp_choices)
                    else:
                        o_f = np.frombuffer(env.observation_array(opp_side), dtype=np.float32).copy()
                        o_c = encode_env_actions(env, opp_side, o_f)
                        if opp_ckpt.needs_structured:
                            o_in = (
                                s_cts_step[opp_side]
                                if (opp_uses_cts and s_cts_step is not None)
                                else observe_env_structured(env, opp_side, o_f)
                            )
                        else:
                            o_in = o_f
                        c_opp = opp_choices[opp_ckpt.act_single(o_in, o_c)[0]]

            # Stream C: label 1-2 off-policy search-matrix child states from this Move turn via MC-R
            if (
                child_budget > 0
                and mc_labeler is not None
                and both_move
                and res_me is not None
                and res_me.leaves > 0
                and len(opp_choices) > 0
                and rng.random() < 0.55
            ):
                # Pick 1 alternative candidate from `res_me.candidates` + opponent's action (or random top reply)
                alt_my = my_choices[int(rng.choice(res_me.candidates))]
                alt_opp = c_opp if (c_opp is not None and rng.random() < 0.5) else rng.choice(opp_choices)
                cc0, cc1 = (alt_my, alt_opp) if my_side == 0 else (alt_opp, alt_my)
                ch_cts = (cts0.snapshot(), cts1.snapshot()) if (cts0 is not None and cts1 is not None) else None
                child_env = _step_to_next_move(env, cc0, cc1, greedy_player, cts_pair=ch_cts)
                if child_env is not None:
                    if ch_cts is not None:
                        co0 = ch_cts[0].observe(child_env, 0)
                        co1 = ch_cts[1].observe(child_env, 1)
                        z_mc0 = mc_labeler.label(child_env, cts0=ch_cts[0], cts1=ch_cts[1])
                    else:
                        co0, co1 = _observe_pair(child_env)
                        z_mc0 = mc_labeler.label(child_env)
                    buf.add_pair(
                        co0, co1,
                        target0=z_mc0, target1=-z_mc0,
                        z0=z_mc0, z1=-z_mc0,
                        weight=child_weight, source=SRC_CHILD_MC, battle_id=cur_bid,
                    )
                    child_pairs += 1
                    child_budget -= 1

            try:
                env.step(c_me, c_opp) if my_side == 0 else env.step(c_opp, c_me)
            except Exception:
                panicked = True
                break

        searcher.clear_battle(env)

        if panicked or not env.done or env.winner is None:
            z0 = 0.0
        else:
            z0 = 1.0 if env.winner == "p1" else (-1.0 if env.winner == "p2" else 0.0)

        if not panicked and traj:
            vs_list = [x[2] for x in traj]
            td0 = _td_lambda_returns(vs_list, z0, lam=td_lambda)
            for (o0, o1, vs0), g0 in zip(traj, td0):
                t0 = w_z * z0 + w_search * vs0 + w_td * g0
                buf.add_pair(
                    o0, o1,
                    target0=t0, target1=-t0,
                    z0=z0, z1=-z0,
                    v_search0=vs0, v_search1=-vs0,
                    weight=traj_weight, source=SRC_SEARCH_TRAJ, battle_id=cur_bid,
                )
            done_battles += 1

        if verbose and ((b + 1) % max(1, battles // 10) == 0 or b + 1 == battles):
            dt = time.perf_counter() - t0
            print(
                f"  [search {b + 1}/{battles}] traj_samples={sum(s == SRC_SEARCH_TRAJ for s in buf.source)} "
                f"child_mc_pairs={child_pairs} ({dt:.1f}s)",
                flush=True,
            )

    return done_battles, child_pairs, bid


def _split_pairs_by_battle(
    battle_id: np.ndarray,
    source: np.ndarray,
    val_frac: float = 0.15,
    seed: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(train_pair_starts, val_pair_starts)` where each entry is an even index `2*k`
    (paired with `2*k + 1`), split strictly by `battle_id` and stratified by `source`."""
    n = len(battle_id)
    assert n % 2 == 0, "SampleBuffer stores paired (p0, p1) entries"
    pair_starts = np.arange(0, n, 2, dtype=np.int64)
    # Assign each battle_id to its primary source (so search battles stratify cleanly)
    bid_to_src: dict[int, int] = {}
    for p in pair_starts:
        b = int(battle_id[p])
        s = int(source[p])
        if b not in bid_to_src or s > bid_to_src[b]:
            bid_to_src[b] = s

    rng = random.Random(seed)
    val_bids: set[int] = set()
    by_src: dict[int, list[int]] = {}
    for b, s in bid_to_src.items():
        by_src.setdefault(s, []).append(b)
    for bids in by_src.values():
        bids_sorted = sorted(bids)
        rng.shuffle(bids_sorted)
        n_val = max(1, int(round(len(bids_sorted) * val_frac))) if len(bids_sorted) >= 2 else 0
        val_bids.update(bids_sorted[:n_val])

    is_val = np.array([int(battle_id[p]) in val_bids for p in pair_starts], dtype=bool)
    return pair_starts[~is_val], pair_starts[is_val]


def _slice_obs(data: dict[str, np.ndarray], idx: np.ndarray, device: torch.device) -> StructuredObs:
    return StructuredObs(
        torch.from_numpy(np.ascontiguousarray(data["field"][idx])).to(device=device, dtype=torch.float32),
        torch.from_numpy(np.ascontiguousarray(data["mon_ids"][idx])).to(device=device, dtype=torch.long),
        torch.from_numpy(np.ascontiguousarray(data["mon_feats"][idx])).to(device=device, dtype=torch.float32),
        torch.from_numpy(np.ascontiguousarray(data["history"][idx])).to(device=device, dtype=torch.long),
        torch.from_numpy(np.ascontiguousarray(data["extra"][idx])).to(device=device, dtype=torch.float32),
    )


def _inject_paired_world_stats(
    obs_t: StructuredObs,
    *,
    jitter_std: float = 0.0,
    generator: torch.Generator | None = None,
) -> StructuredObs:
    """Given an interleaved `(p0, p1)` paired batch `[2*P, ...]`, inject each row's partner's
    own `stored_stats` into its `known == 1` foe rows."""
    n_rows = len(obs_t)
    assert n_rows % 2 == 0
    swap_idx = torch.arange(n_rows, device=obs_t.field.device).view(-1, 2).flip(1).reshape(-1)
    return inject_world_stats(obs_t, obs_t.index(swap_idx), jitter_std=jitter_std, generator=generator)


def _explained_variance(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    var = float(np.var(y_true))
    if var < 1e-8:
        return 0.0
    return float(1.0 - np.var(y_true - y_pred) / var)


@torch.no_grad()
def evaluate_dataset(
    agent: torch.nn.Module,
    ref_agent: torch.nn.Module | None,
    data: dict[str, np.ndarray],
    pair_starts: np.ndarray,
    device: torch.device,
    *,
    batch_pairs: int = 512,
    amp: bool = True,
    loops: int | None = None,
    world_stats: bool = False,
) -> dict[str, Any]:
    """Evaluate value accuracy, zero-sum antisymmetry, OOB rate, and policy drift on `pair_starts`."""
    agent.eval()
    if len(pair_starts) == 0:
        return {}
    use_amp = bool(amp and device.type == "cuda" and torch.cuda.is_bf16_supported())

    preds_all: list[np.ndarray] = []
    tgts_all: list[np.ndarray] = []
    zs_all: list[np.ndarray] = []
    ws_all: list[np.ndarray] = []
    srcs_all: list[np.ndarray] = []
    sym_errs: list[np.ndarray] = []
    pol_mses: list[float] = []

    for start in range(0, len(pair_starts), batch_pairs):
        ps = pair_starts[start : start + batch_pairs]
        rows = np.empty(2 * len(ps), dtype=np.int64)
        rows[0::2] = ps
        rows[1::2] = ps + 1
        obs_t = _slice_obs(data, rows, device)
        obs_in = _inject_paired_world_stats(obs_t) if world_stats else obs_t
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits, vals, pair = agent(obs_in, loops=loops)
            if ref_agent is not None:
                ref_logits, _, ref_pair = ref_agent(obs_t, loops=loops)
        vals_np = vals.float().cpu().numpy()
        preds_all.append(vals_np)
        tgts_all.append(data["target"][rows])
        zs_all.append(data["z_outcome"][rows])
        ws_all.append(data["weight"][rows])
        srcs_all.append(data["source"][rows])
        sym_errs.append(np.abs(vals_np[0::2] + vals_np[1::2]))
        if ref_agent is not None:
            l_mse = float(F.mse_loss(logits.float(), ref_logits.float()).item())
            p_mse = float(F.mse_loss(pair.float(), ref_pair.float()).item()) if pair.numel() else 0.0
            pol_mses.append(l_mse + p_mse)

    preds = np.concatenate(preds_all)
    tgts = np.concatenate(tgts_all)
    zs = np.concatenate(zs_all)
    ws = np.concatenate(ws_all)
    srcs = np.concatenate(srcs_all)
    sym = np.concatenate(sym_errs)

    sq_t = (preds - tgts) ** 2
    sq_z = (preds - zs) ** 2
    out: dict[str, Any] = {
        "n": int(len(preds)),
        "wmse_target": float(np.sum(ws * sq_t) / max(np.sum(ws), 1e-8)),
        "mse_target": float(np.mean(sq_t)),
        "evar_target": _explained_variance(tgts, preds),
        "mse_z": float(np.mean(sq_z)),
        "evar_z": _explained_variance(zs, preds),
        "bce_z": compute_static_bce(torch.from_numpy(preds), torch.from_numpy(zs)),
        "bce_target": compute_static_bce(torch.from_numpy(preds), torch.from_numpy(tgts)),
        "sym_err": float(np.mean(sym)),
        "oob_frac": float(np.mean(np.abs(preds) > 1.0)),
        "pol_mse": float(np.mean(pol_mses)) if pol_mses else 0.0,
        "by_source": {},
    }
    for s_id, s_name in SOURCE_NAMES.items():
        m = srcs == s_id
        if m.any():
            out["by_source"][s_name] = {
                "n": int(m.sum()),
                "mse_target": float(np.mean(sq_t[m])),
                "evar_target": _explained_variance(tgts[m], preds[m]),
                "mse_z": float(np.mean(sq_z[m])),
                "evar_z": _explained_variance(zs[m], preds[m]),
                "sym_err": float(np.mean(np.abs(preds[m][0::2] + preds[m][1::2]))),
            }
    return out


def train_value_ft(
    checkpoint: str | Path,
    data: dict[str, np.ndarray],
    out_dir: Path,
    *,
    mode: str = "trunk-kl",
    device: str | torch.device = "cuda",
    epochs: int = 10,
    batch_pairs: int = 256,
    lr_head: float = 1e-4,
    lr_trunk: float = 1e-5,
    weight_decay: float = 1e-3,
    sym_coef: float = 0.25,
    pol_anchor_coef: float = 1.0,
    aux_anchor_coef: float = 0.1,
    source_weights: tuple[float, float, float] | None = None,
    val_focus: str = "all",
    val_frac: float = 0.15,
    seed: int = 1,
    amp: bool = True,
    loops: int | None = None,
    world_stats: bool = False,
    world_stat_jitter: float = 0.0,
    huber_delta: float = 0.0,
    value_loss: str = "auto",
    value_bins: int = 51,
    hl_gauss_sigma: float = 0.75,
) -> dict[str, Any]:
    """Fine-tune `V_hat` on `data` in mode `'head'`, `'trunk-kl'`, or `'critic-only'`."""
    if mode not in ("head", "trunk-kl", "critic-only"):
        raise ValueError(f"unknown mode {mode!r}; expected 'head', 'trunk-kl', or 'critic-only'")
    raw_vloss = str(value_loss).lower().strip()
    if raw_vloss != "auto" and raw_vloss not in VALID_VALUE_LOSSES:
        raise ValueError(f"unknown value_loss {value_loss!r}; expected 'auto' or one of {VALID_VALUE_LOSSES}")
    eff_huber_delta = float(huber_delta) if huber_delta > 0.0 else 0.5
    dev = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Optionally reweight sources without modifying the caller's dict in place
    if source_weights is not None:
        w_lut = np.asarray(source_weights, dtype=np.float32)
        data = dict(data)
        data["weight"] = w_lut[data["source"]]

    agent, ckpt_info = load_agent(checkpoint, dev)
    if not getattr(agent, "needs_structured", False):
        raise ValueError("ppk-value-ft currently targets LoopedEntityTransformer checkpoints")
    if raw_vloss == "auto":
        eff_vloss = default_value_loss_for_mode(
            getattr(agent.config, "value_mode", "scalar"), huber_delta=huber_delta,
        )
        eff_bins = int(getattr(agent.config, "value_bins", value_bins))
        eff_sigma = float(getattr(agent.config, "hl_gauss_sigma", hl_gauss_sigma))
    else:
        eff_vloss = raw_vloss
        eff_bins = int(value_bins)
        eff_sigma = float(hl_gauss_sigma)
    target_vmode = value_mode_for_loss(eff_vloss)

    ref_agent = copy.deepcopy(agent).eval()
    for p in ref_agent.parameters():
        p.requires_grad_(False)

    # Upgrade a blind checkpoint with the zero-init `world_stat_proj` residual adapter for V_world
    # and/or switch value_mode (e.g., scalar -> bce or hl_gauss) cleanly without disturbing the trunk.
    need_world_up = bool(world_stats and not getattr(agent.config, "world_stats", False))
    need_vmode_up = bool(
        getattr(agent.config, "value_mode", "scalar") != target_vmode
        or (target_vmode == "hl_gauss" and int(getattr(agent.config, "value_bins", 51)) != eff_bins)
    )
    if need_world_up or need_vmode_up:
        new_cfg = copy.deepcopy(agent.config)
        if need_world_up:
            new_cfg.world_stats = True
        if need_vmode_up:
            new_cfg.value_mode = target_vmode
            new_cfg.value_bins = eff_bins
            new_cfg.hl_gauss_sigma = eff_sigma
        upgraded = make_agent(new_cfg).to(dev)
        src_sd = dict(agent.state_dict())
        dst_sd = upgraded.state_dict()
        for k in list(src_sd.keys()):
            if k in dst_sd and src_sd[k].shape != dst_sd[k].shape and k.startswith("value_head."):
                src_sd.pop(k)
        missing, unexpected = upgraded.load_state_dict(src_sd, strict=False)
        def ok_miss(k: str) -> bool:
            return k.startswith(("world_stat_proj.", "value_head."))
        if unexpected or not all(ok_miss(k) for k in missing):
            raise RuntimeError(f"unexpected state_dict diff upgrading checkpoint: missing={missing}, unexpected={unexpected}")
        upgraded.world_stats = bool(new_cfg.world_stats)
        upgraded.cts = bool(getattr(agent, "cts", False))
        agent = upgraded

    # Configure trainable parameter groups by mode (world_stat_proj trains with head_params!)
    head_params = list(agent.value_head.parameters())
    if getattr(agent, "world_stat_proj", None) is not None:
        head_params.extend(agent.world_stat_proj.parameters())
    head_ids = {id(p) for p in head_params}
    trunk_params = [p for p in agent.parameters() if id(p) not in head_ids]

    if mode == "head":
        for p in trunk_params:
            p.requires_grad_(False)
        for p in head_params:
            p.requires_grad_(True)
        param_groups = [{"params": head_params, "lr": lr_head}]
        eff_pol_coef = 0.0
    elif mode == "trunk-kl":
        for p in agent.parameters():
            p.requires_grad_(True)
        param_groups = [
            {"params": head_params, "lr": lr_head},
            {"params": trunk_params, "lr": lr_trunk},
        ]
        eff_pol_coef = pol_anchor_coef
    else:  # critic-only: full 3.74M capacity dedicated purely to V_hat
        for p in agent.parameters():
            p.requires_grad_(True)
        param_groups = [
            {"params": head_params, "lr": lr_head},
            {"params": trunk_params, "lr": lr_trunk},
        ]
        eff_pol_coef = 0.0

    train_ps, val_ps = _split_pairs_by_battle(data["battle_id"], data["source"], val_frac=val_frac, seed=seed)
    if len(train_ps) == 0:
        raise ValueError("dataset has too few battles to form a training split")
    # Filter out zero-weighted training pairs if source_weights zeroed a stream
    train_ps = train_ps[data["weight"][train_ps] > 0.0]
    eval_ps = val_ps if len(val_ps) > 0 else train_ps

    def _select_score(m: dict[str, Any]) -> float:
        bs = m.get("by_source", {})
        if val_focus == "mc" and "child_mc" in bs:
            return float(bs["child_mc"]["mse_target"])
        if val_focus == "search":
            terms = [bs[k]["mse_target"] for k in ("search_traj", "child_mc") if k in bs]
            if terms:
                return float(sum(terms) / len(terms))
        return float(m["wmse_target"])

    opt = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    total_steps = max(1, epochs * math.ceil(len(train_ps) / batch_pairs))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-6)
    use_amp = bool(amp and dev.type == "cuda" and torch.cuda.is_bf16_supported())
    need_aux = bool(eff_pol_coef > 0.0 and aux_anchor_coef > 0.0 and getattr(agent, "aux", None))

    baseline = evaluate_dataset(
        agent, ref_agent, data, eval_ps, dev, batch_pairs=batch_pairs, amp=amp, loops=loops, world_stats=world_stats,
    )
    tag = f"{mode}+world" if world_stats else mode
    print(
        f"[{tag}] Epoch 0 (baseline): val_wmse={baseline['wmse_target']:.4f} "
        f"val_evar_tgt={baseline['evar_target']:.4f} val_evar_z={baseline['evar_z']:.4f} "
        f"sym={baseline['sym_err']:.4f} oob={baseline['oob_frac']:.4f}",
        flush=True,
    )
    for s_name, sm in baseline["by_source"].items():
        print(
            f"   base[{s_name:11s}] n={sm['n']:6d} mse_tgt={sm['mse_target']:.4f} "
            f"evar_tgt={sm['evar_target']:.4f} evar_z={sm['evar_z']:.4f} sym={sm['sym_err']:.4f}",
            flush=True,
        )

    best_score = _select_score(baseline)
    best_epoch = 0
    best_metrics = baseline
    best_path = out_dir / "best.pt"
    # Always write initial checkpoint so best.pt exists even if epoch 0 was already optimal
    save_agent(
        best_path, agent,
        engine_commit=ckpt_info.get("engine_commit") or engine_commit(),
        value_ft_mode=mode, value_ft_source=str(checkpoint), value_ft_epoch=0,
        world_stats=bool(world_stats),
    )

    history: list[dict[str, Any]] = [{"epoch": 0, "val": baseline}]
    rng_np = np.random.default_rng(seed)
    gen_dev = (
        torch.device(f"cuda:{torch.cuda.current_device()}")
        if dev.type == "cuda" and dev.index is None
        else dev
    )
    gen_t = torch.Generator(device=gen_dev)
    gen_t.manual_seed(seed + 1337)

    for ep in range(1, epochs + 1):
        agent.train()
        order = rng_np.permutation(train_ps)
        tr_loss_sum = 0.0
        tr_steps = 0

        for start in range(0, len(order), batch_pairs):
            ps = order[start : start + batch_pairs]
            rows = np.empty(2 * len(ps), dtype=np.int64)
            rows[0::2] = ps
            rows[1::2] = ps + 1

            obs_t = _slice_obs(data, rows, dev)
            obs_in = (
                _inject_paired_world_stats(obs_t, jitter_std=world_stat_jitter, generator=gen_t)
                if world_stats
                else obs_t
            )
            y_t = torch.from_numpy(np.ascontiguousarray(data["target"][rows])).to(dev)
            w_t = torch.from_numpy(np.ascontiguousarray(data["weight"][rows])).to(dev)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                if need_aux:
                    logits, vals, pair, aux_out, v_raw = agent(obs_in, aux=True, loops=loops, return_v_logits=True)
                    with torch.no_grad():
                        ref_logits, _, ref_pair, ref_aux = ref_agent(obs_t, aux=True, loops=loops)
                else:
                    logits, vals, pair, v_raw = agent(obs_in, aux=False, loops=loops, return_v_logits=True)
                    if eff_pol_coef > 0.0:
                        with torch.no_grad():
                            ref_logits, _, ref_pair = ref_agent(obs_t, aux=False, loops=loops)

                v_f = vals.float()
                err_elem = compute_value_loss(
                    v_raw.float(), y_t,
                    loss_type=eff_vloss, value_mode=target_vmode,
                    huber_delta=eff_huber_delta, sigma_ratio=eff_sigma,
                )
                val_loss = torch.sum(w_t * err_elem) / torch.clamp(torch.sum(w_t), min=1e-6)
                sym_loss = torch.mean((v_f[0::2] + v_f[1::2]) ** 2)
                loss = val_loss + sym_coef * sym_loss

                if eff_pol_coef > 0.0:
                    pol_loss = F.mse_loss(logits.float(), ref_logits.float())
                    if pair.numel() > 0:
                        pol_loss = pol_loss + F.mse_loss(pair.float(), ref_pair.float())
                    loss = loss + eff_pol_coef * pol_loss
                    if need_aux:
                        aux_loss = sum(
                            F.mse_loss(aux_out[k].float(), ref_aux[k].float())
                            for k in aux_out
                        ) / max(len(aux_out), 1)
                        loss = loss + aux_anchor_coef * aux_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_loss_sum += float(loss.item())
            tr_steps += 1

        val_m = evaluate_dataset(
            agent, ref_agent, data, eval_ps, dev, batch_pairs=batch_pairs, amp=amp, loops=loops, world_stats=world_stats,
        )
        history.append({"epoch": ep, "train_loss": tr_loss_sum / max(tr_steps, 1), "val": val_m})
        mark = ""
        cur_score = _select_score(val_m)
        if cur_score < best_score:
            best_score = cur_score
            best_epoch = ep
            best_metrics = val_m
            save_agent(
                best_path, agent,
                engine_commit=ckpt_info.get("engine_commit") or engine_commit(),
                value_ft_mode=mode, value_ft_source=str(checkpoint), value_ft_epoch=ep,
                world_stats=bool(world_stats),
            )
            mark = " *BEST*"
        print(
            f"[{tag}] Epoch {ep:2d}/{epochs}: train={tr_loss_sum / max(tr_steps, 1):.4f} "
            f"val_wmse={val_m['wmse_target']:.4f} val_evar_tgt={val_m['evar_target']:.4f} "
            f"val_evar_z={val_m['evar_z']:.4f} sym={val_m['sym_err']:.4f} "
            f"oob={val_m['oob_frac']:.4f} pol_mse={val_m['pol_mse']:.5f}{mark}",
            flush=True,
        )

    for s_name, sm in best_metrics["by_source"].items():
        print(
            f"   best[{s_name:11s}] n={sm['n']:6d} mse_tgt={sm['mse_target']:.4f} "
            f"evar_tgt={sm['evar_target']:.4f} evar_z={sm['evar_z']:.4f} sym={sm['sym_err']:.4f}",
            flush=True,
        )

    summary = {
        "checkpoint": str(checkpoint),
        "mode": mode,
        "world_stats": bool(world_stats),
        "world_stat_jitter": float(world_stat_jitter),
        "train_pairs": int(len(train_ps)),
        "val_pairs": int(len(eval_ps)),
        "best_epoch": best_epoch,
        "best_path": str(best_path),
        "baseline": baseline,
        "best": best_metrics,
        "history": history,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def _discover_checkpoints(patterns: list[str], limit: int = 32) -> list[Path]:
    paths: list[Path] = []
    for pat in patterns:
        p = Path(pat)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.pt")))
        elif p.is_file():
            paths.append(p)
        else:
            paths.extend(sorted(Path(x) for x in glob.glob(pat)))
    seen: set[Path] = set()
    uniq: list[Path] = []
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            uniq.append(p)
    if limit > 0 and len(uniq) > limit:
        step = len(uniq) / limit
        uniq = [uniq[int(i * step)] for i in range(limit)]
    return uniq


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoint", help="base LoopedEntityTransformer checkpoint to calibrate")
    ap.add_argument("--out", required=True, help="output directory for dataset and/or fine-tuned checkpoint")
    ap.add_argument("--dataset", default="", help="existing dataset.pt to load (skips collection when set)")
    ap.add_argument("--collect-only", action="store_true", help="collect & save dataset.pt without training")
    ap.add_argument("--teams", default="meta", help="'meta', 'mix', 'random', or JSON pool path")
    ap.add_argument("--meta-frac", type=float, default=0.7, help="meta fraction when --teams mix")
    ap.add_argument("--mutate-frac", type=float, default=0.0, help="Nessie set-mutation fraction during collection")
    ap.add_argument("--pool-size", type=int, default=2048, help="TeamPool size when --teams is mix/mutated")
    ap.add_argument("--cts", action=argparse.BooleanOptionalAction, default=None,
                    help="Closed Team Sheet mode (default: auto-enable if checkpoint was trained with --cts)")
    ap.add_argument("--cts-prior", default="meta",
                    help="CTS search world prior: 'meta', 'none' (zero prior for unseen formats), or JSON pool path")
    ap.add_argument("--search-worlds", type=int, default=0,
                    help="determinized search worlds in Stream B (0 = auto: 4 for CTS, 2 for OTS)")
    ap.add_argument("--opp-ckpts", nargs="*", default=[], help="opponent checkpoints / exploiter dirs for Stream A & B")
    ap.add_argument("--offpolicy-battles", type=int, default=8000, help="Stream A: clean strong symmetric battles (self + exploiters)")
    ap.add_argument("--offpolicy-mc-positions", type=int, default=4000, help="Stream C2: off-policy heuristic/perturbed/exploiter states labeled via MC-R")
    ap.add_argument("--search-battles", type=int, default=200, help="Stream B: full MatrixSearcher battles (strong symmetric)")
    ap.add_argument("--search-value-ckpt", default="", help="optional calibrated value critic for Stream B search")
    ap.add_argument("--search-belief-ckpt", default="", help="optional autoregressive CTSBeliefTransformer for Stream B search")
    ap.add_argument("--children-per-battle", type=int, default=3, help="Stream C: MC-R child states per search battle")
    ap.add_argument("--mc-rollouts", type=int, default=32, help="Stream C/C2: parallel symmetric rollouts per position")
    ap.add_argument("--envs", type=int, default=64, help="parallel VecEnv slots for Stream A")
    ap.add_argument("--threads", type=int, default=8, help="Rust VecEnv threads")
    ap.add_argument("--loops", type=int, default=0, help="override recurrent loops (0 = checkpoint default)")
    ap.add_argument("--mode", choices=("head", "trunk-kl", "critic-only"), default="trunk-kl")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-pairs", type=int, default=256)
    ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--lr-trunk", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--sym-coef", type=float, default=0.25)
    ap.add_argument("--huber-delta", type=float, default=0.0,
                    help="MIRAS/Yaad robust Huber delta on value targets (0.0 = MSE; e.g. 0.5–1.0 reduces crit/RNG outlier variance)")
    ap.add_argument("--value-loss", choices=("auto", "mse", "huber", "bce", "hl_gauss"), default="auto",
                    help="value head loss ('auto' uses huber if --huber-delta>0 else mse; 'bce'/'hl_gauss' upgrade the value head)")
    ap.add_argument("--value-bins", type=int, default=51, help="distributional value bins when --value-loss hl_gauss")
    ap.add_argument("--hl-gauss-sigma", type=float, default=0.75, help="HL-Gauss std in bin widths")
    ap.add_argument("--pol-anchor", type=float, default=1.0)
    ap.add_argument("--source-weights", type=float, nargs=3, default=None,
                    help="override loss weights for (offpol, search_traj, child_mc)")
    ap.add_argument("--val-focus", choices=("all", "search", "mc"), default="mc",
                    help="metric used to select best.pt checkpoint")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--world-stats", action="store_true",
                    help="inject opponent world stored_stats onto known foe rows to train V_world")
    ap.add_argument("--world-stat-jitter", type=float, default=0.0,
                    help="Gaussian std added to injected foe stats during V_world training (e.g. 3.0)")
    ap.add_argument("--world-spread-aug", type=float, default=0.0,
                    help="fraction of Stream C2 MC-R positions whose spreads are re-rolled from OTS belief")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    check_engine()
    check_structured_engine()
    dev = torch.device(args.device)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    loops = args.loops or None

    if args.dataset:
        print(f"Loading existing dataset from {args.dataset}...", flush=True)
        data = torch.load(args.dataset, map_location="cpu", weights_only=False)
        print(f"Loaded {len(data['target'])} samples ({len(data['target']) // 2} pairs)", flush=True)
    else:
        t_start = time.perf_counter()
        agent, _ = load_agent(args.checkpoint, dev)
        use_cts = bool(getattr(agent, "cts", False)) if args.cts is None else bool(args.cts)
        team_pool, _ = build_team_pool(
            args.teams, rng, mutate_frac=args.mutate_frac, pool_size=args.pool_size, meta_frac=args.meta_frac,
        )
        ckpt_paths = _discover_checkpoints(args.opp_ckpts, limit=12)
        print(
            f"Collecting value calibration dataset on {args.teams} "
            f"(mode={'CTS' if use_cts else 'OTS'}, meta_frac={args.meta_frac:.2f}, mutate={args.mutate_frac:.2f}, "
            f"strong_vec={args.offpolicy_battles}, offpol_mc={args.offpolicy_mc_positions}, "
            f"search={args.search_battles}, opp_ckpts={len(ckpt_paths)}, mc_rollouts={args.mc_rollouts})",
            flush=True,
        )
        opp_models = [load_agent(p, dev)[0] for p in ckpt_paths]
        opp_players = [PolicyPlayer(m, dev, greedy=False, amp=args.amp, loops=loops) for m in opp_models]
        base_player = PolicyPlayer(agent, dev, greedy=False, amp=args.amp, loops=loops)
        mc_labeler = (
            MCRolloutLabeler(
                agent, dev, rollouts=args.mc_rollouts, threads=args.threads,
                amp=args.amp, loops=loops, rng=random.Random(args.seed + 999),
                cts=use_cts,
            )
            if (args.offpolicy_mc_positions > 0 or (args.search_battles > 0 and args.children_per_battle > 0))
            else None
        )

        buf = SampleBuffer()
        bid = 0

        # Stream A: clean strong symmetric battles ONLY (temp=1.0, perturb=0.0 -> zero weak-opp bias!)
        if args.offpolicy_battles > 0:
            t_a = time.perf_counter()
            n_tot = args.offpolicy_battles
            n_self = n_tot // 3 if opp_models else n_tot
            n_ckpts = n_tot - n_self

            done, bid = collect_offpolicy_vec(
                buf, agent, agent, battles=n_self, team_pool=team_pool, device=dev, rng=rng,
                next_battle_id=bid, envs=args.envs, threads=args.threads,
                temp_me=1.0, temp_opp=1.0, perturb_me=0.0, perturb_opp=0.0,
                amp=args.amp, loops=loops, cts=use_cts,
            )
            print(f"  [Stream A] clean self-play: {done} battles ({len(buf)} samples)", flush=True)

            if opp_models and n_ckpts > 0:
                per_m = max(1, n_ckpts // len(opp_models))
                tot_c = 0
                for om in opp_models:
                    done, bid = collect_offpolicy_vec(
                        buf, agent, om, battles=per_m, team_pool=team_pool, device=dev, rng=rng,
                        next_battle_id=bid, envs=args.envs, threads=args.threads,
                        temp_me=1.0, temp_opp=1.0, perturb_me=0.0, perturb_opp=0.0,
                        amp=args.amp, loops=loops, cts=use_cts,
                    )
                    tot_c += done
                print(f"  [Stream A] vs {len(opp_models)} strong opp ckpts: {tot_c} battles ({len(buf)} samples)", flush=True)
            print(f"  [Stream A] complete in {time.perf_counter() - t_a:.1f}s ({len(buf)} samples)", flush=True)

        # Stream C2: diverse off-policy states (heuristics, maxbp, perturbed, exploiters, 1-ply children)
        # labeled strictly with UNBIASED symmetric strong-play MC-R rollouts!
        if args.offpolicy_mc_positions > 0 and mc_labeler is not None:
            t_c2 = time.perf_counter()
            c2_done, bid = collect_offpolicy_mc(
                buf, base_player, mc_labeler,
                positions=args.offpolicy_mc_positions, team_pool=team_pool,
                opp_players=opp_players, rng=rng, next_battle_id=bid,
                spread_aug_prob=args.world_spread_aug, cts=use_cts,
            )
            print(
                f"  [Stream C2] complete in {time.perf_counter() - t_c2:.1f}s: "
                f"{c2_done} MC-{args.mc_rollouts} off-policy pairs ({len(buf)} total samples)",
                flush=True,
            )

        # Stream B + C: strong symmetric search-backed trajectories + search-child MC-R rollouts
        if args.search_battles > 0:
            t_b = time.perf_counter()
            val_agent = load_agent(args.search_value_ckpt, dev)[0] if args.search_value_ckpt else None
            belief_agent = load_belief_model(args.search_belief_ckpt, dev)[0] if args.search_belief_ckpt else None
            eff_worlds = args.search_worlds if args.search_worlds > 0 else (4 if use_cts else 2)
            scfg = SearchConfig(
                top_k=8, opp_top_k=10, seeds=max(8, eff_worlds * 2), worlds=eff_worlds, crn=True,
                determinize=True, determinize_spreads=True,
                opp_prior_weight=0.0, prior_bonus=0.03, opp_source="blend",
                search_preview=False, threads=args.threads, loops=loops, amp=args.amp,
                cts=use_cts, cts_prior=args.cts_prior,
            )
            searcher = MatrixSearcher(
                agent, dev, scfg, rng=random.Random(args.seed + 555),
                value_agent=val_agent, belief_model=belief_agent,
            )
            s_done, c_pairs, bid = collect_search_and_child_mc(
                buf, searcher, base_player, mc_labeler,
                battles=args.search_battles, team_pool=team_pool, opp_players=opp_players,
                rng=rng, next_battle_id=bid, children_per_battle=args.children_per_battle,
            )
            print(
                f"  [Stream B+C] complete in {time.perf_counter() - t_b:.1f}s: "
                f"{s_done} search battles, {c_pairs} MC-{args.mc_rollouts} child pairs ({len(buf)} total samples)",
                flush=True,
            )

        data = buf.to_dict()
        ds_path = out_dir / "dataset.pt"
        torch.save(data, ds_path, pickle_protocol=4)
        print(
            f"Saved {len(data['target'])} samples ({len(data['target']) // 2} pairs) "
            f"to {ds_path} in {time.perf_counter() - t_start:.1f}s",
            flush=True,
        )

    if args.collect_only:
        return

    train_value_ft(
        args.checkpoint,
        data,
        out_dir,
        mode=args.mode,
        device=dev,
        epochs=args.epochs,
        batch_pairs=args.batch_pairs,
        lr_head=args.lr_head,
        lr_trunk=args.lr_trunk,
        weight_decay=args.weight_decay,
        sym_coef=args.sym_coef,
        pol_anchor_coef=args.pol_anchor,
        source_weights=tuple(args.source_weights) if args.source_weights else None,
        val_focus=args.val_focus,
        val_frac=args.val_frac,
        seed=args.seed,
        amp=args.amp,
        loops=loops,
        world_stats=args.world_stats,
        world_stat_jitter=args.world_stat_jitter,
        huber_delta=args.huber_delta,
        value_loss=args.value_loss,
        value_bins=args.value_bins,
        hl_gauss_sigma=args.hl_gauss_sigma,
    )


if __name__ == "__main__":
    main()
