"""AlphaZero / ReBeL Search-Policy Distillation (`ppk-exit` — Expert Iteration).

Distills our strong Bayesian Nash searcher (`MatrixSearcher`, Search v4 + calibrated critic)
back into a fast `LoopedEntityTransformer` policy + value + opponent-model checkpoint:

1. **Multi-shard Search-Nash Data Collection (`--collect-only`):**
   Plays Search-vs-Search (60%, yielding 2× Nash decisions per battle), Search-vs-Exploiters
   (25%), and Search-vs-Heuristics/MaxBP (15%). On every Move turn, records the compact CSR
   legal action set, the **unpruned** RM+ Bayesian Nash mixed strategy `p_nash`, the
   opponent's actual Search-v4 action (to upgrade `aux['opp']` against search opponents),
   and a composite search + TD(λ) + terminal value target.
2. **KL-Anchored Expert Iteration Training (`train_exit_distill`):**
   Fine-tunes a warm-started `LoopedEntityTransformer` on a strict battle-ID train/val split
   using:
   - Masked cross-entropy to smoothed Bayesian Nash targets `(1 - α) * π_Nash + α * π_teacher`
   - Trust-region `KL(π_teacher || π_student)` anchor to prevent overfitting / entropy collapse
   - Value distillation to calibrated search + TD(λ) + terminal targets
   - Supervised `aux['opp']` upgrade on Search-v4 opponent moves
   - Interleaved fresh `VecEnv` anchor rollouts (Team Preview, force-switch, and full
     ground-truth `auxiliary` targets) so Team Preview and auxiliary heads never drift.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import ppk_py
import torch
import torch.nn.functional as F

from . import auxiliary
from .actions import COMPONENTS, NULL, TEAM_PREVIEW, encode_env_actions
from .agent import choice_logits, load_agent, make_agent, pad_choices, save_agent
from .arena import Arena, PolicyPlayer
from .cts import SingleEnvCTSTracker
from .cts_belief import load_belief_model
from .engine import engine_commit, random_seed
from .features import REQUEST_STATE, check_engine
from .ppo import Config as PPOConfig
from .ppo import Rollout, collect, resolve_amp
from .search import MatrixSearcher, SearchConfig, _clean_probs
from .structured import (
    EXTRA_DIM,
    FIELD_DIM,
    HISTORY_LEN,
    MON_FEATS,
    MON_IDS,
    MON_ROWS,
    StructuredObs,
    check_structured_engine,
    observe_env_structured,
)
from .teams import build_species_overrides_list, build_team_pool
from .value_ft import _discover_checkpoints, _explained_variance, _td_lambda_returns
from .value_loss import (
    VALID_VALUE_LOSSES,
    compute_value_loss,
    default_value_loss_for_mode,
    value_mode_for_loss,
)

SRC_SELF_SEARCH = 0
SRC_VS_CKPT = 1
SRC_VS_BUILTIN = 2


class SearchNashBuffer:
    """Compact CSR buffer for Search-Nash policy, value, and opponent-action records."""

    def __init__(self) -> None:
        self.field: list[np.ndarray] = []
        self.mon_ids: list[np.ndarray] = []
        self.mon_feats: list[np.ndarray] = []
        self.history: list[np.ndarray] = []
        self.extra: list[np.ndarray] = []

        self.comp_chunks: list[np.ndarray] = []
        self.comp_lens: list[int] = []
        self.cand_idx_chunks: list[np.ndarray] = []
        self.cand_prob_chunks: list[np.ndarray] = []
        self.cand_lens: list[int] = []

        self.opp_comp_chunks: list[np.ndarray] = []
        self.opp_comp_lens: list[int] = []
        self.opp_action_idx: list[int] = []

        self.v_search: list[float] = []
        self.v_target: list[float] = []
        self.z_outcome: list[float] = []
        self.battle_id: list[int] = []
        self.source: list[int] = []

    def __len__(self) -> int:
        return len(self.v_target)

    def add(
        self,
        obs: StructuredObs,
        comps: np.ndarray,
        cand_idx: np.ndarray,
        nash_probs: np.ndarray,
        *,
        opp_comps: np.ndarray | None,
        opp_action: int,
        v_search: float,
        v_target: float,
        z_outcome: float,
        battle_id: int,
        source: int,
    ) -> None:
        self.field.append(np.asarray(obs.field, dtype=np.float32).reshape(FIELD_DIM))
        self.mon_ids.append(np.asarray(obs.mon_ids, dtype=np.int16).reshape(MON_ROWS, MON_IDS))
        self.mon_feats.append(np.asarray(obs.mon_feats, dtype=np.float32).reshape(MON_ROWS, MON_FEATS))
        self.history.append(np.asarray(obs.history, dtype=np.int16).reshape(HISTORY_LEN, 5))
        self.extra.append(np.asarray(obs.extra, dtype=np.float32).reshape(EXTRA_DIM))

        c_arr = np.asarray(comps, dtype=np.int16).reshape(-1, COMPONENTS)
        self.comp_chunks.append(c_arr)
        self.comp_lens.append(len(c_arr))

        ci = np.asarray(cand_idx, dtype=np.int32).reshape(-1)
        cp = np.asarray(nash_probs, dtype=np.float32).reshape(-1)
        s = float(cp.sum())
        cp = cp / s if s > 1e-8 else np.full(len(ci), 1.0 / max(len(ci), 1), dtype=np.float32)
        self.cand_idx_chunks.append(ci)
        self.cand_prob_chunks.append(cp)
        self.cand_lens.append(len(ci))

        if opp_comps is not None and opp_action >= 0 and len(opp_comps) > 0:
            oc = np.asarray(opp_comps, dtype=np.int16).reshape(-1, COMPONENTS)
            self.opp_comp_chunks.append(oc)
            self.opp_comp_lens.append(len(oc))
            self.opp_action_idx.append(int(opp_action))
        else:
            self.opp_comp_chunks.append(np.zeros((0, COMPONENTS), dtype=np.int16))
            self.opp_comp_lens.append(0)
            self.opp_action_idx.append(-1)

        self.v_search.append(float(np.clip(v_search, -1.0, 1.0)))
        self.v_target.append(float(np.clip(v_target, -1.0, 1.0)))
        self.z_outcome.append(float(np.clip(z_outcome, -1.0, 1.0)))
        self.battle_id.append(int(battle_id))
        self.source.append(int(source))

    def to_dict(self) -> dict[str, np.ndarray]:
        n = len(self.v_target)
        if n == 0:
            return {
                "field": np.zeros((0, FIELD_DIM), dtype=np.float32),
                "mon_ids": np.zeros((0, MON_ROWS, MON_IDS), dtype=np.int16),
                "mon_feats": np.zeros((0, MON_ROWS, MON_FEATS), dtype=np.float32),
                "history": np.zeros((0, HISTORY_LEN, 5), dtype=np.int16),
                "extra": np.zeros((0, EXTRA_DIM), dtype=np.float32),
                "comp_flat": np.zeros((0, COMPONENTS), dtype=np.int16),
                "comp_off": np.zeros(1, dtype=np.int64),
                "cand_idx_flat": np.zeros(0, dtype=np.int32),
                "cand_prob_flat": np.zeros(0, dtype=np.float32),
                "cand_off": np.zeros(1, dtype=np.int64),
                "opp_comp_flat": np.zeros((0, COMPONENTS), dtype=np.int16),
                "opp_comp_off": np.zeros(1, dtype=np.int64),
                "opp_action_idx": np.zeros(0, dtype=np.int32),
                "v_search": np.zeros(0, dtype=np.float32),
                "v_target": np.zeros(0, dtype=np.float32),
                "z_outcome": np.zeros(0, dtype=np.float32),
                "battle_id": np.zeros(0, dtype=np.int32),
                "source": np.zeros(0, dtype=np.uint8),
            }
        comp_off = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(self.comp_lens, out=comp_off[1:])
        cand_off = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(self.cand_lens, out=cand_off[1:])
        opp_off = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(self.opp_comp_lens, out=opp_off[1:])
        return {
            "field": np.stack(self.field, axis=0),
            "mon_ids": np.stack(self.mon_ids, axis=0),
            "mon_feats": np.stack(self.mon_feats, axis=0),
            "history": np.stack(self.history, axis=0),
            "extra": np.stack(self.extra, axis=0),
            "comp_flat": np.concatenate(self.comp_chunks, axis=0),
            "comp_off": comp_off,
            "cand_idx_flat": np.concatenate(self.cand_idx_chunks, axis=0),
            "cand_prob_flat": np.concatenate(self.cand_prob_chunks, axis=0),
            "cand_off": cand_off,
            "opp_comp_flat": np.concatenate(self.opp_comp_chunks, axis=0),
            "opp_comp_off": opp_off,
            "opp_action_idx": np.asarray(self.opp_action_idx, dtype=np.int32),
            "v_search": np.asarray(self.v_search, dtype=np.float32),
            "v_target": np.asarray(self.v_target, dtype=np.float32),
            "z_outcome": np.asarray(self.z_outcome, dtype=np.float32),
            "battle_id": np.asarray(self.battle_id, dtype=np.int32),
            "source": np.asarray(self.source, dtype=np.uint8),
        }


def merge_datasets(datasets: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Merge multiple `SearchNashBuffer.to_dict()` shards with disjoint battle IDs & CSR offsets."""
    non_empty = [d for d in datasets if len(d["v_target"]) > 0]
    if not non_empty:
        return SearchNashBuffer().to_dict()
    if len(non_empty) == 1:
        return non_empty[0]

    def _merge_off(key: str) -> np.ndarray:
        parts = [non_empty[0][key]]
        shift = int(non_empty[0][key][-1])
        for d in non_empty[1:]:
            arr = d[key][1:] + shift
            parts.append(arr)
            shift = int(arr[-1])
        return np.concatenate(parts, axis=0)

    bid_parts = []
    bid_shift = 0
    for d in non_empty:
        b = d["battle_id"].astype(np.int32)
        bid_parts.append(b + bid_shift)
        bid_shift += int(b.max()) + 1 if len(b) > 0 else 0

    return {
        "field": np.concatenate([d["field"] for d in non_empty], axis=0),
        "mon_ids": np.concatenate([d["mon_ids"] for d in non_empty], axis=0),
        "mon_feats": np.concatenate([d["mon_feats"] for d in non_empty], axis=0),
        "history": np.concatenate([d["history"] for d in non_empty], axis=0),
        "extra": np.concatenate([d["extra"] for d in non_empty], axis=0),
        "comp_flat": np.concatenate([d["comp_flat"] for d in non_empty], axis=0),
        "comp_off": _merge_off("comp_off"),
        "cand_idx_flat": np.concatenate([d["cand_idx_flat"] for d in non_empty], axis=0),
        "cand_prob_flat": np.concatenate([d["cand_prob_flat"] for d in non_empty], axis=0),
        "cand_off": _merge_off("cand_off"),
        "opp_comp_flat": np.concatenate([d["opp_comp_flat"] for d in non_empty], axis=0),
        "opp_comp_off": _merge_off("opp_comp_off"),
        "opp_action_idx": np.concatenate([d["opp_action_idx"] for d in non_empty], axis=0),
        "v_search": np.concatenate([d["v_search"] for d in non_empty], axis=0),
        "v_target": np.concatenate([d["v_target"] for d in non_empty], axis=0),
        "z_outcome": np.concatenate([d["z_outcome"] for d in non_empty], axis=0),
        "battle_id": np.concatenate(bid_parts, axis=0),
        "source": np.concatenate([d["source"] for d in non_empty], axis=0),
    }


def collect_search_nash(
    buf: SearchNashBuffer,
    searcher: MatrixSearcher,
    *,
    battles: int,
    team_pool: ppk_py.TeamPool | None,
    opp_players: list[PolicyPlayer],
    rng: random.Random,
    next_battle_id: int = 0,
    self_frac: float = 0.60,
    ckpt_frac: float = 0.25,
    td_lambda: float = 0.80,
    w_search: float = 0.45,
    w_td: float = 0.35,
    w_z: float = 0.20,
    max_decisions: int = 300,
    verbose: bool = True,
) -> tuple[int, int]:
    """Collect Search-Nash policy + value + opponent-action tuples across Search-vs-Search,
    Search-vs-Exploiter, and Search-vs-Builtin battles."""
    if battles <= 0:
        return 0, next_battle_id

    t0 = time.perf_counter()
    bid = next_battle_id
    done_battles = 0
    decisions_recorded = 0

    for b_idx in range(battles):
        u = rng.random()
        if u < self_frac:
            mode = "self_search"
            src_id = SRC_SELF_SEARCH
        elif opp_players and u < self_frac + ckpt_frac:
            mode = "ckpt"
            src_id = SRC_VS_CKPT
        else:
            mode = "builtin"
            src_id = SRC_VS_BUILTIN

        host = None
        if mode == "builtin":
            bname = "simple_heuristics" if rng.random() < 0.75 else "max_base_power"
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
            my_side = b_idx % 2
            opp_side = 1 - my_side

        opp_ckpt = rng.choice(opp_players) if (mode == "ckpt" and opp_players) else None
        use_cts = bool(searcher.cfg.cts)
        opp_uses_cts = bool(
            use_cts if opp_ckpt is None else getattr(opp_ckpt.agent, "cts", False)
        )
        cts_tr = (SingleEnvCTSTracker(), SingleEnvCTSTracker()) if use_cts else None
        # Per-side trajectory buffer: (obs, comps, cands, nash_probs, opp_comps, opp_act, v_search)
        traj: dict[int, list[tuple[StructuredObs, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, int, float]]] = {
            0: [], 1: [],
        }
        failed = False

        for _ in range(max_decisions):
            if host is not None:
                if int(host.ended()[0]):
                    break
                env = host.env(0)
            elif env.done:
                break

            r0, r1 = env.request_state(0), env.request_state(1)
            ch0, ch1 = env.legal_choices(0), env.legal_choices(1)
            both_move = (r0 == "move" and r1 == "move")

            # Advance CTS reveal trackers on EVERY step (Team Preview, forceSwitch, Move) so zero reveals are lost
            f_step: dict[int, np.ndarray] = {}
            s_step: dict[int, StructuredObs] = {}
            if cts_tr is not None:
                sides_tr = (0, 1) if mode != "builtin" else (my_side,)
                for s in sides_tr:
                    f_s = np.frombuffer(env.observation_array(s), dtype=np.float32).copy()
                    f_step[s] = f_s
                    s_step[s] = cts_tr[s].observe(env, s, f_s)

            # Capture structured obs & comps BEFORE stepping when recording Move turns
            obs_cache: dict[int, tuple[StructuredObs, np.ndarray]] = {}
            if both_move:
                sides_to_obs = (0, 1) if mode != "builtin" else (my_side,)
                for s in sides_to_obs:
                    f_s = f_step.get(s)
                    if f_s is None:
                        f_s = np.frombuffer(env.observation_array(s), dtype=np.float32).copy()
                    s_obs = s_step[s] if s in s_step else observe_env_structured(env, s, f_s)
                    obs_cache[s] = (s_obs, encode_env_actions(env, s, f_s))

            if mode == "self_search":
                res0 = searcher.decide(env, 0, ch0) if ch0 else None
                res1 = searcher.decide(env, 1, ch1) if ch1 else None
                c0 = res0.choice if res0 is not None else None
                c1 = res1.choice if res1 is not None else None
                if both_move and res0 is not None and res1 is not None:
                    if len(ch0) > 1 and res0.leaves > 0:
                        np0 = res0.nash_probs if res0.nash_probs is not None else res0.probs
                        v0 = res0.raw_value if res0.raw_value is not None else res0.value
                        traj[0].append((
                            obs_cache[0][0], obs_cache[0][1], res0.candidates, np0,
                            obs_cache[1][1], int(res1.index), float(v0),
                        ))
                    if len(ch1) > 1 and res1.leaves > 0:
                        np1 = res1.nash_probs if res1.nash_probs is not None else res1.probs
                        v1 = res1.raw_value if res1.raw_value is not None else res1.value
                        traj[1].append((
                            obs_cache[1][0], obs_cache[1][1], res1.candidates, np1,
                            obs_cache[0][1], int(res0.index), float(v1),
                        ))
                try:
                    env.step(c0, c1)
                except Exception:
                    failed = True
                    break
            elif mode == "ckpt":
                assert opp_ckpt is not None
                my_ch = ch0 if my_side == 0 else ch1
                opp_ch = ch1 if my_side == 0 else ch0
                res_me = searcher.decide(env, my_side, my_ch) if my_ch else None
                c_me = res_me.choice if res_me is not None else None
                idx_opp = -1
                c_opp: str | None = None
                if opp_ch:
                    if len(opp_ch) == 1:
                        idx_opp = 0
                    else:
                        of_o = f_step.get(opp_side)
                        if of_o is None:
                            of_o = np.frombuffer(env.observation_array(opp_side), dtype=np.float32).copy()
                        oc_o = encode_env_actions(env, opp_side, of_o)
                        if opp_ckpt.needs_structured:
                            o_in = (
                                s_step[opp_side]
                                if (opp_uses_cts and opp_side in s_step)
                                else observe_env_structured(env, opp_side, of_o)
                            )
                        else:
                            o_in = of_o
                        idx_opp = int(opp_ckpt.act_single(o_in, oc_o)[0])
                    c_opp = opp_ch[idx_opp]
                if both_move and res_me is not None and len(my_ch) > 1 and res_me.leaves > 0:
                    np_m = res_me.nash_probs if res_me.nash_probs is not None else res_me.probs
                    v_m = res_me.raw_value if res_me.raw_value is not None else res_me.value
                    traj[my_side].append((
                        obs_cache[my_side][0], obs_cache[my_side][1], res_me.candidates, np_m,
                        obs_cache[opp_side][1], idx_opp, float(v_m),
                    ))
                try:
                    env.step(c_me, c_opp) if my_side == 0 else env.step(c_opp, c_me)
                except Exception:
                    failed = True
                    break
            else:  # builtin
                my_ch = env.legal_choices(my_side)
                if my_ch:
                    res_me = searcher.decide(env, my_side, my_ch)
                    idx_me = int(res_me.index)
                    if both_move and len(my_ch) > 1 and res_me.leaves > 0:
                        np_m = res_me.nash_probs if res_me.nash_probs is not None else res_me.probs
                        v_m = res_me.raw_value if res_me.raw_value is not None else res_me.value
                        traj[my_side].append((
                            obs_cache[my_side][0], obs_cache[my_side][1], res_me.candidates, np_m,
                            None, -1, float(v_m),
                        ))
                else:
                    idx_me = -1
                try:
                    host.step(np.array([idx_me], dtype=np.int32))
                except Exception:
                    failed = True
                    break

        searcher.clear_battle(host.env(0) if host is not None else env)

        if host is not None and int(host.failed()[0]):
            host.take_errors()
            failed = True
        if failed:
            continue

        ended = bool(int(host.ended()[0])) if host is not None else bool(env.done)
        if not ended:
            continue
        if host is not None:
            w = int(host.winners()[0])
            z0 = 1.0 if w == 0 else (-1.0 if w == 1 else 0.0)
        else:
            w_s = env.winner
            z0 = 1.0 if w_s in ("p1", 0) else (-1.0 if w_s in ("p2", 1) else 0.0)
        z_by_side = {0: z0, 1: -z0}

        cur_bid = bid
        bid += 1
        done_battles += 1

        for s in (0, 1):
            steps = traj[s]
            if not steps:
                continue
            z_s = z_by_side[s]
            vs_list = [x[6] for x in steps]
            td_list = _td_lambda_returns(vs_list, z_s, lam=td_lambda)
            for (o_s, comps_s, cands_s, np_s, o_comps, o_act, v_s), v_td in zip(steps, td_list):
                v_tgt = w_search * v_s + w_td * v_td + w_z * z_s
                buf.add(
                    o_s, comps_s, cands_s, np_s,
                    opp_comps=o_comps, opp_action=o_act,
                    v_search=v_s, v_target=v_tgt, z_outcome=z_s,
                    battle_id=cur_bid, source=src_id,
                )
                decisions_recorded += 1

        if verbose and ((b_idx + 1) % max(1, battles // 10) == 0 or (b_idx + 1) == battles):
            dt = time.perf_counter() - t0
            print(
                f"  [exit-collect {b_idx + 1}/{battles}] done={done_battles} "
                f"decisions={decisions_recorded} ({decisions_recorded / max(dt, 1e-3):.2f} dec/s, {dt:.1f}s)",
                flush=True,
            )

    return done_battles, bid


def _split_by_battle(battle_ids: np.ndarray, val_frac: float = 0.15, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    uniq = np.unique(battle_ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    n_val = max(1, int(round(len(perm) * val_frac))) if len(perm) >= 2 and val_frac > 0 else 0
    val_bids = set(perm[:n_val].tolist())
    is_val = np.array([int(b) in val_bids for b in battle_ids], dtype=bool)
    all_idx = np.arange(len(battle_ids), dtype=np.int64)
    return all_idx[~is_val], all_idx[is_val]


def _unpack_batch(
    data: dict[str, np.ndarray],
    idx: np.ndarray,
    device: torch.device,
    *,
    target_min_prob: float = 0.0,
    target_temp: float = 1.0,
    value_key: str = "v_target",
) -> dict[str, Any]:
    """Slice `idx` from CSR `data` and transfer a compact padded minibatch to `device`."""
    obs_t = StructuredObs(
        torch.from_numpy(np.ascontiguousarray(data["field"][idx])).to(device=device, dtype=torch.float32),
        torch.from_numpy(np.ascontiguousarray(data["mon_ids"][idx])).to(device=device, dtype=torch.long),
        torch.from_numpy(np.ascontiguousarray(data["mon_feats"][idx])).to(device=device, dtype=torch.float32),
        torch.from_numpy(np.ascontiguousarray(data["history"][idx])).to(device=device, dtype=torch.long),
        torch.from_numpy(np.ascontiguousarray(data["extra"][idx])).to(device=device, dtype=torch.float32),
    )

    c_off = data["comp_off"]
    c_flat = data["comp_flat"]
    ca_off = data["cand_off"]
    ca_idx = data["cand_idx_flat"]
    ca_pr = data["cand_prob_flat"]

    b = len(idx)
    n_leg = (c_off[idx + 1] - c_off[idx]).astype(np.int64)
    max_l = int(n_leg.max())
    comps_pad = np.full((b, max_l, COMPONENTS), NULL, dtype=np.int16)
    nash_dense = np.zeros((b, max_l), dtype=np.float32)

    for row, i in enumerate(idx):
        lo, hi = int(c_off[i]), int(c_off[i + 1])
        comps_pad[row, : hi - lo] = c_flat[lo:hi]
        clo, chi = int(ca_off[i]), int(ca_off[i + 1])
        ci = ca_idx[clo:chi]
        cp = ca_pr[clo:chi]
        if target_min_prob > 0.0 or target_temp != 1.0:
            cp = _clean_probs(cp, min_prob=target_min_prob, temp=target_temp).astype(np.float32)
        nash_dense[row, ci] = cp
        rs = float(nash_dense[row].sum())
        if rs > 1e-8:
            nash_dense[row] /= rs

    # Opponent action targets (subset of rows where opponent acted)
    opp_act = data["opp_action_idx"][idx]
    has_opp_mask = opp_act >= 0
    opp_rows_local = np.where(has_opp_mask)[0]
    if len(opp_rows_local) > 0:
        o_off = data["opp_comp_off"]
        o_flat = data["opp_comp_flat"]
        o_src = idx[opp_rows_local]
        o_n = (o_off[o_src + 1] - o_off[o_src]).astype(np.int64)
        max_lo = int(o_n.max())
        o_pad = np.full((len(opp_rows_local), max_lo, COMPONENTS), NULL, dtype=np.int16)
        for k, i in enumerate(o_src):
            olo, ohi = int(o_off[i]), int(o_off[i + 1])
            o_pad[k, : ohi - olo] = o_flat[olo:ohi]
        opp_pack = (
            torch.from_numpy(opp_rows_local).to(device=device, dtype=torch.long),
            torch.from_numpy(o_pad).to(device=device),
            torch.from_numpy(o_n).to(device=device, dtype=torch.long),
            torch.from_numpy(opp_act[opp_rows_local]).to(device=device, dtype=torch.long),
        )
    else:
        opp_pack = None

    return {
        "obs": obs_t,
        "comps": torch.from_numpy(comps_pad).to(device=device),
        "n_legal": torch.from_numpy(n_leg).to(device=device, dtype=torch.long),
        "p_nash": torch.from_numpy(nash_dense).to(device=device, dtype=torch.float32),
        "y_val": torch.from_numpy(np.ascontiguousarray(data[value_key][idx])).to(device=device, dtype=torch.float32),
        "z": torch.from_numpy(np.ascontiguousarray(data["z_outcome"][idx])).to(device=device, dtype=torch.float32),
        "opp": opp_pack,
    }


@torch.no_grad()
def evaluate_exit(
    student: torch.nn.Module,
    teacher: torch.nn.Module,
    data: dict[str, np.ndarray],
    indices: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 512,
    amp: bool = True,
    loops: int | None = None,
    target_min_prob: float = 0.0,
    target_temp: float = 1.0,
    value_key: str = "v_target",
) -> dict[str, float]:
    """Evaluate Nash-policy KL, top-1 Nash agreement, entropy, teacher KL drift, opp top-15 recall, and value EVAR."""
    student.eval()
    teacher.eval()
    if len(indices) == 0:
        return {}
    use_amp = resolve_amp(str(device), amp)

    nash_kls, teacher_kls, top1_hits, entropies, opp_top1, opp_top15 = [], [], [], [], [], []
    s_vals, y_vals, z_vals = [], [], []

    for start in range(0, len(indices), batch_size):
        idx = indices[start : start + batch_size]
        b = _unpack_batch(data, idx, device, target_min_prob=target_min_prob, target_temp=target_temp, value_key=value_key)
        width = b["comps"].shape[1]
        valid = torch.arange(width, device=device)[None, :] < b["n_legal"][:, None]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            t_logits, _, t_pair = teacher(b["obs"], aux=False, loops=loops)
            has_aux = bool(getattr(student, "aux", None) and "opp" in student.aux)
            if has_aux:
                s_logits, s_val, s_pair, s_aux = student(b["obs"], aux=True, loops=loops)
            else:
                s_logits, s_val, s_pair = student(b["obs"], aux=False, loops=loops)
                s_aux = None

        t_scores = choice_logits(t_logits.float(), b["comps"], b["n_legal"], t_pair.float(), teacher.pair_emb)
        s_scores = choice_logits(s_logits.float(), b["comps"], b["n_legal"], s_pair.float(), student.pair_emb)
        t_logp = F.log_softmax(t_scores, dim=1)
        s_logp = F.log_softmax(s_scores, dim=1)
        t_probs = torch.where(valid, t_logp.exp(), torch.zeros_like(t_logp))
        s_probs = torch.where(valid, s_logp.exp(), torch.zeros_like(s_logp))

        p_n = b["p_nash"]
        p_n_log = torch.where(p_n > 1e-8, p_n.clamp_min(1e-8).log(), torch.zeros_like(p_n))
        n_kl = torch.where(valid & (p_n > 1e-8), p_n * (p_n_log - s_logp), torch.zeros_like(s_logp)).sum(dim=1)
        t_kl = torch.where(valid, t_probs * (t_logp - s_logp), torch.zeros_like(s_logp)).sum(dim=1)
        s_ent = -torch.where(valid, s_probs * s_logp, torch.zeros_like(s_logp)).sum(dim=1)

        nash_kls.append(n_kl.cpu().numpy())
        teacher_kls.append(t_kl.cpu().numpy())
        top1_hits.append((s_scores.argmax(dim=1) == p_n.argmax(dim=1)).float().cpu().numpy())
        entropies.append(s_ent.cpu().numpy())
        s_vals.append(s_val.float().cpu().numpy())
        y_vals.append(b["y_val"].cpu().numpy())
        z_vals.append(b["z"].cpu().numpy())

        if s_aux is not None and b["opp"] is not None:
            o_rows, o_comps, o_n, o_act = b["opp"]
            opp_pad = F.pad(s_aux["opp"].float()[o_rows], (0, 1))
            o_scores = choice_logits(opp_pad, o_comps, o_n)
            opp_top1.append((o_scores.argmax(dim=1) == o_act).float().cpu().numpy())
            k15 = min(15, o_scores.shape[1])
            top15_idx = o_scores.topk(k15, dim=1).indices
            opp_top15.append((top15_idx == o_act.unsqueeze(1)).any(dim=1).float().cpu().numpy())

    sv = np.concatenate(s_vals)
    yv = np.concatenate(y_vals)
    zv = np.concatenate(z_vals)
    return {
        "n": int(len(sv)),
        "nash_kl": float(np.concatenate(nash_kls).mean()),
        "teacher_kl": float(np.concatenate(teacher_kls).mean()),
        "nash_top1": float(np.concatenate(top1_hits).mean()),
        "entropy": float(np.concatenate(entropies).mean()),
        "val_mse": float(np.mean((sv - yv) ** 2)),
        "val_evar": _explained_variance(yv, sv),
        "z_evar": _explained_variance(zv, sv),
        "opp_top1": float(np.concatenate(opp_top1).mean()) if opp_top1 else 0.0,
        "opp_top15": float(np.concatenate(opp_top15).mean()) if opp_top15 else 0.0,
    }


def collect_anchor_rollout(
    teacher: torch.nn.Module,
    *,
    device: torch.device,
    teams: str,
    rng: random.Random,
    envs: int = 128,
    rounds: int = 48,
    threads: int = 8,
    amp: bool = True,
    loops: int | None = None,
    meta_frac: float = 0.7,
    mutate_frac: float = 0.0,
    pool_size: int = 2048,
    cts: bool | None = None,
) -> Rollout:
    """Collect a fresh on-policy `VecEnv` anchor rollout (Team Preview, force-switch, Move, full aux).

    When `cts=True` (or auto-detected from `teacher.cts`), runs strictly CTS-masked `Arena` rollouts
    whose ground-truth `cts_gt` targets automatically train & preserve the 3 neural CTS belief heads.
    """
    use_cts = bool(getattr(teacher, "cts", False)) if cts is None else bool(cts)
    pool, species = build_team_pool(
        teams, rng, mutate_frac=mutate_frac, pool_size=pool_size, meta_frac=meta_frac,
    )
    overrides = build_species_overrides_list(envs, species, mutate_frac, rng)
    player = PolicyPlayer(teacher, str(device), greedy=False, amp=amp, loops=loops)
    arena = Arena(
        envs, lambda _b: (player, player), rng, max_decisions=400,
        team_pool=pool, species_overrides=overrides, learner=player,
        threads=threads, fast_rng=True, cts=use_cts,
    )
    ppo_cfg = PPOConfig(
        envs=envs, rounds=rounds, device=str(device), amp=amp,
        threads=threads, fast_rng=True, max_decisions=400, cts=use_cts,
    )
    roll, _ = collect(arena, player, ppo_cfg, update_league_stats=False)
    return roll


def train_exit_distill(
    checkpoint: str | Path,
    data: dict[str, np.ndarray],
    out_dir: Path,
    *,
    device: str | torch.device = "cuda",
    epochs: int = 10,
    batch_size: int = 512,
    lr: float = 4e-5,
    lr_end: float = 4e-6,
    weight_decay: float = 1e-2,
    smooth_teacher: float = 0.08,
    target_min_prob: float = 0.0,
    target_temp: float = 1.0,
    kl_coef: float = 0.15,
    kl_mode: str = "forward",
    ent_coef: float = 0.0,
    value_key: str = "v_target",
    vf_coef: float = 0.5,
    opp_coef: float = 0.3,
    anchor_coef: float = 0.5,
    aux_coef: float = 0.2,
    anchor_rollout: Rollout | None = None,
    replay_data: dict[str, np.ndarray] | None = None,
    replay_weight: float = 0.4,
    replay_val_weight: float = 0.0,
    val_frac: float = 0.15,
    seed: int = 1,
    amp: bool = True,
    loops: int | None = None,
    value_loss: str = "auto",
    value_bins: int = 51,
    hl_gauss_sigma: float = 0.75,
    huber_delta: float = 0.5,
) -> dict[str, Any]:
    """KL-anchored Expert Iteration distillation from Search-Nash targets into `checkpoint`."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    student, ckpt_info = load_agent(checkpoint, dev)
    if not getattr(student, "needs_structured", False):
        raise ValueError("ppk-exit currently targets LoopedEntityTransformer checkpoints")
    raw_vloss = str(value_loss).lower().strip()
    if raw_vloss == "auto":
        eff_vloss = default_value_loss_for_mode(getattr(student.config, "value_mode", "scalar"))
        eff_bins = int(getattr(student.config, "value_bins", value_bins))
        eff_sigma = float(getattr(student.config, "hl_gauss_sigma", hl_gauss_sigma))
    else:
        if raw_vloss not in VALID_VALUE_LOSSES:
            raise ValueError(f"unknown value_loss {value_loss!r}; expected 'auto' or one of {VALID_VALUE_LOSSES}")
        eff_vloss = raw_vloss
        eff_bins = int(value_bins)
        eff_sigma = float(hl_gauss_sigma)
    target_vmode = value_mode_for_loss(eff_vloss)

    teacher = copy.deepcopy(student).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    if (
        getattr(student.config, "value_mode", "scalar") != target_vmode
        or (target_vmode == "hl_gauss" and int(getattr(student.config, "value_bins", 51)) != eff_bins)
    ):
        new_cfg = copy.deepcopy(student.config)
        new_cfg.value_mode = target_vmode
        new_cfg.value_bins = eff_bins
        new_cfg.hl_gauss_sigma = eff_sigma
        upgraded = make_agent(new_cfg).to(dev)
        src_sd = dict(student.state_dict())
        dst_sd = upgraded.state_dict()
        for k in list(src_sd.keys()):
            if k in dst_sd and src_sd[k].shape != dst_sd[k].shape and k.startswith("value_head."):
                src_sd.pop(k)
        upgraded.load_state_dict(src_sd, strict=False)
        upgraded.cts = bool(getattr(student, "cts", False))
        upgraded.world_stats = bool(getattr(student, "world_stats", False))
        student = upgraded

    train_idx, val_idx = _split_by_battle(data["battle_id"], val_frac=val_frac, seed=seed)
    if len(train_idx) == 0:
        raise ValueError("dataset has too few battles to form a training split")
    eval_idx = val_idx if len(val_idx) > 0 else train_idx

    n_replay = 0
    if replay_data is not None and len(replay_data["v_target"]) > 0 and replay_weight > 0.0:
        n_fresh = len(data["v_target"])
        n_replay = len(replay_data["v_target"])
        train_data = merge_datasets([data, replay_data])
        rep_idx = np.arange(n_fresh, n_fresh + n_replay, dtype=np.int64)
        train_pool_idx = np.concatenate([train_idx, rep_idx])
        sample_w = np.empty(n_fresh + n_replay, dtype=np.float32)
        sample_w[:n_fresh] = 1.0
        sample_w[n_fresh:] = float(replay_weight)
        val_w = np.empty(n_fresh + n_replay, dtype=np.float32)
        val_w[:n_fresh] = 1.0
        val_w[n_fresh:] = float(max(0.0, replay_val_weight))
    else:
        train_data = data
        train_pool_idx = train_idx
        sample_w = np.ones(len(data["v_target"]), dtype=np.float32)
        val_w = np.ones(len(data["v_target"]), dtype=np.float32)

    # Pre-stage anchor rollout tensors on device if provided
    anc_pack = None
    if anchor_rollout is not None and len(anchor_rollout) > 0:
        a_comps, a_n = pad_choices(anchor_rollout.comps)
        a_struct = (
            anchor_rollout.struct.to_batch()
            if hasattr(anchor_rollout.struct, "to_batch")
            else StructuredObs.stack(anchor_rollout.struct)
        )
        a_obs = a_struct.to(dev)
        if hasattr(anchor_rollout.obs, "extract_cols"):
            a_req = anchor_rollout.obs.extract_cols(np.array([REQUEST_STATE], dtype=np.int64))[:, 0]
        else:
            a_req = np.stack(anchor_rollout.obs)[:, REQUEST_STATE]
        # Upweight Team Preview (state==1) and force-switch (state==2) frames 2× so they never drift!
        a_w = np.where((a_req == TEAM_PREVIEW) | (a_req == 2.0), 2.0, 1.0).astype(np.float32)
        anc_pack = {
            "obs": a_obs,
            "comps": torch.from_numpy(a_comps).to(dev),
            "n_legal": torch.from_numpy(a_n).to(dev),
            "weights": torch.from_numpy(a_w).to(dev),
            "targets": anchor_rollout.targets.to(dev) if anchor_rollout.targets is not None else None,
            "n": len(anchor_rollout),
        }

    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_ep = max(1, math.ceil(len(train_pool_idx) / batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * steps_per_ep), eta_min=lr_end)
    use_amp = resolve_amp(str(dev), amp)

    base_m = evaluate_exit(
        student, teacher, data, eval_idx, dev, batch_size=batch_size, amp=amp, loops=loops,
        target_min_prob=target_min_prob, target_temp=target_temp, value_key=value_key,
    )
    print(
        f"[exit] Epoch 0 (baseline): nash_kl={base_m['nash_kl']:.4f} nash_top1={base_m['nash_top1']:.1%} "
        f"ent={base_m['entropy']:.3f} val_mse={base_m['val_mse']:.4f} val_evar={base_m['val_evar']:.4f} "
        f"opp_top15={base_m['opp_top15']:.1%} opp_top1={base_m['opp_top1']:.1%}",
        flush=True,
    )

    best_kl = base_m["nash_kl"]
    best_epoch = 0
    best_m = base_m
    best_path = out_dir / "best.pt"
    save_agent(
        best_path, student,
        engine_commit=ckpt_info.get("engine_commit") or engine_commit(),
        exit_source=str(checkpoint), exit_epoch=0,
    )

    history: list[dict[str, Any]] = [{"epoch": 0, "val": base_m}]
    rng_np = np.random.default_rng(seed)

    for ep in range(1, epochs + 1):
        student.train()
        order = rng_np.permutation(train_pool_idx)
        tr_pol, tr_kl, tr_val, tr_opp, tr_anc = [], [], [], [], []

        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            b = _unpack_batch(
                train_data, idx, dev,
                target_min_prob=target_min_prob, target_temp=target_temp, value_key=value_key,
            )
            width = b["comps"].shape[1]
            valid = torch.arange(width, device=dev)[None, :] < b["n_legal"][:, None]
            sw = torch.from_numpy(sample_w[idx]).to(device=dev, dtype=torch.float32)
            vw = torch.from_numpy(val_w[idx]).to(device=dev, dtype=torch.float32)
            sw_sum = sw.sum().clamp_min(1e-6)

            opt.zero_grad(set_to_none=True)

            # 1. Search-Nash Expert Iteration backward pass
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    t_logits, _, t_pair = teacher(b["obs"], aux=False, loops=loops)
                t_scores = choice_logits(t_logits.float(), b["comps"], b["n_legal"], t_pair.float(), teacher.pair_emb)
                t_logp = F.log_softmax(t_scores, dim=1)
                t_probs = torch.where(valid, t_logp.exp(), torch.zeros_like(t_logp))

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                want_opp = bool(opp_coef > 0.0 and getattr(student, "aux", None) and "opp" in student.aux and b["opp"] is not None)
                if want_opp:
                    s_logits, s_val, s_pair, s_aux, s_vraw = student(b["obs"], aux=True, loops=loops, return_v_logits=True)
                else:
                    s_logits, s_val, s_pair, s_vraw = student(b["obs"], aux=False, loops=loops, return_v_logits=True)
                    s_aux = None

            s_scores = choice_logits(s_logits.float(), b["comps"], b["n_legal"], s_pair.float(), student.pair_emb)
            s_logp = F.log_softmax(s_scores, dim=1)

            target_p = (1.0 - smooth_teacher) * b["p_nash"] + smooth_teacher * t_probs
            pol_row = torch.where(valid, -target_p * s_logp, torch.zeros_like(s_logp)).sum(dim=1)
            s_probs = torch.where(valid, s_logp.exp(), torch.zeros_like(s_logp))
            if kl_mode == "reverse":
                kl_row = torch.where(valid, s_probs * (s_logp - t_logp.clamp_min(-30.0)), torch.zeros_like(s_logp)).sum(dim=1)
            else:
                kl_row = torch.where(valid, t_probs * (t_logp - s_logp), torch.zeros_like(s_logp)).sum(dim=1)
            pol_loss = (pol_row * sw).sum() / sw_sum
            kl_loss = (kl_row * sw).sum() / sw_sum
            vw_sum = vw.sum()
            if float(vw_sum.item()) > 1e-6:
                v_elem = compute_value_loss(
                    s_vraw.float(), b["y_val"],
                    loss_type=eff_vloss, value_mode=target_vmode,
                    huber_delta=huber_delta, sigma_ratio=eff_sigma,
                )
                val_loss = (v_elem * vw).sum() / vw_sum
            else:
                val_loss = s_val.float().sum() * 0.0
            loss = pol_loss + kl_coef * kl_loss + vf_coef * val_loss
            if ent_coef != 0.0:
                ent_row = -torch.where(valid, s_probs * s_logp, torch.zeros_like(s_logp)).sum(dim=1)
                loss = loss + ent_coef * ((ent_row * sw).sum() / sw_sum)

            opp_l_val = 0.0
            if s_aux is not None and b["opp"] is not None:
                o_rows, o_comps, o_n, o_act = b["opp"]
                opp_pad = F.pad(s_aux["opp"].float()[o_rows], (0, 1))
                o_scores = choice_logits(opp_pad, o_comps, o_n)
                o_sw = sw[o_rows]
                o_loss = (F.cross_entropy(o_scores, o_act, reduction="none") * o_sw).sum() / o_sw.sum().clamp_min(1e-6)
                loss = loss + opp_coef * o_loss
                opp_l_val = float(o_loss.item())

            loss.backward()
            tr_pol.append(float(pol_loss.item()))
            tr_kl.append(float(kl_loss.item()))
            tr_val.append(float(val_loss.item()))
            tr_opp.append(opp_l_val)

            # 2. Separate Anchor backward pass (keeps peak VRAM at 1 minibatch!)
            if anc_pack is not None and anchor_coef > 0.0:
                a_idx = torch.randint(0, anc_pack["n"], (min(batch_size, anc_pack["n"]),), device=dev)
                a_n = anc_pack["n_legal"][a_idx]
                a_w_max = int(a_n.max())
                a_comps = anc_pack["comps"][a_idx, :a_w_max]
                a_valid = torch.arange(a_w_max, device=dev)[None, :] < a_n[:, None]
                a_obs = anc_pack["obs"].index(a_idx)
                a_wt = anc_pack["weights"][a_idx]

                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        at_logits, _, at_pair = teacher(a_obs, aux=False, loops=loops)
                    at_sc = choice_logits(at_logits.float(), a_comps, a_n, at_pair.float(), teacher.pair_emb)
                    at_logp = F.log_softmax(at_sc, dim=1)
                    at_p = torch.where(a_valid, at_logp.exp(), torch.zeros_like(at_logp))

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    if anc_pack["targets"] is not None and student.aux:
                        as_logits, _, as_pair, as_aux = student(a_obs, aux=True, loops=loops)
                    else:
                        as_logits, _, as_pair = student(a_obs, aux=False, loops=loops)
                        as_aux = None

                as_sc = choice_logits(as_logits.float(), a_comps, a_n, as_pair.float(), student.pair_emb)
                as_logp = F.log_softmax(as_sc, dim=1)
                a_kl_row = torch.where(a_valid, at_p * (at_logp - as_logp), torch.zeros_like(as_logp)).sum(dim=1)
                a_kl = (a_kl_row * a_wt).sum() / a_wt.sum().clamp_min(1e-6)
                anc_loss = a_kl

                if as_aux is not None and anc_pack["targets"] is not None:
                    mb_tg = {k: v[a_idx] for k, v in anc_pack["targets"].items()}
                    aux_res = auxiliary.losses({k: v.float() for k, v in as_aux.items()}, mb_tg)
                    if aux_res:
                        anc_loss = anc_loss + aux_coef * auxiliary.total(aux_res)

                (anchor_coef * anc_loss).backward()
                tr_anc.append(float(anc_loss.item()))

            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            sched.step()

        val_m = evaluate_exit(
            student, teacher, data, eval_idx, dev, batch_size=batch_size, amp=amp, loops=loops,
            target_min_prob=target_min_prob, target_temp=target_temp, value_key=value_key,
        )
        history.append({"epoch": ep, "val": val_m})
        mark = ""
        if val_m["nash_kl"] < best_kl:
            best_kl = val_m["nash_kl"]
            best_epoch = ep
            best_m = val_m
            save_agent(
                best_path, student,
                engine_commit=ckpt_info.get("engine_commit") or engine_commit(),
                exit_source=str(checkpoint), exit_epoch=ep,
            )
            mark = " *BEST*"
        print(
            f"[exit] Epoch {ep:2d}/{epochs}: pol={np.mean(tr_pol):.3f} t_kl={np.mean(tr_kl):.4f} "
            f"val_nash_kl={val_m['nash_kl']:.4f} top1={val_m['nash_top1']:.1%} ent={val_m['entropy']:.3f} "
            f"drift_kl={val_m['teacher_kl']:.4f} vmse={val_m['val_mse']:.4f} evar={val_m['val_evar']:.4f} "
            f"opp15={val_m['opp_top15']:.1%}{mark}",
            flush=True,
        )

    last_path = out_dir / "last.pt"
    save_agent(
        last_path, student,
        engine_commit=ckpt_info.get("engine_commit") or engine_commit(),
        exit_source=str(checkpoint), exit_epoch=epochs,
    )

    summary = {
        "checkpoint": str(checkpoint),
        "train_samples": int(len(train_idx)),
        "replay_samples": int(n_replay),
        "val_samples": int(len(eval_idx)),
        "best_epoch": best_epoch,
        "best_path": str(best_path),
        "last_path": str(last_path),
        "baseline": base_m,
        "best": best_m,
        "history": history,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoint", help="base LoopedEntityTransformer checkpoint to improve via ExIt")
    ap.add_argument("--out", required=True, help="output directory for shard/dataset and/or distilled checkpoint")
    ap.add_argument("--datasets", nargs="*", default=[], help="one or more collected search_data*.pt shards to load & merge")
    ap.add_argument("--replay-datasets", nargs="*", default=[], help="optional prior-round replay shards (train-only, weighted)")
    ap.add_argument("--replay-weight", type=float, default=0.4, help="policy/opp loss weight for --replay-datasets")
    ap.add_argument("--replay-val-weight", type=float, default=0.0, help="value loss weight for --replay-datasets (0 skips legacy PiKL-shifted targets)")
    ap.add_argument("--collect-only", action="store_true", help="collect & save search_data.pt shard without training")
    ap.add_argument("--shard-name", default="search_data.pt", help="filename written under --out during collection")
    ap.add_argument("--teams", default="meta", help="'meta', 'mix', 'random', or JSON pool path")
    ap.add_argument("--meta-frac", type=float, default=0.7, help="meta fraction when --teams mix")
    ap.add_argument("--mutate-frac", type=float, default=0.0, help="Nessie-style mutation fraction during collection")
    ap.add_argument("--pool-size", type=int, default=2048, help="TeamPool size during collection")
    ap.add_argument("--anchor-teams", default="meta", help="team pool for fresh VecEnv anchor rollout")
    ap.add_argument("--anchor-meta-frac", type=float, default=0.7, help="meta fraction when --anchor-teams mix")
    ap.add_argument("--anchor-mutate-frac", type=float, default=0.0, help="Nessie/R05 mutation fraction for anchor rollout")
    ap.add_argument("--anchor-pool-size", type=int, default=2048, help="TeamPool size for anchor rollout")
    ap.add_argument("--cts", action=argparse.BooleanOptionalAction, default=None,
                    help="Closed Team Sheet mode (default: auto-enable if checkpoint was trained with --cts)")
    ap.add_argument("--cts-prior", default="meta",
                    help="CTS search world prior: 'meta', 'none' (zero prior for unseen formats), or JSON pool path")
    ap.add_argument("--search-cts-temp", type=float, default=1.0, help="temperature for neural CTS world sampling")
    ap.add_argument("--value-ckpt", default="", help="calibrated value critic checkpoint for Search v4 collection")
    ap.add_argument("--belief-ckpt", default="", help="optional autoregressive CTSBeliefTransformer checkpoint for Search v4 collection")
    ap.add_argument("--opp-ckpts", nargs="*", default=[], help="opponent checkpoints / exploiter dirs for collection")
    ap.add_argument("--battles", type=int, default=600, help="Search-Nash battles to collect per shard")
    ap.add_argument("--self-frac", type=float, default=0.60, help="fraction of Search-vs-Search battles (2x data)")
    ap.add_argument("--ckpt-frac", type=float, default=0.25, help="fraction of Search-vs-Exploiter battles")
    ap.add_argument("--td-lambda", type=float, default=0.80, help="TD(lambda) for Search-Nash value targets")
    ap.add_argument("--w-search", type=float, default=0.45, help="weight of unpenalized Search Nash value in v_target")
    ap.add_argument("--w-td", type=float, default=0.35, help="weight of TD(lambda) return in v_target")
    ap.add_argument("--w-z", type=float, default=0.20, help="weight of terminal battle outcome in v_target")
    # Search config for collection (fast training-grade Search v4 defaults)
    ap.add_argument("--search-k", type=int, default=8)
    ap.add_argument("--search-my-screen-k", type=int, default=0,
                    help="Stage-1 coarse-to-fine own-candidate screening pool (> --search-k enables screening, e.g. 24)")
    ap.add_argument("--search-my-screen-seeds", type=int, default=2)
    ap.add_argument("--search-opp-k", type=int, default=12)
    ap.add_argument("--search-opp-screen-k", type=int, default=0, help="Stage-1 Double-Oracle opponent screening pool (e.g. 24)")
    ap.add_argument("--search-opp-screen-seeds", type=int, default=2, help="CRN seeds per cell in Stage-1 opponent screening")
    ap.add_argument("--search-opp-prior", type=float, default=0.0, help="blend weight toward opponent prior EV (0 = pure Nash)")
    ap.add_argument("--search-seeds", type=int, default=8)
    ap.add_argument("--search-worlds", type=int, default=2)
    ap.add_argument("--search-prior-bonus", type=float, default=0.04)
    ap.add_argument("--search-prior-floor", type=float, default=0.002)
    ap.add_argument("--search-depth2-alive", type=int, default=2)
    ap.add_argument("--search-depth2-vol", type=float, default=0.0)
    ap.add_argument("--search-depth2-vol-min-turn", type=int, default=1)
    ap.add_argument("--search-vol-seed-scale", type=float, default=0.0)
    ap.add_argument("--search-depth2-cells", type=int, default=3)
    ap.add_argument("--search-depth2-k", type=int, default=5)
    ap.add_argument("--search-depth2-seeds", type=int, default=2)
    ap.add_argument("--search-preview-temp", type=float, default=0.0,
                    help="Team Preview sampling temp during ExIt collection (0 = greedy argmax, <0 = raw policy)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--loops", type=int, default=0)
    # Training hyperparameters
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--lr-end", type=float, default=4e-6)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--smooth-teacher", type=float, default=0.08)
    ap.add_argument("--target-min-prob", type=float, default=0.0, help="prune RM+ Nash tails below this before distilling")
    ap.add_argument("--target-temp", type=float, default=1.0, help="sharpen Nash target distribution (e.g. 0.5)")
    ap.add_argument("--kl-coef", type=float, default=0.15)
    ap.add_argument("--kl-mode", choices=("forward", "reverse"), default="forward",
                    help="teacher trust-region KL direction ('reverse' KL(s||t) is mode-seeking and avoids entropy inflation)")
    ap.add_argument("--ent-coef", type=float, default=0.0,
                    help="optional student entropy penalty (>0 sharpens policy to counter distillation entropy creep)")
    ap.add_argument("--value-key", choices=("v_target", "v_search", "z_outcome"), default="v_target",
                    help="which value column in the dataset to distill ('v_search' uses pure unbiased SearchResult.raw_value)")
    ap.add_argument("--value-loss", choices=("auto", "mse", "huber", "bce", "hl_gauss"), default="auto",
                    help="value head loss ('auto' preserves checkpoint value_mode; 'bce'/'hl_gauss' upgrade the value head)")
    ap.add_argument("--value-bins", type=int, default=51, help="distributional value bins when --value-loss hl_gauss")
    ap.add_argument("--hl-gauss-sigma", type=float, default=0.75, help="HL-Gauss std in bin widths")
    ap.add_argument("--huber-delta", type=float, default=0.5, help="Huber delta when --value-loss huber")
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--opp-coef", type=float, default=0.3)
    ap.add_argument("--anchor-coef", type=float, default=0.5)
    ap.add_argument("--anchor-envs", type=int, default=128)
    ap.add_argument("--anchor-rounds", type=int, default=48)
    ap.add_argument("--aux-coef", type=float, default=0.2)
    ap.add_argument("--val-frac", type=float, default=0.15)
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

    if args.datasets:
        shards = [torch.load(p, map_location="cpu", weights_only=False) for p in args.datasets]
        data = merge_datasets(shards)
        print(
            f"Loaded & merged {len(shards)} shard(s): {len(data['v_target'])} Search-Nash decisions "
            f"across {len(np.unique(data['battle_id']))} battles",
            flush=True,
        )
    else:
        t_start = time.perf_counter()
        agent, _ = load_agent(args.checkpoint, dev)
        use_cts = bool(getattr(agent, "cts", False)) if args.cts is None else bool(args.cts)
        val_agent = load_agent(args.value_ckpt, dev)[0] if args.value_ckpt else None
        belief_agent = load_belief_model(args.belief_ckpt, dev)[0] if args.belief_ckpt else None
        team_pool, _ = build_team_pool(
            args.teams, rng, mutate_frac=args.mutate_frac, pool_size=args.pool_size, meta_frac=args.meta_frac,
        )
        ckpt_paths = _discover_checkpoints(args.opp_ckpts, limit=12)
        opp_players = [
            PolicyPlayer(load_agent(p, dev)[0], str(dev), greedy=False, amp=args.amp, loops=loops)
            for p in ckpt_paths
        ]
        scfg = SearchConfig(
            top_k=args.search_k,
            my_screen_k=args.search_my_screen_k, my_screen_seeds=args.search_my_screen_seeds,
            opp_top_k=args.search_opp_k,
            opp_screen_k=args.search_opp_screen_k, opp_screen_seeds=args.search_opp_screen_seeds,
            seeds=args.search_seeds, worlds=args.search_worlds, crn=True,
            diverse_candidates=True, determinize=True, determinize_spreads=True,
            belief_tracking=True, opp_prior_weight=args.search_opp_prior,
            prior_bonus=args.search_prior_bonus, prior_floor=args.search_prior_floor,
            min_prob=0.12, temp=0.5, opp_source="blend",
            depth2_max_alive=args.search_depth2_alive,
            depth2_vol_thresh=args.search_depth2_vol,
            depth2_vol_min_turn=args.search_depth2_vol_min_turn,
            vol_seed_scale=args.search_vol_seed_scale,
            depth2_cells=args.search_depth2_cells,
            depth2_k=args.search_depth2_k,
            depth2_seeds=args.search_depth2_seeds,
            search_preview=False, preview_temp=args.search_preview_temp,
            threads=args.threads, loops=loops, amp=args.amp,
            cts=use_cts, cts_belief_temp=args.search_cts_temp, cts_prior=args.cts_prior,
        )
        searcher = MatrixSearcher(
            agent, dev, scfg, rng=random.Random(args.seed + 777),
            value_agent=val_agent, belief_model=belief_agent,
        )
        print(
            f"Collecting Search-Nash dataset on {args.teams} (mode={'CTS' if use_cts else 'OTS'}, "
            f"cts_prior={args.cts_prior}, meta_frac={args.meta_frac:.2f}, mutate={args.mutate_frac:.2f}): "
            f"battles={args.battles} (self={args.self_frac:.0%}, ckpt={args.ckpt_frac:.0%}, opp_ckpts={len(opp_players)}, "
            f"value_ckpt={args.value_ckpt or 'native'}, belief_ckpt={args.belief_ckpt or 'marginal'})",
            flush=True,
        )
        buf = SearchNashBuffer()
        done_b, _ = collect_search_nash(
            buf, searcher, battles=args.battles, team_pool=team_pool,
            opp_players=opp_players, rng=rng, next_battle_id=0,
            self_frac=args.self_frac, ckpt_frac=args.ckpt_frac,
            td_lambda=args.td_lambda, w_search=args.w_search, w_td=args.w_td, w_z=args.w_z,
            verbose=True,
        )
        data = buf.to_dict()
        ds_path = out_dir / args.shard_name
        torch.save(data, ds_path, pickle_protocol=4)
        print(
            f"Saved {len(data['v_target'])} Search-Nash decisions from {done_b} battles "
            f"to {ds_path} in {time.perf_counter() - t_start:.1f}s",
            flush=True,
        )

    if args.collect_only:
        return

    replay_data = None
    if args.replay_datasets:
        rep_shards = [torch.load(p, map_location="cpu", weights_only=False) for p in args.replay_datasets]
        replay_data = merge_datasets(rep_shards)
        print(
            f"Loaded {len(rep_shards)} replay shard(s): {len(replay_data['v_target'])} decisions "
            f"(weight={args.replay_weight}, val_weight={args.replay_val_weight})",
            flush=True,
        )

    anchor = None
    if args.anchor_coef > 0.0 and args.anchor_envs > 0 and args.anchor_rounds > 0:
        t_anc = time.perf_counter()
        teacher_anc, _ = load_agent(args.checkpoint, dev)
        anc_cts = bool(getattr(teacher_anc, "cts", False)) if args.cts is None else bool(args.cts)
        anchor = collect_anchor_rollout(
            teacher_anc, device=dev, teams=args.anchor_teams, rng=random.Random(args.seed + 2025),
            envs=args.anchor_envs, rounds=args.anchor_rounds, threads=args.threads, amp=args.amp, loops=loops,
            meta_frac=args.anchor_meta_frac, mutate_frac=args.anchor_mutate_frac,
            pool_size=args.anchor_pool_size, cts=anc_cts,
        )
        print(
            f"Collected {len(anchor)} anchor frames on {args.anchor_teams} "
            f"(mode={'CTS' if anc_cts else 'OTS'}, mutate={args.anchor_mutate_frac:.2f}) "
            f"in {time.perf_counter() - t_anc:.1f}s",
            flush=True,
        )

    train_exit_distill(
        args.checkpoint, data, out_dir,
        device=dev, epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, lr_end=args.lr_end, weight_decay=args.weight_decay,
        smooth_teacher=args.smooth_teacher,
        target_min_prob=args.target_min_prob, target_temp=args.target_temp,
        kl_coef=args.kl_coef, kl_mode=args.kl_mode, ent_coef=args.ent_coef, value_key=args.value_key,
        vf_coef=args.vf_coef, opp_coef=args.opp_coef,
        anchor_coef=args.anchor_coef, aux_coef=args.aux_coef,
        anchor_rollout=anchor,
        replay_data=replay_data, replay_weight=args.replay_weight, replay_val_weight=args.replay_val_weight,
        val_frac=args.val_frac,
        seed=args.seed, amp=args.amp, loops=loops,
        value_loss=args.value_loss, value_bins=args.value_bins,
        hl_gauss_sigma=args.hl_gauss_sigma, huber_delta=args.huber_delta,
    )


if __name__ == "__main__":
    main()
