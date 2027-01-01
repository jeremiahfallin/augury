"""Neural-guided simultaneous-move Bayesian Nash search (`MatrixSearcher`).

Combines our `LoopedEntityTransformer` (or legacy flat-MLP `Agent`) with `ppk_py`'s R11/R18
parallel cloning (`fork_from` + `fast,<hex>` xoshiro256++ reseeding + `Env.from_state` +
`set_spreads`) to solve each turn as a 1-ply incomplete-information zero-sum matrix game:

1. Root proposal: evaluate the neural policy on `(env, side)` to pick our top `K` joint actions.
2. Honest OTS determinization (`worlds` sampled worlds):
   - Never peeks at future RNG: every branch is reseeded with an independent `fast,<hex>` seed.
   - Never peeks at unrevealed opponent reserves: re-samples WHICH unrevealed OTS mons were
     brought into `sides[opp_side]['pokemon']` via `Env.from_state` (sampling distinct
     combinations without replacement, Illusion-safe via `hidden_bench`).
   - Optionally re-rolls hidden opponent EV spreads / natures via `Env.set_spreads` from
     plausible competitive Champions SP spreads inferred strictly from public base stats.
3. Parallel batched lookahead: fork `W × K_me × K_opp × seeds_per_world` clones in one `VecEnv`,
   step all simultaneous-move cells in parallel on Rust worker threads (`step_bound`), resolve
   any mid-turn KO `forceSwitch` sub-steps (`resolve_switches`), and evaluate every non-terminal
   leaf in ONE batched GPU forward pass (optionally zero-sum symmetrized `0.5 * (V_me - V_opp)`).
4. Exact Bayesian Nash Equilibrium via Regret Matching+:
       max_{p in Δ(K_me)}  (1 / W) * sum_w  min_{q_w in Δ(K_opp)}  p^T M_w q_w
   so our single mixed strategy `p` hedges simultaneously across all `W` hidden-info worlds
   (avoiding naive PIMC strategy-fusion leakage), with optional opponent-prior EV blending.
"""

from __future__ import annotations

import itertools
import math
import random
import time
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any

import numpy as np
import ppk_py
import torch

from .actions import COMPONENTS, TEAM_PREVIEW, encode_env_actions, encode_vec_rows
from .agent import choice_logits, pad_choices, pad_flat_choices
from .arena import PolicyPlayer, normalize_builtin_opponent, summarize_match
from .belief import SpreadBeliefTracker
from .cts import SingleEnvCTSTracker, VecCTSTracker, sample_cts_world_sets
from .engine import random_seed
from .features import FOE_BASE, FOE_STRIDE, OBS_LEN, REQUEST_STATE, TEAM_SIZE
from .move_style import MoveStyleCounter
from .structured import (
    MON_KNOWN_COL,
    StructuredBuffers,
    StructuredObs,
    inject_world_stats,
    observe_env_structured,
)
from .transformer import frozen_inference_tables

MAX_ROWS_PER_SIDE = 1024
# Largest ply-2 GPU batch in observation rows (matches one k=10 x 32 x 2-seed screening rollout).
_PLY2_BATCH_ROWS = 1280
_STATS = ("hp", "atk", "def", "spa", "spd", "spe")
_COMPETITIVE_SPREADS = (
    # (primary_a, primary_b, nature_plus_role) — Champions SPs sum to 66 (max 32 per stat)
    ("off", "spe", "spe"),
    ("off", "spe", "off"),
    ("hp", "off", "off"),
    ("hp", "def", "def"),
    ("hp", "spd", "spd"),
    ("hp", "spe", "spe"),
)


_PROTECT_MOVES = frozenset({
    "protect", "detect", "kingsshield", "spikyshield", "banefulbunker",
    "wideguard", "quickguard", "silktrap", "burningbulwark", "obstruct", "endure",
})
_REDIRECT_ALLY_MOVES = frozenset({
    "followme", "ragepowder", "helpinghand", "coaching", "allyswitch", "encore",
})
_PIVOT_MOVES = frozenset({
    "partingshot", "uturn", "voltswitch", "flipturn", "chillyreception",
})
_SUPPORT_MOVES = frozenset({
    "fakeout", "tailwind", "trickroom", "sleeppowder", "spore",
    "taunt", "willowisp", "thunderwave", "icywind", "snarl",
    "wideguard", "quickguard",
})


def _choice_move_names(parts: list[str]) -> tuple[str, ...]:
    """Extract canonical move names from split Showdown choice parts."""
    out: list[str] = []
    for p in parts:
        toks = p.split()
        if len(toks) >= 2 and toks[0] == "move":
            out.append(toks[1])
    return tuple(out)


def _select_diverse_candidates(
    choices: list[str],
    probs: np.ndarray,
    k: int,
    *,
    is_opp: bool = False,
    diverse: bool = True,
) -> np.ndarray:
    """Select up to `k` legal action indices, preserving high-prior moves while guaranteeing
    category coverage for switches, Protects, redirection/ally-support, pivots, disruption, and non-Mega lines."""
    n = len(choices)
    order = np.argsort(-probs)
    if n <= k or not diverse or k <= 3:
        return order[: min(k, n)].astype(np.int32)

    sw0: list[int] = []
    sw1: list[int] = []
    sw0_distinct: list[int] = []
    sw1_distinct: list[int] = []
    seen_sw0_tgt: set[str] = set()
    seen_sw1_tgt: set[str] = set()
    sw_prot_distinct: list[int] = []
    seen_sw_prot_key: set[tuple[int, str]] = set()
    dsw: list[int] = []
    prot: list[int] = []
    redir: list[int] = []
    piv: list[int] = []
    supp: list[int] = []
    no_mega: list[int] = []

    for idx in order:
        i = int(idx)
        c = choices[i]
        parts = c.split(", ")
        mvs = _choice_move_names(parts)
        p0_sw = parts[0].startswith("switch ")
        p1_sw = len(parts) > 1 and parts[1].startswith("switch ")
        has_prot = any(m in _PROTECT_MOVES for m in mvs)
        if p0_sw:
            sw0.append(i)
            if parts[0] not in seen_sw0_tgt:
                seen_sw0_tgt.add(parts[0])
                sw0_distinct.append(i)
        if p1_sw:
            sw1.append(i)
            if parts[1] not in seen_sw1_tgt:
                seen_sw1_tgt.add(parts[1])
                sw1_distinct.append(i)
        if p0_sw and p1_sw:
            dsw.append(i)
        elif (p0_sw or p1_sw) and has_prot:
            sw_key = (0, parts[0]) if p0_sw else (1, parts[1])
            if sw_key not in seen_sw_prot_key:
                seen_sw_prot_key.add(sw_key)
                sw_prot_distinct.append(i)
        if has_prot:
            prot.append(i)
        if any(m in _REDIRECT_ALLY_MOVES for m in mvs):
            redir.append(i)
        if any(m in _PIVOT_MOVES for m in mvs):
            piv.append(i)
        if any(m in _SUPPORT_MOVES for m in mvs):
            supp.append(i)
        if " mega" not in c:
            no_mega.append(i)

    top3_has_mega = any(" mega" in choices[int(i)] for i in order[: min(3, n)])
    top3_all_mega = all(" mega" in choices[int(i)] for i in order[: min(3, n)])

    quotas: list[int] = []
    if is_opp:
        if k >= 16:
            # Stage-1 Double-Oracle screening pool: guarantee full switch+protect, distinct-bench
            # switch+action, redirection/ally-support, pivot, and double-switch coverage.
            k_base = max(4, k - 14)
            quotas.extend(sw_prot_distinct[:2])
            quotas.extend(sw0_distinct[:2])
            quotas.extend(sw1_distinct[:2])
            quotas.extend(prot[:2])
            quotas.extend(redir[:2])
            quotas.extend(piv[:2])
            quotas.extend(supp[:2])
            if top3_all_mega:
                quotas.extend(no_mega[:2])
            elif top3_has_mega:
                quotas.extend(no_mega[:1])
            quotas.extend(dsw[:1])
            quotas.extend(sw_prot_distinct[2:4])
            quotas.extend(sw0[:3])
            quotas.extend(sw1[:3])
        else:
            k_base = max(2, k - 8)
            quotas.extend(sw_prot_distinct[:1])
            quotas.extend(sw0_distinct[:2])
            quotas.extend(sw1_distinct[:2])
            quotas.extend(prot[:2])
            quotas.extend(redir[:1])
            quotas.extend(piv[:1])
            quotas.extend(supp[:1])
            if top3_all_mega:
                quotas.extend(no_mega[:2])
            elif top3_has_mega:
                quotas.extend(no_mega[:1])
            quotas.extend(dsw[:1])
    else:
        if k >= 16:
            # Stage-1 own-candidate screening pool: wide coverage across redirection/ally-support,
            # damaging pivots, switches, Protects, disruption, and non-Mega lines.
            k_base = max(4, k - 14)
            quotas.extend(sw0_distinct[:2])
            quotas.extend(sw1_distinct[:2])
            quotas.extend(prot[:2])
            quotas.extend(redir[:3])
            quotas.extend(piv[:3])
            quotas.extend(supp[:2])
            if top3_all_mega:
                quotas.extend(no_mega[:2])
            elif top3_has_mega:
                quotas.extend(no_mega[:1])
            quotas.extend(sw_prot_distinct[:2])
        else:
            k_base = max(2, k - 6) if k >= 10 else (max(2, k - 5) if k >= 8 else max(2, k - 4))
            quotas.extend(sw0_distinct[:1])
            quotas.extend(sw1_distinct[:1])
            quotas.extend(prot[:1])
            quotas.extend(redir[:1])
            quotas.extend(piv[:1])
            quotas.extend(supp[:1])
            if top3_all_mega:
                quotas.extend(no_mega[:1])
            quotas.extend(sw_prot_distinct[:1])

    selected: list[int] = [int(i) for i in order[:k_base]]
    seen = set(selected)
    for q in quotas:
        if len(selected) >= k:
            break
        if q not in seen:
            selected.append(q)
            seen.add(q)
    for idx in order[k_base:]:
        if len(selected) >= k:
            break
        i = int(idx)
        if i not in seen:
            selected.append(i)
            seen.add(i)

    selected.sort(key=lambda i: float(probs[i]), reverse=True)
    return np.asarray(selected, dtype=np.int32)


@dataclass
class SearchConfig:
    top_k: int = 10  # max candidate joint actions for `side` in the payoff matrix
    my_screen_k: int = 0  # Stage-1 coarse-to-fine own-candidate screening pool (> top_k enables screening)
    my_screen_seeds: int = 2  # CRN seeds per cell during Stage-1 own-candidate screening
    opp_top_k: int = 0  # max opponent candidate replies (0 = same as `top_k`)
    opp_screen_k: int = 0  # Stage-1 Double-Oracle screening pool (> opp_top_k enables coarse-to-fine screening)
    opp_screen_seeds: int = 2  # CRN seeds per cell during Stage-1 opponent screening
    opp_aux_weight: float = 0.3  # weight of `aux['opp']` in `opp_source='blend'` (e.g. 0.6 for wider recall)
    seeds: int = 16  # total reseeded RNG rollouts per (my_action, opp_action) cell across worlds
    worlds: int = 2  # determinized hidden-info worlds (tiled across seeds: seeds_per_world >= 1)
    crn: bool = True  # Common Random Numbers: reuse the same S fast,<hex> seeds across all (i, j) cells
    diverse_candidates: bool = True  # reserve candidate slots for switch/protect/support/non-Mega lines
    determinize: bool = True  # re-sample unrevealed opponent brought reserves from public OTS roster
    determinize_spreads: bool = True  # re-roll opponent hidden EV spreads / nature per world
    determinize_counters: bool = True  # re-randomize hidden sleep & confusion counters per world
    belief_tracking: bool = True  # Bayesian OTS prior + move-order & damage belief updates for spreads
    resolve_switches: bool = True  # resolve mid-turn KO forceSwitch sub-steps before leaf eval
    sym_value: bool = True  # zero-sum symmetrize leaf values: 0.5 * (V_me - V_opp)
    rm_iters: int = 300  # Regret Matching+ iterations for Bayesian Nash solve
    opp_prior_weight: float = 0.0  # blend weight toward EV vs opponent prior (0.0 = pure Nash)
    prior_bonus: float = 0.0  # PiKL-style log-prior regularizer on our payoff rows (e.g. 0.04)
    prior_floor: float = 0.002  # minimum prior floor inside log() so true blunders flip without noisy overrides
    min_prob: float = 0.12  # prune tiny/risky RM+ tail probabilities below this before sampling
    temp: float = 0.5  # sharpened equilibrium sampling temperature (greedy overrides)
    greedy: bool = False  # if True, pick argmax of equilibrium; False samples mixed Nash
    closer_val: float = 0.0  # when > 0 and raw_val >= this, switch to risk-averse deterministic closing (e.g. 0.45)
    search_preview: bool = False  # also run matrix search at Team Preview (default: trust trained policy)
    preview_temp: float = -1.0  # Team Preview sampling temp when not searching preview (<0=legacy, 0=greedy, >0=p^(1/T))
    bring_mode: str = "marginal"  # dedicated BringValueTransformer mode at Team Preview: "marginal" or "nash"
    bring_temp: float = 0.25  # z-scored Boltzmann temp for marginal preview / PiKL prior in nash mode
    opp_source: str = "policy"  # "policy" (on determinized world), "aux" (egocentric aux['opp']), or "blend"
    depth2_max_alive: int = 2  # trigger selective ply-2 refinement when both sides have <= this many alive (0=off)
    depth2_vol_thresh: float = 0.0  # trigger selective ply-2 when predicted 1-turn volatility >= this (0=off)
    depth2_vol_min_turn: int = 1  # minimum turn for volatility-triggered ply-2 (e.g. 4 skips Turn 1-3 CTS uncertainty)
    vol_seed_scale: float = 0.0  # JEPAfish 3-tier seed scaling around `seeds` by predicted volatility (0=off, e.g. 0.5)
    depth2_cells: int = 4  # top `d2 × d2` active cells refined to depth 2 in endgame
    depth2_k: int = 6  # max candidate actions per side at ply 2
    depth2_seeds: int = 4  # CRN seeds per cell at ply 2
    depth2_worlds: int = 4  # cap worlds refined at ply 2 so W=8/16 CTS search stays fast (0=all)
    depth2_children: int = 0  # non-terminal ply-1 outcomes averaged per refined cell (0=all, 1=first only)
    threads: int = 8  # Rust VecEnv worker threads for parallel search stepping
    loops: int | None = None  # optional LoopedEntityTransformer loop override
    amp: bool = True  # BF16 autocast on CUDA
    cts: bool = False  # Closed Team Sheet (CTS) mode: strict reveal masking + honest neural CTS world sampling
    cts_belief_temp: float = 1.0  # temperature for neural CTS set-inference world sampling
    cts_prior: str = "meta"  # CTS set prior: "meta" (Reg M-C), "none" (zero prior for unseen formats), or JSON path
    map_world0_weight: float = 0.0  # optional explicit weight in (0, 1) for MAP World 0 (0 = uniform 1/W)


@dataclass
class SearchResult:
    index: int
    choice: str
    probs: np.ndarray  # [K_me] equilibrium probabilities over `candidates`
    value: float  # estimated Bayesian Nash game value in [-1, 1]
    exploitability: float  # RM+ Nash gap (0 = exact equilibrium)
    candidates: np.ndarray  # [K_me] legal action indices considered for `side`
    payoff_matrix: np.ndarray  # [W, K_me, K_opp] expected payoff matrices
    elapsed_ms: float
    leaves: int
    nash_probs: np.ndarray | None = None  # [K_me] unpruned RM+ Bayesian Nash mixed strategy (before _clean_probs)
    raw_value: float | None = None  # unpenalized Nash payoff p^T M q in [-1, 1] (no PiKL log-prior shift)
    world_weights: np.ndarray | None = None  # [W] normalized world probabilities used in Bayesian Nash solve
    volatility: float | None = None  # predicted expected 1-turn win-probability swing in [0, 1] when aux head exists


def _normalize_world_weights(world_weights: np.ndarray | None, w_cnt: int) -> np.ndarray:
    """Return a validated `[w_cnt]` float64 probability vector summing to 1."""
    if world_weights is None:
        return np.full(w_cnt, 1.0 / max(w_cnt, 1), dtype=np.float64)
    ww = np.asarray(world_weights, dtype=np.float64).reshape(-1)
    if ww.shape[0] != w_cnt:
        raise ValueError(f"world_weights length {ww.shape[0]} != n_worlds {w_cnt}")
    ww = np.maximum(ww, 0.0)
    s = float(ww.sum())
    if s <= 1e-12:
        return np.full(w_cnt, 1.0 / max(w_cnt, 1), dtype=np.float64)
    return ww / s


def solve_bayesian_nash_rm_plus(
    payoffs: np.ndarray,
    *,
    iters: int = 300,
    opp_priors: np.ndarray | None = None,
    opp_prior_weight: float = 0.0,
    world_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Solve the 1-turn incomplete-information zero-sum Bayesian game via Regret Matching+.

    Args:
        payoffs: `[W, K_me, K_opp]` float64 expected payoffs for `me` in world `w`.
        iters: number of RM+ iterations with linear averaging (`t = 1..iters`).
        opp_priors: optional `[W, K_opp]` prior reply probabilities for blending.
        opp_prior_weight: in `[0, 1]`; when `> 0` and `opp_priors` is given, constrains opponent
            in each world to play `(1 - alpha) * q_w + alpha * opp_prior_w` (bounded-rationality
            / Quantal-Nash blend that smoothly interpolates from pure Nash at 0 to pure EV at 1).
        world_weights: optional `[W]` non-negative world posterior weights (defaults to uniform `1/W`).

    Returns:
        `(p_avg [K_me], q_avg [W, K_opp], game_value, exploitability)`.
    """
    M = np.asarray(payoffs, dtype=np.float64)
    if M.ndim == 2:
        M = M[None, :, :]
    w_cnt, k_me, k_opp = M.shape
    ww = _normalize_world_weights(world_weights, w_cnt)

    if k_me == 1:
        q = np.full((w_cnt, k_opp), 1.0 / max(k_opp, 1), dtype=np.float64)
        val = float(ww @ np.min(M[:, 0, :], axis=1)) if k_opp > 0 else 0.0
        return np.array([1.0], dtype=np.float64), q, val, 0.0

    if k_opp == 1:
        col = np.einsum("w,wi->i", ww, M[:, :, 0])  # [K_me]
        best = int(np.argmax(col))
        p = np.zeros(k_me, dtype=np.float64)
        p[best] = 1.0
        return p, np.ones((w_cnt, 1), dtype=np.float64), float(col[best]), 0.0

    # Pure EV maximization against opponent prior when alpha >= 1
    alpha = float(min(1.0, max(0.0, opp_prior_weight)))
    if opp_priors is not None and alpha >= 0.999:
        qp = np.asarray(opp_priors, dtype=np.float64)
        ev = np.einsum("w,wij,wj->i", ww, M, qp)
        best = int(np.argmax(ev))
        p = np.zeros(k_me, dtype=np.float64)
        p[best] = 1.0
        return p, qp, float(ev[best]), 0.0

    # If blending with opponent prior (0 < alpha < 1), fold the fixed prior mixture into
    # an effective payoff matrix M_eff[w, i, j] = (1 - alpha) * M[w, i, j] + alpha * (M[w] @ qp[w])[i].
    if opp_priors is not None and alpha > 0.0:
        qp = np.asarray(opp_priors, dtype=np.float64)
        prior_ev = np.einsum("wij,wj->wi", M, qp)[:, :, None]  # [W, K_me, 1]
        M_eff = (1.0 - alpha) * M + alpha * prior_ev
    else:
        M_eff = M

    r_me = np.zeros(k_me, dtype=np.float64)
    r_opp = np.zeros((w_cnt, k_opp), dtype=np.float64)
    p = np.full(k_me, 1.0 / k_me, dtype=np.float64)
    q = np.full((w_cnt, k_opp), 1.0 / k_opp, dtype=np.float64)

    p_sum = np.zeros(k_me, dtype=np.float64)
    q_sum = np.zeros((w_cnt, k_opp), dtype=np.float64)
    w_total = 0.0

    for t in range(1, iters + 1):
        # Payoff vector for `me` across worlds: sum_w ww[w] * (M_eff[w] @ q[w])
        u_me = np.einsum("w,wij,wj->i", ww, M_eff, q)  # [K_me]
        v_me = float(p @ u_me)
        np.maximum(0.0, r_me + (u_me - v_me), out=r_me)
        s_me = float(r_me.sum())
        p = (r_me / s_me) if s_me > 1e-12 else np.full(k_me, 1.0 / k_me, dtype=np.float64)

        # Payoff vector for opponent in each world w: M_eff[w]^T @ p (opponent minimizes `me`'s payoff)
        u_opp = np.einsum("wij,i->wj", M_eff, p)  # [W, K_opp]
        v_opp = np.einsum("wj,wj->w", u_opp, q)[:, None]  # [W, 1]
        np.maximum(0.0, r_opp + (v_opp - u_opp), out=r_opp)
        s_opp = r_opp.sum(axis=1, keepdims=True)  # [W, 1]
        q = np.where(s_opp > 1e-12, r_opp / np.maximum(s_opp, 1e-12), 1.0 / k_opp)

        wt = float(t)
        p_sum += wt * p
        q_sum += wt * q
        w_total += wt

    p_avg = p_sum / w_total
    q_avg = q_sum / w_total
    # Exact exploitability of the average strategy profile in M_eff
    u_me_final = np.einsum("w,wij,wj->i", ww, M_eff, q_avg)
    u_opp_final = np.einsum("wij,i->wj", M_eff, p_avg)
    val = float(p_avg @ u_me_final)
    br_me = float(np.max(u_me_final))
    br_opp = float(ww @ np.min(u_opp_final, axis=1))
    exploitability = max(0.0, (br_me - val) + (val - br_opp))
    return p_avg, q_avg, val, exploitability


def _matrix_game_values(payoffs: list[np.ndarray], *, iters: int) -> np.ndarray:
    """Value of each independent zero-sum game `[K_me, K_opp]`: single-world RM+ vectorized across
    all games sharing a `(K_me, K_opp)` shape."""
    values = np.zeros(len(payoffs), dtype=np.float64)
    if not payoffs:
        return values
    by_shape: dict[tuple[int, ...], list[int]] = {}
    for n, game in enumerate(payoffs):
        by_shape.setdefault(game.shape, []).append(n)

    def _strategy(regret: np.ndarray) -> np.ndarray:
        total = regret.sum(axis=1, keepdims=True)
        return np.where(total > 1e-12, regret / np.maximum(total, 1e-12), 1.0 / regret.shape[1])

    for (k_me, k_opp), idx in by_shape.items():
        M = np.stack([payoffs[n] for n in idx]).astype(np.float64)  # [N, K_me, K_opp]
        if k_me == 0 or k_opp == 0:
            values[idx] = 0.0
            continue
        if k_me == 1 or k_opp == 1:
            values[idx] = M.min(axis=2).max(axis=1)
            continue
        r_me = np.zeros((len(idx), k_me), dtype=np.float64)
        r_opp = np.zeros((len(idx), k_opp), dtype=np.float64)
        p, q = _strategy(r_me), _strategy(r_opp)
        p_sum, q_sum = np.zeros_like(p), np.zeros_like(q)
        for t in range(1, iters + 1):
            u_me = np.einsum("nij,nj->ni", M, q)
            r_me = np.maximum(0.0, r_me + u_me - (p * u_me).sum(axis=1, keepdims=True))
            p = _strategy(r_me)
            u_opp = np.einsum("nij,ni->nj", M, p)
            r_opp = np.maximum(0.0, r_opp + (q * u_opp).sum(axis=1, keepdims=True) - u_opp)
            q = _strategy(r_opp)
            p_sum += t * p
            q_sum += t * q
        w_total = iters * (iters + 1) / 2
        values[idx] = np.einsum("ni,nij,nj->n", p_sum / w_total, M, q_sum / w_total)
    return values


def _pick_closer_action(
    M: np.ndarray,
    q_nash: np.ndarray,
    my_prior: np.ndarray,
    *,
    floor_weight: float = 0.25,
    low_prior_thresh: float = 0.02,
    low_prior_margin: float = 0.08,
    ev_slack: float = 0.06,
    world_weights: np.ndarray | None = None,
) -> int:
    """Risk-averse deterministic action selector for clearly winning endgames.

    Maximizes `ev_under_q + floor_weight * worst_case_floor` across all worlds and active
    opponent replies, while blocking noisy overrides by low-prior (`< 2%`) actions unless
    they beat the top-prior move by at least `low_prior_margin`.
    """
    n_worlds, k_me, _ = M.shape
    ww = _normalize_world_weights(world_weights, n_worlds)
    ev = np.einsum("w,wij,wj->i", ww, M, q_nash)
    floors = np.full(k_me, np.inf, dtype=np.float64)
    for w in range(n_worlds):
        active = q_nash[w] >= 0.05
        if not np.any(active):
            active = np.zeros_like(q_nash[w], dtype=bool)
            active[int(np.argmax(q_nash[w]))] = True
        w_min = M[w][:, active].min(axis=1)
        floors = np.minimum(floors, w_min)
    scores = ev + floor_weight * floors

    top_prior_idx = int(np.argmax(my_prior))
    best_ev = float(ev.max())
    top_prior_score = float(scores[top_prior_idx])

    eligible = np.ones(k_me, dtype=bool)
    for i in range(k_me):
        if i == top_prior_idx:
            if ev[i] < best_ev - max(ev_slack, low_prior_margin):
                eligible[i] = False
            continue
        if ev[i] < best_ev - ev_slack:
            eligible[i] = False
        elif my_prior[i] < low_prior_thresh and scores[i] < top_prior_score + low_prior_margin:
            eligible[i] = False
    if not np.any(eligible):
        return int(np.argmax(scores))
    masked = np.where(eligible, scores, -1e9)
    return int(np.argmax(masked))


def _clean_probs(probs: np.ndarray, *, min_prob: float = 0.03, temp: float = 1.0) -> np.ndarray:
    """Prune tiny RM+ residual noise probabilities and apply sampling temperature."""
    p = np.asarray(probs, dtype=np.float64).copy()
    if p.size <= 1:
        return np.ones_like(p)
    if min_prob > 0.0:
        keep = p >= min_prob
        if keep.any():
            p = np.where(keep, p, 0.0)
    s = float(p.sum())
    if s <= 1e-12:
        best = int(np.argmax(probs))
        p = np.zeros_like(probs, dtype=np.float64)
        p[best] = 1.0
        return p
    p /= s
    if temp != 1.0 and temp > 0.0:
        p = np.where(p > 0.0, np.power(p, 1.0 / temp), 0.0)
        p /= float(p.sum())
    return p


def _is_mega_forme(mon: dict[str, Any]) -> bool:
    """Return True only for Mega Evolution / Primal Reversion formes (NOT non-Mega forme changes
    such as Mimikyu-Busted, Aegislash-Blade, Palafin-Hero, Eiscue-Noice, or Terapagos-Terastal)."""
    sp = str(mon.get("species") or "")
    base = str(mon.get("baseSpecies") or "")
    if not sp or sp == base:
        return False
    sp_low = sp.lower()
    return "-mega" in sp_low or "-primal" in sp_low


def _mon_public_ots_set(mon: dict[str, Any]) -> dict[str, Any]:
    """Convert one `omniscient_state` mon entry into a `TeamPool` set dict using public OTS fields."""
    moves = [m["id"] for m in (mon.get("baseMoves") or []) if m.get("id")]
    d: dict[str, Any] = {
        "species": mon["baseSpecies"],
        "item": mon.get("item") or mon.get("lastItem") or "",
        "ability": mon.get("baseAbility") or "",
        "moves": moves,
        "level": int(mon.get("level") or 50),
    }
    gender = mon.get("gender")
    if gender in ("M", "F"):
        d["gender"] = gender
    return d


def _sample_plausible_spread(mon: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """Sample a plausible competitive Champions SP spread (`<= 66` SPs, max `32`/stat) using
    ONLY public Pokédex species base stats (never reading opponent hidden EVs/nature)."""
    bs = mon.get("baseStats") or {}
    if isinstance(bs, (list, tuple)) and len(bs) >= 6:
        atk, spa, spe = int(bs[1]), int(bs[3]), int(bs[5])
    else:
        atk = int(bs.get("atk", 80))
        spa = int(bs.get("spa", 80))
        spe = int(bs.get("spe", 80))
    off_stat = "atk" if atk >= spa else "spa"
    dump_stat = "spa" if off_stat == "atk" else "atk"

    # Fast attackers skew toward max-speed/offense; slower mons skew toward HP/bulk/offense.
    if spe >= 90:
        weights = (0.35, 0.30, 0.15, 0.05, 0.05, 0.10)
    elif spe <= 55:
        weights = (0.05, 0.05, 0.45, 0.20, 0.20, 0.05)
    else:
        weights = (0.20, 0.20, 0.30, 0.10, 0.10, 0.10)

    a_role, b_role, plus_role = rng.choices(_COMPETITIVE_SPREADS, weights=weights, k=1)[0]
    role_map = {"hp": "hp", "off": off_stat, "def": "def", "spd": "spd", "spe": "spe"}
    sa, sb, splus = role_map[a_role], role_map[b_role], role_map[plus_role]
    evs = [0, 0, 0, 0, 0, 0]
    ia, ib = _STATS.index(sa), _STATS.index(sb)
    evs[ia] = 32
    evs[ib] = 32
    # Allocate remaining 2 SPs to hp/def/spd (indices 0, 2, 4) not already maxed
    rem_choices = [i for i in (0, 2, 4) if i != ia and i != ib]
    evs[rng.choice(rem_choices)] = 2
    sminus = dump_stat if splus != dump_stat else ("spe" if spe <= 55 else "def")
    return {"evs": evs, "plus": splus, "minus": sminus}


def _obs_has_hidden_counters(env: ppk_py.Env, side: int) -> bool:
    """Fast public check for any alive Pokémon with hidden sleep or confusion counters."""
    obs = env.observation(side)
    for key in ("self", "foe"):
        for m in obs.get(key, {}).get("pokemon", ()):
            if m.get("fainted"):
                continue
            if m.get("status") == "slp":
                return True
            vols = m.get("volatiles")
            if isinstance(vols, dict) and "confusion" in vols:
                return True
            if isinstance(vols, (list, tuple)) and any(
                (v == "confusion" if isinstance(v, str) else isinstance(v, dict) and v.get("id") == "confusion")
                for v in vols
            ):
                return True
    return False


def _is_rest_sleep(m: dict[str, Any]) -> bool:
    """Return True if a sleeping Pokémon in `omniscient_state()` is in deterministic Rest sleep.

    `ppk_py`'s `omniscient_state()` exposes `statusState` with `{startTime, time, packed}`
    (no explicit source field). Rest always sets `startTime == 3` (2 sleeping turns + wake),
    and leaves `lastMove == "rest"` on the turn Rest was used. If the Pokémon subsequently
    uses Sleep Talk or Snore (overwriting `lastMove`), or switches out (`lastMove is None`),
    its `rest` move slot still records `used=True` / `pp < maxpp`.
    """
    ss = m.get("statusState")
    if not isinstance(ss, dict):
        return False
    if m.get("lastMove") == "rest" or m.get("lastMoveUsed") == "rest":
        return True
    if int(ss.get("startTime", 0)) != 3:
        return False
    if m.get("lastMove") in ("sleeptalk", "snore", None):
        for slot in m.get("moves") or ():
            if isinstance(slot, dict) and slot.get("id") == "rest":
                if slot.get("used") or (
                    slot.get("maxpp") is not None
                    and slot.get("pp") is not None
                    and int(slot["pp"]) < int(slot["maxpp"])
                ):
                    return True
    return False


def _state_has_hidden_counters(st: dict[str, Any]) -> bool:
    """Check whether any alive Pokémon in `omniscient_state()` carries a hidden sleep or confusion counter."""
    for s_obj in st.get("sides", ()):
        for m in s_obj.get("mons", ()):
            if m.get("fainted"):
                continue
            if m.get("status") == "slp" and isinstance(m.get("statusState"), dict) and not _is_rest_sleep(m):
                return True
            for v in m.get("volatiles") or ():
                if isinstance(v, dict) and v.get("id") == "confusion" and isinstance(v.get("state"), dict):
                    return True
    return False


def _resample_hidden_counters(st_mod: dict[str, Any], rng: random.Random) -> None:
    """Re-randomize hidden sleep (`slp`, excluding deterministic Rest) and `confusion` timers on
    BOTH sides of `st_mod` without mutating any shared nested dicts/lists from the parent state.

    Pops the Rust `packed` blob on modified entries so `Env.from_state` honors the resampled
    `startTime` / `time` fields instead of restoring the packed true timer.
    """
    new_sides = []
    for s_obj in st_mod["sides"]:
        new_mons = []
        side_changed = False
        for m in s_obj["mons"]:
            m_new = m
            if not m.get("fainted"):
                # 1. Regular sleep: Gen 9 / Champions starts in {2, 3, 4}; elapsed = startTime - time is public.
                if (
                    m.get("status") == "slp"
                    and isinstance(m.get("statusState"), dict)
                    and not _is_rest_sleep(m)
                ):
                    ss = dict(m["statusState"])
                    orig_start = int(ss.get("startTime", 3))
                    orig_time = int(ss.get("time", orig_start))
                    elapsed = max(0, orig_start - orig_time)
                    valid_starts = [s for s in (2, 3, 4) if s > elapsed] or [elapsed + 1]
                    new_start = int(rng.choice(valid_starts))
                    new_time = max(1, new_start - elapsed)
                    ss.pop("packed", None)
                    ss["startTime"] = new_start
                    ss["time"] = new_time
                    m_new = dict(m_new)
                    m_new["statusState"] = ss
                    side_changed = True
                # 2. Confusion: Gen 7+ / Champions lasts 1-4 attacking turns (time in {1, 2, 3, 4}).
                vols = m_new.get("volatiles")
                if vols:
                    new_vols = None
                    for vi, v in enumerate(vols):
                        if isinstance(v, dict) and v.get("id") == "confusion" and isinstance(v.get("state"), dict):
                            if new_vols is None:
                                new_vols = list(vols)
                            v_copy = dict(v)
                            v_st = dict(v["state"])
                            v_st.pop("packed", None)
                            v_st["time"] = int(rng.choice((1, 2, 3, 4)))
                            v_copy["state"] = v_st
                            new_vols[vi] = v_copy
                    if new_vols is not None:
                        m_new = dict(m_new)
                        m_new["volatiles"] = new_vols
                        side_changed = True
            new_mons.append(m_new)
        if side_changed:
            s_copy = dict(s_obj)
            s_copy["mons"] = new_mons
            new_sides.append(s_copy)
        else:
            new_sides.append(s_obj)
    st_mod["sides"] = new_sides


@dataclass
class _VecPool:
    """Reusable `ppk_py.VecEnv` + pre-bound zero-copy numpy/structured buffers."""
    venv: ppk_py.VecEnv
    cap: int
    obs: np.ndarray
    rows: np.ndarray
    offsets: np.ndarray
    ended: np.ndarray
    winners: np.ndarray
    turns: np.ndarray
    sbuf: StructuredBuffers | None
    cts_vec: VecCTSTracker | None = None


@dataclass
class _ValueInputs:
    """One rollout's leaf-value model inputs, copied out of the pool's reusable buffers."""
    obs: StructuredObs | np.ndarray  # one row per slot from `side`, then the other side's where `both_move`
    pair_obs: StructuredObs | None  # opposite perspective of each `obs` row (world-stats critics only)
    both_move: np.ndarray


class _DeferredValues:
    """Collects leaf evaluations from many small rollouts and runs them in shared GPU forwards."""

    def __init__(self, searcher: MatrixSearcher, max_rows: int):
        self._searcher = searcher
        self._max_rows = max_rows
        self._pending: list[tuple[_ValueInputs, np.ndarray, np.ndarray, float]] = []
        self._rows = 0

    def add(self, inputs: _ValueInputs, leaf_val: np.ndarray, slots: np.ndarray, sign: float) -> None:
        if self._rows + len(inputs.obs) > self._max_rows:
            self.flush()
        self._pending.append((inputs, leaf_val, slots, sign))
        self._rows += len(inputs.obs)

    def flush(self) -> None:
        if self._pending:
            values = self._searcher._values([p[0] for p in self._pending])
            for (_, leaf_val, slots, sign), v in zip(self._pending, values):
                leaf_val[slots] = sign * v
        self._pending = []
        self._rows = 0


def _concat_obs(parts: list[StructuredObs] | list[np.ndarray]) -> StructuredObs | np.ndarray:
    if len(parts) == 1:
        return parts[0]
    if isinstance(parts[0], StructuredObs):
        return StructuredObs(*(np.concatenate(f) for f in zip(*(p.as_tuple() for p in parts))))
    return np.concatenate(parts)


class MatrixSearcher:
    """Reusable simultaneous-move Bayesian Nash searcher backed by persistent `ppk_py.VecEnv`s."""

    def __init__(
        self,
        agent: torch.nn.Module,
        device: str | torch.device,
        cfg: SearchConfig | None = None,
        rng: random.Random | None = None,
        value_agent: torch.nn.Module | None = None,
        value_world_stats: bool | None = None,
        belief_model: torch.nn.Module | None = None,
        bring_model: torch.nn.Module | None = None,
    ):
        self.agent = agent.eval()
        self.value_agent = value_agent.eval() if value_agent is not None else self.agent
        self.belief_model = belief_model.eval() if belief_model is not None else None
        self.bring_model = bring_model.eval() if bring_model is not None else None
        self._last_world_weights: np.ndarray | None = None
        self._last_root_vol: float | None = None
        self.device = torch.device(device)
        self.cfg = cfg or SearchConfig()
        self.rng = rng or random.Random(1)
        self.needs_structured = bool(getattr(agent, "needs_structured", False))
        self.value_needs_structured = bool(getattr(self.value_agent, "needs_structured", False))
        self.value_world_stats = (
            bool(getattr(self.value_agent, "world_stats", False))
            if value_world_stats is None
            else bool(value_world_stats)
        )
        self.amp = bool(self.cfg.amp and self.device.type == "cuda" and torch.cuda.is_bf16_supported())
        self.loops = self.cfg.loops

        self._pool: _VecPool | None = None
        self._pool2: _VecPool | None = None
        # Concurrent-battle-safe caches of per-battle honest spread & CTS reveal trackers
        self._belief_trackers: dict[tuple[Any, ...], SpreadBeliefTracker] = {}
        self._cts_trackers: dict[tuple[Any, ...], SingleEnvCTSTracker] = {}

    def _get_cts_tracker(self, env: ppk_py.Env, side: int) -> SingleEnvCTSTracker:
        """Return (creating lazily) the per-battle `SingleEnvCTSTracker` for `(env, side)`."""
        sig = (str(env.seed), int(side))
        tracker = self._cts_trackers.get(sig)
        if tracker is None:
            if len(self._cts_trackers) >= 128:
                self._cts_trackers.pop(next(iter(self._cts_trackers)))
            tracker = SingleEnvCTSTracker()
            self._cts_trackers[sig] = tracker
        return tracker

    def ingest_showdown_line(self, env: ppk_py.Env, side: int, line: str) -> None:
        """Feed one public Showdown protocol line into both our CTS tracker and our self-public tracker."""
        foe_prefix = "p2" if int(side) == 0 else "p1"
        own_prefix = "p1" if int(side) == 0 else "p2"
        self._get_cts_tracker(env, side).ingest_showdown_line(line, foe_prefix)
        self._get_cts_tracker(env, 1 - int(side)).ingest_showdown_line(line, own_prefix)

    def clear_battle(self, env: ppk_py.Env) -> None:
        """Drop per-battle trackers when a battle finishes (prevents unbounded growth in long benches)."""
        seed = str(env.seed)
        for s in (0, 1):
            self._cts_trackers.pop((seed, s), None)
            self._belief_trackers.pop((seed, s), None)

    def _observe_belief(
        self, env: ppk_py.Env, side: int, *, cts_tracker: SingleEnvCTSTracker | None = None
    ) -> SpreadBeliefTracker:
        """Update and return the per-battle `SpreadBeliefTracker` for `(env, side)`."""
        sig = (str(env.seed), int(side))
        tracker = self._belief_trackers.get(sig)
        if tracker is None:
            if len(self._belief_trackers) >= 64:
                # Evict oldest entry (FIFO dict order in Python 3.7+)
                self._belief_trackers.pop(next(iter(self._belief_trackers)))
            tracker = SpreadBeliefTracker()
            self._belief_trackers[sig] = tracker
        tracker.observe(env, side, cts_tracker=cts_tracker)
        return tracker

    def _make_pool(self, env: ppk_py.Env, cap: int) -> _VecPool:
        venv = ppk_py.VecEnv.from_env(env, cap, threads=self.cfg.threads or None)
        obs = np.zeros((2 * cap, OBS_LEN), dtype=np.float32)
        rows = np.zeros((2 * cap * MAX_ROWS_PER_SIDE, COMPONENTS), dtype=np.int16)
        offsets = np.zeros(2 * cap + 1, dtype=np.int32)
        ended = np.zeros(cap, dtype=np.uint8)
        winners = np.zeros(cap, dtype=np.int8)
        turns = np.zeros(cap, dtype=np.int32)
        venv.bind(obs=obs, rows=rows, offsets=offsets, ended=ended, winners=winners, turns=turns)
        sbuf = StructuredBuffers(cap) if (self.needs_structured or self.value_needs_structured) else None
        cts_vec = VecCTSTracker(cap) if (self.cfg.cts and sbuf is not None) else None
        return _VecPool(venv, cap, obs, rows, offsets, ended, winners, turns, sbuf, cts_vec)

    def _ensure_pool(self, env: ppk_py.Env, needed: int, *, ply2: bool = False) -> _VecPool:
        """Lazily create (or grow) the persistent Rust `VecEnv` + pre-bound zero-copy buffers."""
        cur = self._pool2 if ply2 else self._pool
        if cur is not None and cur.cap >= needed:
            return cur
        cap = max(needed, cur.cap if cur is not None else 0)
        pool = self._make_pool(env, cap)
        if ply2:
            self._pool2 = pool
        else:
            self._pool = pool
        return pool

    @torch.no_grad()
    def _forward(
        self,
        obs_t: torch.Tensor | StructuredObs,
        *,
        aux: bool = False,
        model: torch.nn.Module | None = None,
    ):
        net = self.agent if model is None else model
        net_struct = bool(getattr(net, "needs_structured", False))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            if net_struct:
                out = net(obs_t, aux=aux, loops=self.loops)
            else:
                out = net(obs_t, aux=aux)
        if aux:
            logits, value, pair, aux_out = out
            return logits.float(), value.float(), pair.float(), {k: v.float() for k, v in aux_out.items()}
        logits, value, pair = out
        return logits.float(), value.float(), pair.float()

    @torch.no_grad()
    def _single_policy(
        self,
        env: ppk_py.Env,
        side: int,
        *,
        need_aux: bool = False,
        pre_obs_flat: np.ndarray | None = None,
        pre_struct: StructuredObs | None = None,
        want_cts_aux: bool = False,
    ) -> tuple[np.ndarray, float, torch.Tensor | None, dict[str, np.ndarray] | None]:
        """Policy probabilities `[L]` and value scalar for `(env, side)`, plus optional
        `aux['opp']` and neural CTS set-inference logits (`foe_item`, `foe_ability`, `foe_moves`)."""
        obs_flat = (
            np.frombuffer(env.observation_array(side), dtype=np.float32).copy()
            if pre_obs_flat is None
            else pre_obs_flat
        )
        comps = encode_env_actions(env, side, obs_flat)
        if self.needs_structured:
            s_obs = observe_env_structured(env, side, obs_flat) if pre_struct is None else pre_struct
            obs_t: torch.Tensor | StructuredObs = StructuredObs.stack([s_obs]).to(self.device)
        else:
            obs_t = torch.from_numpy(obs_flat[None]).to(self.device)

        aux_heads = getattr(self.agent, "aux", None) or {}
        want_opp = bool(need_aux and "opp" in aux_heads)
        want_cts = bool(want_cts_aux and any(k in aux_heads for k in ("foe_item", "foe_ability", "foe_moves")))
        want_vol = bool("volatility" in aux_heads)
        self._last_root_vol = None
        if want_opp or want_cts or want_vol:
            logits, value, pair, aux_out = self._forward(obs_t, aux=True)
            opp_logits = aux_out.get("opp") if want_opp else None
            if want_vol and "volatility" in aux_out:
                self._last_root_vol = float(torch.sigmoid(aux_out["volatility"].reshape(-1)[0]).item())
            cts_logits = (
                {
                    "item": aux_out["foe_item"][0].cpu().numpy() if "foe_item" in aux_out else None,
                    "ability": aux_out["foe_ability"][0].cpu().numpy() if "foe_ability" in aux_out else None,
                    "moves": aux_out["foe_moves"][0].cpu().numpy() if "foe_moves" in aux_out else None,
                }
                if want_cts
                else None
            )
        else:
            logits, value, pair = self._forward(obs_t, aux=False)
            opp_logits = None
            cts_logits = None

        comps_t = torch.from_numpy(comps[None]).to(self.device)
        n_t = torch.tensor([len(comps)], device=self.device)
        scores = choice_logits(logits, comps_t, n_t, pair, self.agent.pair_emb)
        probs = torch.softmax(scores, dim=1)[0].cpu().numpy()
        return probs, float(value[0].item()), opp_logits, cts_logits

    def _mask_pool_struct(
        self,
        pool: _VecPool,
        s_all: StructuredObs,
        rows: np.ndarray,
        side: int,
        me_cts: SingleEnvCTSTracker | None,
        opp_cts: SingleEnvCTSTracker | None,
    ) -> StructuredObs:
        """Apply strictly honest CTS masking to `s_all[rows]` using root reveal snapshots."""
        if not self.cfg.cts or me_cts is None:
            return s_all.slice_rows(rows)
        if pool.cts_vec is None:
            pool.cts_vec = VecCTSTracker(pool.cap)
        slot_ids = np.unique(rows // 2)
        pool.cts_vec.seed_from_single(me_cts, opp_cts, side, slot_ids)
        masked, _ = pool.cts_vec.update_and_mask(s_all, pool.obs, rows, pre_sliced=False)
        return masked

    def _value_inputs(
        self,
        pool: _VecPool,
        slot_indices: np.ndarray,
        side: int,
        *,
        me_cts: SingleEnvCTSTracker | None = None,
        opp_cts: SingleEnvCTSTracker | None = None,
    ) -> _ValueInputs:
        """Copy the value-head inputs for `slot_indices` (0..cap-1) out of the bound `pool` buffers."""
        me_rows = 2 * slot_indices + side
        opp_rows = 2 * slot_indices + (1 - side)
        if self.cfg.sym_value:
            both_move = (pool.obs[me_rows, REQUEST_STATE] == 3.0) & (pool.obs[opp_rows, REQUEST_STATE] == 3.0)
        else:
            both_move = np.zeros(len(slot_indices), dtype=bool)
        all_rows = np.concatenate([me_rows, opp_rows[both_move]])

        if not self.value_needs_structured:
            return _ValueInputs(pool.obs[all_rows].copy(), None, both_move)
        assert pool.sbuf is not None
        s_all = pool.sbuf.observe(pool.venv, pool.obs)
        pair_obs = None
        if self.value_world_stats:
            pair_obs = s_all.slice_rows(np.concatenate([opp_rows, me_rows[both_move]]))
        return _ValueInputs(
            self._mask_pool_struct(pool, s_all, all_rows, side, me_cts, opp_cts), pair_obs, both_move
        )

    @torch.no_grad()
    def _values(self, batches: list[_ValueInputs]) -> list[np.ndarray]:
        """Evaluate the value head for every batch in ONE forward; returns one value per slot of each."""
        obs = _concat_obs([b.obs for b in batches])
        if isinstance(obs, StructuredObs):
            obs_t: torch.Tensor | StructuredObs = obs.to(self.device)
            if batches[0].pair_obs is not None:
                obs_t = inject_world_stats(obs_t, _concat_obs([b.pair_obs for b in batches]).to(self.device))
        else:
            obs_t = torch.from_numpy(np.ascontiguousarray(obs)).to(self.device)
        vals = self._forward(obs_t, model=self.value_agent)[1].cpu().numpy()

        out: list[np.ndarray] = []
        start = 0
        for b in batches:
            n = len(b.both_move)
            v_me = vals[start : start + n].copy()
            v_opp = vals[start + n : start + len(b.obs)]
            if b.both_move.any():
                v_me[b.both_move] = 0.5 * (v_me[b.both_move] - v_opp)
            # Keep non-terminal value estimates strictly inside (-1, 1) so they never outrank
            # proven terminal wins (+1.0) or under-rank proven terminal losses (-1.0).
            out.append(np.clip(v_me, -0.98, 0.98))
            start += len(b.obs)
        return out

    @torch.no_grad()
    def _batch_values_from_pool(
        self,
        pool: _VecPool,
        slot_indices: np.ndarray,
        side: int,
        *,
        me_cts: SingleEnvCTSTracker | None = None,
        opp_cts: SingleEnvCTSTracker | None = None,
    ) -> np.ndarray:
        """Evaluate value head for `slot_indices` (0..cap-1) from current bound `pool` buffers."""
        if len(slot_indices) == 0:
            return np.zeros(0, dtype=np.float32)
        inputs = self._value_inputs(pool, slot_indices, side, me_cts=me_cts, opp_cts=opp_cts)
        return self._values([inputs])[0]

    @torch.no_grad()
    def _batch_greedy_actions_from_pool(
        self,
        pool: _VecPool,
        side_rows: np.ndarray,
        *,
        side: int = 0,
        me_cts: SingleEnvCTSTracker | None = None,
        opp_cts: SingleEnvCTSTracker | None = None,
    ) -> np.ndarray:
        """Pick greedy legal action index for each `side_row` (0..2*cap-1) in bound `pool` buffers."""
        if len(side_rows) == 0:
            return np.zeros(0, dtype=np.int32)
        if self.needs_structured:
            assert pool.sbuf is not None
            s_all = pool.sbuf.observe(pool.venv, pool.obs)
            obs_t: torch.Tensor | StructuredObs = self._mask_pool_struct(
                pool, s_all, side_rows, side, me_cts, opp_cts
            ).to(self.device)
        else:
            obs_t = torch.from_numpy(np.ascontiguousarray(pool.obs[side_rows])).to(self.device)
        logits, _, pair = self._forward(obs_t)
        is_preview = pool.obs[:, REQUEST_STATE] == TEAM_PREVIEW
        flat_comps = encode_vec_rows(pool.rows, pool.offsets, is_preview)
        comps, n = pad_flat_choices(flat_comps, pool.offsets, side_rows)
        scores = choice_logits(
            logits,
            torch.from_numpy(comps).to(self.device),
            torch.from_numpy(n).to(self.device),
            pair,
            self.agent.pair_emb,
        )
        return scores.argmax(dim=1).cpu().numpy().astype(np.int32)

    def _build_world_envs(
        self,
        env: ppk_py.Env,
        opp_side: int,
        n_worlds: int,
        *,
        side: int | None = None,
        tracker: SpreadBeliefTracker | None = None,
        cts_tracker: SingleEnvCTSTracker | None = None,
        cts_logits: dict[str, np.ndarray | None] | None = None,
        row_by_ti: dict[int, int] | None = None,
        root_struct: StructuredObs | None = None,
    ) -> list[ppk_py.Env]:
        """Build `n_worlds` honest determinized clones of `env` (OTS or Closed Team Sheets):

        1. Under CTS (`cfg.cts=True`), samples complete hypothetical opponent `(item, ability, moves)`
           sets strictly from public reveals + neural CTS belief logits (or meta priors) — NEVER
           reading hidden opponent items, abilities, moves, spreads, or unrevealed reserves.
        2. True Bring-6-Pick-4 unrevealed back-mon determinization: re-samples WHICH unrevealed
           opponent mons were brought into hidden bench slots via `Env.from_state`, sampling
           distinct combinations without replacement.
        3. Optional hidden EV spread / nature re-rolling via `Env.set_spreads` sampled from
           `SpreadBeliefTracker` (sanitized under CTS) or public Pokédex `baseStats` fallback.

        Runs in O(n_worlds) (~1-2 ms per world)."""
        cfg = self.cfg
        if side is None:
            side = 1 - opp_side
        req = env.request_state(opp_side)
        hb_set = set(env.hidden_bench(opp_side)) if (cfg.determinize and req != "teampreview") else set()
        need_spreads = bool(cfg.determinize_spreads)
        is_cts = bool(cfg.cts and cts_tracker is not None)
        need_counters = bool(cfg.determinize_counters and req != "teampreview" and _obs_has_hidden_counters(env, side))
        if not is_cts and not hb_set and not need_spreads and not need_counters:
            self._last_world_weights = np.array([1.0], dtype=np.float64)
            return [env.clone()]

        # Fast path (OTS only): all brought opponent mons are already revealed and no hidden
        # sleep/confusion counters exist -> skip `omniscient_state()`!
        if not is_cts and not hb_set and need_spreads and not need_counters:
            pub_foes = env.observation(side)["foe"]["pokemon"]
            n_mons = max(len(pub_foes), 6)
            if tracker is not None:
                world_spreads = tracker.sample_spreads_for_worlds(n_worlds, self.rng, n_mons=n_mons)
            else:
                foe_by_ti = {int(fm.get("teamIndex", i)): fm for i, fm in enumerate(pub_foes) if fm.get("known")}
                world_spreads = [
                    [_sample_plausible_spread(foe_by_ti.get(ti, {}), self.rng) for ti in range(n_mons)]
                    for _ in range(n_worlds)
                ]
            world_envs: list[ppk_py.Env] = []
            for w in range(n_worlds):
                w_env = env.clone()
                w_env.set_spreads(opp_side, world_spreads[w])
                world_envs.append(w_env)
            ww_fast = np.full(len(world_envs), 1.0 / max(len(world_envs), 1), dtype=np.float64)
            if len(world_envs) > 1 and cfg.map_world0_weight > 0.0 and tracker is not None:
                w0 = float(min(0.95, max(0.0, cfg.map_world0_weight)))
                ww_fast[0] = w0
                ww_fast[1:] = (1.0 - w0) / float(len(world_envs) - 1)
            self._last_world_weights = _normalize_world_weights(ww_fast, len(world_envs))
            return world_envs

        st = env.omniscient_state()
        if cfg.determinize_counters and not need_counters:
            need_counters = _state_has_hidden_counters(st)
        opp_st = st["sides"][opp_side]
        opp_mons = opp_st["mons"]
        brought = list(opp_st["pokemon"])
        active_set = {a for a in opp_st["active"] if a is not None}

        # Truly unrevealed opponent mons: never switched in, not active, not fainted,
        # no revealed item gone, full HP, and cleared by Rust `hidden_bench` (Illusion-safe).
        unrevealed = [
            i for i, m in enumerate(opp_mons)
            if i in hb_set
            and i not in active_set
            and not m.get("fainted", False)
            and int(m.get("previouslySwitchedIn") or 0) == 0
            and not m.get("revealedItemGone", False)
            and m.get("hp") == m.get("maxhp")
        ]
        unrevealed_set = set(unrevealed)
        hidden_brought_pos = [p for p, idx in enumerate(brought) if idx in unrevealed_set]
        k_hidden = len(hidden_brought_pos)
        need_bench = k_hidden >= 1 and len(unrevealed) > k_hidden

        if not is_cts and not need_bench and not need_spreads and not need_counters:
            self._last_world_weights = np.array([1.0], dtype=np.float64)
            return [env.clone()]

        sampled_combos: list[tuple[int, ...]] = []
        if need_bench:
            all_combos = list(itertools.combinations(unrevealed, k_hidden))
            self.rng.shuffle(all_combos)
            if not is_cts and not need_spreads and not need_counters and len(all_combos) < n_worlds:
                n_worlds = len(all_combos)
            for w in range(n_worlds):
                sampled_combos.append(all_combos[w % len(all_combos)])

        own_sets = [_mon_public_ots_set(m) for m in st["sides"][side]["mons"]]
        opp_ots_sets = None if is_cts else [_mon_public_ots_set(m) for m in opp_mons]

        public_opp_mons: list[dict[str, Any]] | None = None
        if is_cts:
            # Extract STRICTLY public CTS fields (never reading hidden item, ability, moves, or spread!)
            public_opp_mons = [
                {
                    "species": m["baseSpecies"],
                    "level": int(m.get("level") or 50),
                    "gender": m.get("gender") or "",
                    "teamIndex": i,
                    "itemGone": bool(m.get("revealedItemGone", False)),
                    "seenOnField": bool(i in active_set or int(m.get("previouslySwitchedIn") or 0) > 0),
                }
                for i, m in enumerate(opp_mons)
            ]

        world_spreads: list[list[dict[str, Any]]] | None = None
        if need_spreads or is_cts:
            if tracker is not None:
                world_spreads = tracker.sample_spreads_for_worlds(n_worlds, self.rng, n_mons=len(opp_mons))
            else:
                pub_foes = env.observation(side)["foe"]["pokemon"]
                foe_by_ti = {int(fm.get("teamIndex", i)): fm for i, fm in enumerate(pub_foes)}
                world_spreads = [
                    [_sample_plausible_spread(foe_by_ti.get(ti, {}), self.rng) for ti in range(len(opp_mons))]
                    for _ in range(n_worlds)
                ]

        batched_cts_worlds: list[list[dict[str, Any]]] | None = None
        if is_cts and self.belief_model is not None and root_struct is not None:
            assert cts_tracker is not None and public_opp_mons is not None
            batched_cts_worlds = self.belief_model.sample_worlds(
                root_struct,
                public_opp_mons,
                cts_tracker,
                row_by_ti,
                n_worlds=n_worlds,
                temp=cfg.cts_belief_temp,
                cts_prior=cfg.cts_prior,
                rng=self.rng,
                amp=self.amp,
                map_world0=True,
            )

        world_envs = []
        for w in range(n_worlds):
            if is_cts or need_bench or need_counters:
                opp_mons_mod = [dict(m) for m in opp_mons]
                new_brought = list(brought)
                if need_bench:
                    for pos, mon_idx in zip(hidden_brought_pos, sampled_combos[w]):
                        new_brought[pos] = mon_idx
                    brought_set = set(new_brought)
                    for pos, mon_idx in enumerate(new_brought):
                        opp_mons_mod[mon_idx]["position"] = pos
                    next_pos = len(new_brought)
                    for mon_idx in range(len(opp_mons_mod)):
                        if mon_idx not in brought_set:
                            opp_mons_mod[mon_idx]["position"] = next_pos
                            next_pos += 1

                if is_cts:
                    assert cts_tracker is not None and public_opp_mons is not None
                    if batched_cts_worlds is not None:
                        opp_w_sets = batched_cts_worlds[w]
                    else:
                        opp_w_sets = sample_cts_world_sets(
                            public_opp_mons,
                            cts_tracker,
                            self.rng,
                            item_logits=cts_logits.get("item") if cts_logits else None,
                            ability_logits=cts_logits.get("ability") if cts_logits else None,
                            move_logits=cts_logits.get("moves") if cts_logits else None,
                            row_by_ti=row_by_ti,
                            temp=cfg.cts_belief_temp,
                            cts_prior=cfg.cts_prior,
                        )
                    # Replace every hidden opponent set field in `st_mod` so ZERO hidden info survives!
                    for i, m_mod in enumerate(opp_mons_mod):
                        cset = opp_w_sets[i]
                        # Scrub hidden true stats/spread/exact HP -> keep strictly public hpPct!
                        for k_rm in ("spread", "stats", "baseStats", "maxhp", "baseMaxhp", "hp"):
                            m_mod.pop(k_rm, None)
                        if m_mod.get("fainted"):
                            m_mod["hp"] = 0
                        is_mega = _is_mega_forme(m_mod)
                        # Always scrub hidden item (even on Transformed / non-Mega forme changes like
                        # Mimikyu-Busted, Aegislash-Blade, Palafin-Hero, Imposter Ditto); keep only
                        # public Mega/Primal stones on already-Mega-Evolved Pokémon.
                        if not is_mega:
                            m_mod["item"] = "" if m_mod.get("revealedItemGone") else cset["item"]
                            if not m_mod.get("revealedItemGone"):
                                m_mod.pop("itemState", None)
                                m_mod.pop("lastItem", None)
                            m_mod.pop("canMegaEvo", None)
                        if not m_mod.get("transformed", False):
                            m_mod.pop("moves", None)
                            m_mod.pop("baseMoves", None)
                            is_forme = m_mod.get("species") != m_mod.get("baseSpecies")
                            if is_mega or is_forme:
                                # Already Mega Evolved / forme-changed: keep public forme & forme ability
                                m_mod["baseAbility"] = m_mod.get("ability", "")
                            else:
                                m_mod["ability"] = cset["ability"]
                                m_mod["baseAbility"] = cset["ability"]
                                m_mod.pop("abilityState", None)
                else:
                    assert opp_ots_sets is not None
                    opp_w_sets = opp_ots_sets

                t0_sets = own_sets if side == 0 else opp_w_sets
                t1_sets = opp_w_sets if side == 0 else own_sets

                opp_st_mod = dict(opp_st)
                opp_st_mod["pokemon"] = new_brought
                opp_st_mod["mons"] = opp_mons_mod
                sides_mod = list(st["sides"])
                sides_mod[opp_side] = opp_st_mod
                st_mod = dict(st)
                st_mod["sides"] = sides_mod
                if need_counters:
                    _resample_hidden_counters(st_mod, self.rng)
                if is_cts or need_counters:
                    st_mod.pop("prng", None)
                    st_mod.pop("seed", None)
                w_env = ppk_py.Env.from_state(random_seed(self.rng), t0_sets, t1_sets, st_mod)
            else:
                w_env = env.clone()
            if world_spreads is not None:
                w_env.set_spreads(opp_side, world_spreads[w])
            world_envs.append(w_env)

        # Compute world posterior weights (applies explicit MAP World-0 weight whenever World 0 is MAP)
        ww = np.full(len(world_envs), 1.0 / max(len(world_envs), 1), dtype=np.float64)
        if (
            len(world_envs) > 1
            and cfg.map_world0_weight > 0.0
            and (batched_cts_worlds is not None or tracker is not None)
        ):
            w0 = float(min(0.95, max(0.0, cfg.map_world0_weight)))
            ww[0] = w0
            ww[1:] = (1.0 - w0) / float(len(world_envs) - 1)
        self._last_world_weights = _normalize_world_weights(ww, len(world_envs))
        return world_envs

    @torch.no_grad()
    def _propose_opp_for_worlds(
        self,
        world_envs: list[ppk_py.Env],
        opp_side: int,
        aux_opp_logits: torch.Tensor | None,
        k_opp: int,
        *,
        opp_cts: SingleEnvCTSTracker | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Propose top `k_opp` opponent legal action indices `[W, eff_k]` and normalized prior
        probabilities `[W, eff_k]` across all `W` determinized worlds in ONE batched GPU forward."""
        w_cnt = len(world_envs)
        flat_list = []
        struct_list = []
        comps_list = []
        for w_env in world_envs:
            o_flat = np.frombuffer(w_env.observation_array(opp_side), dtype=np.float32).copy()
            flat_list.append(o_flat)
            comps_list.append(encode_env_actions(w_env, opp_side, o_flat))
            if self.needs_structured:
                if self.cfg.cts and opp_cts is not None:
                    struct_list.append(opp_cts.snapshot().observe(w_env, opp_side, o_flat))
                else:
                    struct_list.append(observe_env_structured(w_env, opp_side, o_flat))

        comps_np, n_np = pad_choices(comps_list)
        comps_t = torch.from_numpy(comps_np).to(self.device)
        n_t = torch.from_numpy(n_np).to(self.device)

        src = self.cfg.opp_source
        scores_pol = None
        scores_aux = None
        if src in ("policy", "blend") or aux_opp_logits is None:
            if self.needs_structured:
                obs_t: torch.Tensor | StructuredObs = StructuredObs.stack(struct_list).to(self.device)
            else:
                obs_t = torch.from_numpy(np.stack(flat_list)).to(self.device)
            logits, _, pair = self._forward(obs_t)
            scores_pol = choice_logits(logits, comps_t, n_t, pair, self.agent.pair_emb)

        if src in ("aux", "blend") and aux_opp_logits is not None:
            aux_pad = torch.nn.functional.pad(aux_opp_logits, (0, 1)).expand(w_cnt, -1)
            scores_aux = choice_logits(aux_pad, comps_t, n_t)

        if src == "blend" and scores_pol is not None and scores_aux is not None:
            aw = float(min(1.0, max(0.0, self.cfg.opp_aux_weight)))
            logp = (1.0 - aw) * torch.log_softmax(scores_pol, dim=1) + aw * torch.log_softmax(scores_aux, dim=1)
            probs_t = torch.softmax(logp, dim=1)
        elif src == "aux" and scores_aux is not None:
            probs_t = torch.softmax(scores_aux, dim=1)
        else:
            assert scores_pol is not None
            probs_t = torch.softmax(scores_pol, dim=1)

        probs_np = probs_t.cpu().numpy()  # [W, max_L]
        min_l = int(n_np.min())
        eff_k = max(1, min(k_opp, min_l))
        opp_idx = np.zeros((w_cnt, eff_k), dtype=np.int32)
        opp_pr = np.zeros((w_cnt, eff_k), dtype=np.float64)
        use_div = bool(self.cfg.diverse_candidates and world_envs[0].request_state(opp_side) != "teampreview")
        for w in range(w_cnt):
            lw = int(n_np[w])
            p_w = probs_np[w, :lw]
            if use_div and lw > eff_k:
                w_choices = world_envs[w].legal_choices(opp_side)
                top = _select_diverse_candidates(w_choices, p_w, eff_k, is_opp=True, diverse=True)
            else:
                top = np.argsort(-p_w)[:eff_k].astype(np.int32)
            opp_idx[w] = top
            pr = p_w[top].astype(np.float64)
            s = float(pr.sum())
            opp_pr[w] = pr / s if s > 1e-12 else np.full(eff_k, 1.0 / eff_k)
        return opp_idx, opp_pr

    def _screen_my_candidates(
        self,
        world_env0: ppk_py.Env,
        side: int,
        scr_my_cands: np.ndarray,
        my_probs_all: np.ndarray,
        opp_cands0: np.ndarray,
        opp_waiting: bool,
        k_me: int,
        *,
        me_cts: SingleEnvCTSTracker | None = None,
        opp_cts: SingleEnvCTSTracker | None = None,
    ) -> tuple[np.ndarray, int]:
        """Stage-1 coarse-to-fine own-candidate screening on World 0 (MAP belief):
        evaluates `K_my_screen × min(8, K_opp) × my_screen_seeds` cheaply and promotes the
        `k_me` strongest own candidates (Nash-active + best-response + highest EV + top prior)
        so sub-1% redirection/pivot/support plays survive into Stage-2 full-seed Nash."""
        eff_scr = len(scr_my_cands)
        eff_k = max(1, min(k_me, eff_scr))
        if eff_scr <= eff_k:
            return scr_my_cands, 0

        opp_sub = opp_cands0[:1] if opp_waiting else opp_cands0[: min(8, len(opp_cands0))]
        scr_seeds = max(1, int(self.cfg.my_screen_seeds))
        scr_leaves = eff_scr * len(opp_sub) * scr_seeds
        pool_scr = self._ensure_pool(world_env0, scr_leaves, ply2=False)
        M_scr, _, _, _ = self._rollout_world(
            pool_scr, world_env0, side, scr_my_cands, opp_sub, opp_waiting, scr_seeds,
            capture_cells=False, me_cts=me_cts, opp_cts=opp_cts,
        )
        scr_prior = my_probs_all[scr_my_cands].astype(np.float64)
        scr_prior /= max(float(scr_prior.sum()), 1e-12)
        pikl_scr: np.ndarray | float = (
            self.cfg.prior_bonus * np.log(np.maximum(scr_prior, max(self.cfg.prior_floor, 1e-6)))[None, :, None]
            if self.cfg.prior_bonus > 0.0
            else 0.0
        )
        p_s1, q_s1, _, _ = solve_bayesian_nash_rm_plus(
            M_scr[None, :, :] + pikl_scr,
            iters=150,
            opp_priors=None,
            opp_prior_weight=0.0,
        )
        ev_s1 = M_scr @ q_s1[0]
        if isinstance(pikl_scr, np.ndarray):
            ev_s1 = ev_s1 + pikl_scr[0, :, 0]

        chosen_local: list[int] = []
        seen: set[int] = set()

        def _add(i: int) -> None:
            if i not in seen and len(chosen_local) < eff_k:
                seen.add(i)
                chosen_local.append(i)

        # 1. All Nash-active own rows in Stage-1 equilibrium
        for i in np.argsort(-p_s1):
            if p_s1[int(i)] >= 0.015:
                _add(int(i))
        # 2. Best own response against each of the top opponent replies
        for j in range(min(6, M_scr.shape[1])):
            _add(int(np.argmax(M_scr[:, j])))
        # 3. Top rows by equilibrium EV (captures high-value tail lines like Follow Me / Flip Turn)
        for i in np.argsort(-ev_s1):
            _add(int(i))
        # 4. Backfill any remaining slots by raw policy prior
        for i in range(eff_scr):
            _add(i)

        promoted = scr_my_cands[np.asarray(chosen_local, dtype=np.int32)]
        promoted = promoted[np.argsort(-my_probs_all[promoted])].astype(np.int32)
        return promoted, scr_leaves

    def _screen_opp_candidates(
        self,
        world_envs: list[ppk_py.Env],
        side: int,
        my_cands: np.ndarray,
        my_prior: np.ndarray,
        scr_cands: np.ndarray,
        scr_priors: np.ndarray,
        k_opp: int,
        pikl_term: np.ndarray | float,
        *,
        me_cts: SingleEnvCTSTracker | None = None,
        opp_cts: SingleEnvCTSTracker | None = None,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Stage-1 Double-Oracle opponent screening on World 0 (MAP belief):
        evaluates `K_me × K_screen × scr_seeds` cheaply and promotes the `k_opp` deadliest
        opponent replies (Nash-active threats + per-row worst-case best responses + top prior)
        to Stage-2 multi-world CRN evaluation. Returns `(opp_cands, opp_priors, scr_leaves)`."""
        n_worlds, eff_scr = scr_cands.shape
        eff_k = max(1, min(k_opp, eff_scr))
        if eff_scr <= eff_k:
            return scr_cands, scr_priors, 0

        opp_side = 1 - side
        k_me = len(my_cands)
        scr_seeds = max(1, int(self.cfg.opp_screen_seeds))
        scr_leaves = k_me * eff_scr * scr_seeds
        pool_scr = self._ensure_pool(world_envs[0], scr_leaves, ply2=False)
        M_scr, _, _, _ = self._rollout_world(
            pool_scr, world_envs[0], side, my_cands, scr_cands[0], False, scr_seeds,
            capture_cells=False, me_cts=me_cts, opp_cts=opp_cts,
        )
        p_s1, q_s1, _, _ = solve_bayesian_nash_rm_plus(
            M_scr[None, :, :] + pikl_term,
            iters=150,
            opp_priors=scr_priors[:1] if self.cfg.opp_prior_weight > 0 else None,
            opp_prior_weight=self.cfg.opp_prior_weight,
        )

        chosen_local: list[int] = []
        seen: set[int] = set()

        def _add(j: int) -> None:
            if j not in seen and len(chosen_local) < eff_k:
                seen.add(j)
                chosen_local.append(j)

        # 1. All Nash-active opponent replies in Stage-1 equilibrium
        for j in np.argsort(-q_s1[0]):
            if q_s1[0, int(j)] >= 0.015:
                _add(int(j))
        # 2. Worst-case best-response punish against every candidate row (and #2 punish vs top 4)
        row_ord = np.argsort(-(p_s1 + 0.5 * my_prior))
        for r in row_ord:
            punish = np.argsort(M_scr[int(r)])
            _add(int(punish[0]))
        for r in row_ord[:4]:
            punish = np.argsort(M_scr[int(r)])
            if len(punish) > 1:
                _add(int(punish[1]))
        # 3. Fill remaining slots with highest opponent prior (`scr_cands[0]` is sorted descending)
        for j in range(eff_scr):
            _add(j)

        chosen_arr = np.asarray(chosen_local, dtype=np.int32)
        w0_choices = world_envs[0].legal_choices(opp_side)
        promoted_strs = [w0_choices[int(scr_cands[0, j])] for j in chosen_arr]

        opp_cands = np.zeros((n_worlds, eff_k), dtype=np.int32)
        opp_priors = np.zeros((n_worlds, eff_k), dtype=np.float64)
        opp_cands[0] = scr_cands[0, chosen_arr]
        pr0 = scr_priors[0, chosen_arr]
        s0 = float(pr0.sum())
        opp_priors[0] = pr0 / s0 if s0 > 1e-12 else np.full(eff_k, 1.0 / eff_k)

        for w in range(1, n_worlds):
            w_choices = world_envs[w].legal_choices(opp_side)
            str_to_idx = {c: idx for idx, c in enumerate(w_choices)}
            scr_idx_to_pr = {int(c): float(p) for c, p in zip(scr_cands[w], scr_priors[w])}
            mapped: list[int] = []
            mapped_set: set[int] = set()
            for s in promoted_strs:
                idx = str_to_idx.get(s)
                if idx is not None and idx not in mapped_set:
                    mapped.append(idx)
                    mapped_set.add(idx)
            for c in scr_cands[w]:
                if len(mapped) >= eff_k:
                    break
                ci = int(c)
                if ci not in mapped_set:
                    mapped.append(ci)
                    mapped_set.add(ci)
            opp_cands[w] = np.asarray(mapped[:eff_k], dtype=np.int32)
            pr_w = np.asarray([scr_idx_to_pr.get(int(c), 1e-4) for c in opp_cands[w]], dtype=np.float64)
            sw = float(pr_w.sum())
            opp_priors[w] = pr_w / sw if sw > 1e-12 else np.full(eff_k, 1.0 / eff_k)

        return opp_cands, opp_priors, scr_leaves

    def _rollout_world(
        self,
        pool: _VecPool,
        w_env: ppk_py.Env,
        side: int,
        my_cands: np.ndarray,
        opp_cands_w: np.ndarray,
        opp_waiting: bool,
        seeds_per_world: int,
        *,
        capture_cells: bool = False,
        me_cts: SingleEnvCTSTracker | None = None,
        opp_cts: SingleEnvCTSTracker | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, list[list[list[ppk_py.Env]]] | None]:
        """Roll `w_env` out one turn (`_rollout_leaves`) and return `(M_w [k_me, k_opp],
        term_sum, term_cnt, children)`; `children[i][j]` holds up to `depth2_children`
        non-terminal next envs (0 = all)."""
        max_children = (self.cfg.depth2_children or seeds_per_world) if capture_cells else 0
        leaf_val, is_terminal, children = self._rollout_leaves(
            pool, w_env, side, my_cands, opp_cands_w, opp_waiting, seeds_per_world,
            max_children=max_children, me_cts=me_cts, opp_cts=opp_cts,
        )
        M_w = leaf_val.mean(axis=-1).astype(np.float64)
        if not capture_cells:
            return M_w, None, None, None
        term_sum = np.where(is_terminal, leaf_val, 0.0).sum(axis=-1).astype(np.float64)
        return M_w, term_sum, is_terminal.sum(axis=-1).astype(np.int32), children

    def _rollout_leaves(
        self,
        pool: _VecPool,
        w_env: ppk_py.Env,
        side: int,
        my_cands: np.ndarray,
        opp_cands_w: np.ndarray,
        opp_waiting: bool,
        seeds_per_world: int,
        *,
        max_children: int = 0,
        deferred: _DeferredValues | None = None,
        me_cts: SingleEnvCTSTracker | None = None,
        opp_cts: SingleEnvCTSTracker | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[list[list[ppk_py.Env]]]]:
        """Fork `w_env` into `k_me * k_opp * seeds_per_world` reseeded branches, step 1 turn,
        and optionally resolve mid-turn KO `forceSwitch`es. Returns `(leaf_val, is_terminal)`
        shaped `[k_me, k_opp, seeds_per_world]` and up to `max_children` non-terminal next envs."""
        opp_side = 1 - side
        k_me = len(my_cands)
        k_opp = len(opp_cands_w)
        n_used = k_me * k_opp * seeds_per_world
        venv = pool.venv

        if self.cfg.crn:
            base_seeds = [f"fast,{self.rng.getrandbits(64):016x}" for _ in range(seeds_per_world)]
            n_cells = k_me * k_opp
            slot_seeds = base_seeds * n_cells
            if pool.cap > n_used:
                slot_seeds.extend([base_seeds[0]] * (pool.cap - n_used))
            venv.fork_from(w_env, seeds=slot_seeds)
        else:
            venv.fork_from(w_env, seeds=random_seed(self.rng), fast_rng=True)
        venv.legal_actions_into(pool.rows, pool.offsets)

        actions = np.zeros(2 * pool.cap, dtype=np.int32)
        act_view = actions[: 2 * n_used].reshape(k_me, k_opp, seeds_per_world, 2)
        act_view[..., side] = my_cands[:, None, None]
        if opp_waiting:
            act_view[..., opp_side] = -1
        else:
            act_view[..., opp_side] = opp_cands_w[None, :, None]

        if n_used < pool.cap:
            counts = np.diff(pool.offsets)
            tail_rows = np.arange(2 * n_used, 2 * pool.cap)
            actions[tail_rows] = np.where(counts[tail_rows] > 0, 0, -1)

        venv.step_bound(actions)
        if np.frombuffer(venv.failed(), dtype=np.uint8).any():
            venv.take_errors()

        used = np.arange(n_used, dtype=np.int64)
        leaf_val = np.zeros(n_used, dtype=np.float32)
        resolved = np.zeros(n_used, dtype=bool)
        is_terminal = np.zeros(n_used, dtype=bool)
        children: list[list[list[ppk_py.Env]]] = [[[] for _ in range(k_opp)] for _ in range(k_me)]

        def _capture_move_slots(mask: np.ndarray) -> None:
            if max_children <= 0 or not mask.any():
                return
            for slot in np.where(mask)[0]:
                ci, cj = divmod(int(slot) // seeds_per_world, k_opp)
                if len(children[ci][cj]) < max_children:
                    children[ci][cj].append(venv.env(int(slot)))

        def _score_leaves(slots: np.ndarray, view: int) -> None:
            if len(slots) == 0:
                return
            cts = (me_cts, opp_cts) if view == side else (opp_cts, me_cts)
            inputs = self._value_inputs(pool, slots, view, me_cts=cts[0], opp_cts=cts[1])
            sign = 1.0 if view == side else -1.0
            if deferred is None:
                leaf_val[slots] = sign * self._values([inputs])[0]
            else:
                deferred.add(inputs, leaf_val, slots, sign)

        def _score_terminals() -> None:
            done_now = (~resolved) & (pool.ended[:n_used] != 0)
            if not done_now.any():
                return
            w_arr = pool.winners[:n_used][done_now]
            leaf_val[done_now] = np.where(w_arr == side, 1.0, np.where(w_arr == opp_side, -1.0, 0.0))
            resolved[done_now] = True
            is_terminal[done_now] = True

        _score_terminals()

        req_s0 = pool.obs[0 : 2 * n_used : 2, REQUEST_STATE]
        req_s1 = pool.obs[1 : 2 * n_used : 2, REQUEST_STATE]
        at_move = (~resolved) & (req_s0 == 3.0) & (req_s1 == 3.0)
        if at_move.any():
            _capture_move_slots(at_move)
            _score_leaves(used[at_move], side)
            resolved[at_move] = True

        if self.cfg.resolve_switches:
            for _ in range(2):
                pending = ~resolved
                if not pending.any():
                    break
                counts = np.diff(pool.offsets)
                # Rust VecEnv.step_bound requires a legal index (not -1) for every non-ended slot
                # with a pending request; fill 0 by default and overwrite only pending forceSwitches.
                sub_act = np.where(counts > 0, 0, -1).astype(np.int32)
                p_slots = used[pending]
                p_rows = np.concatenate([2 * p_slots, 2 * p_slots + 1])
                # Skip GPU forward whenever a forceSwitch has only 1 legal choice (`sub_act` is already 0).
                active_p_rows = p_rows[counts[p_rows] > 1]
                if len(active_p_rows) > 0:
                    sub_act[active_p_rows] = self._batch_greedy_actions_from_pool(
                        pool, active_p_rows, side=side, me_cts=me_cts, opp_cts=opp_cts,
                    )
                ended_all = pool.ended != 0
                sub_act[0::2][ended_all] = -1
                sub_act[1::2][ended_all] = -1
                venv.step_bound(sub_act)
                if np.frombuffer(venv.failed(), dtype=np.uint8).any():
                    venv.take_errors()
                _score_terminals()
                req_s0 = pool.obs[0 : 2 * n_used : 2, REQUEST_STATE]
                req_s1 = pool.obs[1 : 2 * n_used : 2, REQUEST_STATE]
                newly_move = (~resolved) & (req_s0 == 3.0) & (req_s1 == 3.0)
                if newly_move.any():
                    _capture_move_slots(newly_move)
                    _score_leaves(used[newly_move], side)
                    resolved[newly_move] = True

        still = ~resolved
        if still.any():
            counts = np.diff(pool.offsets[: 2 * n_used + 1])
            s_idx = used[still]
            me_dec = counts[2 * s_idx + side] > 0
            _score_leaves(s_idx[me_dec], side)
            _score_leaves(s_idx[~me_dec], opp_side)

        shape = (k_me, k_opp, seeds_per_world)
        return leaf_val.reshape(shape), is_terminal.reshape(shape), children

    @torch.no_grad()
    def _eval_ply2_nodes(
        self,
        nodes: list[ppk_py.Env],
        side: int,
        *,
        me_cts: SingleEnvCTSTracker | None = None,
        opp_cts: SingleEnvCTSTracker | None = None,
    ) -> tuple[np.ndarray, int]:
        """Solve each ply-2 Move node via a compact `depth2_k × depth2_k` CRN matrix; returns
        `(values [len(nodes)], leaves)`. Policy proposals and leaf values share GPU forwards."""
        if not nodes:
            return np.zeros(0, dtype=np.float64), 0
        opp_side = 1 - side
        k2 = max(2, self.cfg.depth2_k)
        s2 = max(1, self.cfg.depth2_seeds)
        n_leaves = 0
        rollouts: list[np.ndarray] = []
        deferred = _DeferredValues(self, _PLY2_BATCH_ROWS)
        for start in range(0, len(nodes), _PLY2_BATCH_ROWS // 2):
            chunk = nodes[start : start + _PLY2_BATCH_ROWS // 2]
            trackers = [
                tuple(t.snapshot() if (self.cfg.cts and t is not None) else None for t in (me_cts, opp_cts))
                for _ in chunk
            ]
            probs, n_choices = self._ply2_policies(chunk, side, trackers)
            for c, node in enumerate(chunk):
                n_me = int(n_choices[2 * c])
                n_opp = int(n_choices[2 * c + 1])
                if n_me <= 0 or n_opp <= 0:
                    rollouts.append(np.zeros((1, 1, 1), dtype=np.float32))
                    continue
                c_me = _select_diverse_candidates(
                    node.legal_choices(side), probs[2 * c, :n_me], min(k2, n_me),
                    is_opp=False, diverse=self.cfg.diverse_candidates,
                )
                c_opp = _select_diverse_candidates(
                    node.legal_choices(opp_side), probs[2 * c + 1, :n_opp], min(k2, n_opp),
                    is_opp=True, diverse=self.cfg.diverse_candidates,
                )
                need = len(c_me) * len(c_opp) * s2
                n_leaves += need
                leaf_val, _, _ = self._rollout_leaves(
                    self._ensure_pool(node, need, ply2=True), node, side, c_me, c_opp, False, s2,
                    deferred=deferred, me_cts=trackers[c][0], opp_cts=trackers[c][1],
                )
                rollouts.append(leaf_val)
        deferred.flush()
        values = _matrix_game_values([lv.mean(axis=-1) for lv in rollouts], iters=150)
        return np.clip(values, -1.0, 1.0), n_leaves

    @torch.no_grad()
    def _ply2_policies(
        self,
        nodes: list[ppk_py.Env],
        side: int,
        trackers: list[tuple[SingleEnvCTSTracker | None, SingleEnvCTSTracker | None]],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Both sides' policy at every ply-2 node in ONE forward: `(probs [2N, maxL], n_choices [2N])`."""
        obs: list[Any] = []
        comps: list[np.ndarray] = []
        for node, pair in zip(nodes, trackers):
            for s, tracker in zip((side, 1 - side), pair):
                flat = np.frombuffer(node.observation_array(s), dtype=np.float32).copy()
                comps.append(encode_env_actions(node, s, flat))
                if not self.needs_structured:
                    obs.append(flat)
                elif tracker is not None:
                    obs.append(tracker.observe(node, s, flat))
                else:
                    obs.append(observe_env_structured(node, s, flat))
        comps_np, n_np = pad_choices(comps)
        obs_t: torch.Tensor | StructuredObs = (
            StructuredObs.stack(obs).to(self.device)
            if self.needs_structured
            else torch.from_numpy(np.stack(obs)).to(self.device)
        )
        logits, _, pair_t = self._forward(obs_t)
        scores = choice_logits(
            logits,
            torch.from_numpy(comps_np).to(self.device),
            torch.from_numpy(n_np).to(self.device),
            pair_t,
            self.agent.pair_emb,
        )
        return torch.softmax(scores, dim=1).cpu().numpy(), n_np

    @torch.no_grad()
    def _eval_ply2_node(
        self,
        child_env: ppk_py.Env,
        side: int,
        *,
        me_cts: SingleEnvCTSTracker | None = None,
        opp_cts: SingleEnvCTSTracker | None = None,
    ) -> tuple[float, int]:
        """Single-node wrapper around `_eval_ply2_nodes`."""
        vals, n_leaves = self._eval_ply2_nodes([child_env], side, me_cts=me_cts, opp_cts=opp_cts)
        return float(vals[0]) if len(vals) else 0.0, n_leaves

    def decide(
        self, env: ppk_py.Env, side: int, choices: list[str] | None = None
    ) -> SearchResult:
        """Run Bayesian Nash matrix search on `(env, side)` and return the chosen legal action."""
        t0 = time.perf_counter()
        cfg = self.cfg
        opp_side = 1 - side
        # Always observe public turn events BEFORE any early return (Team Preview, forced 1-choice turns)
        # so neither the CTS reveal tracker nor the spread belief tracker ever misses a turn transition!
        root_flat = np.frombuffer(env.observation_array(side), dtype=np.float32).copy()
        me_cts: SingleEnvCTSTracker | None = None
        opp_cts: SingleEnvCTSTracker | None = None
        root_struct: StructuredObs | None = None
        if cfg.cts:
            me_cts = self._get_cts_tracker(env, side)
            root_struct = me_cts.observe(env, side, root_flat)
            # Also track what WE ourselves have publicly revealed to the opponent (100% public!)
            opp_cts = self._get_cts_tracker(env, opp_side)
            opp_cts.observe(env, opp_side)
        tracker = (
            self._observe_belief(env, side, cts_tracker=me_cts)
            if (cfg.determinize_spreads and cfg.belief_tracking)
            else None
        )

        choices = env.legal_choices(side) if choices is None else choices
        n_choices = len(choices)
        if n_choices <= 1:
            return SearchResult(
                index=0, choice=choices[0] if choices else "",
                probs=np.array([1.0]), value=0.0, exploitability=0.0,
                candidates=np.array([0], dtype=np.int32),
                payoff_matrix=np.zeros((1, 1, 1), dtype=np.float64),
                elapsed_ms=0.0, leaves=0, nash_probs=np.array([1.0]), raw_value=0.0,
            )

        req_me = env.request_state(side)

        if req_me == "teampreview" and not cfg.search_preview and self.bring_model is not None:
            s_tp = root_struct if root_struct is not None else observe_env_structured(env, side, root_flat)
            comps_tp = encode_env_actions(env, side, root_flat)
            res_tp = self.bring_model.choose_preview_result(
                s_tp,
                comps_tp,
                mode=cfg.bring_mode,
                temp=cfg.bring_temp,
                greedy=cfg.greedy,
                rng=self.rng,
                amp=self.amp,
            )
            if res_tp is not None:
                idx, choice_probs, bring_val = res_tp
                return SearchResult(
                    index=idx, choice=choices[idx], probs=choice_probs, value=bring_val,
                    exploitability=0.0, candidates=np.arange(n_choices, dtype=np.int32),
                    payoff_matrix=np.zeros((1, n_choices, 1), dtype=np.float64),
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0, leaves=0,
                    nash_probs=choice_probs, raw_value=bring_val,
                )

        # 1. Root neural policy proposal for `side` (strictly CTS-masked when `cfg.cts=True`)
        need_aux = cfg.opp_source in ("aux", "blend")
        my_probs_all, root_val, aux_opp_logits, cts_logits = self._single_policy(
            env, side, need_aux=need_aux, pre_obs_flat=root_flat, pre_struct=root_struct,
            want_cts_aux=cfg.cts,
        )
        root_vol = self._last_root_vol

        if req_me == "teampreview" and not cfg.search_preview:
            if cfg.greedy or cfg.preview_temp == 0.0:
                tp_probs = my_probs_all
                idx = int(np.argmax(my_probs_all))
            elif cfg.preview_temp > 0.0:
                log_p = np.log(np.maximum(my_probs_all.astype(np.float64), 1e-12)) / cfg.preview_temp
                log_p -= log_p.max()
                tp_probs = np.exp(log_p)
                tp_probs /= tp_probs.sum()
                idx = int(self.rng.choices(range(n_choices), weights=tp_probs, k=1)[0])
            else:
                tp_probs = my_probs_all
                idx = int(self.rng.choices(range(n_choices), weights=my_probs_all, k=1)[0])
            return SearchResult(
                index=idx, choice=choices[idx], probs=tp_probs, value=root_val, exploitability=0.0,
                candidates=np.arange(n_choices, dtype=np.int32),
                payoff_matrix=np.zeros((1, n_choices, 1), dtype=np.float64),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0, leaves=0,
                nash_probs=tp_probs, raw_value=root_val, volatility=root_vol,
            )

        k_me = min(cfg.top_k, n_choices)
        want_my_screen = bool(cfg.my_screen_k > k_me and req_me != "teampreview")
        prop_my_k = min(cfg.my_screen_k, n_choices) if want_my_screen else k_me
        my_cands = _select_diverse_candidates(
            choices, my_probs_all, prop_my_k, is_opp=False,
            diverse=(cfg.diverse_candidates and req_me != "teampreview"),
        )
        my_prior = my_probs_all[my_cands].astype(np.float64)
        my_prior /= max(float(my_prior.sum()), 1e-12)

        # Under CTS never peek at `len(env.legal_choices(opp_side))` — use public request_state only!
        opp_waiting = (env.request_state(opp_side) == "")

        # Check public alive counts and JEPAfish volatility gate for selective depth-2 deepening
        do_depth2 = False
        if not opp_waiting and req_me == "move":
            if cfg.depth2_max_alive > 0:
                obs_pub = env.observation(side)
                if (
                    int(obs_pub["self"].get("pokemonLeft", 4)) <= cfg.depth2_max_alive
                    and int(obs_pub["foe"].get("pokemonLeft", 4)) <= cfg.depth2_max_alive
                ):
                    do_depth2 = True
            if (
                not do_depth2
                and cfg.depth2_vol_thresh > 0.0
                and int(env.turn) >= cfg.depth2_vol_min_turn
                and root_vol is not None
                and root_vol >= cfg.depth2_vol_thresh
            ):
                do_depth2 = True

        # JEPAfish-style 3-tier rollout seed budget scaling driven by predicted 1-turn volatility
        eff_seeds = cfg.seeds
        if cfg.vol_seed_scale > 0.0 and root_vol is not None and req_me == "move":
            ref_vol = cfg.depth2_vol_thresh if cfg.depth2_vol_thresh > 0.0 else 0.12
            if root_vol >= ref_vol:
                eff_seeds = max(cfg.seeds, int(round(cfg.seeds * (1.0 + cfg.vol_seed_scale))))
            elif root_vol < 0.5 * ref_vol:
                eff_seeds = max(1, int(round(cfg.seeds / (1.0 + cfg.vol_seed_scale))))

        # Map foe teamIndex -> observation row 0..5 for neural CTS world sampling
        row_by_ti: dict[int, int] | None = None
        if cfg.cts and root_struct is not None:
            row_by_ti = {}
            for j in range(TEAM_SIZE):
                if root_struct.mon_feats[6 + j, MON_KNOWN_COL] > 0.5:
                    ti = int(np.clip(root_flat[FOE_BASE + FOE_STRIDE * j], 0, TEAM_SIZE - 1))
                    row_by_ti[ti] = j

        # 2. Build W honest determinized world clones (OTS or CTS)
        req_worlds = max(1, min(cfg.worlds, eff_seeds))
        world_envs = self._build_world_envs(
            env, opp_side, req_worlds, side=side, tracker=tracker,
            cts_tracker=me_cts, cts_logits=cts_logits, row_by_ti=row_by_ti,
            root_struct=root_struct,
        )
        n_worlds = len(world_envs)
        world_weights = getattr(self, "_last_world_weights", None)
        if world_weights is None or len(world_weights) != n_worlds:
            world_weights = _normalize_world_weights(None, n_worlds)
        seeds_per_world = max(1, math.ceil(eff_seeds / n_worlds))

        pikl_term: np.ndarray | float = (
            cfg.prior_bonus * np.log(np.maximum(my_prior, max(cfg.prior_floor, 1e-6)))[None, :, None]
            if cfg.prior_bonus > 0.0
            else 0.0
        )

        # 3. Propose world-specific opponent candidate replies in ONE batched GPU forward (B = W),
        #    with optional Stage-1 own-candidate (`my_screen_k > top_k`) and Double-Oracle opponent
        #    (`opp_screen_k > opp_top_k`) screening on World 0.
        scr_leaves = 0
        if opp_waiting:
            opp_cands = np.full((n_worlds, 1), -1, dtype=np.int32)
            opp_priors = np.ones((n_worlds, 1), dtype=np.float64)
            k_opp = 1
            if want_my_screen and len(my_cands) > k_me:
                my_cands, my_scr_leaves = self._screen_my_candidates(
                    world_envs[0], side, my_cands, my_probs_all, opp_cands[0], True, k_me,
                    me_cts=me_cts, opp_cts=opp_cts,
                )
                scr_leaves += my_scr_leaves
                k_me = len(my_cands)
                my_prior = my_probs_all[my_cands].astype(np.float64)
                my_prior /= max(float(my_prior.sum()), 1e-12)
                pikl_term = (
                    cfg.prior_bonus * np.log(np.maximum(my_prior, max(cfg.prior_floor, 1e-6)))[None, :, None]
                    if cfg.prior_bonus > 0.0
                    else 0.0
                )
        else:
            # Derive legal opponent action count strictly from determinized worlds (zero CTS leakage!)
            world_min_opp = min(len(w.legal_choices(opp_side)) for w in world_envs)
            if world_min_opp <= 0:
                opp_waiting = True
                opp_cands = np.full((n_worlds, 1), -1, dtype=np.int32)
                opp_priors = np.ones((n_worlds, 1), dtype=np.float64)
                k_opp = 1
                if want_my_screen and len(my_cands) > k_me:
                    my_cands, my_scr_leaves = self._screen_my_candidates(
                        world_envs[0], side, my_cands, my_probs_all, opp_cands[0], True, k_me,
                        me_cts=me_cts, opp_cts=opp_cts,
                    )
                    scr_leaves += my_scr_leaves
                    k_me = len(my_cands)
                    my_prior = my_probs_all[my_cands].astype(np.float64)
                    my_prior /= max(float(my_prior.sum()), 1e-12)
                    pikl_term = (
                        cfg.prior_bonus * np.log(np.maximum(my_prior, max(cfg.prior_floor, 1e-6)))[None, :, None]
                        if cfg.prior_bonus > 0.0
                        else 0.0
                    )
            else:
                opp_k_cfg = cfg.opp_top_k if cfg.opp_top_k > 0 else cfg.top_k
                est_k_opp = min(opp_k_cfg, world_min_opp)
                want_screen = bool(cfg.opp_screen_k > est_k_opp and req_me != "teampreview")
                prop_k = min(cfg.opp_screen_k, world_min_opp) if want_screen else est_k_opp
                opp_cands, opp_priors = self._propose_opp_for_worlds(
                    world_envs, opp_side, aux_opp_logits, prop_k, opp_cts=opp_cts,
                )
                if want_my_screen and len(my_cands) > k_me:
                    my_cands, my_scr_leaves = self._screen_my_candidates(
                        world_envs[0], side, my_cands, my_probs_all, opp_cands[0], False, k_me,
                        me_cts=me_cts, opp_cts=opp_cts,
                    )
                    scr_leaves += my_scr_leaves
                    k_me = len(my_cands)
                    my_prior = my_probs_all[my_cands].astype(np.float64)
                    my_prior /= max(float(my_prior.sum()), 1e-12)
                    pikl_term = (
                        cfg.prior_bonus * np.log(np.maximum(my_prior, max(cfg.prior_floor, 1e-6)))[None, :, None]
                        if cfg.prior_bonus > 0.0
                        else 0.0
                    )
                if want_screen and opp_cands.shape[1] > est_k_opp:
                    opp_cands, opp_priors, opp_scr_leaves = self._screen_opp_candidates(
                        world_envs, side, my_cands, my_prior, opp_cands, opp_priors, est_k_opp,
                        pikl_term, me_cts=me_cts, opp_cts=opp_cts,
                    )
                    scr_leaves += opp_scr_leaves
                k_opp = opp_cands.shape[1]

        # 4. Evaluate each world's K_me × K_opp payoff matrix in parallel on one persistent VecEnv
        per_world = k_me * k_opp * seeds_per_world
        pool = self._ensure_pool(world_envs[0], per_world, ply2=False)
        M = np.zeros((n_worlds, k_me, k_opp), dtype=np.float64)
        term_sums: list[np.ndarray | None] = []
        term_cnts: list[np.ndarray | None] = []
        children_all: list[list[list[list[ppk_py.Env]]] | None] = []
        d2_w_cnt = min(n_worlds, cfg.depth2_worlds) if cfg.depth2_worlds > 0 else n_worlds
        for w, w_env in enumerate(world_envs):
            M_w, ts_w, tc_w, ch_w = self._rollout_world(
                pool, w_env, side, my_cands, opp_cands[w], opp_waiting, seeds_per_world,
                capture_cells=(do_depth2 and w < d2_w_cnt), me_cts=me_cts, opp_cts=opp_cts,
            )
            M[w] = M_w
            term_sums.append(ts_w)
            term_cnts.append(tc_w)
            children_all.append(ch_w)

        total_leaves = scr_leaves + n_worlds * per_world

        # 4b. Selective Endgame Depth-2 Deepening: refine top `d2 × d2` active cells using
        # exact ply-1 terminal expectation + the mean ply-2 Nash value of the sampled child envs.
        if do_depth2 and k_me >= 2 and k_opp >= 2:
            p1, q1, _, _ = solve_bayesian_nash_rm_plus(
                M + pikl_term,
                iters=150,
                opp_priors=opp_priors if cfg.opp_prior_weight > 0 else None,
                opp_prior_weight=cfg.opp_prior_weight,
                world_weights=world_weights,
            )
            d2_me = min(cfg.depth2_cells, k_me)
            d2_opp = min(cfg.depth2_cells, k_opp)
            row_score = p1 + 1e-3 * M.mean(axis=(0, 2))
            top_rows = np.argsort(-row_score)[:d2_me]
            cells: list[tuple[int, int, int, int]] = []  # (world, row, col, n_children)
            nodes: list[ppk_py.Env] = []
            for w in range(d2_w_cnt):
                tc_w, ch_w = term_cnts[w], children_all[w]
                if tc_w is None or ch_w is None:
                    continue
                col_score = q1[w] + 1e-3 * (-M[w].mean(axis=0))
                top_cols = np.argsort(-col_score)[:d2_opp]
                for i in top_rows:
                    ii = int(i)
                    for j in top_cols:
                        jj = int(j)
                        if int(tc_w[ii, jj]) >= seeds_per_world or abs(M[w, ii, jj]) >= 0.90:
                            continue  # 100% terminal or already near-certain at ply 1 -> skip ply-2!
                        if ch_w[ii][jj]:
                            cells.append((w, ii, jj, len(ch_w[ii][jj])))
                            nodes.extend(ch_w[ii][jj])
            v_nodes, d2_leaves = self._eval_ply2_nodes(nodes, side, me_cts=me_cts, opp_cts=opp_cts)
            total_leaves += d2_leaves
            start = 0
            for w, ii, jj, n_ch in cells:
                v_cont = float(v_nodes[start : start + n_ch].mean())
                start += n_ch
                ts_w = term_sums[w]
                tc_w = term_cnts[w]
                assert ts_w is not None and tc_w is not None
                live = seeds_per_world - int(tc_w[ii, jj])
                M[w, ii, jj] = (float(ts_w[ii, jj]) + live * v_cont) / seeds_per_world

        M_solved = M + pikl_term

        # 5. Solve exact Bayesian Nash Equilibrium via Regret Matching+
        p_nash, q_nash, game_val, expl = solve_bayesian_nash_rm_plus(
            M_solved,
            iters=cfg.rm_iters,
            opp_priors=opp_priors if cfg.opp_prior_weight > 0 else None,
            opp_prior_weight=cfg.opp_prior_weight,
            world_weights=world_weights,
        )
        if isinstance(pikl_term, np.ndarray):
            raw_val = float(np.clip(game_val - float(p_nash @ pikl_term[0, :, 0]), -1.0, 1.0))
        else:
            raw_val = float(np.clip(game_val, -1.0, 1.0))
        probs = _clean_probs(p_nash, min_prob=cfg.min_prob, temp=cfg.temp)
        if cfg.closer_val > 0.0 and raw_val >= cfg.closer_val:
            alpha_opp = float(min(1.0, max(0.0, cfg.opp_prior_weight)))
            q_eff = (1.0 - alpha_opp) * q_nash + alpha_opp * opp_priors if alpha_opp > 0.0 else q_nash
            pick_local = _pick_closer_action(M, q_eff, my_prior, world_weights=world_weights)
            probs = np.zeros(k_me, dtype=np.float64)
            probs[pick_local] = 1.0
        elif cfg.greedy:
            pick_local = int(np.argmax(probs))
        else:
            pick_local = int(self.rng.choices(range(k_me), weights=probs, k=1)[0])
        chosen_idx = int(my_cands[pick_local])

        return SearchResult(
            index=chosen_idx,
            choice=choices[chosen_idx],
            probs=probs,
            value=game_val,
            exploitability=expl,
            candidates=my_cands,
            payoff_matrix=M_solved,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            leaves=total_leaves,
            nash_probs=p_nash,
            raw_value=raw_val,
            world_weights=world_weights,
            volatility=root_vol,
        )


def eval_search_match(
    searcher: MatrixSearcher,
    opponent: PolicyPlayer | str,
    battles: int,
    rng: random.Random,
    *,
    team_pool: ppk_py.TeamPool | None = None,
    max_decisions: int = 400,
    paired: bool = True,
    opp_cts: bool = False,
    verbose: bool = False,
    return_pair_means: bool = False,
    track_style: bool = False,
) -> dict[str, Any]:
    """Play `battles` battles between `searcher` and `opponent` (a `PolicyPlayer` or a built-in
    Rust baseline name). When `paired=True` (default), each team matchup `(T1, T2)` is played
    twice with teams and `p1`/`p2` seats swapped. Returns win rate, paired CI, and search stats."""
    builtin = normalize_builtin_opponent(opponent) if isinstance(opponent, str) else None

    wins = losses = draws = panics = 0
    pair_scores: dict[int, list[float]] = {}
    total_ms = 0.0
    total_decisions = 0
    total_leaves = 0
    style_ours = MoveStyleCounter() if track_style else None
    style_opp = MoveStyleCounter() if (track_style and builtin is None) else None
    t_match = time.perf_counter()

    if battles <= 0:
        return {
            **summarize_match(0, 0, 0, 0, paired=paired),
            "avg_ms_per_decision": 0.0,
            "avg_leaves_per_decision": 0.0,
            "decisions": 0,
            "seconds": 0.0,
        }

    with ExitStack() as stack:
        stack.enter_context(frozen_inference_tables(searcher.agent, amp=searcher.amp))
        if searcher.value_agent is not searcher.agent:
            stack.enter_context(frozen_inference_tables(searcher.value_agent, amp=searcher.amp))
        if isinstance(opponent, PolicyPlayer):
            stack.enter_context(frozen_inference_tables(opponent.agent, amp=opponent.amp))
        if builtin is not None:
            # Drive a 1-slot VecEnv with Rust's exact built-in opponent + alternating seats (`installs % 2`)!
            if paired:
                total_matchups = (battles + 1) // 2
                if team_pool is not None:
                    pool = team_pool
                    matchups = [
                        (rng.randrange(len(pool)), rng.randrange(len(pool)))
                        for _ in range(total_matchups)
                    ]
                else:
                    rand_teams = [
                        ppk_py.random_team(random_seed(rng), fast=True)
                        for _ in range(2 * total_matchups)
                    ]
                    pool = ppk_py.TeamPool(rand_teams)
                    matchups = [(2 * m, 2 * m + 1) for m in range(total_matchups)]
                i1, i2 = matchups[0]
                host = ppk_py.VecEnv(
                    1,
                    [f"fast,{rng.getrandbits(64):016x}"],
                    [pool.team(i1)],
                    [pool.team(i2)],
                    threads=1,
                    record=False,
                    autoreset="off",
                    reset_pool=pool,
                    reset_fast_rng=True,
                    opponent=builtin,
                    side_randomize=True,
                    observe_builtin=False,
                )
            else:
                pool = team_pool
                matchups = []
                master = random_seed(rng)
                common = {"threads": 1, "record": False, "fast_rng": True, "autoreset": "off",
                              "opponent": builtin, "side_randomize": True, "observe_builtin": False}
                host = (ppk_py.VecEnv.from_pool(1, team_pool, master, **common)
                        if team_pool is not None else ppk_py.VecEnv.from_random(1, master, fast=True, **common))

            for b in range(battles):
                if b > 0:
                    seed_b = f"fast,{rng.getrandbits(64):016x}"
                    ended_prev = bool(int(host.ended()[0]))
                    if paired:
                        assert pool is not None
                        i1, i2 = matchups[b // 2]
                        if ended_prev:
                            host.reset_done_pool(pool, [seed_b], [i1], [i2], fast_rng=True)
                        else:
                            host.reset(0, seed_b, pool.team(i1), pool.team(i2))
                    elif team_pool is not None:
                        i1, i2 = rng.randrange(len(team_pool)), rng.randrange(len(team_pool))
                        if ended_prev:
                            host.reset_done_pool(team_pool, [seed_b], [i1], [i2], fast_rng=True)
                        else:
                            host.reset(0, seed_b, team_pool.team(i1), team_pool.team(i2))
                    else:
                        if ended_prev:
                            host.reset_done_random(random_seed(rng), fast=True, fast_rng=True)
                        else:
                            t1 = ppk_py.random_team(random_seed(rng), fast=True)
                            t2 = ppk_py.random_team(random_seed(rng), fast=True)
                            host.reset(0, seed_b, t1, t2)
                bot_side = int(host.builtin_sides()[0])
                my_side = 1 - bot_side
                step = 0
                while not int(host.ended()[0]) and step < max_decisions:
                    env = host.env(0)
                    my_choices = env.legal_choices(my_side)
                    if my_choices:
                        res = searcher.decide(env, my_side, my_choices)
                        if style_ours is not None:
                            style_ours.record_env_choice(env, my_side, res.choice)
                        act = np.array([res.index], dtype=np.int32)
                        if res.leaves > 0:
                            total_ms += res.elapsed_ms
                            total_decisions += 1
                            total_leaves += res.leaves
                    else:
                        act = np.array([-1], dtype=np.int32)
                    host.step(act)
                    step += 1
                searcher.clear_battle(host.env(0))
                if int(host.failed()[0]):
                    host.take_errors()
                    panics += 1
                    draws += 1
                    score = 0.5
                elif not int(host.ended()[0]):
                    draws += 1
                    score = 0.5
                else:
                    w = int(np.frombuffer(host.winners(), dtype=np.int8)[0])
                    if w == my_side:
                        wins += 1
                        score = 1.0
                    elif w == bot_side:
                        losses += 1
                        score = 0.0
                    else:
                        draws += 1
                        score = 0.5
                if paired:
                    pair_scores.setdefault(b // 2, []).append(score)
                if verbose and ((b + 1) % max(1, battles // 10) == 0 or b + 1 == battles):
                    wr = (wins + 0.5 * draws) / (b + 1)
                    print(f"  [{b + 1}/{battles}] {wins}W-{losses}L-{draws}D ({wr:.1%})  "
                          f"{total_ms / max(total_decisions, 1):.1f} ms/dec", flush=True)
        else:
            assert isinstance(opponent, PolicyPlayer)
            cached_pair: tuple[list[dict], list[dict]] | None = None
            for b in range(battles):
                if paired and b % 2 == 1 and cached_pair is not None:
                    t1, t2 = cached_pair
                else:
                    if team_pool is not None:
                        t1 = team_pool.team(rng.randrange(len(team_pool)))
                        t2 = team_pool.team(rng.randrange(len(team_pool)))
                    else:
                        t1 = ppk_py.random_team(random_seed(rng), fast=True)
                        t2 = ppk_py.random_team(random_seed(rng), fast=True)
                    if paired:
                        cached_pair = (t1, t2)
                env = ppk_py.Env(random_seed(rng), t1, t2)
                my_side = b % 2
                opp_side = 1 - my_side
                opp_tracker = SingleEnvCTSTracker() if (opp_cts and opponent.needs_structured) else None
                step = 0
                panicked = False
                while not env.done and step < max_decisions:
                    my_choices = env.legal_choices(my_side)
                    opp_choices = env.legal_choices(opp_side)
                    c_me = None
                    c_opp = None
                    if my_choices:
                        res = searcher.decide(env, my_side, my_choices)
                        c_me = res.choice
                        if style_ours is not None:
                            style_ours.record_env_choice(env, my_side, c_me)
                        if res.leaves > 0:
                            total_ms += res.elapsed_ms
                            total_decisions += 1
                            total_leaves += res.leaves
                    if opp_choices:
                        o_flat = np.frombuffer(env.observation_array(opp_side), dtype=np.float32).copy()
                        o_comps = encode_env_actions(env, opp_side, o_flat)
                        if opponent.needs_structured:
                            o_in = (
                                opp_tracker.observe(env, opp_side, o_flat)
                                if opp_tracker is not None
                                else observe_env_structured(env, opp_side, o_flat)
                            )
                        else:
                            o_in = o_flat
                        oidx, _, _ = opponent.act_single(o_in, o_comps)
                        c_opp = opp_choices[oidx]
                        if style_opp is not None:
                            style_opp.record_env_choice(env, opp_side, c_opp)
                    try:
                        env.step(c_me, c_opp) if my_side == 0 else env.step(c_opp, c_me)
                    except Exception:
                        panicked = True
                        break
                    step += 1
                searcher.clear_battle(env)

                if panicked:
                    panics += 1
                    draws += 1
                    score = 0.5
                elif not env.done or env.winner is None:
                    draws += 1
                    score = 0.5
                elif (env.winner == "p1" and my_side == 0) or (env.winner == "p2" and my_side == 1):
                    wins += 1
                    score = 1.0
                else:
                    losses += 1
                    score = 0.0
                if paired:
                    pair_scores.setdefault(b // 2, []).append(score)
                if verbose and ((b + 1) % max(1, battles // 10) == 0 or b + 1 == battles):
                    wr = (wins + 0.5 * draws) / (b + 1)
                    print(f"  [{b + 1}/{battles}] {wins}W-{losses}L-{draws}D ({wr:.1%})  "
                          f"{total_ms / max(total_decisions, 1):.1f} ms/dec", flush=True)

    out = {
        **summarize_match(wins, losses, draws, panics, pair_scores if paired else None, paired=paired),
        "avg_ms_per_decision": round(total_ms / max(total_decisions, 1), 2),
        "avg_leaves_per_decision": round(total_leaves / max(total_decisions, 1), 1),
        "decisions": total_decisions,
        "seconds": round(time.perf_counter() - t_match, 1),
    }
    if style_ours is not None and style_ours.turns > 0:
        out["move_style"] = (
            {"ours": style_ours.to_dict(), "opponent": style_opp.to_dict()}
            if style_opp is not None and style_opp.turns > 0
            else {"ours": style_ours.to_dict()}
        )
    if return_pair_means and paired:
        out["_pair_means"] = [0.5 * (sc[0] + sc[1]) for sc in pair_scores.values() if len(sc) == 2]
    return out
