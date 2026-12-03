"""Unit tests for Bayesian Nash neural-guided search (`search.py`)."""

from __future__ import annotations

import random

import numpy as np
import ppk_py
import pytest
import torch

from ppokemon_rl import auxiliary
from ppokemon_rl.agent import AgentConfig, make_agent
from ppokemon_rl.arena import PolicyPlayer
from ppokemon_rl.search import (
    MatrixSearcher,
    SearchConfig,
    _clean_probs,
    eval_search_match,
    solve_bayesian_nash_rm_plus,
)
from ppokemon_rl.teams import build_team_pool


def _tiny_transformer():
    torch.manual_seed(0)
    return make_agent(AgentConfig(
        arch="transformer", d_model=32, n_heads=4,
        prelude_layers=1, core_layers=1, loops=2, pair_dim=16,
        aux=auxiliary.HEADS,
    )).eval()


def _tiny_mlp():
    torch.manual_seed(0)
    return make_agent(AgentConfig(arch="mlp", hidden=64, pokemon_dim=32, aux=auxiliary.HEADS)).eval()


def test_bayesian_nash_rm_plus_classic_games():
    # 1. Rock-Paper-Scissors: exact uniform (1/3, 1/3, 1/3), value 0
    rps = np.array([[[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]]])
    p, q, val, expl = solve_bayesian_nash_rm_plus(rps, iters=500)
    assert np.allclose(p, [1 / 3, 1 / 3, 1 / 3], atol=1e-2)
    assert np.allclose(q[0], [1 / 3, 1 / 3, 1 / 3], atol=1e-2)
    assert abs(val) < 1e-2
    assert expl < 5e-3

    # 2. Asymmetric Matching Pennies: [[2, 0], [0, 1]] -> p = (1/3, 2/3), value = 2/3
    amp = np.array([[[2.0, 0.0], [0.0, 1.0]]])
    p, q, val, expl = solve_bayesian_nash_rm_plus(amp, iters=600)
    assert np.allclose(p, [1 / 3, 2 / 3], atol=1.5e-2)
    assert abs(val - 2 / 3) < 1.5e-2
    assert expl < 5e-3

    # 3. Strictly dominated action gets ~0 weight
    dom = np.array([[[0.5, 0.4], [-0.9, -0.8], [0.2, 0.7]]])
    p, _, _, expl = solve_bayesian_nash_rm_plus(dom, iters=400)
    assert p[1] < 1e-3
    assert expl < 5e-3

    # 4. opp_prior_weight=1.0 maximizes pure EV vs opp_priors
    mat = np.array([[[1.0, -1.0], [0.0, 0.0]]])
    priors = np.array([[0.9, 0.1]])  # opp strongly favors col 0 -> row 0 EV = +0.8 vs row 1 EV = 0.0
    p_nash, _, _, _ = solve_bayesian_nash_rm_plus(mat, iters=300, opp_priors=priors, opp_prior_weight=0.0)
    p_ev, _, val_ev, _ = solve_bayesian_nash_rm_plus(mat, iters=300, opp_priors=priors, opp_prior_weight=1.0)
    assert p_nash[1] > 0.95  # pure Nash picks safe row 1 (col 1 punishes row 0)
    assert np.allclose(p_ev, [1.0, 0.0])
    assert abs(val_ev - 0.8) < 1e-6


def test_bayesian_nash_prevents_pimc_strategy_fusion():
    # Two equally likely hidden-info worlds where an informed opponent knows the world:
    # - World 0: row 0 = +1, row 1 = -1, safe row 2 = +0.25
    # - World 1: row 0 = -1, row 1 = +1, safe row 2 = +0.25
    # Naive PIMC solves each world separately -> mixes 50/50 on (row 0, row 1) -> EV = 0.0.
    # True Bayesian Nash picks safe row 2 with prob 1.0 -> EV = +0.25!
    M = np.array([
        [[1.0, 0.9], [-1.0, -0.9], [0.25, 0.25]],
        [[-1.0, -0.9], [1.0, 0.9], [0.25, 0.25]],
    ])
    p, _, val, expl = solve_bayesian_nash_rm_plus(M, iters=400)
    assert p[2] > 0.98
    assert abs(val - 0.25) < 1e-2
    assert expl < 5e-3

    # Also check probability cleaner
    cleaned = _clean_probs(np.array([0.01, 0.60, 0.39]), min_prob=0.03, temp=1.0)
    assert cleaned[0] == 0.0
    assert np.isclose(cleaned.sum(), 1.0)


def test_ots_determinization_true_back_mon_resampling_and_immutability():
    rng = random.Random(42)
    pool, _ = build_team_pool("meta", rng)
    env = ppk_py.Env("1,2,3,4", pool.team(0), pool.team(1))

    agent = _tiny_transformer()
    cfg = SearchConfig(
        top_k=4, seeds=4, worlds=4, determinize=True, determinize_spreads=True,
        search_preview=True, threads=2, amp=False,
    )
    searcher = MatrixSearcher(agent, "cpu", cfg, rng=random.Random(100))

    # 1. Team Preview: determinization (spreads) works and parent env is untouched
    st_tp_before = env.omniscient_state()
    tp_worlds = searcher._build_world_envs(env, opp_side=1, n_worlds=4)
    assert len(tp_worlds) == 4
    res_tp = searcher.decide(env, side=0)
    assert res_tp.choice in env.legal_choices(0)
    assert res_tp.leaves > 0
    assert env.omniscient_state() == st_tp_before

    # 2. Turn 1 (2 opponent leads revealed, 4 unrevealed OTS mons -> C(4,2) = 6 pairs)
    env.step(env.legal_choices(0)[-1], env.legal_choices(1)[-1])
    st_t1_before = env.omniscient_state()
    my_obs_t1 = env.observation(0)
    my_stats_t1 = [(m["stats"], m["spread"]) for m in st_t1_before["sides"][0]["mons"]]

    worlds_t1 = searcher._build_world_envs(env, opp_side=1, n_worlds=4)
    assert len(worlds_t1) == 4
    brought_sets = set()
    opp_spreads = set()
    for w_env in worlds_t1:
        # Zero information leak: my observation must be 100% identical across all worlds!
        assert w_env.observation(0) == my_obs_t1
        w_st = w_env.omniscient_state()
        # Own stats and spreads must be preserved exactly
        assert [(m["stats"], m["spread"]) for m in w_st["sides"][0]["mons"]] == my_stats_t1
        brought = tuple(sorted(w_st["sides"][1]["pokemon"][2:]))
        brought_sets.add(brought)
        opp_spreads.add(tuple(tuple(m["spread"]["evs"].values()) for m in w_st["sides"][1]["mons"]))

    # Sampling without replacement from C(4, 2) = 6 pairs yields 4 distinct back-mon pairs!
    assert len(brought_sets) == 4
    assert len(opp_spreads) >= 2

    # Decide on Turn 1 does not mutate parent env
    res_t1 = searcher.decide(env, side=0)
    assert res_t1.choice in env.legal_choices(0)
    assert np.isfinite(res_t1.value)
    assert env.omniscient_state() == st_t1_before

    # 3. Turn 2 after opponent switches in a 3rd mon (only 1 unrevealed bench slot left, 3 candidates)
    sw_choice = next(c for c in env.legal_choices(1) if "switch " in c)
    env.step(env.legal_choices(0)[0], sw_choice)
    st_t2 = env.omniscient_state()
    revealed_opp = {
        i for i, m in enumerate(st_t2["sides"][1]["mons"])
        if int(m.get("previouslySwitchedIn") or 0) > 0 or m.get("fainted", False)
    }
    assert len(revealed_opp) == 3

    worlds_t2 = searcher._build_world_envs(env, opp_side=1, n_worlds=3)
    unrevealed_picked = set()
    for w_env in worlds_t2:
        w_st = w_env.omniscient_state()
        w_brought = set(w_st["sides"][1]["pokemon"])
        # All 3 revealed mons MUST remain in opponent's brought team!
        assert revealed_opp.issubset(w_brought)
        unrevealed_picked.add(next(iter(w_brought - revealed_opp)))
    # All 3 remaining unrevealed OTS mons covered across 3 worlds!
    assert len(unrevealed_picked) == 3


@pytest.mark.parametrize("opp_source,opp_prior_weight", [
    ("policy", 0.0),
    ("aux", 0.0),
    ("blend", 0.15),
])
def test_matrix_searcher_transformer_modes_and_matches(opp_source: str, opp_prior_weight: float):
    rng = random.Random(7)
    pool, _ = build_team_pool("meta", rng)
    agent = _tiny_transformer()
    cfg = SearchConfig(
        top_k=4, seeds=4, worlds=2, determinize=True, determinize_spreads=True,
        opp_source=opp_source, opp_prior_weight=opp_prior_weight,
        search_preview=(opp_source == "policy"), threads=2, amp=False,
    )
    searcher = MatrixSearcher(agent, "cpu", cfg, rng=random.Random(11))

    # Match vs PolicyPlayer
    opp_player = PolicyPlayer(agent, "cpu", greedy=True, amp=False)
    res_pol = eval_search_match(searcher, opp_player, battles=2, rng=random.Random(12), team_pool=pool)
    assert res_pol["panics"] == 0
    assert res_pol["decisions"] > 0
    assert np.isfinite(res_pol["avg_ms_per_decision"])

    # Match vs Rust built-in simple_heuristics (only once to keep tests fast)
    if opp_source == "policy":
        res_h = eval_search_match(searcher, "simple_heuristics", battles=2, rng=random.Random(13), team_pool=pool)
        assert res_h["panics"] == 0
        assert res_h["decisions"] > 0


def test_matrix_searcher_legacy_flat_mlp():
    rng = random.Random(21)
    pool, _ = build_team_pool("meta", rng)
    mlp = _tiny_mlp()
    cfg = SearchConfig(
        top_k=4, seeds=4, worlds=2, determinize=True, determinize_spreads=True,
        threads=2, amp=False,
    )
    searcher = MatrixSearcher(mlp, "cpu", cfg, rng=random.Random(22))
    res = eval_search_match(searcher, "random", battles=2, rng=random.Random(23), team_pool=pool)
    assert res["panics"] == 0
    assert res["decisions"] > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_matrix_searcher_cuda_bf16():
    rng = random.Random(31)
    pool, _ = build_team_pool("meta", rng)
    agent = _tiny_transformer().to("cuda")
    cfg = SearchConfig(
        top_k=4, opp_top_k=6, seeds=8, worlds=2, crn=True,
        prior_bonus=0.03, threads=2, amp=True,
    )
    searcher = MatrixSearcher(agent, "cuda", cfg, rng=random.Random(32))
    env = ppk_py.Env("5,6,7,8", pool.team(0), pool.team(1))
    env.step(env.legal_choices(0)[0], env.legal_choices(1)[0])
    res = searcher.decide(env, side=0)
    assert res.choice in env.legal_choices(0)
    assert res.payoff_matrix.shape == (2, 4, 6)
    assert np.isfinite(res.value)
