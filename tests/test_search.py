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
    _select_diverse_candidates,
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

    # Also check sharpened probability cleaner: prunes risky 13.6% tail while preserving close mixes
    cleaned = _clean_probs(np.array([0.864, 0.136]), min_prob=0.15, temp=0.5)
    assert np.allclose(cleaned, [1.0, 0.0])
    mixed = _clean_probs(np.array([0.55, 0.45]), min_prob=0.15, temp=0.5)
    assert 0.58 < mixed[0] < 0.62 and np.isclose(mixed.sum(), 1.0)


def test_diverse_candidate_proposal_guarantees_switch_protect_and_non_mega():
    # Simulate an overconfident policy whose top-10 are all Mega attack variants
    choices = [
        f"move powergem +1 mega, move darkestlariat +{i % 2 + 1}" for i in range(10)
    ] + [
        "move powergem +1, switch 3",
        "switch 4, move partingshot +1",
        "move protect, move partingshot +2",
        "move protect, move encore +2",
        "move dragonpulse +1, move flareblitz +2",
    ]
    probs = np.array([0.50, 0.20, 0.10, 0.08, 0.05, 0.03, 0.02, 0.01, 0.005, 0.004,
                      0.0005, 0.0004, 0.0003, 0.0002, 0.0001], dtype=np.float64)
    c_me = _select_diverse_candidates(choices, probs, 8, is_opp=False, diverse=True)
    picked_me = [choices[i] for i in c_me]
    assert len(c_me) == 8
    assert choices[0] in picked_me
    assert any(c.endswith("switch 3") for c in picked_me)
    assert any(c.startswith("switch 4") for c in picked_me)
    assert any("protect" in c for c in picked_me)
    assert any(" mega" not in c for c in picked_me)

    c_opp = _select_diverse_candidates(choices, probs, 12, is_opp=True, diverse=True)
    picked_opp = [choices[i] for i in c_opp]
    assert len(c_opp) == 12
    assert sum("protect" in c for c in picked_opp) >= 2
    assert any("encore" in c for c in picked_opp)
    assert any("switch 3" in c for c in picked_opp)

    # Stage-1 screening pool (k=32): buried switch+protect, distinct bench targets, and double-switch
    big_choices = [f"move heatwave, move shadowball +{i % 2 + 1}" for i in range(34)] + [
        "switch 4, move heatwave",
        "switch 3, move heatwave",
        "move heatwave, switch 4",
        "move heatwave, switch 3",
        "switch 3, move protect",
        "switch 4, move protect",
        "move protect, switch 3",
        "switch 3, switch 4",
    ]
    big_probs = np.linspace(0.05, 0.0001, len(big_choices), dtype=np.float64)
    big_probs /= big_probs.sum()
    c_scr = _select_diverse_candidates(big_choices, big_probs, 32, is_opp=True, diverse=True)
    picked_scr = {big_choices[i] for i in c_scr}
    assert len(c_scr) == 32
    for must_have in (
        "switch 4, move heatwave",
        "switch 3, move heatwave",
        "move heatwave, switch 4",
        "move heatwave, switch 3",
        "switch 3, move protect",
        "switch 4, move protect",
        "move protect, switch 3",
        "switch 3, switch 4",
    ):
        assert must_have in picked_scr, f"Missing tactical opponent line {must_have!r} in Stage-1 pool"


def test_endgame_depth2_refinement_transformer_and_mlp():
    rng = random.Random(51)
    pool, _ = build_team_pool("meta", rng)
    env = ppk_py.Env("7,8,9,10", pool.team(0), pool.team(1))
    env.step(env.legal_choices(0)[0], env.legal_choices(1)[0])
    st_before = env.omniscient_state()

    for agent in (_tiny_transformer(), _tiny_mlp()):
        cfg = SearchConfig(
            top_k=4, opp_top_k=4, seeds=4, worlds=1, crn=True,
            diverse_candidates=True, depth2_max_alive=4, depth2_cells=2,
            depth2_k=3, depth2_seeds=2, threads=2, amp=False,
        )
        searcher = MatrixSearcher(agent, "cpu", cfg, rng=random.Random(52))
        res = searcher.decide(env, side=0)
        assert res.choice in env.legal_choices(0)
        assert np.isfinite(res.value)
        # Depth-2 expanded leaves beyond the 1-ply grid (4 * 4 * 4 = 64)
        assert res.leaves > 64
        assert env.omniscient_state() == st_before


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


def test_double_oracle_opponent_screening_multiworld_and_honest():
    rng = random.Random(71)
    pool, _ = build_team_pool("meta", rng)
    agent = _tiny_transformer()
    cfg = SearchConfig(
        top_k=5, opp_top_k=8, opp_screen_k=24, opp_screen_seeds=2, opp_aux_weight=0.6,
        seeds=8, worlds=4, crn=True, diverse_candidates=True,
        determinize=True, determinize_spreads=True, belief_tracking=True,
        prior_bonus=0.02, prior_floor=0.002, opp_source="blend",
        depth2_max_alive=2, depth2_cells=3, depth2_k=5, depth2_seeds=2,
        search_preview=False, threads=2, amp=False,
    )
    env_a = ppk_py.Env("21,22,23,24", pool.team(0), pool.team(1))
    env_a.step(env_a.legal_choices(0)[0], env_a.legal_choices(1)[0])
    st_before = env_a.omniscient_state()

    # Exact honesty check: changing hidden opponent spreads on true env must give bit-identical output!
    env_b = env_a.clone()
    env_b.set_spreads(1, [{"evs": [32, 0, 32, 0, 2, 0], "plus": "def", "minus": "spe"} for _ in range(6)])

    sa = MatrixSearcher(agent, "cpu", cfg, rng=random.Random(72))
    sb = MatrixSearcher(agent, "cpu", cfg, rng=random.Random(72))
    ra = sa.decide(env_a, side=0)
    rb = sb.decide(env_b, side=0)

    assert env_a.omniscient_state() == st_before
    assert ra.choice in env_a.legal_choices(0)
    assert ra.payoff_matrix.shape == (4, 5, 8)
    # Leaves must include Stage-1 screening (5 * 24 * 2 = 240) + Stage-2 (4 * 5 * 8 * 2 = 320) = 560
    assert ra.leaves >= 5 * min(24, len(env_a.legal_choices(1))) * 2 + 4 * 5 * 8 * 2
    assert ra.choice == rb.choice
    assert np.allclose(ra.probs, rb.probs, atol=1e-6)
    assert np.allclose(ra.payoff_matrix, rb.payoff_matrix, atol=1e-6)

    # End-to-end 2-battle match completes cleanly with 0 panics
    res = eval_search_match(sa, "simple_heuristics", battles=2, rng=random.Random(73), team_pool=pool)
    assert res["panics"] == 0
    assert res["decisions"] > 0


def test_endgame_closer_blocks_noisy_low_prior_and_prefers_safe_floor():
    from ppokemon_rl.search import _pick_closer_action

    # 2 worlds, 3 actions, 2 active opp replies (q = [0.5, 0.5] per world)
    q = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float64)

    # Case 1: Action 0 (p=0.90) is safe (+0.66 across both replies), Action 1 (p=0.002)
    # has slightly higher EV (+0.68) via a risky gamble (+0.96 / +0.40). Closer picks Action 0.
    M1 = np.array([
        [[0.66, 0.66], [0.96, 0.40], [0.20, 0.20]],
        [[0.66, 0.66], [0.96, 0.40], [0.20, 0.20]],
    ], dtype=np.float64)
    prior1 = np.array([0.90, 0.002, 0.098], dtype=np.float64)
    assert _pick_closer_action(M1, q, prior1) == 0

    # Case 2: Action 0 (p=0.90) is a genuine tactical blunder (+0.10 / -0.40) while Action 1
    # (p=0.005) is a forced win (+0.85 / +0.80). Closer MUST still allow the tactical save!
    M2 = np.array([
        [[0.10, -0.40], [0.85, 0.80], [0.00, 0.00]],
        [[0.10, -0.40], [0.85, 0.80], [0.00, 0.00]],
    ], dtype=np.float64)
    prior2 = np.array([0.90, 0.005, 0.095], dtype=np.float64)
    assert _pick_closer_action(M2, q, prior2) == 1

    # Case 3: Both Action 0 (p=0.50) and Action 1 (p=0.45) are high-prior with equal EV (+0.70),
    # but Action 1 has a higher worst-case floor (+0.68 vs +0.45). Closer picks safer Action 1.
    M3 = np.array([
        [[0.95, 0.45], [0.72, 0.68], [0.10, 0.10]],
        [[0.95, 0.45], [0.72, 0.68], [0.10, 0.10]],
    ], dtype=np.float64)
    prior3 = np.array([0.50, 0.45, 0.05], dtype=np.float64)
    assert _pick_closer_action(M3, q, prior3) == 1


def test_search_preview_temp_controls_team_preview_independently_of_battle_greedy():
    agent = _tiny_transformer()
    pool, _ = build_team_pool("vgc", random.Random(0), pool_size=4)
    env = ppk_py.Env("fast,0000000000000001", pool.team(0), pool.team(1))
    assert env.request_state(0) == "teampreview"

    # preview_temp=0.0 picks exact argmax even when battle `greedy=False`
    s_greedy = MatrixSearcher(agent, "cpu", SearchConfig(greedy=False, preview_temp=0.0, amp=False), rng=random.Random(7))
    r0 = s_greedy.decide(env, 0)
    assert r0.index == int(np.argmax(r0.probs))
    for sd in range(1, 6):
        r = MatrixSearcher(agent, "cpu", SearchConfig(greedy=False, preview_temp=0.0, amp=False), rng=random.Random(sd)).decide(env, 0)
        assert r.index == r0.index

    # preview_temp=0.25 sharpens the Team Preview distribution (`max(probs)` strictly rises)
    s_sharp = MatrixSearcher(agent, "cpu", SearchConfig(greedy=False, preview_temp=0.25, amp=False), rng=random.Random(7))
    r_sharp = s_sharp.decide(env, 0)
    assert float(r_sharp.probs.max()) > float(r0.probs.max())
    assert abs(float(r_sharp.probs.sum()) - 1.0) < 1e-6
