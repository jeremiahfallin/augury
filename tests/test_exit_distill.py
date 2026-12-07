"""Unit tests for AlphaZero / ReBeL Search-Policy Distillation (`exit_distill.py` / `ppk-exit`)."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import ppk_py
import torch

from ppokemon_rl import auxiliary
from ppokemon_rl.agent import AgentConfig, load_agent, make_agent, save_agent
from ppokemon_rl.arena import PolicyPlayer
from ppokemon_rl.exit_distill import (
    SRC_SELF_SEARCH,
    SRC_VS_BUILTIN,
    SRC_VS_CKPT,
    SearchNashBuffer,
    collect_anchor_rollout,
    collect_search_nash,
    merge_datasets,
    train_exit_distill,
)
from ppokemon_rl.search import MatrixSearcher, SearchConfig
from ppokemon_rl.teams import build_team_pool


def _tiny_xformer():
    torch.manual_seed(0)
    return make_agent(AgentConfig(
        arch="transformer", d_model=32, n_heads=4,
        prelude_layers=1, core_layers=1, loops=2, pair_dim=16,
        aux=auxiliary.HEADS,
    )).eval()


def test_search_result_exposes_unpruned_nash_probs():
    rng = random.Random(5)
    pool, _ = build_team_pool("meta", rng)
    agent = _tiny_xformer()
    scfg = SearchConfig(
        top_k=4, opp_top_k=4, seeds=4, worlds=2, crn=True,
        min_prob=0.12, temp=0.5, threads=2, amp=False,
    )
    searcher = MatrixSearcher(agent, "cpu", scfg, rng=random.Random(6))
    env = ppk_py.Env("1,2,3,4", pool.team(0), pool.team(1))
    env.step(env.legal_choices(0)[0], env.legal_choices(1)[0])
    res = searcher.decide(env, 0)
    assert res.nash_probs is not None
    assert len(res.nash_probs) == len(res.candidates)
    assert np.isclose(res.nash_probs.sum(), 1.0, atol=1e-5)
    assert np.all(res.nash_probs >= 0.0)
    assert res.raw_value is not None
    assert -1.0 <= res.raw_value <= 1.0


def test_search_result_raw_value_removes_pikl_bias():
    rng = random.Random(21)
    pool, _ = build_team_pool("meta", rng)
    agent = _tiny_xformer()
    scfg_pikl = SearchConfig(
        top_k=4, opp_top_k=4, seeds=4, worlds=2, crn=True,
        prior_bonus=0.05, prior_floor=0.002, min_prob=0.12, temp=0.5, threads=2, amp=False,
    )
    searcher = MatrixSearcher(agent, "cpu", scfg_pikl, rng=random.Random(22))
    env = ppk_py.Env("11,12,13,14", pool.team(0), pool.team(1))
    env.step(env.legal_choices(0)[0], env.legal_choices(1)[0])
    res = searcher.decide(env, 0)
    assert res.raw_value is not None
    assert -1.0 <= res.raw_value <= 1.0
    # PiKL term is prior_bonus * log(prior) <= 0, so unpenalized raw_value must be strictly higher than penalized value.
    if len(res.candidates) > 1:
        assert res.raw_value > res.value + 1e-4

    scfg_zero = SearchConfig(
        top_k=4, opp_top_k=4, seeds=4, worlds=2, crn=True,
        prior_bonus=0.0, min_prob=0.12, temp=0.5, threads=2, amp=False,
    )
    res0 = MatrixSearcher(agent, "cpu", scfg_zero, rng=random.Random(22)).decide(env, 0)
    assert res0.raw_value is not None
    assert np.isclose(res0.raw_value, np.clip(res0.value, -1.0, 1.0), atol=1e-6)


def test_collect_merge_and_train_exit_distill(tmp_path: Path):
    rng = random.Random(17)
    pool, _ = build_team_pool("meta", rng)
    agent = _tiny_xformer()
    ckpt_path = tmp_path / "base.pt"
    save_agent(ckpt_path, agent, engine_commit="test")

    dev = torch.device("cpu")
    scfg = SearchConfig(
        top_k=4, opp_top_k=4, seeds=4, worlds=2, crn=True,
        determinize=True, determinize_spreads=True, belief_tracking=True,
        depth2_max_alive=2, depth2_cells=2, depth2_k=3, depth2_seeds=2,
        search_preview=False, threads=2, amp=False,
    )
    searcher = MatrixSearcher(agent, dev, scfg, rng=random.Random(18))
    opp_player = PolicyPlayer(agent, "cpu", greedy=False, amp=False)

    # Collect two separate shards to test CSR packing + disjoint battle-ID merging
    buf1 = SearchNashBuffer()
    b1, _ = collect_search_nash(
        buf1, searcher, battles=4, team_pool=pool, opp_players=[opp_player],
        rng=random.Random(101), self_frac=0.5, ckpt_frac=0.25, verbose=False,
    )
    buf2 = SearchNashBuffer()
    b2, _ = collect_search_nash(
        buf2, searcher, battles=4, team_pool=pool, opp_players=[opp_player],
        rng=random.Random(102), self_frac=0.5, ckpt_frac=0.25, verbose=False,
    )
    assert b1 == 4 and b2 == 4
    d1, d2 = buf1.to_dict(), buf2.to_dict()
    merged = merge_datasets([d1, d2])

    assert len(merged["v_target"]) == len(d1["v_target"]) + len(d2["v_target"])
    assert len(merged["v_target"]) >= 12
    assert len(np.unique(merged["battle_id"])) == len(np.unique(d1["battle_id"])) + len(np.unique(d2["battle_id"]))
    assert int(merged["comp_off"][-1]) == len(merged["comp_flat"])
    assert int(merged["cand_off"][-1]) == len(merged["cand_idx_flat"])
    assert int(merged["opp_comp_off"][-1]) == len(merged["opp_comp_flat"])
    # Must contain search-vs-search, non-zero real battle outcomes (catching env.winner string vs int), and opp actions
    assert (merged["source"] == SRC_SELF_SEARCH).any()
    assert (merged["z_outcome"][merged["source"] == SRC_SELF_SEARCH] != 0.0).any()
    assert (merged["opp_action_idx"] >= 0).any()
    assert np.all(np.abs(merged["v_target"]) <= 1.0)

    # Collect small anchor rollout (Team Preview + Move + aux targets)
    anchor = collect_anchor_rollout(
        agent, device=dev, teams="meta", rng=random.Random(200),
        envs=4, rounds=6, threads=2, amp=False,
    )
    assert len(anchor) >= 8

    # Train ExIt distillation with Search v4 target sharpening and verify held-out Nash KL decreases cleanly
    out_dir = tmp_path / "exit_run"
    summary = train_exit_distill(
        ckpt_path, merged, out_dir,
        device=dev, epochs=4, batch_size=8, lr=2e-3, lr_end=2e-4,
        target_min_prob=0.12, target_temp=0.5,
        kl_coef=0.1, vf_coef=0.5, opp_coef=0.3, anchor_coef=0.3,
        anchor_rollout=anchor, val_frac=0.25, seed=9, amp=False,
    )
    best_pt = Path(summary["best_path"])
    assert best_pt.is_file()
    assert summary["best"]["nash_kl"] <= summary["baseline"]["nash_kl"]
    loaded, info = load_agent(best_pt, dev)
    assert info["exit_source"] == str(ckpt_path)

    # Verify distilled checkpoint works cleanly in MatrixSearcher
    sr_new = MatrixSearcher(loaded, dev, scfg, rng=random.Random(99))
    env = ppk_py.Env("7,8,9,10", pool.team(0), pool.team(1))
    env.step(env.legal_choices(0)[0], env.legal_choices(1)[0])
    res = sr_new.decide(env, 0)
    assert res.choice in env.legal_choices(0)
    assert np.isfinite(res.value)

    # Also test multi-round replay buffer with reverse KL, v_search target, and replay_val_weight=0.0
    rep_dir = tmp_path / "exit_replay_run"
    rep_summary = train_exit_distill(
        ckpt_path, d1, rep_dir,
        device=dev, epochs=3, batch_size=8, lr=2e-3, lr_end=2e-4,
        target_min_prob=0.12, target_temp=0.5,
        kl_coef=0.1, kl_mode="reverse", value_key="v_search",
        vf_coef=0.5, opp_coef=0.3, anchor_coef=0.2,
        anchor_rollout=anchor, replay_data=d2, replay_weight=0.4, replay_val_weight=0.0,
        val_frac=0.25, seed=11, amp=False,
    )
    assert rep_summary["replay_samples"] == len(d2["v_target"])
    assert rep_summary["best"]["nash_kl"] <= rep_summary["baseline"]["nash_kl"]
    assert rep_summary["best"]["entropy"] >= 0.0


def test_cts_exit_collect_anchor_and_train_preserves_belief_heads(tmp_path: Path):
    torch.manual_seed(0)
    cts_agent = make_agent(AgentConfig(
        arch="transformer", d_model=32, n_heads=4,
        prelude_layers=1, core_layers=1, loops=2, pair_dim=16,
        aux=auxiliary.parse_heads("all,cts"), cts=True,
    )).eval()
    ckpt_path = tmp_path / "cts_base.pt"
    save_agent(ckpt_path, cts_agent, engine_commit="test")

    dev = torch.device("cpu")
    pool, _ = build_team_pool("meta", random.Random(71))
    scfg = SearchConfig(
        top_k=3, opp_top_k=3, seeds=4, worlds=2, crn=True,
        determinize=True, determinize_spreads=True, belief_tracking=True,
        cts=True, cts_prior="none", search_preview=False, threads=2, amp=False,
    )
    searcher = MatrixSearcher(cts_agent, dev, scfg, rng=random.Random(72))
    opp_player = PolicyPlayer(cts_agent, "cpu", greedy=False, amp=False)

    buf = SearchNashBuffer()
    b_done, _ = collect_search_nash(
        buf, searcher, battles=4, team_pool=pool, opp_players=[opp_player],
        rng=random.Random(73), self_frac=0.5, ckpt_frac=0.25, verbose=False,
    )
    assert b_done == 4 and len(buf) >= 6
    data = buf.to_dict()
    # CTS observations must have unrevealed foe moves/items/abilities masked to 0
    assert (data["mon_ids"][:, 6:12, 1:7] == 0).mean() > 0.50

    anchor = collect_anchor_rollout(
        cts_agent, device=dev, teams="mix", rng=random.Random(74),
        envs=4, rounds=6, threads=2, amp=False, meta_frac=0.5, mutate_frac=0.5, pool_size=32, cts=True,
    )
    assert len(anchor) >= 8
    assert anchor.targets is not None and anchor.targets.foe_item is not None
    assert anchor.targets.foe_ability is not None and anchor.targets.foe_moves is not None

    out_dir = tmp_path / "exit_cts"
    before_mv = cts_agent.aux["foe_moves"].weight.detach().clone()
    summary = train_exit_distill(
        ckpt_path, data, out_dir,
        device=dev, epochs=3, batch_size=8, lr=2e-3, lr_end=2e-4,
        target_temp=0.5, kl_coef=0.2, vf_coef=0.5, opp_coef=0.3,
        anchor_coef=0.5, aux_coef=0.25, anchor_rollout=anchor,
        val_frac=0.25, seed=75, amp=False,
    )
    loaded, _ = load_agent(summary["best_path"], dev)
    assert loaded.cts is True
    assert set(loaded.aux.keys()) == set(auxiliary.ALL_HEADS.keys())
    # CTS belief heads must stay finite and receive real anchor gradients!
    assert torch.isfinite(loaded.aux["foe_moves"].weight).all()
    assert not torch.allclose(loaded.aux["foe_moves"].weight, before_mv)
