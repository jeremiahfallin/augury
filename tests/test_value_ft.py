"""Unit tests for search-backed & off-policy value head calibration (`value_ft.py`)."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import ppk_py
import pytest
import torch

from ppokemon_rl import auxiliary
from ppokemon_rl.agent import AgentConfig, load_agent, make_agent, save_agent
from ppokemon_rl.arena import PolicyPlayer
from ppokemon_rl.search import MatrixSearcher, SearchConfig
from ppokemon_rl.teams import build_team_pool
from ppokemon_rl.value_ft import (
    MCRolloutLabeler,
    SRC_CHILD_MC,
    SRC_OFFPOLICY,
    SRC_SEARCH_TRAJ,
    SampleBuffer,
    _split_pairs_by_battle,
    _td_lambda_returns,
    collect_offpolicy_mc,
    collect_offpolicy_vec,
    collect_search_and_child_mc,
    train_value_ft,
)


def _tiny_xformer():
    torch.manual_seed(0)
    return make_agent(AgentConfig(
        arch="transformer", d_model=32, n_heads=4,
        prelude_layers=1, core_layers=1, loops=2, pair_dim=16,
        aux=auxiliary.HEADS,
    )).eval()


def _tiny_mlp():
    torch.manual_seed(1)
    return make_agent(AgentConfig(arch="mlp", hidden=64, pokemon_dim=32, aux=auxiliary.HEADS)).eval()


def test_td_lambda_and_strict_battle_split():
    # TD(lambda) with lambda=1 equals terminal z everywhere; lambda=0 equals next-step v (last=z)
    vals = [0.1, 0.2, 0.5]
    assert np.allclose(_td_lambda_returns(vals, 1.0, lam=1.0), [1.0, 1.0, 1.0])
    assert np.allclose(_td_lambda_returns(vals, 1.0, lam=0.0), [0.2, 0.5, 1.0])

    # Battle-ID split never puts the same battle in both train and val, and keeps pairs contiguous
    bids = np.repeat(np.arange(20, dtype=np.int32), 4)  # 20 battles, 2 pairs each = 80 samples
    srcs = np.where(bids < 12, SRC_OFFPOLICY, np.where(bids < 16, SRC_SEARCH_TRAJ, SRC_CHILD_MC)).astype(np.uint8)
    tr, va = _split_pairs_by_battle(bids, srcs, val_frac=0.2, seed=42)
    assert len(tr) > 0 and len(va) > 0
    assert (tr % 2 == 0).all() and (va % 2 == 0).all()
    tr_bids = set(bids[tr].tolist())
    va_bids = set(bids[va].tolist())
    assert tr_bids.isdisjoint(va_bids)
    # Stratified: every source present in val
    assert {int(srcs[p]) for p in va} == {SRC_OFFPOLICY, SRC_SEARCH_TRAJ, SRC_CHILD_MC}


def test_collect_streams_and_train_all_modes(tmp_path: Path):
    rng = random.Random(7)
    pool, _ = build_team_pool("meta", rng)
    agent = _tiny_xformer()
    mlp_opp = _tiny_mlp()
    ckpt_path = tmp_path / "base.pt"
    save_agent(ckpt_path, agent, engine_commit="test")

    dev = torch.device("cpu")
    buf = SampleBuffer()
    bid = 0

    # Stream A: perturbed self-play, built-in heuristic, AND mixed-arch legacy MLP opponent
    done_s, bid = collect_offpolicy_vec(
        buf, agent, agent, battles=4, team_pool=pool, device=dev, rng=rng,
        next_battle_id=bid, envs=2, threads=2, temp_me=1.2, perturb_opp=0.2, amp=False,
    )
    done_h, bid = collect_offpolicy_vec(
        buf, agent, "simple_heuristics", battles=4, team_pool=pool, device=dev, rng=rng,
        next_battle_id=bid, envs=2, threads=2, perturb_me=0.1, amp=False,
    )
    done_m, bid = collect_offpolicy_vec(
        buf, agent, mlp_opp, battles=4, team_pool=pool, device=dev, rng=rng,
        next_battle_id=bid, envs=2, threads=2, amp=False,
    )
    assert done_s == 4 and done_h == 4 and done_m == 4
    n_stream_a = len(buf)
    assert n_stream_a >= 16 and n_stream_a % 2 == 0

    # Verify rows copied out of StructuredBuffers are NOT aliased to the last turn
    data_a = buf.to_dict()
    turns_col = data_a["field"][:, 0]
    assert len(np.unique(turns_col)) >= 2

    # Stream B + C: search-backed trajectories + MC-4 search-child rollouts
    scfg = SearchConfig(
        top_k=4, opp_top_k=4, seeds=4, worlds=2, crn=True,
        search_preview=False, threads=2, amp=False,
    )
    searcher = MatrixSearcher(agent, dev, scfg, rng=random.Random(10))
    base_player = PolicyPlayer(agent, dev, greedy=False, amp=False)
    mc_labeler = MCRolloutLabeler(agent, dev, rollouts=4, threads=2, amp=False, rng=random.Random(11))
    c2_done, bid = collect_offpolicy_mc(
        buf, base_player, mc_labeler,
        positions=4, team_pool=pool, opp_players=[base_player],
        rng=rng, next_battle_id=bid, samples_per_battle=2, verbose=False,
    )
    assert c2_done == 4

    s_done, c_pairs, bid = collect_search_and_child_mc(
        buf, searcher, base_player, mc_labeler,
        battles=3, team_pool=pool, opp_players=[base_player],
        rng=rng, next_battle_id=bid, children_per_battle=2, verbose=False,
    )
    assert s_done >= 2
    assert c_pairs >= 1

    data = buf.to_dict()
    assert len(data["target"]) % 2 == 0
    assert (data["source"] == SRC_OFFPOLICY).any()
    assert (data["source"] == SRC_SEARCH_TRAJ).any()
    assert (data["source"] == SRC_CHILD_MC).any()
    # Targets are exact antisymmetric pairs in [-1, 1]
    assert np.allclose(data["target"][0::2] + data["target"][1::2], 0.0, atol=1e-6)
    assert np.all(np.abs(data["target"]) <= 1.0)

    # Train all three modes (`head`, `trunk-kl`, `critic-only`) and verify saved checkpoints
    for mode in ("head", "trunk-kl", "critic-only"):
        out_m = tmp_path / f"ft_{mode}"
        summary = train_value_ft(
            ckpt_path, data, out_m, mode=mode, device=dev,
            epochs=2, batch_pairs=16, source_weights=(0.5, 2.0, 4.0),
            val_focus="mc", val_frac=0.25, seed=3, amp=False,
        )
        best_pt = Path(summary["best_path"])
        assert best_pt.is_file()
        loaded, info = load_agent(best_pt, dev)
        assert info["value_ft_mode"] == mode
        if mode == "head":
            # Policy head & trunk weights must be 100% unchanged!
            assert summary["best"]["pol_mse"] < 1e-10
        # Verify decoupled value_agent works seamlessly in MatrixSearcher
        if mode == "critic-only":
            dec_searcher = MatrixSearcher(agent, dev, scfg, rng=random.Random(99), value_agent=loaded)
            env = ppk_py.Env("1,2,3,4", pool.team(0), pool.team(1))
            env.step(env.legal_choices(0)[0], env.legal_choices(1)[0])
            res = dec_searcher.decide(env, 0)
            assert res.choice in env.legal_choices(0)
            assert np.isfinite(res.value)
