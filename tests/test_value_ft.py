"""Unit tests for search-backed & off-policy value head calibration (`value_ft.py`)."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import ppk_py
import torch

from ppokemon_rl import auxiliary
from ppokemon_rl.agent import AgentConfig, load_agent, make_agent, save_agent
from ppokemon_rl.arena import PolicyPlayer
from ppokemon_rl.search import MatrixSearcher, SearchConfig
from ppokemon_rl.structured import (
    MON_KNOWN_COL,
    MON_STAT_SLICE,
    StructuredObs,
    inject_world_stats,
    observe_env_structured,
)
from ppokemon_rl.teams import build_team_pool
from ppokemon_rl.value_ft import (
    SRC_CHILD_MC,
    SRC_OFFPOLICY,
    SRC_SEARCH_TRAJ,
    MCRolloutLabeler,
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


def test_inject_world_stats_exact_and_non_mutating():
    rng = random.Random(19)
    pool, _ = build_team_pool("meta", rng)
    env = ppk_py.Env("3,4,5,6", pool.team(0), pool.team(1))

    def _pair(e: ppk_py.Env):
        f0 = np.frombuffer(e.observation_array(0), dtype=np.float32).copy()
        f1 = np.frombuffer(e.observation_array(1), dtype=np.float32).copy()
        return observe_env_structured(e, 0, f0), observe_env_structured(e, 1, f1)

    # Check both Team Preview (all 6 foes known) and Turn 1 (2 active foes known, 4 hidden)
    for stage in ("tp", "t1"):
        if stage == "t1":
            env.step(env.legal_choices(0)[0], env.legal_choices(1)[0])
        o0, o1 = _pair(env)
        orig_feats = o0.mon_feats.copy()

        # Single-frame NumPy vs batched PyTorch must match bit-for-bit
        inj_np = inject_world_stats(o0, o1)
        inj_t = inject_world_stats(
            StructuredObs.stack([o0]).to("cpu"),
            StructuredObs.stack([o1]).to("cpu"),
        )
        assert np.array_equal(o0.mon_feats, orig_feats)  # non-mutating
        assert np.allclose(inj_np.mon_feats, inj_t.mon_feats[0].numpy(), atol=1e-6)

        known_foe = o0.mon_feats[6:12, MON_KNOWN_COL] > 0.5
        if stage == "tp":
            assert known_foe.sum() == 6
        else:
            assert known_foe.sum() == 2

        # Every known foe row must match the exact stored_stats of that species in o1's own rows
        opp_sp_to_stats = {
            int(o1.mon_ids[k, 0]): o1.mon_feats[k, MON_STAT_SLICE]
            for k in range(6)
        }
        for j in range(6):
            row = 6 + j
            if known_foe[j]:
                sp = int(o0.mon_ids[row, 0])
                assert np.allclose(inj_np.mon_feats[row, MON_STAT_SLICE], opp_sp_to_stats[sp])
                assert inj_np.mon_feats[row, MON_STAT_SLICE].sum() > 100.0
            else:
                assert np.all(inj_np.mon_feats[row, MON_STAT_SLICE] == 0.0)

        # Jitter perturbs ONLY known foe stat cols (never own rows or unknown rows) and stays >= 1
        gen = torch.Generator(device="cpu").manual_seed(123)
        inj_jit = inject_world_stats(
            StructuredObs.stack([o0]).to("cpu"),
            StructuredObs.stack([o1]).to("cpu"),
            jitter_std=5.0,
            generator=gen,
        ).mon_feats[0].numpy()
        assert np.array_equal(inj_jit[0:6], orig_feats[0:6])
        for j in range(6):
            row = 6 + j
            if known_foe[j]:
                assert not np.allclose(inj_jit[row, MON_STAT_SLICE], inj_np.mon_feats[row, MON_STAT_SLICE])
                assert np.all(inj_jit[row, MON_STAT_SLICE] >= 1.0)
            else:
                assert np.all(inj_jit[row, MON_STAT_SLICE] == 0.0)


def test_vworld_training_autodetect_and_honest_search(tmp_path: Path):
    rng = random.Random(23)
    pool, _ = build_team_pool("meta", rng)
    agent = _tiny_xformer()
    ckpt_path = tmp_path / "base.pt"
    save_agent(ckpt_path, agent, engine_commit="test")

    dev = torch.device("cpu")
    buf = SampleBuffer()
    base_player = PolicyPlayer(agent, dev, greedy=False, amp=False)
    mc_labeler = MCRolloutLabeler(agent, dev, rollouts=4, threads=2, amp=False, rng=random.Random(24))
    c2_done, _ = collect_offpolicy_mc(
        buf, base_player, mc_labeler,
        positions=6, team_pool=pool, opp_players=[base_player],
        rng=rng, next_battle_id=0, samples_per_battle=2, spread_aug_prob=0.5, verbose=False,
    )
    assert c2_done == 6
    data = buf.to_dict()

    # Train V_world critic-only with world_stats=True and stat jitter; also verify Epoch 0 has ZERO shock!
    out_blind = tmp_path / "blind_ref"
    sum_blind = train_value_ft(
        ckpt_path, data, out_blind, mode="critic-only", device=dev,
        epochs=0, batch_pairs=4, val_frac=0.34, seed=5, amp=False,
        world_stats=False,
    )
    out_w = tmp_path / "vworld"
    summary = train_value_ft(
        ckpt_path, data, out_w, mode="critic-only", device=dev,
        epochs=3, batch_pairs=4, val_frac=0.34, seed=5, amp=False,
        lr_head=1e-2, lr_trunk=1e-4,
        world_stats=True, world_stat_jitter=3.0,
    )
    assert summary["world_stats"] is True
    assert abs(summary["baseline"]["wmse_target"] - sum_blind["baseline"]["wmse_target"]) < 1e-5
    vworld_agent, vworld_info = load_agent(summary["best_path"], dev)
    assert vworld_info["world_stats"] is True
    assert vworld_agent.config.world_stats is True
    assert getattr(vworld_agent, "world_stats", False) is True
    assert vworld_agent.world_stat_proj is not None

    # Base checkpoint stays blind (world_stats=False)
    base_loaded, base_info = load_agent(ckpt_path, dev)
    assert getattr(base_loaded, "world_stats", False) is False
    assert base_info.get("world_stats", False) is False

    scfg = SearchConfig(
        top_k=4, opp_top_k=4, seeds=4, worlds=2, crn=True,
        determinize=True, determinize_spreads=True, belief_tracking=True,
        search_preview=False, threads=2, amp=False,
    )
    searcher_a = MatrixSearcher(base_loaded, dev, scfg, rng=random.Random(314), value_agent=vworld_agent)
    searcher_b = MatrixSearcher(base_loaded, dev, scfg, rng=random.Random(314), value_agent=vworld_agent)
    assert searcher_a.value_world_stats is True

    # 100% HONESTY PROOF: changing hidden opponent spreads on the true battle env must produce
    # bit-identical Search v4 + V_world decisions because V_world ONLY sees belief-sampled worlds!
    env_a = ppk_py.Env("11,12,13,14", pool.team(0), pool.team(1))
    env_a.step(env_a.legal_choices(0)[0], env_a.legal_choices(1)[0])
    env_b = env_a.clone()
    env_b.set_spreads(1, [{"evs": [32, 0, 32, 0, 2, 0], "plus": "def", "minus": "spe"} for _ in range(6)])

    res_a = searcher_a.decide(env_a, side=0)
    res_b = searcher_b.decide(env_b, side=0)
    assert res_a.choice == res_b.choice
    assert np.allclose(res_a.probs, res_b.probs, atol=1e-6)
    assert abs(res_a.value - res_b.value) < 1e-6
    assert np.allclose(res_a.payoff_matrix, res_b.payoff_matrix, atol=1e-6)

    # Confirm V_world ACTUALLY reads the world's sampled stats (unlike a blind critic)
    env_fast = env_a.clone()
    env_slow = env_a.clone()
    env_fast.set_spreads(1, [{"evs": [0, 32, 0, 2, 0, 32], "plus": "spe", "minus": "def"} for _ in range(6)])
    env_slow.set_spreads(1, [{"evs": [32, 0, 32, 0, 2, 0], "plus": "def", "minus": "spe"} for _ in range(6)])
    scfg_fixed = SearchConfig(
        top_k=2, opp_top_k=2, seeds=2, worlds=1, crn=True,
        determinize=False, determinize_spreads=False, belief_tracking=False,
        threads=2, amp=False,
    )
    s_fast = MatrixSearcher(base_loaded, dev, scfg_fixed, rng=random.Random(7), value_agent=vworld_agent)
    s_slow = MatrixSearcher(base_loaded, dev, scfg_fixed, rng=random.Random(7), value_agent=vworld_agent)
    r_fast = s_fast.decide(env_fast, side=0)
    r_slow = s_slow.decide(env_slow, side=0)
    assert not np.allclose(r_fast.payoff_matrix, r_slow.payoff_matrix, atol=1e-6)


def test_cts_value_ft_streams_and_critic_only(tmp_path: Path):
    torch.manual_seed(0)
    cts_agent = make_agent(AgentConfig(
        arch="transformer", d_model=32, n_heads=4,
        prelude_layers=1, core_layers=1, loops=2, pair_dim=16,
        aux=auxiliary.parse_heads("all,cts"), cts=True,
    )).eval()
    ckpt_path = tmp_path / "cts_base.pt"
    save_agent(ckpt_path, cts_agent, engine_commit="test")

    rng = random.Random(51)
    pool, _ = build_team_pool("mix", rng, mutate_frac=0.5, pool_size=32, meta_frac=0.5)
    dev = torch.device("cpu")
    buf = SampleBuffer()
    bid = 0

    done_a, bid = collect_offpolicy_vec(
        buf, cts_agent, cts_agent, battles=4, team_pool=pool, device=dev, rng=rng,
        next_battle_id=bid, envs=2, threads=2, amp=False, cts=True,
    )
    assert done_a == 4
    base_player = PolicyPlayer(cts_agent, dev, greedy=False, amp=False)
    mc_labeler = MCRolloutLabeler(cts_agent, dev, rollouts=4, threads=2, amp=False, rng=random.Random(52), cts=True)
    c2_done, bid = collect_offpolicy_mc(
        buf, base_player, mc_labeler,
        positions=4, team_pool=pool, opp_players=[base_player],
        rng=rng, next_battle_id=bid, samples_per_battle=2, cts=True, verbose=False,
    )
    assert c2_done == 4

    scfg = SearchConfig(
        top_k=3, opp_top_k=3, seeds=4, worlds=2, crn=True,
        cts=True, cts_prior="none", search_preview=False, threads=2, amp=False,
    )
    searcher = MatrixSearcher(cts_agent, dev, scfg, rng=random.Random(53))
    s_done, c_pairs, bid = collect_search_and_child_mc(
        buf, searcher, base_player, mc_labeler,
        battles=3, team_pool=pool, opp_players=[base_player],
        rng=rng, next_battle_id=bid, children_per_battle=2, verbose=False,
    )
    assert s_done >= 2 and c_pairs >= 1

    data = buf.to_dict()
    assert len(data["target"]) % 2 == 0
    # Strict CTS masking: most foe item/ability/move entries must stay 0 (unrevealed)
    assert (data["mon_ids"][:, 6:12, 1:7] == 0).mean() > 0.50

    out_c = tmp_path / "vcal_cts"
    summary = train_value_ft(
        ckpt_path, data, out_c, mode="critic-only", device=dev,
        epochs=2, batch_pairs=8, val_focus="mc", val_frac=0.25, seed=54, amp=False,
    )
    loaded, info = load_agent(summary["best_path"], dev)
    assert loaded.cts is True
    assert info["value_ft_mode"] == "critic-only"
    dec_searcher = MatrixSearcher(cts_agent, dev, scfg, rng=random.Random(55), value_agent=loaded)
    env = ppk_py.Env("5,6,7,8", pool.team(0), pool.team(1))
    env.step(env.legal_choices(0)[0], env.legal_choices(1)[0])
    res = dec_searcher.decide(env, 0)
    assert res.choice in env.legal_choices(0) and np.isfinite(res.value)
