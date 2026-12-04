"""Unit tests for multi-architecture League bucketing and online DAgger distillation."""

from __future__ import annotations

import random

import numpy as np
import torch

from ppokemon_rl.agent import AgentConfig, make_agent, save_agent
from ppokemon_rl.arena import Arena, PolicyPlayer
from ppokemon_rl.auxiliary import parse_heads
from ppokemon_rl.distill import DistillConfig, _build_rollout_arena, distill_update
from ppokemon_rl.league import League
from ppokemon_rl.ppo import Config as PPOConfig
from ppokemon_rl.ppo import collect, load_resume, make_arena


def _small_xformer(d_model: int, n_heads: int, loops: int, pair_dim: int = 16):
    return make_agent(AgentConfig(
        arch="transformer",
        d_model=d_model,
        n_heads=n_heads,
        prelude_layers=1,
        core_layers=1,
        loops=loops,
        pair_dim=pair_dim,
        aux=parse_heads("all"),
    )).eval()


def test_league_multi_arch_bucketing_in_arena():
    """League must seamlessly vmap snapshots with different widths/pair_dims/loops in one Arena."""
    torch.manual_seed(0)
    rng = random.Random(1)
    small_a = _small_xformer(d_model=48, n_heads=4, loops=1, pair_dim=16)
    small_b = _small_xformer(d_model=48, n_heads=4, loops=1, pair_dim=16)
    wide_a = _small_xformer(d_model=64, n_heads=4, loops=2, pair_dim=24)

    league = League("cpu", size=6, exploiter_size=4)
    s0 = league.add(small_a, "seed_exp002_u100", role="main")
    s1 = league.add(small_b, "seed_exp002_exp1", role="exploiter")
    s2 = league.add(wide_a, "update_0000", role="main")

    assert len(league._groups) == 2
    assert s0.group == s1.group
    assert s0.group != s2.group
    assert [s0.row, s1.row, s2.row] == [0, 1, 0]

    # Run a real Arena with wide learner playing against BOTH arch buckets in the same League
    learner = PolicyPlayer(wide_a, "cpu")
    cfg = PPOConfig(
        device="cpu", amp=False, envs=6, rounds=32, threads=2,
        opponent="league", league_frac=1.0,
    )
    arena = make_arena(cfg, learner, rng, league)
    roll, stats = collect(arena, learner, cfg)
    assert len(roll) > 0
    assert stats["panics"] == 0
    assert sum(m.games for m in league.members) > 0


def test_distill_update_reduces_kl_and_resumes_cleanly(tmp_path):
    """Distilling a small d=48 teacher into a wider d=64 student reduces KL and saves PPO-resumable weights."""
    torch.manual_seed(2)
    rng = random.Random(3)
    teacher = _small_xformer(d_model=48, n_heads=4, loops=1, pair_dim=16).requires_grad_(False)
    # Sharpen random teacher heads so its policy is non-uniform (like a trained teacher)
    with torch.no_grad():
        for head in (teacher.move_base, teacher.switch_head[-1], teacher.preview_head[-1]):
            head.weight.mul_(40.0)
            if head.bias is not None:
                head.bias.normal_(0.0, 1.0)
    student = _small_xformer(d_model=64, n_heads=4, loops=2, pair_dim=24)

    dcfg = DistillConfig(
        device="cpu", amp=False, envs=4, rounds=12, threads=2,
        teams="random", mutate_frac=0.0, epochs=1, minibatch=128, lr=3e-3,
    )
    t_player = PolicyPlayer(teacher, "cpu")
    s_player = PolicyPlayer(student, "cpu")
    arena = _build_rollout_arena(dcfg, t_player, t_player, False, None, rng)
    ccfg = PPOConfig(device="cpu", amp=False, envs=4, rounds=12, threads=2)
    roll, _ = collect(arena, t_player, ccfg, update_league_stats=False)
    assert len(roll) > 0

    opt = torch.optim.AdamW(student.parameters(), lr=dcfg.lr)
    first = distill_update(student, teacher, opt, roll, dcfg)
    assert np.isfinite(first["kl"]) and first["kl"] >= 0.0
    assert np.isfinite(first["val_mse"])
    for _ in range(4):
        last = distill_update(student, teacher, opt, roll, dcfg)
    assert last["kl"] < first["kl"], f"expected KL to drop: {first['kl']:.4f} -> {last['kl']:.4f}"

    # Verify DAgger mode (student actor vs teacher) also collects & updates cleanly
    arena_d = _build_rollout_arena(dcfg, s_player, t_player, True, None, rng, prev_field=arena.field)
    roll_d, _ = collect(arena_d, s_player, ccfg, update_league_stats=False)
    res_d = distill_update(student, teacher, opt, roll_d, dcfg)
    assert np.isfinite(res_d["kl"])

    # Verify saved weights-only checkpoint resumes cleanly into PPO with fresh optimizer
    ckpt = tmp_path / "best.pt"
    save_agent(ckpt, student, engine_commit="test", run="kd-test", update=0)
    fresh = _small_xformer(d_model=64, n_heads=4, loops=2, pair_dim=24)
    fresh_opt = torch.optim.Adam(fresh.parameters(), lr=1e-4)
    info = load_resume(ckpt, fresh, fresh_opt, "cpu")
    assert info["optimizer"] is False
    for p1, p2 in zip(student.parameters(), fresh.parameters()):
        assert torch.equal(p1, p2)
