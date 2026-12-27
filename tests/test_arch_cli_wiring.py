"""Tests for `--event-age-emb` CLI wiring, config propagation, League bucketing, and PPO/distill smoke checks."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch

from ppokemon_rl import auxiliary
from ppokemon_rl.agent import AgentConfig, make_agent, save_agent
from ppokemon_rl.arena import Arena, PolicyPlayer
from ppokemon_rl.distill import (
    DistillConfig,
    _build_rollout_arena,
    build_student_config,
    distill_update,
)
from ppokemon_rl.distill import parse_args as distill_parse_args
from ppokemon_rl.league import League, _arch_key
from ppokemon_rl.ppo import Config as PPOConfig
from ppokemon_rl.ppo import (
    build_agent_config,
    build_priv_critic_config,
    collect,
    load_resume,
    make_adam,
    ppo_update,
)
from ppokemon_rl.ppo import parse_args as ppo_parse_args


def _small_xformer_cfg(*, event_age_emb: bool = False, aux: dict | None = None) -> AgentConfig:
    return AgentConfig(
        arch="transformer",
        d_model=32,
        n_heads=4,
        prelude_layers=1,
        core_layers=1,
        postlude_layers=0,
        loops=1,
        pair_dim=8,
        aux=aux if aux is not None else auxiliary.HEADS,
        event_age_emb=event_age_emb,
    )


def test_ppo_parse_args_and_config_propagation(monkeypatch):
    monkeypatch.setattr("sys.argv", ["ppk-train", "--arch", "transformer"])
    cfg_def = ppo_parse_args()
    assert cfg_def.event_age_emb is False
    assert build_agent_config(cfg_def).event_age_emb is False
    assert build_priv_critic_config(cfg_def).event_age_emb is False

    monkeypatch.setattr("sys.argv", ["ppk-train", "--arch", "transformer", "--event-age-emb"])
    cfg_on = ppo_parse_args()
    assert cfg_on.event_age_emb is True
    assert build_agent_config(cfg_on).event_age_emb is True
    assert build_priv_critic_config(cfg_on).event_age_emb is True

    monkeypatch.setattr("sys.argv", ["ppk-train", "--arch", "transformer", "--no-event-age-emb"])
    assert ppo_parse_args().event_age_emb is False

    # Rejected on flat MLP architecture
    monkeypatch.setattr("sys.argv", ["ppk-train", "--arch", "mlp", "--event-age-emb"])
    with pytest.raises(SystemExit):
        ppo_parse_args()


def test_distill_parse_args_and_config_propagation(tmp_path: Path, monkeypatch):
    teacher_ckpt = tmp_path / "teacher.pt"
    teacher_ckpt.write_bytes(b"placeholder")

    monkeypatch.setattr("sys.argv", ["ppk-distill", "--teacher", str(teacher_ckpt)])
    cfg_def = distill_parse_args()
    assert cfg_def.event_age_emb is False
    assert build_student_config(cfg_def).event_age_emb is False

    monkeypatch.setattr("sys.argv", ["ppk-distill", "--teacher", str(teacher_ckpt), "--event-age-emb"])
    cfg_on = distill_parse_args()
    assert cfg_on.event_age_emb is True
    assert build_student_config(cfg_on).event_age_emb is True

    monkeypatch.setattr("sys.argv", ["ppk-distill", "--teacher", str(teacher_ckpt), "--arch", "mlp", "--event-age-emb"])
    with pytest.raises(SystemExit):
        distill_parse_args()


def test_load_resume_event_age_emb_compat_and_mismatch_guard(tmp_path: Path):
    torch.manual_seed(0)
    old_agent = make_agent(_small_xformer_cfg(event_age_emb=False, aux={}))
    old_ckpt = tmp_path / "legacy.pt"
    save_agent(old_ckpt, old_agent, update=5, run="legacy")
    # Simulate a pre-event_age_emb checkpoint missing the key in `agent_config`
    raw = torch.load(old_ckpt, map_location="cpu", weights_only=False)
    raw["agent_config"].pop("event_age_emb", None)
    torch.save(raw, old_ckpt)

    # Resuming legacy checkpoint into event_age_emb=False works cleanly
    dst_false = make_agent(_small_xformer_cfg(event_age_emb=False, aux={}))
    info = load_resume(old_ckpt, dst_false, make_adam(dst_false.parameters(), 1e-4, "cpu"), "cpu")
    assert info["update"] == 5

    # Resuming legacy (False) checkpoint into event_age_emb=True fails loudly
    dst_true = make_agent(_small_xformer_cfg(event_age_emb=True, aux={}))
    with pytest.raises(SystemExit):
        load_resume(old_ckpt, dst_true, make_adam(dst_true.parameters(), 1e-4, "cpu"), "cpu")

    # Resuming event_age_emb=True checkpoint into event_age_emb=True succeeds
    new_ckpt = tmp_path / "age_emb.pt"
    save_agent(new_ckpt, dst_true, update=9, run="age_emb")
    dst_true2 = make_agent(_small_xformer_cfg(event_age_emb=True, aux={}))
    info2 = load_resume(new_ckpt, dst_true2, make_adam(dst_true2.parameters(), 1e-4, "cpu"), "cpu")
    assert info2["update"] == 9


def test_league_mixes_event_age_emb_false_and_true_snapshots_safely():
    torch.manual_seed(0)
    a_off = make_agent(_small_xformer_cfg(event_age_emb=False, aux={}))
    a_on = make_agent(_small_xformer_cfg(event_age_emb=True, aux={}))
    a_on.load_state_dict(a_off.state_dict())

    assert _arch_key(a_off) != _arch_key(a_on)

    league = League("cpu", size=8, compile=False)
    s_off = league.add(a_off, "legacy_off", role="main", restack=False)
    s_on = league.add(a_on, "new_on", role="main", restack=True)
    assert s_off.group != s_on.group
    assert len(league._groups) == 2

    # Play both snapshots simultaneously in one Arena round to verify act_vec across both buckets
    rng = random.Random(7)
    arena = Arena(4, lambda k: (s_off, s_on) if k % 2 == 0 else (s_on, s_off), rng, max_decisions=40, threads=1)
    for _ in range(6):
        acted, _ = arena.round()
        assert len(acted) > 0


def test_mini_ppo_and_distill_smoke_with_event_age_emb():
    torch.manual_seed(0)
    cfg = PPOConfig(
        device="cpu", amp=False, compile=False,
        arch="transformer", d_model=32, n_heads=4, prelude_layers=1, core_layers=1,
        postlude_layers=0, loops=1, pair_dim=8, aux="all",
        event_age_emb=True, envs=2, rounds=6, threads=1, epochs=1, minibatch=16,
    )
    agent = make_agent(build_agent_config(cfg))
    assert agent.config.event_age_emb is True
    opt = make_adam(agent.parameters(), cfg.lr, "cpu")
    learner = PolicyPlayer(agent, "cpu", amp=False)
    arena = Arena(cfg.envs, lambda _k: (learner, learner), random.Random(1), max_decisions=60, threads=1)
    roll, _ = collect(arena, learner, cfg)
    assert len(roll) > 0
    ppo_stats = ppo_update(agent, opt, roll, cfg)
    assert np.isfinite(ppo_stats["policy_loss"]) and np.isfinite(ppo_stats["value_loss"])

    # Mini distill smoke: legacy teacher (event_age_emb=False) -> student (event_age_emb=True)
    teacher = make_agent(_small_xformer_cfg(event_age_emb=False))
    dcfg = DistillConfig(
        device="cpu", amp=False, teams="random", envs=2, rounds=6, threads=1,
        epochs=1, minibatch=16, arch="transformer", d_model=32, n_heads=4,
        prelude_layers=1, core_layers=1, postlude_layers=0, loops=1, pair_dim=8,
        aux="all", event_age_emb=True,
    )
    student = make_agent(build_student_config(dcfg))
    assert student.config.event_age_emb is True
    t_pl = PolicyPlayer(teacher, "cpu", amp=False)
    d_arena = _build_rollout_arena(dcfg, t_pl, t_pl, False, None, random.Random(2), capture_structured=True)
    d_roll, _ = collect(d_arena, t_pl, PPOConfig(device="cpu", amp=False, envs=2, rounds=6, threads=1))
    d_opt = torch.optim.AdamW(student.parameters(), lr=1e-3)
    d_stats = distill_update(student, teacher, d_opt, d_roll, dcfg)
    assert np.isfinite(d_stats["kl"]) and np.isfinite(d_stats["val_mse"])
