"""Tests for Gen-12 training upgrades: KataGo terminal auxiliary heads, advantage winsorizing,
and ExIt greedy Team Preview default."""

from __future__ import annotations

import copy
import math
import random
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from ppokemon_rl import auxiliary
from ppokemon_rl.agent import Agent, AgentConfig, make_agent, save_agent
from ppokemon_rl.arena import Arena, PolicyPlayer
from ppokemon_rl.ppo import (
    Config,
    build_agent_config,
    collect,
    load_resume,
    make_adam,
    parse_args,
    ppo_update,
)


def test_parse_heads_terminal_backwards_compat():
    assert "alive_end" not in auxiliary.parse_heads("all")
    assert "alive_end" not in auxiliary.parse_heads("all,cts")
    term = auxiliary.parse_heads("terminal")
    assert term == {"alive_end": 12, "hp_end": 12, "hp_margin": 1}
    full = auxiliary.parse_heads("all,cts,terminal")
    assert set(term).issubset(full)
    assert set(auxiliary.HEADS).issubset(full)
    assert set(auxiliary.CTS_HEADS).issubset(full)


@pytest.mark.parametrize("ht_subsample", [False, True])
def test_terminal_aux_heads_targets_and_ppo_update(ht_subsample: bool):
    """Real-engine CTS rollout computes valid terminal survival/HP/margin targets and trains cleanly."""
    torch.manual_seed(0)
    cfg = Config(
        device="cpu",
        amp=False,
        compile=False,
        arch="transformer",
        d_model=32,
        n_heads=4,
        prelude_layers=1,
        core_layers=1,
        postlude_layers=0,
        loops=1,
        pair_dim=8,
        cts=True,
        species_mode="movepool",
        value_loss="hl_gauss",
        event_age_emb=True,
        aux="all,cts,terminal",
        ht_subsample=ht_subsample,
        envs=8,
        rounds=40,
        threads=2,
        epochs=1,
        minibatch=64,
    )
    agent = make_agent(build_agent_config(cfg))
    opt = make_adam(agent.parameters(), lr=1e-3, device="cpu")
    learner = PolicyPlayer(agent, "cpu", amp=False)
    arena = Arena(cfg.envs, lambda _k: (learner, learner), random.Random(11), max_decisions=200, threads=2, cts=True)
    roll, stats = collect(arena, learner, cfg)
    assert stats["battles"] > 0
    tg = roll.targets
    assert tg is not None
    assert tg.term_mask is not None and tg.term_mask.any()
    assert tg.alive_end is not None and tg.hp_end is not None and tg.hp_margin is not None

    valid_a = tg.alive_end[tg.term_mask]
    assert np.isin(valid_a, [0.0, 1.0]).all()
    valid_hp = tg.hp_end[tg.term_mask]
    assert ((valid_hp >= 0.0) & (valid_hp <= 1.0)).all()
    valid_m = tg.hp_margin[np.isfinite(tg.hp_margin)]
    assert len(valid_m) > 0 and ((valid_m >= -1.0) & (valid_m <= 1.0)).all()

    out = ppo_update(agent, opt, roll, cfg)
    for key in ("aux_alive_end", "aux_hp_end", "aux_hp_margin"):
        assert key in out and math.isfinite(out[key]) and out[key] >= 0.0


def test_load_resume_warmstarts_terminal_aux_heads(tmp_path: Path):
    """A checkpoint trained with aux=all,cts warm-starts cleanly into aux=all,cts,terminal."""
    torch.manual_seed(3)
    base_cfg = AgentConfig(
        arch="transformer",
        d_model=32,
        n_heads=4,
        prelude_layers=1,
        core_layers=1,
        postlude_layers=0,
        loops=1,
        pair_dim=8,
        cts=True,
        event_age_emb=True,
        aux=auxiliary.parse_heads("all,cts"),
    )
    src = make_agent(base_cfg)
    ckpt = tmp_path / "gen11.pt"
    save_agent(ckpt, src, update=100, run="gen11")

    dst_cfg = copy.deepcopy(base_cfg)
    dst_cfg.aux = auxiliary.parse_heads("all,cts,terminal")
    dst = make_agent(dst_cfg)
    info = load_resume(ckpt, dst, make_adam(dst.parameters(), 1e-4, "cpu"), "cpu")
    missing = set(info.get("warm_start_missing") or [])
    assert missing == {
        "aux.alive_end.weight", "aux.alive_end.bias",
        "aux.hp_end.weight", "aux.hp_end.bias",
        "aux.hp_margin.weight", "aux.hp_margin.bias",
    }
    # Existing weights match bit-for-bit
    torch.testing.assert_close(dst.aux["opp"].weight, src.aux["opp"].weight, atol=0.0, rtol=0.0)


def test_adv_clip_flag_and_winsorization():
    with patch.object(sys, "argv", ["ppk-train", "--adv-clip", "4.0"]):
        assert parse_args().adv_clip == 4.0
    with patch.object(sys, "argv", ["ppk-train", "--adv-clip", "-1.0"]), pytest.raises(SystemExit):
        parse_args()

    torch.manual_seed(0)
    agent = Agent()
    cfg = Config(device="cpu", amp=False, envs=4, rounds=20, threads=2, epochs=1, minibatch=1_000_000)
    learner = PolicyPlayer(agent, "cpu")
    arena = Arena(cfg.envs, lambda _k: (learner, learner), random.Random(2), max_decisions=200, threads=2)
    roll, _ = collect(arena, learner, cfg)
    # Inject a huge outlier reward so normalized advantage has |a| >> 1.5
    roll.reward[0] = 500.0

    a0, a1 = copy.deepcopy(agent), copy.deepcopy(agent)
    cfg0 = copy.copy(cfg)
    cfg1 = copy.copy(cfg)
    cfg1.adv_clip = 1.5
    torch.manual_seed(7)
    st0 = ppo_update(a0, torch.optim.Adam(a0.parameters(), lr=1e-3), roll, cfg0)
    torch.manual_seed(7)
    st1 = ppo_update(a1, torch.optim.Adam(a1.parameters(), lr=1e-3), roll, cfg1)
    assert math.isfinite(st1["policy_loss"])
    assert not math.isclose(st0["policy_loss"], st1["policy_loss"], rel_tol=1e-4, abs_tol=1e-4)
