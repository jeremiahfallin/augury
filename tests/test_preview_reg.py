"""Unit tests for Team Preview regularization (per-phase entropy, magnet KL weighting,
and League opponent Team Preview temperature)."""

from __future__ import annotations

import copy
import random
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch

from ppokemon_rl.actions import COMPONENTS, NULL, PICKS, PREVIEW, is_preview_mask
from ppokemon_rl.agent import AgentConfig, make_agent
from ppokemon_rl.arena import PolicyPlayer
from ppokemon_rl.features import OBS_LEN
from ppokemon_rl.league import League
from ppokemon_rl.ppo import Config, collect, make_arena, parse_args, ppo_update


def _tiny_transformer() -> torch.nn.Module:
    return make_agent(
        AgentConfig(
            arch="transformer",
            d_model=32,
            n_heads=4,
            prelude_layers=1,
            core_layers=1,
            postlude_layers=0,
            loops=1,
            pair_dim=8,
            cts=True,
        )
    )


def _preview_choice_row(picks: tuple[int, int, int, int]) -> list[int]:
    return [PREVIEW + (p - 1) * PICKS + q for q, p in enumerate(picks)]


def test_is_preview_mask_numpy_and_torch() -> None:
    comps = np.full((4, 3, COMPONENTS), NULL, dtype=np.int16)
    # Row 0: multi-choice Team Preview
    comps[0, 0] = _preview_choice_row((1, 2, 3, 4))
    comps[0, 1] = _preview_choice_row((2, 1, 3, 4))
    # Row 1: forced single-choice Team Preview (n_legal=1 -> False)
    comps[1, 0] = _preview_choice_row((1, 2, 3, 4))
    # Row 2: normal battle move turn
    comps[2, 0] = [0, 47, NULL, NULL]
    comps[2, 1] = [1, 48, NULL, NULL]
    # Row 3: switch turn
    comps[3, 0] = [40, NULL, NULL, NULL]
    comps[3, 1] = [41, NULL, NULL, NULL]
    n_legal = np.array([2, 1, 2, 2], dtype=np.int32)

    m_np = is_preview_mask(comps, n_legal)
    assert m_np.tolist() == [True, False, False, False]

    m_pt = is_preview_mask(torch.from_numpy(comps), torch.from_numpy(n_legal))
    assert m_pt.tolist() == [True, False, False, False]

    # Empty K=0 edge case
    empty_np = np.empty((2, 0, COMPONENTS), dtype=np.int16)
    n0 = np.zeros(2, dtype=np.int32)
    assert is_preview_mask(empty_np, n0).tolist() == [False, False]
    assert is_preview_mask(torch.from_numpy(empty_np), torch.from_numpy(n0)).tolist() == [False, False]


def test_ppo_preview_telemetry_and_regularization() -> None:
    torch.manual_seed(0)
    base = _tiny_transformer()
    cfg_base = Config(
        arch="transformer",
        cts=True,
        device="cpu",
        amp=False,
        envs=4,
        rounds=8,
        minibatch=32,
        epochs=2,
        ent_coef=0.01,
        target_kl=10.0,
        lr=1e-3,
        aux="",
        seed=7,
    )
    learner = PolicyPlayer(base, "cpu")
    arena = make_arena(cfg_base, learner, random.Random(7))
    roll, _ = collect(arena, learner, cfg_base)

    # Confirm rollout contains both Team Preview and battle decisions
    has_tp = any(
        len(c) > 1 and PREVIEW <= int(c[0, 0]) < NULL and PREVIEW <= int(c[0, 3]) < NULL
        for c in roll.comps
    )
    has_bat = any(not (PREVIEW <= int(c[0, 0]) < NULL) for c in roll.comps if len(c) > 0)
    assert has_tp and has_bat

    # 1. Default preview_ent_coef=0 / preview_magnet_mult=1 matches apply_preview_reg=False exactly
    magnet = copy.deepcopy(base).eval()
    with torch.no_grad():
        for p in magnet.parameters():
            p.add_(0.05)

    a1 = copy.deepcopy(base)
    a2 = copy.deepcopy(base)
    torch.manual_seed(123)
    st1 = ppo_update(
        a1, torch.optim.Adam(a1.parameters(), lr=1e-3), roll, cfg_base,
        magnet_agent=magnet, magnet_coef=0.05, apply_preview_reg=True,
    )
    torch.manual_seed(123)
    st2 = ppo_update(
        a2, torch.optim.Adam(a2.parameters(), lr=1e-3), roll, cfg_base,
        magnet_agent=magnet, magnet_coef=0.05, apply_preview_reg=False,
    )
    for k in ("preview_entropy", "battle_entropy", "preview_approx_kl", "preview_magnet_kl", "battle_magnet_kl"):
        assert k in st1 and np.isfinite(st1[k])
        assert k in st2 and np.isclose(st1[k], st2[k], atol=1e-5)
    for p1, p2 in zip(a1.parameters(), a2.parameters(), strict=True):
        assert torch.allclose(p1, p2, atol=1e-6)

    # 2. High preview_ent_coef raises Team Preview entropy on a peaked on-policy checkpoint
    peaked = copy.deepcopy(base)
    with torch.no_grad():
        g = torch.Generator().manual_seed(17)
        peaked.preview_head[0].weight.normal_(0.0, 1.0, generator=g)
        peaked.preview_head[2].weight.normal_(0.0, 1.5, generator=g)
    peaked_learner = PolicyPlayer(peaked, "cpu")
    peaked_arena = make_arena(cfg_base, peaked_learner, random.Random(19))
    roll_p, _ = collect(peaked_arena, peaked_learner, cfg_base)

    cfg_ent_lo = copy.deepcopy(cfg_base)
    cfg_ent_lo.ent_coef = 0.0
    cfg_ent_lo.preview_ent_coef = 0.0
    cfg_ent_lo.epochs = 4
    cfg_ent_hi = copy.deepcopy(cfg_ent_lo)
    cfg_ent_hi.preview_ent_coef = 1.0

    a_no_ent = copy.deepcopy(peaked)
    a_hi_ent = copy.deepcopy(peaked)
    torch.manual_seed(42)
    st_no = ppo_update(a_no_ent, torch.optim.Adam(a_no_ent.parameters(), lr=2e-3), roll_p, cfg_ent_lo)
    torch.manual_seed(42)
    st_hi = ppo_update(a_hi_ent, torch.optim.Adam(a_hi_ent.parameters(), lr=2e-3), roll_p, cfg_ent_hi)
    assert st_no["preview_entropy"] < 4.5
    assert st_hi["preview_entropy"] > st_no["preview_entropy"]

    # 3. High preview_magnet_mult pulls Team Preview KL closer to magnet_agent
    magnet_p = copy.deepcopy(base).eval()
    with torch.no_grad():
        g2 = torch.Generator().manual_seed(99)
        magnet_p.preview_head[0].weight.normal_(0.0, 1.0, generator=g2)
        magnet_p.preview_head[2].weight.normal_(0.0, 1.5, generator=g2)
    cfg_mag_lo = copy.deepcopy(cfg_base)
    cfg_mag_lo.epochs = 4
    cfg_mag_hi = copy.deepcopy(cfg_mag_lo)
    cfg_mag_hi.preview_magnet_mult = 20.0
    a_m1 = copy.deepcopy(peaked)
    a_m20 = copy.deepcopy(peaked)
    torch.manual_seed(99)
    st_m1 = ppo_update(
        a_m1, torch.optim.Adam(a_m1.parameters(), lr=2e-3), roll_p, cfg_mag_lo,
        magnet_agent=magnet_p, magnet_coef=0.5,
    )
    torch.manual_seed(99)
    st_m20 = ppo_update(
        a_m20, torch.optim.Adam(a_m20.parameters(), lr=2e-3), roll_p, cfg_mag_hi,
        magnet_agent=magnet_p, magnet_coef=0.5,
    )
    assert st_m20["preview_magnet_kl"] < st_m1["preview_magnet_kl"]


def test_league_preview_temp_broadens_main_only() -> None:
    torch.manual_seed(0)
    agent = make_agent(AgentConfig(arch="mlp", hidden=16, emb_dim=4, pokemon_dim=8, pair_dim=0))
    # Force a sharply peaked logit bias on both Team Preview pick 1@pos0 and battle move 0
    with torch.no_grad():
        for p in agent.parameters():
            p.zero_()
        # Output layer bias is last parameter in MLP head
        head_bias = agent.policy.bias
        head_bias[PREVIEW + 0] = 5.0  # pick mon 1 at pos 0 -> choice 0 strongly preferred
        head_bias[0] = 5.0            # battle move 0 -> choice 0 strongly preferred

    # Build a synthetic batch of 256 slots: 128 Team Preview + 128 Battle
    n_tp = 128
    n_bat = 128
    n_total = n_tp + n_bat
    tp_choices = np.array([
        _preview_choice_row((1, 2, 3, 4)),
        _preview_choice_row((2, 1, 3, 4)),
        _preview_choice_row((3, 4, 1, 2)),
        _preview_choice_row((4, 3, 2, 1)),
    ], dtype=np.int16)
    bat_choices = np.array([
        [0, 47, NULL, NULL],
        [1, 48, NULL, NULL],
        [2, 49, NULL, NULL],
    ], dtype=np.int16)

    flat_list = [tp_choices] * n_tp + [bat_choices] * n_bat
    flat_comps = np.concatenate(flat_list, axis=0)
    counts_per_slot = [len(tp_choices)] * n_tp + [len(bat_choices)] * n_bat
    offsets = np.zeros(n_total + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(counts_per_slot)
    obs_all = np.zeros((n_total, OBS_LEN), dtype=np.float32)

    lg_cold = League("cpu", size=4, preview_temp=1.0)
    s_main_cold = lg_cold.add(agent, "m0", role="main")

    lg_warm = League("cpu", size=4, preview_temp=4.0)
    s_main_warm = lg_warm.add(agent, "m0", role="main")
    s_spec_warm = lg_warm.add(agent, "sp0", role="specialist", archetype="perishtrap")

    tp_slots = np.arange(0, n_tp, dtype=np.int64)
    bat_slots = np.arange(n_tp, n_total, dtype=np.int64)

    torch.manual_seed(11)
    tp_cold = lg_cold.act_vec(obs_all, flat_comps, offsets, {s_main_cold: tp_slots})[s_main_cold]
    torch.manual_seed(11)
    tp_warm_res = lg_warm.act_vec(obs_all, flat_comps, offsets, {s_main_warm: tp_slots, s_spec_warm: tp_slots})
    tp_main_warm = tp_warm_res[s_main_warm]
    tp_spec_warm = tp_warm_res[s_spec_warm]

    # All sampled indices must stay strictly within legal choices
    assert (tp_main_warm >= 0).all() and (tp_main_warm < len(tp_choices)).all()
    assert (tp_spec_warm >= 0).all() and (tp_spec_warm < len(tp_choices)).all()

    # Main at T=1.0 picks choice 0 almost always (~98%); at T=4.0 picks choice 0 much less (~50-65%)
    assert (tp_cold == 0).mean() > 0.90
    assert (tp_main_warm == 0).mean() < 0.75
    # Specialist stays un-tempered (>90% choice 0) even with league preview_temp=4.0
    assert (tp_spec_warm == 0).mean() > 0.90

    # Battle moves stay un-tempered for main even with preview_temp=4.0
    torch.manual_seed(11)
    bat_warm = lg_warm.act_vec(obs_all, flat_comps, offsets, {s_main_warm: bat_slots})[s_main_warm]
    assert (bat_warm >= 0).all() and (bat_warm < len(bat_choices)).all()
    assert (bat_warm == 0).mean() > 0.90

    with pytest.raises(ValueError, match="preview_temp"):
        League("cpu", preview_temp=0.0)


def test_ppo_parse_args_preview_validation() -> None:
    with patch.object(
        sys, "argv",
        ["ppk-train", "--preview-ent-coef", "0.03", "--preview-magnet-mult", "8.0", "--league-preview-temp", "1.6"],
    ):
        cfg = parse_args()
        assert cfg.preview_ent_coef == pytest.approx(0.03)
        assert cfg.preview_magnet_mult == pytest.approx(8.0)
        assert cfg.league_preview_temp == pytest.approx(1.6)

    for bad_args in (
        ["ppk-train", "--preview-ent-coef", "-0.01"],
        ["ppk-train", "--preview-magnet-mult", "-1.0"],
        ["ppk-train", "--league-preview-temp", "0.0"],
    ):
        with patch.object(sys, "argv", bad_args):
            with pytest.raises(SystemExit):
                parse_args()
