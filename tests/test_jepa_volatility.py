"""Tests for CTS Cross-View JEPA latent alignment and JEPAfish-style volatility head + search gating."""

from __future__ import annotations

import copy
import math
import random
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import ppk_py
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
from ppokemon_rl.engine import random_seed
from ppokemon_rl.jepa import JEPAPredictor, jepa_alignment_loss
from ppokemon_rl.league import League
from ppokemon_rl.ppo import (
    Config,
    build_agent_config,
    build_priv_critic_config,
    collect,
    load_resume,
    make_adam,
    parse_args,
    ppo_update,
)
from ppokemon_rl.search import MatrixSearcher, SearchConfig, _select_diverse_candidates


def _small_xformer_cfg(
    *,
    d_model: int = 32,
    n_heads: int = 4,
    cts: bool = True,
    world_stats: bool = False,
    aux: dict | None = None,
) -> AgentConfig:
    return AgentConfig(
        arch="transformer",
        d_model=d_model,
        n_heads=n_heads,
        prelude_layers=1,
        core_layers=1,
        postlude_layers=0,
        loops=1,
        pair_dim=8,
        cts=cts,
        world_stats=world_stats,
        species_mode="movepool" if cts else "none",
        value_mode="hl_gauss",
        event_age_emb=True,
        aux=aux if aux is not None else auxiliary.parse_heads("all,cts,terminal,volatility"),
    )


def test_parse_heads_volatility_backwards_compat():
    assert "volatility" not in auxiliary.parse_heads("all")
    assert "volatility" not in auxiliary.parse_heads("all,cts,terminal")
    assert auxiliary.parse_heads("volatility") == {"volatility": 1}
    assert auxiliary.parse_heads("vol") == {"volatility": 1}
    full = auxiliary.parse_heads("all,cts,terminal,vol")
    assert full["volatility"] == 1
    assert set(auxiliary.HEADS).issubset(full)
    assert set(auxiliary.TERMINAL_HEADS).issubset(full)


def test_transformer_return_latents_parity():
    torch.manual_seed(0)
    agent = make_agent(_small_xformer_cfg(d_model=32, cts=True))
    agent.eval()
    learner = PolicyPlayer(agent, "cpu", amp=False)
    arena = Arena(2, lambda _k: (learner, learner), random.Random(5), max_decisions=60, threads=1, cts=True)
    acted, _ = arena.round()
    obs_t = acted[learner].struct.to("cpu")
    b = len(obs_t)

    l0, v0, p0 = agent(obs_t, aux=False)
    l1, v1, p1, h_foe, h_pool = agent(obs_t, aux=False, return_latents=True)
    torch.testing.assert_close(l1, l0)
    torch.testing.assert_close(v1, v0)
    torch.testing.assert_close(p1, p0)
    assert h_foe.shape == (b, 6, 32)
    assert h_pool.shape == (b, 96)

    la, va, pa, aux_a, vr_a = agent(obs_t, aux=True, return_v_logits=True)
    lb, vb, pb, aux_b, vr_b, h_foe2, h_pool2 = agent(obs_t, aux=True, return_v_logits=True, return_latents=True)
    torch.testing.assert_close(lb, la)
    torch.testing.assert_close(vb, va)
    torch.testing.assert_close(pb, pa)
    torch.testing.assert_close(vr_b, vr_a)
    torch.testing.assert_close(aux_b["volatility"], aux_a["volatility"])
    torch.testing.assert_close(h_foe2, h_foe)
    torch.testing.assert_close(h_pool2, h_pool)


def test_jepa_predictor_stop_grad_and_unseen_masking():
    torch.manual_seed(1)
    pred = JEPAPredictor(d_student=32, d_target=48)
    h_foe_s = torch.randn(4, 6, 32, requires_grad=True)
    h_pool_s = torch.randn(4, 96, requires_grad=True)
    tgt_foe = torch.randn(4, 6, 48, requires_grad=True)
    tgt_pool = torch.randn(4, 144, requires_grad=True)
    foe_valid = torch.tensor(
        [
            [True, True, False, False, False, False],
            [False, False, False, False, False, False],  # all-unseen edge case
            [True, True, True, True, True, True],
            [True, False, True, False, False, False],
        ],
        dtype=torch.bool,
    )
    loss, metrics = jepa_alignment_loss(pred, h_foe_s, h_pool_s, tgt_foe, tgt_pool, foe_valid, pool_weight=0.5)
    assert torch.isfinite(loss) and 0.0 <= float(loss.item()) <= 2.0
    assert -1.0 <= float(metrics["jepa_foe_cos"].item()) <= 1.0
    assert -1.0 <= float(metrics["jepa_pool_cos"].item()) <= 1.0
    loss.backward()
    assert h_foe_s.grad is not None and torch.isfinite(h_foe_s.grad).all()
    assert h_pool_s.grad is not None and torch.isfinite(h_pool_s.grad).all()
    # Target embeddings must NEVER receive gradients (stop-grad)
    assert tgt_foe.grad is None and tgt_pool.grad is None
    # Unseen foe row (batch idx 1) has zero foe gradient
    assert float(h_foe_s.grad[1].abs().max().item()) == 0.0


@pytest.mark.parametrize("ht_subsample", [False, True])
def test_ppo_cross_view_jepa_with_omniscient_critic_and_volatility(ht_subsample: bool):
    """Real-engine CTS rollout trains Cross-View JEPA (against priv_critic) + volatility head cleanly."""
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
        aux="all,cts,terminal,volatility",
        omniscient_critic=True,
        priv_critic_d_model=48,
        jepa_coef=0.1,
        jepa_pool_weight=0.5,
        ht_subsample=ht_subsample,
        envs=6,
        rounds=24,
        threads=2,
        epochs=1,
        minibatch=64,
    )
    agent = make_agent(build_agent_config(cfg))
    priv_critic = make_agent(build_priv_critic_config(cfg))
    jepa_pred = JEPAPredictor(cfg.d_model, priv_critic.config.d_model)
    opt = make_adam(agent.parameters(), lr=1e-3, device="cpu")
    priv_opt = make_adam(priv_critic.parameters(), lr=1e-3, device="cpu")
    jepa_opt = make_adam(jepa_pred.parameters(), lr=1e-3, device="cpu")

    learner = PolicyPlayer(agent, "cpu", amp=False)
    arena = Arena(
        cfg.envs, lambda _k: (learner, learner), random.Random(13),
        max_decisions=160, threads=2, cts=True, capture_omniscient=True,
    )
    roll, _ = collect(arena, learner, cfg, priv_critic=priv_critic)
    assert len(roll) > 0 and len(roll.priv_struct) == len(roll)
    assert roll.targets is not None and roll.targets.volatility is not None
    valid_vol = roll.targets.volatility[np.isfinite(roll.targets.volatility)]
    assert len(valid_vol) > 0 and ((valid_vol >= 0.0) & (valid_vol <= 1.0)).all()

    jepa_w_before = jepa_pred.foe_pred[1].weight.detach().clone()
    out = ppo_update(
        agent, opt, roll, cfg,
        priv_critic=priv_critic, priv_opt=priv_opt,
        jepa_pred=jepa_pred, jepa_opt=jepa_opt, jepa_target=priv_critic,
    )
    for k in ("jepa_loss", "jepa_foe_cos", "jepa_pool_cos", "aux_volatility", "aux_volatility_mae", "priv_vloss"):
        assert k in out and math.isfinite(out[k])
    assert not torch.equal(jepa_w_before, jepa_pred.foe_pred[1].weight)


def test_ppo_cross_view_jepa_with_frozen_teacher_without_omniscient_critic():
    """Cross-View JEPA works with a frozen OTS/world_stats teacher even without --omniscient-critic."""
    torch.manual_seed(2)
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
        event_age_emb=True,
        aux="all,cts,volatility",
        omniscient_critic=False,
        jepa_coef=0.15,
        envs=4,
        rounds=16,
        threads=1,
        epochs=1,
        minibatch=64,
    )
    agent = make_agent(build_agent_config(cfg))
    teacher = make_agent(_small_xformer_cfg(d_model=48, n_heads=4, cts=False, world_stats=True, aux={}))
    teacher.eval().requires_grad_(False)
    jepa_pred = JEPAPredictor(cfg.d_model, teacher.config.d_model)
    opt = make_adam(agent.parameters(), lr=1e-3, device="cpu")
    jepa_opt = make_adam(jepa_pred.parameters(), lr=1e-3, device="cpu")

    learner = PolicyPlayer(agent, "cpu", amp=False)
    arena = Arena(
        cfg.envs, lambda _k: (learner, learner), random.Random(19),
        max_decisions=120, threads=1, cts=True, capture_omniscient=True,
    )
    roll, _ = collect(arena, learner, cfg)
    assert len(roll.priv_struct) == len(roll)
    out = ppo_update(
        agent, opt, roll, cfg,
        jepa_pred=jepa_pred, jepa_opt=jepa_opt, jepa_target=teacher,
    )
    assert "jepa_loss" in out and math.isfinite(out["jepa_loss"])
    assert "priv_vloss" not in out


def test_load_resume_warmstarts_volatility_and_restores_jepa_pred(tmp_path: Path):
    torch.manual_seed(4)
    base_cfg = _small_xformer_cfg(aux=auxiliary.parse_heads("all,cts,terminal"))
    src = make_agent(base_cfg)
    ckpt_old = tmp_path / "gen12.pt"
    save_agent(ckpt_old, src, update=100, run="gen12")

    # Warm-start into volatility aux head + fresh JEPAPredictor
    dst_cfg = copy.deepcopy(base_cfg)
    dst_cfg.aux = auxiliary.parse_heads("all,cts,terminal,volatility")
    dst = make_agent(dst_cfg)
    jp = JEPAPredictor(32, 48)
    jopt = make_adam(jp.parameters(), 1e-4, "cpu")
    info = load_resume(ckpt_old, dst, make_adam(dst.parameters(), 1e-4, "cpu"), "cpu", jepa_pred=jp, jepa_opt=jopt)
    assert set(info.get("warm_start_missing") or []) == {"aux.volatility.weight", "aux.volatility.bias"}
    assert info["jepa_pred"] == "fresh"

    # Save with jepa_pred and verify exact restore
    ckpt_new = tmp_path / "gen13.pt"
    save_agent(ckpt_new, dst, update=110, run="gen13", jepa_pred=jp.state_dict(), jepa_optimizer=jopt.state_dict())
    dst2 = make_agent(dst_cfg)
    jp2 = JEPAPredictor(32, 48)
    jopt2 = make_adam(jp2.parameters(), 1e-4, "cpu")
    info2 = load_resume(ckpt_new, dst2, make_adam(dst2.parameters(), 1e-4, "cpu"), "cpu", jepa_pred=jp2, jepa_opt=jopt2)
    assert info2["jepa_pred"] == "resumed" and info2["jepa_optimizer"] is True
    torch.testing.assert_close(jp2.foe_pred[1].weight, jp.foe_pred[1].weight)


def test_distill_with_cross_view_jepa_and_volatility(tmp_path: Path):
    torch.manual_seed(6)
    teacher = make_agent(_small_xformer_cfg(d_model=48, cts=False, world_stats=True, aux=auxiliary.HEADS))
    dcfg = DistillConfig(
        device="cpu", amp=False, teams="random", envs=2, rounds=10, threads=1,
        epochs=1, minibatch=32, arch="transformer", d_model=32, n_heads=4,
        prelude_layers=1, core_layers=1, postlude_layers=0, loops=1, pair_dim=8,
        cts=True, species_mode="movepool", event_age_emb=True,
        aux="all,cts,volatility", jepa_coef=0.1,
    )
    student = make_agent(build_student_config(dcfg))
    jepa_pred = JEPAPredictor(dcfg.d_model, teacher.config.d_model)
    opt = torch.optim.AdamW(student.parameters(), lr=1e-3)
    jopt = torch.optim.AdamW(jepa_pred.parameters(), lr=1e-3)

    t_pl = PolicyPlayer(teacher, "cpu", amp=False)
    s_pl = PolicyPlayer(student, "cpu", amp=False)
    arena = _build_rollout_arena(
        dcfg, s_pl, t_pl, True, None, random.Random(21),
        capture_structured=True, capture_omniscient=True,
    )
    roll, _ = collect(arena, s_pl, Config(device="cpu", amp=False, envs=2, rounds=10, threads=1))
    assert len(roll.priv_struct) == len(roll)
    roll.targets = auxiliary.targets(roll, arena.field)
    st = distill_update(student, teacher, opt, roll, dcfg, jepa_pred=jepa_pred, jepa_opt=jopt)
    assert math.isfinite(st["jepa_loss"]) and math.isfinite(st["vol_mae"])


def test_cli_validation_for_jepa_flags(tmp_path: Path):
    dummy = tmp_path / "teacher.pt"
    dummy.write_bytes(b"x")

    with patch.object(sys, "argv", ["ppk-train", "--arch", "transformer", "--omniscient-critic", "--jepa-coef", "0.1"]):
        cfg = parse_args()
        assert cfg.jepa_coef == 0.1 and cfg.jepa_pool_weight == 0.5
    with patch.object(sys, "argv", ["ppk-train", "--arch", "transformer", "--jepa-teacher", str(dummy), "--jepa-coef", "0.1"]):
        assert parse_args().jepa_teacher == str(dummy)
    # Missing both --omniscient-critic and --jepa-teacher
    with patch.object(sys, "argv", ["ppk-train", "--arch", "transformer", "--jepa-coef", "0.1"]), pytest.raises(SystemExit):
        parse_args()
    # Disallowed on MLP
    with patch.object(sys, "argv", ["ppk-train", "--arch", "mlp", "--jepa-teacher", str(dummy), "--jepa-coef", "0.1"]), pytest.raises(SystemExit):
        parse_args()
    # Negative jepa-coef
    with patch.object(sys, "argv", ["ppk-train", "--arch", "transformer", "--jepa-coef", "-0.1"]), pytest.raises(SystemExit):
        parse_args()
    # Distill validation
    with patch.object(sys, "argv", ["ppk-distill", "--teacher", str(dummy), "--jepa-coef", "0.1"]):
        assert distill_parse_args().jepa_coef == 0.1
    with patch.object(sys, "argv", ["ppk-distill", "--teacher", str(dummy), "--arch", "mlp", "--jepa-coef", "0.1"]), pytest.raises(SystemExit):
        distill_parse_args()


def test_matrix_search_volatility_gating_and_seed_scaling():
    """Verify `SearchResult.volatility`, volatility-triggered depth-2 on 4v4, and 3-tier seed scaling."""
    torch.manual_seed(9)
    rng = random.Random(42)
    t1 = ppk_py.random_team(random_seed(rng), fast=True)
    t2 = ppk_py.random_team(random_seed(rng), fast=True)
    env = ppk_py.Env(random_seed(rng), t1, t2)
    # Advance past team preview to Turn 1 (4v4 move turn)
    env.step(env.legal_choices(0)[0], env.legal_choices(1)[0])
    assert env.request_state(0) == "move"

    # Model without volatility head -> result.volatility is None
    agent_no_vol = make_agent(_small_xformer_cfg(cts=False, aux=auxiliary.HEADS))
    s_no_vol = MatrixSearcher(
        agent_no_vol, "cpu",
        SearchConfig(top_k=3, opp_top_k=3, seeds=4, worlds=1, depth2_max_alive=0, threads=1),
        rng=random.Random(1),
    )
    res_no_vol = s_no_vol.decide(env, 0)
    assert res_no_vol.volatility is None

    # Model with volatility head -> force high vs low volatility via bias
    agent_vol = make_agent(_small_xformer_cfg(cts=False, aux=auxiliary.parse_heads("all,volatility")))
    with torch.no_grad():
        agent_vol.aux["volatility"].weight.zero_()
        agent_vol.aux["volatility"].bias.fill_(3.0)  # sigmoid(3.0) ≈ 0.95 (high volatility)

    base_cfg = SearchConfig(
        top_k=3, opp_top_k=3, seeds=4, worlds=1, depth2_max_alive=0,
        depth2_cells=2, depth2_k=2, depth2_seeds=2, threads=1,
    )
    s_base = MatrixSearcher(agent_vol, "cpu", base_cfg, rng=random.Random(1))
    res_base = s_base.decide(env, 0)
    assert res_base.volatility is not None and res_base.volatility > 0.9

    # 1. Volatility-gated depth-2 triggers on 4v4 even when depth2_max_alive == 0
    d2_cfg = copy.copy(base_cfg)
    d2_cfg.depth2_vol_thresh = 0.20
    s_d2 = MatrixSearcher(agent_vol, "cpu", d2_cfg, rng=random.Random(1))
    res_d2 = s_d2.decide(env, 0)
    assert res_d2.leaves > res_base.leaves

    # 1b. depth2_vol_min_turn=4 suppresses volatility-triggered depth-2 on Turn 1
    d2_t4_cfg = copy.copy(d2_cfg)
    d2_t4_cfg.depth2_vol_min_turn = 4
    s_d2_t4 = MatrixSearcher(agent_vol, "cpu", d2_t4_cfg, rng=random.Random(1))
    res_d2_t4 = s_d2_t4.decide(env, 0)
    assert res_d2_t4.leaves == res_base.leaves

    # 2. 3-tier seed scaling: high vol boosts leaves, low vol reduces leaves
    scale_cfg = copy.copy(base_cfg)
    scale_cfg.seeds = 8
    scale_cfg.vol_seed_scale = 0.5
    s_hi = MatrixSearcher(agent_vol, "cpu", scale_cfg, rng=random.Random(1))
    res_hi = s_hi.decide(env, 0)

    with torch.no_grad():
        agent_vol.aux["volatility"].bias.fill_(-5.0)  # sigmoid(-5.0) ≈ 0.0067 (quiet turn)
    s_lo = MatrixSearcher(agent_vol, "cpu", scale_cfg, rng=random.Random(1))
    res_lo = s_lo.decide(env, 0)
    assert res_lo.volatility is not None and res_lo.volatility < 0.02
    assert res_hi.leaves > res_lo.leaves


def test_diverse_candidates_preserves_redirection_and_pivots_on_mega_turns():
    """Redirection/ally-support (`followme`, `helpinghand`) and damaging pivots (`uturn`, `flipturn`)
    must survive candidate selection even when top-3 lines are all Mega Evolutions and `fakeout` competes."""
    choices = [
        "move hypervoice mega, move moonblast +1",
        "move hypervoice mega, move moonblast +2",
        "move dazzlinggleam mega, move fakeout +1",
        "move dazzlinggleam mega, move fakeout +2",
        "move moonblast +1 mega, move protect",
        "switch 3, move moonblast +1 mega",
        "move hypervoice mega, switch 4",
        "move hypervoice, move moonblast +1",
        "move protect, switch 3",
        "move hypervoice mega, move psychic +1",
        "move hypervoice mega, move shadowball +2",
        "move hypervoice mega, move followme",
        "move uturn +1, move moonblast +2",
        "move hypervoice mega, move helpinghand -1",
        "move flipturn +2, move protect",
    ]
    # Put followme / uturn / helpinghand / flipturn deep in the tail below top-10
    probs = np.array(
        [0.25, 0.20, 0.15, 0.10, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02, 0.015, 0.002, 0.0015, 0.001, 0.0005],
        dtype=np.float64,
    )
    sel = _select_diverse_candidates(choices, probs, k=10, is_opp=False, diverse=True)
    picked = {choices[int(i)] for i in sel}
    assert len(sel) == 10
    assert "move hypervoice mega, move followme" in picked
    assert "move uturn +1, move moonblast +2" in picked
    assert "move hypervoice, move moonblast +1" in picked  # non-Mega quota still preserved

    # Opponent screening pool (k=16) also preserves both redirection and pivot categories
    sel_opp = _select_diverse_candidates(choices, probs, k=12, is_opp=True, diverse=True)
    picked_opp = {choices[int(i)] for i in sel_opp}
    assert "move hypervoice mega, move followme" in picked_opp
    assert "move uturn +1, move moonblast +2" in picked_opp


def test_my_screen_k_stage1_own_screening():
    """Verify Stage-1 coarse-to-fine own-candidate screening (`my_screen_k > top_k`) runs cleanly,
    expands Stage-1 leaves while preserving `top_k` final candidates, and leaves `my_screen_k=0` unchanged."""
    torch.manual_seed(11)
    rng = random.Random(101)
    t1 = ppk_py.random_team(random_seed(rng), fast=True)
    t2 = ppk_py.random_team(random_seed(rng), fast=True)
    env = ppk_py.Env(random_seed(rng), t1, t2)
    env.step(env.legal_choices(0)[0], env.legal_choices(1)[0])
    assert env.request_state(0) == "move"

    agent = make_agent(_small_xformer_cfg(cts=True, aux=auxiliary.parse_heads("all,cts,volatility")))
    base_cfg = SearchConfig(
        top_k=4, my_screen_k=0, opp_top_k=4, opp_screen_k=8, opp_screen_seeds=2,
        seeds=4, worlds=2, depth2_max_alive=0, threads=1, cts=True, cts_prior="none",
    )
    scr_cfg = copy.copy(base_cfg)
    scr_cfg.my_screen_k = 16
    scr_cfg.my_screen_seeds = 2

    res_base = MatrixSearcher(agent, "cpu", base_cfg, rng=random.Random(7)).decide(env, 0)
    res_scr = MatrixSearcher(agent, "cpu", scr_cfg, rng=random.Random(7)).decide(env, 0)

    assert len(res_scr.candidates) <= base_cfg.top_k
    assert res_scr.leaves > res_base.leaves
    assert math.isfinite(res_scr.value) and abs(res_scr.value) <= 1.0001
    assert np.isclose(float(res_scr.probs.sum()), 1.0, atol=1e-5)


def test_league_compat_with_volatility_head():
    """Models with the `volatility` aux head stack and run cleanly in `League` / `BatchedTransformerRunner`."""
    torch.manual_seed(0)
    a1 = make_agent(_small_xformer_cfg(cts=True, aux=auxiliary.parse_heads("all,cts,terminal,volatility")))
    a2 = make_agent(_small_xformer_cfg(cts=True, aux=auxiliary.parse_heads("all,cts,terminal,volatility")))
    league = League("cpu", size=4, compile=False)
    s1 = league.add(a1, "u1", role="main", restack=False)
    s2 = league.add(a2, "u2", role="main", restack=True)
    arena = Arena(4, lambda k: (s1, s2) if k % 2 == 0 else (s2, s1), random.Random(3), max_decisions=40, threads=1, cts=True)
    for _ in range(4):
        acted, _ = arena.round()
        assert len(acted) > 0
