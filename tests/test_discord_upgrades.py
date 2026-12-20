"""Tests for Discord-sourced upgrades:
1. BCE & HL-Gauss value heads + warm-start compatibility across PPO, value_ft, and ExIt.
2. Omniscient (privileged) CTS critic in Arena + PPO.
3. Hidden sleep/confusion counter resampling and world_weights in MatrixSearcher.
4. Species lying test (`lying_test.py`) + `hide_species` / `species_dropout` ablations.
"""

from __future__ import annotations

import random

import numpy as np
import ppk_py
import pytest
import torch

from ppokemon_rl import auxiliary
from ppokemon_rl.agent import AgentConfig, load_agent, make_agent, save_agent
from ppokemon_rl.arena import Arena, PolicyPlayer
from ppokemon_rl.lying_test import run_lying_test
from ppokemon_rl.ppo import Config, collect, load_resume, make_arena, ppo_update
from ppokemon_rl.search import (
    MatrixSearcher,
    SearchConfig,
    _pick_closer_action,
    solve_bayesian_nash_rm_plus,
)
from ppokemon_rl.structured import MON_STAT_SLICE, StructuredObs, observe_env_structured
from ppokemon_rl.value_loss import (
    compute_static_bce,
    compute_value_loss,
    expected_value_from_logits,
    hl_gauss_bin_centers,
    hl_gauss_target_probs,
    value_mode_for_loss,
)


def _tiny_xformer(**kw) -> torch.nn.Module:
    base = dict(
        arch="transformer",
        d_model=64,
        n_heads=4,
        prelude_layers=1,
        core_layers=1,
        loops=2,
        pair_dim=8,
        aux=auxiliary.parse_heads("all"),
    )
    base.update(kw)
    return make_agent(AgentConfig(**base))


def test_hl_gauss_and_bce_math_and_checkpoint_roundtrip(tmp_path):
    y = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0])
    probs = hl_gauss_target_probs(y, n_bins=51, sigma_ratio=0.75)
    assert probs.shape == (5, 51)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(5), atol=1e-5)
    centers = hl_gauss_bin_centers(51)
    means = (probs * centers).sum(dim=-1)
    assert torch.allclose(means[1:4], y[1:4], atol=0.02)

    for loss_type in ("bce", "hl_gauss"):
        vmode = value_mode_for_loss(loss_type)
        net = _tiny_xformer(value_mode=vmode, value_bins=21, hl_gauss_sigma=0.75)
        env = ppk_py.Env("fast,01", ppk_py.random_team("fast,02"), ppk_py.random_team("fast,03"))
        f = np.frombuffer(env.observation_array(0), dtype=np.float32).copy()
        obs = StructuredObs.stack([observe_env_structured(env, 0, f)]).to("cpu")
        logits, val, pair, v_raw = net(obs, return_v_logits=True)
        assert val.shape == (1,) and -1.0 <= float(val.item()) <= 1.0
        if loss_type == "hl_gauss":
            assert v_raw.shape == (1, 21)
        else:
            assert v_raw.shape == (1, 1)
        loss = compute_value_loss(v_raw, torch.tensor([1.0]), loss_type=loss_type, value_mode=vmode)
        assert torch.isfinite(loss).all()
        loss.mean().backward()

        # Roundtrip save/load preserves value_mode and exact scalar output
        p = tmp_path / f"{loss_type}.pt"
        save_agent(p, net)
        loaded, _ = load_agent(p, "cpu")
        assert loaded.config.value_mode == vmode
        with torch.no_grad():
            _, v1, _ = net.eval()(obs)
            _, v2, _ = loaded(obs)
        assert torch.allclose(v1, v2, atol=1e-6)

    # Warm-start from scalar checkpoint into HL-Gauss via load_resume
    scalar_net = _tiny_xformer(value_mode="scalar")
    scalar_path = tmp_path / "scalar.pt"
    save_agent(scalar_path, scalar_net, update=10, run="test")
    hlg_net = _tiny_xformer(value_mode="hl_gauss", value_bins=31)
    hlg_opt = torch.optim.Adam(hlg_net.parameters(), lr=1e-4)
    info = load_resume(scalar_path, hlg_net, hlg_opt, "cpu")
    assert info["optimizer"] is False
    assert any(k.startswith("value_head.") for k in info["warm_start_missing"])
    assert compute_static_bce(torch.tensor([0.9, -0.9]), torch.tensor([1.0, -1.0])) < 0.1


@pytest.mark.parametrize("vloss", ["bce", "hl_gauss"])
def test_ppo_value_losses_and_omniscient_cts_critic(vloss):
    torch.manual_seed(0)
    rng = random.Random(0)
    vmode = value_mode_for_loss(vloss)
    agent = _tiny_xformer(
        cts=True,
        aux=auxiliary.parse_heads("all,cts"),
        value_mode=vmode,
        value_bins=21,
    )
    priv_critic = _tiny_xformer(
        d_model=48,
        n_heads=4,
        pair_dim=0,
        aux={},
        world_stats=True,
        cts=False,
        value_mode=vmode,
        value_bins=21,
    )
    opt = torch.optim.Adam(agent.parameters(), lr=1e-3)
    priv_opt = torch.optim.Adam(priv_critic.parameters(), lr=1e-3)

    cfg = Config(
        device="cpu",
        arch="transformer",
        cts=True,
        omniscient_critic=True,
        value_loss=vloss,
        value_bins=21,
        envs=4,
        rounds=12,
        minibatch=64,
        threads=2,
        amp=False,
    )
    learner = PolicyPlayer(agent, "cpu", amp=False)
    arena = make_arena(cfg, learner, rng)

    # Confirm Arena captured omniscient obs with strictly more foe info than CTS-masked obs
    acted, _ = arena.round()
    rd = acted[learner]
    assert rd.struct is not None and rd.priv_struct is not None
    # At Team Preview, CTS masks all foe items/abilities/moves to 0 while priv_struct keeps them unmasked
    cts_foe_nonzero = int((rd.struct.mon_ids[:, 6:12, 1:7] > 0).sum())
    priv_foe_nonzero = int((rd.priv_struct.mon_ids[:, 6:12, 1:7] > 0).sum())
    assert cts_foe_nonzero == 0 and priv_foe_nonzero > 0
    # And priv_struct has live Level-50 foe stats injected
    assert float(rd.priv_struct.mon_feats[:, 6:12, MON_STAT_SLICE].sum()) > 0.0

    # Full collect + ppo_update with asymmetric omniscient critic
    roll, _ = collect(arena, learner, cfg, priv_critic=priv_critic)
    assert len(roll) > 0 and len(roll.priv_struct) == len(roll)
    stats = ppo_update(agent, opt, roll, cfg, priv_critic=priv_critic, priv_opt=priv_opt)
    assert np.isfinite(stats["value_loss"]) and np.isfinite(stats["priv_vloss"])
    assert np.isfinite(stats["val_bce"]) and np.isfinite(stats["priv_val_bce"])


def test_bayesian_nash_and_closer_respect_world_weights():
    # World 0 favors action 0 (+0.8 vs -0.8); World 1 favors action 1 (-0.8 vs +0.8).
    M = np.array([
        [[0.8, 0.8], [-0.8, -0.8]],
        [[-0.8, -0.8], [0.8, 0.8]],
    ], dtype=np.float64)
    p_w0, _, val_w0, expl_w0 = solve_bayesian_nash_rm_plus(M, iters=300, world_weights=np.array([0.9, 0.1]))
    p_w1, _, val_w1, expl_w1 = solve_bayesian_nash_rm_plus(M, iters=300, world_weights=np.array([0.1, 0.9]))
    assert p_w0[0] > 0.95 and val_w0 > 0.5 and expl_w0 < 0.02
    assert p_w1[1] > 0.95 and val_w1 > 0.5 and expl_w1 < 0.02

    # Closer also uses weighted EV across worlds
    q = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float64)
    prior = np.array([0.5, 0.5], dtype=np.float64)
    assert _pick_closer_action(M, q, prior, world_weights=np.array([0.9, 0.1])) == 0
    assert _pick_closer_action(M, q, prior, world_weights=np.array([0.1, 0.9])) == 1


def test_hidden_sleep_and_confusion_counters_resampled_without_mutating_parent():
    t1 = [
        {"species": "Venusaur", "level": 50, "ability": "Overgrow", "moves": ["Sleep Powder", "Protect"]},
        {"species": "Dragonite", "level": 50, "ability": "Multiscale", "moves": ["Outrage", "Confuse Ray", "Protect"]},
        {"species": "Snorlax", "level": 50, "ability": "Thick Fat", "moves": ["Rest", "Protect"]},
        {"species": "Whimsicott", "level": 50, "ability": "Prankster", "moves": ["Protect"]},
        {"species": "Garchomp", "level": 50, "ability": "Rough Skin", "moves": ["Protect"]},
        {"species": "Incineroar", "level": 50, "ability": "Intimidate", "moves": ["Protect"]},
    ]
    env = ppk_py.Env("sodium,0102030405060708", t1, t1)
    env.step("team 1234", "team 1234")
    # Put p2 Dragonite to sleep via Sleep Powder and confuse p1 Dragonite via Confuse Ray
    env.step("move 1 2, move 1", "move 2, move 2 2")

    orig_st = env.omniscient_state()
    orig_slp = orig_st["sides"][1]["mons"][1]["statusState"]["time"]
    orig_conf = orig_st["sides"][0]["mons"][1]["volatiles"][0]["state"]["time"]

    net = _tiny_xformer()
    scfg = SearchConfig(
        worlds=12,
        seeds=12,
        determinize=False,
        determinize_spreads=False,
        determinize_counters=True,
        amp=False,
    )
    searcher = MatrixSearcher(net, "cpu", scfg, rng=random.Random(42))
    worlds = searcher._build_world_envs(env, opp_side=1, n_worlds=12, side=0)
    assert len(worlds) == 12

    slp_times = set()
    conf_times = set()
    for w_env in worlds:
        wst = w_env.omniscient_state()
        slp_times.add(wst["sides"][1]["mons"][1]["statusState"]["time"])
        conf_times.add(wst["sides"][0]["mons"][1]["volatiles"][0]["state"]["time"])
        # Every world must step cleanly without panicking!
        w_env.step(w_env.legal_choices(0)[0], w_env.legal_choices(1)[0])

    # Multiple distinct sleep and confusion counters should appear across 12 worlds
    assert len(slp_times) >= 2 and slp_times <= {2, 3, 4}
    assert len(conf_times) >= 2 and conf_times <= {1, 2, 3, 4}
    # Parent env state must be untouched
    after_st = env.omniscient_state()
    assert after_st["sides"][1]["mons"][1]["statusState"]["time"] == orig_slp
    assert after_st["sides"][0]["mons"][1]["volatiles"][0]["state"]["time"] == orig_conf


def test_lying_test_and_hide_species_zeroes_memorization():
    torch.manual_seed(7)
    net_visible = _tiny_xformer(hide_species=False)
    res_vis = run_lying_test(net_visible, n_positions=24, teams="random", seed=1, device="cpu")
    assert res_vis["n_positions"] == 24
    assert res_vis["modes"]["both"]["mean_abs_dval"] > 0.0
    assert res_vis["modes"]["both"]["mean_policy_kl"] > 0.0

    net_hidden = _tiny_xformer(hide_species=True)
    res_hid = run_lying_test(net_hidden, n_positions=24, teams="random", seed=1, device="cpu")
    assert res_hid["modes"]["own"]["mean_abs_dval"] == 0.0
    assert res_hid["modes"]["foe"]["mean_abs_dval"] == 0.0
    assert res_hid["modes"]["both"]["mean_abs_dval"] == 0.0
    assert res_hid["modes"]["both"]["mean_policy_kl"] == 0.0
    assert res_hid["modes"]["both"]["top1_flip_rate"] == 0.0


def test_movepool_species_mode_zero_memorization_cts_bag_vmap_and_distill(tmp_path):
    from ppokemon_rl.cts import SingleEnvCTSTracker
    from ppokemon_rl.distill import DistillConfig, distill_update
    from ppokemon_rl.league import League
    from ppokemon_rl.structured import legal_dex_tables

    # 1. Legal dex tables cover base species & Mega formes cleanly
    mv_m, ab_m, mega_m = legal_dex_tables()
    assert mv_m.shape == (ppk_py.SPECIES_VOCAB, ppk_py.MOVE_VOCAB)
    assert ab_m.shape == (ppk_py.SPECIES_VOCAB, ppk_py.ABILITY_VOCAB)
    assert mega_m.shape == (ppk_py.SPECIES_VOCAB, ppk_py.ITEM_VOCAB)
    assert int(mv_m.any(axis=1).sum()) >= 350
    assert int(ab_m.any(axis=1).sum()) >= 350
    assert int(mega_m.any(axis=1).sum()) >= 40

    # 2. Build CTS obs (unrevealed foe) and OTS obs (revealed foe)
    torch.manual_seed(11)
    net = _tiny_xformer(cts=True, species_mode="movepool", value_mode="hl_gauss", value_bins=21)
    t1 = ppk_py.random_team("fast,101")
    t2 = ppk_py.random_team("fast,102")
    env = ppk_py.Env("fast,103", t1, t2)
    f0 = np.frombuffer(env.observation_array(0), dtype=np.float32).copy()
    cts_obs = StructuredObs.stack([SingleEnvCTSTracker().observe(env, 0, f0)]).to("cpu")
    ots_obs = StructuredObs.stack([observe_env_structured(env, 0, f0)]).to("cpu")

    # 3. Verify gradients flow into movepool_gate, ability_gate, movepool_proj — and NEVER into species_emb!
    lg, val, pr, v_raw = net(cts_obs, return_v_logits=True)
    loss = lg.sum() + val.sum() + pr.sum() + v_raw.sum()
    loss.backward()
    assert net.species_emb.weight.grad is None
    assert net.movepool_gate.weight.grad is not None and net.movepool_gate.weight.grad.abs().sum() > 0
    assert net.ability_gate.weight.grad is not None and net.ability_gate.weight.grad.abs().sum() > 0
    assert net.movepool_proj[-1].weight.grad is not None and net.movepool_proj[-1].weight.grad.abs().sum() > 0

    # 4. Verify ZERO sensitivity to species_emb weights and static species_feat[:, 0:25]
    net.eval()
    with torch.no_grad():
        lg_a, v_a, _ = net(cts_obs)
        lg_o1, v_o1, _ = net(ots_obs)
        orig_emb = net.species_emb.weight.clone()
        orig_sf = net.species_feat.clone()
        net.species_emb.weight.add_(100.0)
        net.species_feat[:, :25].add_(100.0)
        lg_b, v_b, _ = net(cts_obs)
        lg_o2, v_o2, _ = net(ots_obs)
        net.species_emb.weight.copy_(orig_emb)
        net.species_feat.copy_(orig_sf)
    assert torch.allclose(lg_a, lg_b, atol=0.0) and torch.allclose(v_a, v_b, atol=0.0)
    assert torch.allclose(lg_o1, lg_o2, atol=0.0) and torch.allclose(v_o1, v_o2, atol=0.0)

    # 5. Under CTS, unrevealed foe movepool/ability bag DOES distinguish different opponent species
    cts_swapped = StructuredObs(
        cts_obs.field, cts_obs.mon_ids.clone(), cts_obs.mon_feats, cts_obs.history, cts_obs.extra
    )
    cts_swapped.mon_ids[:, 6:12, 0] = (cts_swapped.mon_ids[:, 6:12, 0] % (ppk_py.SPECIES_VOCAB - 2)) + 1
    with torch.no_grad():
        _, v_sw, _ = net(cts_swapped)
    assert not torch.allclose(v_a, v_sw, atol=1e-6)

    # 6. Checkpoint save/load roundtrip + warm-start from legacy checkpoint via load_resume
    p_mp = tmp_path / "movepool.pt"
    save_agent(p_mp, net)
    loaded, _ = load_agent(p_mp, "cpu")
    assert loaded.config.species_mode == "movepool"
    with torch.no_grad():
        _, v_ld, _ = loaded(cts_obs)
    assert torch.allclose(v_a, v_ld, atol=1e-6)

    legacy_net = _tiny_xformer(cts=True, species_mode="legacy")
    p_leg = tmp_path / "legacy.pt"
    save_agent(p_leg, legacy_net, update=5, run="leg")
    warm_mp = _tiny_xformer(cts=True, species_mode="movepool", value_mode="hl_gauss", value_bins=21)
    warm_opt = torch.optim.Adam(warm_mp.parameters(), lr=1e-4)
    info = load_resume(p_leg, warm_mp, warm_opt, "cpu")
    assert info["optimizer"] is False
    assert any(k.startswith("movepool_proj.") for k in info["warm_start_missing"])

    # 7. Heterogeneous League torch.vmap with BOTH legacy and movepool snapshots works cleanly
    league = League("cpu", size=4, amp=False)
    league.add(legacy_net, "leg_0", role="main")
    league.add(net, "mp_0", role="main")
    assert len(league._groups) == 2
    cfg = Config(device="cpu", arch="transformer", cts=True, species_mode="movepool",
                 opponent="league", envs=4, rounds=6, minibatch=32, threads=2, amp=False)
    learner = PolicyPlayer(net, "cpu", amp=False)
    arena = make_arena(cfg, learner, random.Random(3), league)
    roll, _ = collect(arena, learner, cfg)
    assert len(roll) > 0

    # 8. Distill legacy teacher -> movepool + hl_gauss student
    dcfg = DistillConfig(
        device="cpu", amp=False, cts=True, arch="transformer",
        species_mode="movepool", value_loss="hl_gauss", value_bins=21,
        epochs=1, minibatch=32,
    )
    dstats = distill_update(warm_mp, legacy_net, warm_opt, roll, dcfg)
    assert np.isfinite(dstats["kl"]) and np.isfinite(dstats["val_mse"])


def test_load_resume_warmstarts_and_restores_priv_critic(tmp_path):
    """Resuming from a non-omniscient checkpoint warm-starts priv_critic from agent's trunk + value
    head (keeping world_stat_proj zero-init); resuming from an omniscient checkpoint restores both."""
    torch.manual_seed(11)
    src_agent = _tiny_xformer(cts=True, value_mode="bce")
    p_plain = tmp_path / "plain.pt"
    save_agent(p_plain, src_agent, update=10, run="plain")

    # 1. Resume from plain checkpoint into omniscient-critic run -> warm-starts priv_critic from agent
    dst_agent = _tiny_xformer(cts=True, value_mode="bce")
    dst_opt = torch.optim.Adam(dst_agent.parameters(), lr=1e-4)
    priv_cfg = AgentConfig(
        arch="transformer", d_model=src_agent.config.d_model, n_heads=src_agent.config.n_heads,
        prelude_layers=src_agent.config.prelude_layers, core_layers=src_agent.config.core_layers,
        postlude_layers=src_agent.config.postlude_layers, loops=src_agent.config.loops,
        pair_dim=0, aux={}, world_stats=True, cts=False, value_mode="bce",
    )
    priv = make_agent(priv_cfg)
    priv_opt = torch.optim.Adam(priv.parameters(), lr=1e-4)
    info = load_resume(p_plain, dst_agent, dst_opt, "cpu", priv_critic=priv, priv_opt=priv_opt)
    assert info["priv_critic"].startswith("warm_from_agent(")
    assert info["priv_optimizer"] is False
    assert torch.allclose(priv.value_head[2].weight, src_agent.value_head[2].weight)
    assert torch.allclose(priv.world_stat_proj[-1].weight, torch.zeros_like(priv.world_stat_proj[-1].weight))

    # 2. Save omniscient checkpoint (with priv_critic + priv_optimizer), mutate priv, then restore
    with torch.no_grad():
        priv.world_stat_proj[-1].weight.fill_(0.25)
    # Run one dummy step so priv_optimizer has state
    loss_dummy = priv.value_head[2].weight.pow(2).sum()
    loss_dummy.backward()
    priv_opt.step()
    p_omni = tmp_path / "omni.pt"
    save_agent(
        p_omni, dst_agent, update=20, run="omni",
        optimizer=dst_opt.state_dict(),
        priv_critic=priv.state_dict(),
        priv_optimizer=priv_opt.state_dict(),
    )

    dst_agent2 = _tiny_xformer(cts=True, value_mode="bce")
    dst_opt2 = torch.optim.Adam(dst_agent2.parameters(), lr=1e-4)
    priv2 = make_agent(priv_cfg)
    priv_opt2 = torch.optim.Adam(priv2.parameters(), lr=1e-4)
    info2 = load_resume(p_omni, dst_agent2, dst_opt2, "cpu", priv_critic=priv2, priv_opt=priv_opt2)
    assert info2["priv_critic"] == "resumed"
    assert info2["priv_optimizer"] is True
    assert torch.allclose(priv2.world_stat_proj[-1].weight, torch.full_like(priv2.world_stat_proj[-1].weight, 0.25))
    assert len(priv_opt2.state) > 0


