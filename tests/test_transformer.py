import random

import numpy as np
import ppk_py
import pytest
import torch

from ppokemon_rl import auxiliary
from ppokemon_rl.actions import N_LOGITS, PREVIEW, encode_env_actions
from ppokemon_rl.agent import Agent, AgentConfig, load_agent, make_agent, save_agent
from ppokemon_rl.arena import PolicyPlayer
from ppokemon_rl.engine import new_battle, random_seed
from ppokemon_rl.evaluate import play_match
from ppokemon_rl.features import (MOVE_REQUESTS, NO_ID, OVR_OWN_BASE, OVR_OWN_STRIDE, OWN_BASE,
                                  OWN_COUNT, OWN_STRIDE, R07_FOE_BASE, R07_FOE_STRIDE, TEAM_SIZE)
from ppokemon_rl.league import League
from ppokemon_rl.ppo import Config, collect, load_resume, make_arena, ppo_update
from ppokemon_rl.structured import (FIELD_DIM, HISTORY_LEN, MON_FEATS, MON_IDS, MON_ROWS,
                                    StructuredBuffers, StructuredObs, check_structured_engine,
                                    dex_tables_arrays, observe_env_structured)
from ppokemon_rl.teams import build_species_overrides_list, build_team_pool
from ppokemon_rl.transformer import LoopedEntityTransformer


def _small_xformer_cfg(**kw) -> AgentConfig:
    defaults = dict(
        arch="transformer",
        d_model=64,
        n_heads=4,
        prelude_layers=1,
        core_layers=1,
        loops=2,
        pair_dim=16,
        aux=auxiliary.HEADS,
    )
    defaults.update(kw)
    return AgentConfig(**defaults)


def test_dex_tables_and_structured_alignment():
    """Verify dex tables and exact alignment between R17 StructuredObs + extract_extra and flat obs,
    including after mid-battle switches reorder own live slots and under R05 species_overrides."""
    check_structured_engine()
    move_num, move_target, move_cond, species_feat = dex_tables_arrays()
    assert move_num.shape == (ppk_py.MOVE_VOCAB, 71)
    assert move_target.shape == (ppk_py.MOVE_VOCAB,)
    assert move_cond.shape == (ppk_py.MOVE_VOCAB, 7)
    assert species_feat.shape == (ppk_py.SPECIES_VOCAB, 26)
    assert np.isfinite(move_num).all() and np.isfinite(species_feat).all()
    assert (move_num[0] == 0).all() and (species_feat[0] == 0).all()

    rng = random.Random(42)
    pool, species = build_team_pool("meta", rng, mutate_frac=0.5, pool_size=32)
    n = 8
    overrides = build_species_overrides_list(n, species, 0.5, rng)
    venv = ppk_py.VecEnv.from_pool(
        n,
        pool,
        random_seed(rng),
        species_overrides=overrides,
        threads=2,
        fast_rng=True,
        autoreset="same_step",
        reset_fast_rng=True,
    )
    obs = np.zeros((2 * n, ppk_py.OBSERVATION_LEN), dtype=np.float32)
    final_obs = np.zeros((2 * n, ppk_py.OBSERVATION_LEN), dtype=np.float32)
    rows = np.zeros((2 * n * 1024, 4), dtype=np.int16)
    offsets = np.zeros(2 * n + 1, dtype=np.int32)
    ended = np.zeros(n, dtype=np.uint8)
    winners = np.zeros(n, dtype=np.int8)
    turns = np.zeros(n, dtype=np.int32)
    venv.bind(obs=obs, rows=rows, offsets=offsets, ended=ended, winners=winners, turns=turns, final_obs=final_obs)
    venv.observe_into(obs)
    venv.legal_actions_into(rows, offsets)
    sbuf = StructuredBuffers(n)

    saw_reordered = False
    for _ in range(30):
        s_obs = sbuf.observe(venv, obs)
        for row in range(2 * n):
            own_cnt = int(obs[row, OWN_COUNT])
            if own_cnt == 0:
                continue
            slot_to_ti = s_obs.extra[row, 0:6].astype(np.int64)
            if any(slot_to_ti[k] != k for k in range(own_cnt)):
                saw_reordered = True
            for k in range(own_cnt):
                ti = int(slot_to_ti[k])
                # Own species (+1) and HP fraction align after mapping live slot -> teamIndex
                flat_sp = int(obs[row, OWN_BASE + OWN_STRIDE * k + 1])
                struct_sp = int(s_obs.mon_ids[row, ti, 0])
                assert struct_sp == (0 if flat_sp == NO_ID else flat_sp + 1)

                flat_hp = obs[row, OWN_BASE + OWN_STRIDE * k + 3] / max(obs[row, OWN_BASE + OWN_STRIDE * k + 4], 1.0)
                struct_hp = float(s_obs.mon_feats[row, ti, 5])
                assert np.isclose(struct_hp, flat_hp, atol=1e-5)

                # R05 battle-scoped base stats scattered to teamIndex order match flat_obs
                flat_bs = obs[row, OVR_OWN_BASE + OVR_OWN_STRIDE * k : OVR_OWN_BASE + OVR_OWN_STRIDE * k + 6] / 100.0
                struct_bs = s_obs.extra[row, 30 + ti * 6 : 30 + (ti + 1) * 6]
                np.testing.assert_allclose(struct_bs, flat_bs, atol=1e-6)

            # Request move IDs (+1) align with flat_obs MOVE_REQUESTS
            for s_idx, at in enumerate(MOVE_REQUESTS):
                n_mv = int(obs[row, at])
                for j in range(4):
                    raw = int(obs[row, at + 1 + 3 * j])
                    expected = 0 if (j >= n_mv or raw == NO_ID or raw < 0) else raw + 1
                    assert int(s_obs.extra[row, 6 + s_idx * 4 + j]) == expected

            # Foe known mask matches R07 flat_obs known flag
            for fk in range(TEAM_SIZE):
                flat_known = obs[row, R07_FOE_BASE + R07_FOE_STRIDE * fk] > 0.5
                struct_known = s_obs.mon_feats[row, TEAM_SIZE + fk, 1] > 0.5
                assert flat_known == struct_known

        counts = np.diff(offsets)
        picks = np.array([rng.randrange(int(c)) if c > 0 else -1 for c in counts], dtype=np.int32)
        venv.step_bound(picks)

    assert saw_reordered, "expected switches to reorder own live slots during 30 random rounds"


def test_transformer_permutation_equivariance():
    """Permuting own teamIndex rows (and remapping `extra[0:6]` + history references) must leave
    value/policy identical (and permute bench/preview logits equivariantly with live slot order)."""
    torch.manual_seed(0)
    net = LoopedEntityTransformer(_small_xformer_cfg()).eval()

    obs = StructuredObs.zeros((2,))
    obs.field[:] = np.random.RandomState(1).randn(2, FIELD_DIM).astype(np.float32) * 0.2
    obs.field[:, 1] = 0
    obs.field[:, 3] = 0
    # Populate 6 distinct own Pokémon and 4 known foes
    rs = np.random.RandomState(2)
    obs.mon_ids[:, 0:6, 0] = np.arange(1, 7)
    obs.mon_ids[:, 0:6, 3:7] = np.arange(10, 34).reshape(6, 4)
    obs.mon_ids[:, 6:10, 0] = np.arange(20, 24)
    obs.mon_feats[:, 0:10, 1] = 1.0  # known
    obs.mon_feats[:, 0:6, 0] = 1.0   # is_mine
    obs.mon_feats[:, 0, 2] = 1.0     # own active A
    obs.mon_feats[:, 1, 3] = 1.0     # own active B
    obs.mon_feats[:, 6, 2] = 1.0     # foe active A
    obs.mon_feats[:, 7, 3] = 1.0     # foe active B
    obs.mon_feats[:, 0:10, 5] = rs.uniform(0.2, 1.0, size=(2, 10))
    obs.extra[:, 0:6] = np.arange(6, dtype=np.float32)
    obs.extra[:, 6:14] = np.array([10, 11, 12, 13, 14, 15, 16, 17], dtype=np.float32)
    obs.extra[:, 30:102] = rs.uniform(0.5, 1.5, size=(2, 72)).astype(np.float32)
    # Add a history event pointing to own mon row 2 targeting foe row 6
    obs.history[:, 0] = [1, 0, 2, 6, 15]

    with torch.no_grad():
        l1, v1, p1, a1 = net(obs.to("cpu"), aux=True)

    # 1. Permute own teamIndex storage order (rows 0..5), keeping live slot order identical!
    #    Everything (logits, value, pair, aux) must be IDENTICAL!
    perm = np.array([3, 5, 0, 4, 1, 2], dtype=np.int64)  # new_row -> old_row
    inv_perm = np.argsort(perm)  # old_row -> new_row
    obs_p = obs.slice_rows(np.array([0, 1]))
    obs_p.mon_ids[:, 0:6] = obs.mon_ids[:, perm]
    obs_p.mon_feats[:, 0:6] = obs.mon_feats[:, perm]
    own_bs = obs.extra[:, 30:66].reshape(2, 6, 6)
    obs_p.extra[:, 30:66] = own_bs[:, perm].reshape(2, 36)
    # live slot k previously pointed to old_row k -> now points to new_row inv_perm[k]
    obs_p.extra[:, 0:6] = inv_perm.astype(np.float32)
    obs_p.history[:, 0, 2] = int(inv_perm[2])

    with torch.no_grad():
        l2, v2, p2, a2 = net(obs_p.to("cpu"), aux=True)

    torch.testing.assert_close(v1, v2, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(l1, l2, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p1, p2, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(a1["hp"], a2["hp"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(a1["faint"], a2["faint"], atol=1e-5, rtol=1e-5)

    # 2. Swap bench live slots 2 and 4 -> switch logits (40+2 vs 40+4), preview logits, and aux["hp"][2 vs 4] swap!
    obs_sw = obs.slice_rows(np.array([0, 1]))
    live_swap = np.array([0, 1, 4, 3, 2, 5], dtype=np.float32)
    obs_sw.extra[:, 0:6] = live_swap
    with torch.no_grad():
        l3, v3, _, a3 = net(obs_sw.to("cpu"), aux=True)

    torch.testing.assert_close(v1, v3, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(l1[:, 40 + 2], l3[:, 40 + 4], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(l1[:, 40 + 4], l3[:, 40 + 2], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(l1[:, PREVIEW + 2 * 4 : PREVIEW + 3 * 4],
                               l3[:, PREVIEW + 4 * 4 : PREVIEW + 5 * 4], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(a1["hp"][:, 2], a3["hp"][:, 4], atol=1e-5, rtol=1e-5)


def test_transformer_foe_active_target_selection():
    """When foe active slot A is empty/fainted and foe active slot B occupies row 6 (`foe_entries[0]`),
    target +1 (idx 3) must NOT alias foe B, while target +2 (idx 4) MUST attend to foe B."""
    torch.manual_seed(3)
    net = LoopedEntityTransformer(_small_xformer_cfg()).eval()

    obs_a = StructuredObs.zeros((1,))
    obs_a.mon_ids[0, 0:6, 0] = np.arange(1, 7)
    obs_a.mon_feats[0, 0:6, 0] = 1.0
    obs_a.mon_feats[0, 0:6, 1] = 1.0
    obs_a.mon_feats[0, 0, 2] = 1.0
    obs_a.mon_feats[0, 1, 3] = 1.0
    obs_a.extra[0, 0:6] = np.arange(6, dtype=np.float32)
    obs_a.extra[0, 6:10] = [10, 11, 12, 13]
    # Only foe B is alive and occupies row 6 (active_a=0, active_b=1)
    obs_a.mon_ids[0, 6, 0] = 50
    obs_a.mon_feats[0, 6, 1] = 1.0
    obs_a.mon_feats[0, 6, 2] = 0.0  # active_a = 0
    obs_a.mon_feats[0, 6, 3] = 1.0  # active_b = 1
    obs_a.mon_feats[0, 6, 5] = 0.8

    # Move the same foe B to row 7 (keeping active_b=1, active_a=0) -> identical logits!
    obs_b = obs_a.slice_rows(np.array([0]))
    obs_b.mon_ids[0, 7] = obs_a.mon_ids[0, 6]
    obs_b.mon_feats[0, 7] = obs_a.mon_feats[0, 6]
    obs_b.mon_ids[0, 6] = 0
    obs_b.mon_feats[0, 6] = 0

    with torch.no_grad():
        la, va, _ = net(obs_a.to("cpu"))
        lb, vb, _ = net(obs_b.to("cpu"))

    torch.testing.assert_close(la, lb, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(va, vb, atol=1e-5, rtol=1e-5)

    # Specifically check that target +1 (t=3) uses zero foe key -> target score equals target_bias[3],
    # while target +2 (t=4) differs because foe B is present!
    # Move 0, non-mega: logit(m=0, t=3, mega=0) = idx (0*5 + 3)*2 = 6; t=4 -> idx 8
    diff_t3_t4 = (la[0, 8] - net.target_bias[4]) - (la[0, 6] - net.target_bias[3])
    assert abs(float(diff_t3_t4.detach().item())) > 1e-4


def test_transformer_loops_and_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(7)
    cfg = _small_xformer_cfg(loops=3)
    agent = make_agent(cfg)
    assert isinstance(agent, LoopedEntityTransformer) and agent.needs_structured

    obs = StructuredObs.zeros((4,))
    obs.mon_ids[:, 0:6, 0] = np.arange(1, 7)
    obs.mon_feats[:, 0:6, 0:2] = 1.0
    obs.extra[:, 0:6] = np.arange(6, dtype=np.float32)
    t_obs = obs.to("cpu")

    l1, v1, _ = agent(t_obs, loops=1)
    l3, v3, _ = agent(t_obs)
    l5, v5, _ = agent(t_obs, loops=5)
    assert l1.shape == (4, N_LOGITS) and l5.shape == (4, N_LOGITS)
    assert not torch.allclose(l1, l3)
    assert not torch.allclose(l3, l5)
    # Test backward pass through looped core
    (l3.sum() + v3.sum()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for n, p in agent.named_parameters() if "aux." not in n and "pair_" not in n)

    # Save & load checkpoint roundtrip
    ckpt = tmp_path / "xformer.pt"
    opt = torch.optim.Adam(agent.parameters(), lr=1e-3)
    opt.step()
    save_agent(ckpt, agent, optimizer=opt.state_dict(), update=12, run="test-xf")
    loaded, info = load_agent(ckpt, device="cpu")
    assert isinstance(loaded, LoopedEntityTransformer)
    assert info["update"] == 12 and loaded.config.arch == "transformer" and loaded.config.loops == 3
    with torch.no_grad():
        la, va, pa = agent.eval()(t_obs)
        lb, vb, pb = loaded.eval()(t_obs)
    torch.testing.assert_close(la, lb)
    torch.testing.assert_close(va, vb)
    torch.testing.assert_close(pa, pb)

    # Resume into a fresh agent + optimizer
    fresh = make_agent(cfg)
    fresh_opt = torch.optim.Adam(fresh.parameters(), lr=1e-3)
    rinfo = load_resume(str(ckpt), fresh, fresh_opt, "cpu")
    assert rinfo["optimizer"] is True and rinfo["update"] == 12
    with torch.no_grad():
        lc, _, _ = fresh.eval()(t_obs)
    torch.testing.assert_close(la, lc)


def test_mixed_transformer_vs_mlp_arena():
    """A LoopedEntityTransformer and a legacy flat-MLP Agent must play directly against each other
    inside the same Arena (in either seat order)."""
    torch.manual_seed(11)
    xf = make_agent(_small_xformer_cfg())
    mlp = Agent(AgentConfig(hidden=64, pokemon_dim=32, pair_dim=16))
    p_xf = PolicyPlayer(xf, "cpu", loops=3)
    p_mlp = PolicyPlayer(mlp, "cpu")
    assert p_xf.needs_structured and not p_mlp.needs_structured

    rng = random.Random(11)
    res1 = play_match(p_xf, p_mlp, 10, rng, envs=4, threads=2)
    assert res1["wins"] + res1["losses"] + res1["draws"] == 10 and res1["panics"] == 0
    res2 = play_match(p_mlp, p_xf, 10, rng, envs=4, threads=2)
    assert res2["wins"] + res2["losses"] + res2["draws"] == 10 and res2["panics"] == 0


@pytest.mark.parametrize("opponent", ["self", "league", "simple_heuristics"])
def test_transformer_ppo_and_league_update(opponent):
    cfg = Config(
        device="cpu",
        arch="transformer",
        d_model=64,
        n_heads=4,
        prelude_layers=1,
        core_layers=1,
        loops=2,
        pair_dim=16,
        envs=6,
        rounds=30,
        minibatch=64,
        opponent=opponent,
        league_size=2,
        threads=2,
    )
    torch.manual_seed(0)
    rng = random.Random(0)
    agent = make_agent(_small_xformer_cfg())
    learner = PolicyPlayer(agent, "cpu")
    league = None
    if opponent == "league":
        league = League("cpu", size=2)
        s0 = league.add(agent, "snap_0")
        s1 = league.add(make_agent(_small_xformer_cfg()), "snap_1")
        # Force overflow while s0/s1 are in_play, then verify reset_in_play trims back to size
        s0.in_play = 1
        s1.in_play = 1
        league.add(make_agent(_small_xformer_cfg()), "snap_2")
        assert len(league.members) == 3
        league.reset_in_play()
        assert len(league.members) == 2
        assert all(m.in_play == 0 for m in league.members)

    arena = make_arena(cfg, learner, rng, league)
    roll, stats = collect(arena, learner, cfg)
    assert stats["battles"] > 0 and stats["panics"] == 0
    assert len(roll.struct) == len(roll)
    if opponent == "league":
        assert sum(m.games for m in league.members) > 0

    before = [p.detach().clone() for p in agent.parameters()]
    out = ppo_update(agent, torch.optim.Adam(agent.parameters(), lr=1e-3), roll, cfg)
    assert all(np.isfinite(v) for v in out.values())
    assert "aux_hp" in out and "aux_faint" in out
    assert any(not torch.equal(a, b) for a, b in zip(before, agent.parameters()))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_transformer_cuda_bf16_and_vmap():
    torch.manual_seed(0)
    device = torch.device("cuda")
    for extra_kw in (
        dict(loops=3),
        dict(core_layers=3, postlude_layers=1, loops=2, inj_mode="norm_gate", inj_gate_rank=8),
        dict(core_layers=2, postlude_layers=1, loops=3, inj_mode="norm_gate", loop_rank=8),
    ):
        agent = make_agent(_small_xformer_cfg(d_model=128, n_heads=4, **extra_kw)).to(device)
        league = League(device, size=6, amp=True, gpu_size=4)
        for i in range(6):
            league.add(agent, f"snap_{i}", restack=False)
        league.refresh_working_set(random.Random(7))
        assert len(league.members) == 6 and len(league.active_members()) == 4
        # Stacked GPU params must be BF16 (halving VRAM) while CPU RAM archive stays FP32
        grp = league._groups[league._default_group]
        assert all(
            v.dtype == torch.bfloat16 for v in grp.params.values() if v.is_floating_point()
        )
        assert all(
            p.dtype == torch.float32 for p in league.members[0].agent.parameters() if p.is_floating_point()
        )

        obs_s = StructuredObs.zeros((4, 8))
        obs_s.mon_ids[..., 0:6, 0] = np.arange(1, 7)
        obs_s.mon_feats[..., 0:6, 0:2] = 1.0
        obs_s.extra[..., 0:6] = np.arange(6, dtype=np.float32)

        logits, values, pair = league.forward([0, 1, 2, 3], obs_s.to(device))
        assert logits.shape == (4, 8, N_LOGITS)
        assert values.shape == (4, 8)
        assert pair.shape == (4, 8, 16)
        assert torch.isfinite(logits).all() and torch.isfinite(values).all() and torch.isfinite(pair).all()


def test_observe_env_structured_single_env():
    """Verify `observe_env_structured` + `PolicyPlayer.act_single` drives a single `ppk_py.Env`
    battle (the exact path used by `showdown_bench.py`) cleanly from turn 0 to completion."""
    torch.manual_seed(5)
    net = make_agent(_small_xformer_cfg()).eval()
    player = PolicyPlayer(net, "cpu", greedy=True, loops=4)
    env = new_battle(random.Random(12345))
    steps = 0
    while not env.done and steps < 400:
        picks = []
        for side in (0, 1):
            choices = env.legal_choices(side)
            if not choices:
                picks.append(None)
                continue
            obs_flat = np.frombuffer(env.observation_array(side), dtype=np.float32).copy()
            comps = encode_env_actions(env, side, obs_flat)
            s_obs = observe_env_structured(env, side, obs_flat)
            idx, logp, val = player.act_single(s_obs, comps)
            assert 0 <= idx < len(choices) and np.isfinite(logp) and np.isfinite(val)
            picks.append(choices[idx])
        env.step(*picks)
        steps += 1
    assert env.done


def _dummy_struct_obs(batch: int = 4) -> StructuredObs:
    obs_s = StructuredObs.zeros((batch,))
    obs_s.mon_ids[..., 0:6, 0] = np.arange(1, 7)
    obs_s.mon_ids[..., 6:12, 0] = np.arange(7, 13)
    obs_s.mon_feats[..., 0:12, 0:2] = 1.0
    obs_s.mon_feats[..., 6, 2] = 1.0
    obs_s.mon_feats[..., 7, 3] = 1.0
    obs_s.extra[..., 0:6] = np.arange(6, dtype=np.float32)
    return obs_s.to("cpu")


def test_ekbote_norm_gate_and_postlude_forward_backward_checkpoint(tmp_path):
    """Verify Gen-5 Middle-Stack (`prelude=1, core=3x2, postlude=1, inj_mode='norm_gate'`)
    forward, test-time loop scaling (`loops=3`), full gradient flow, and checkpoint round-trip."""
    torch.manual_seed(17)
    cfg = _small_xformer_cfg(
        prelude_layers=1,
        core_layers=3,
        postlude_layers=1,
        loops=2,
        inj_mode="norm_gate",
        inj_gate_rank=8,
        cts=True,
        aux=auxiliary.parse_heads("all,cts"),
    )
    net = make_agent(cfg)
    assert net.inj_proj is None and net.inj_norm is None
    assert net.inj_norm_x is not None and net.inj_norm_h is not None
    assert net.inj_gate_down is not None and net.inj_gate_up is not None
    assert len(net.postlude) == 1

    obs_s = _dummy_struct_obs(4)
    logits, val, pair, aux_out = net(obs_s, aux=True)
    assert logits.shape == (4, N_LOGITS) and val.shape == (4,) and pair.shape == (4, 16)
    assert torch.isfinite(logits).all() and torch.isfinite(val).all() and torch.isfinite(pair).all()
    assert "foe_item" in aux_out and "foe_ability" in aux_out and "foe_moves" in aux_out

    # Test-time loop scaling (eval_loops=3 > train loops=2) works cleanly and changes output
    with torch.no_grad():
        logits_3, val_3, _ = net(obs_s, loops=3)
    assert torch.isfinite(logits_3).all() and torch.isfinite(val_3).all()
    assert not torch.allclose(logits, logits_3)

    # Full gradient flow through norm_gate, core, and postlude
    loss = logits.pow(2).mean() + val.pow(2).mean() + pair.pow(2).mean()
    loss.backward()
    for name in (
        "inj_norm_x.weight",
        "inj_norm_h.weight",
        "inj_gate_down.weight",
        "inj_gate_up.weight",
        "inj_gate_up.bias",
        "postlude.0.out_proj.weight",
        "postlude.0.ffn.w3.weight",
    ):
        p = dict(net.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0

    # Save / reload round-trip is bit-exact
    ckpt_path = tmp_path / "gen5.pt"
    save_agent(ckpt_path, net, run="test-gen5", update=1)
    loaded, _ = load_agent(ckpt_path, "cpu")
    assert loaded.config == net.config
    assert loaded.cts is True
    net.eval()
    with torch.no_grad():
        l1, v1, p1 = net(obs_s)
        l2, v2, p2 = loaded(obs_s)
    torch.testing.assert_close(l1, l2)
    torch.testing.assert_close(v1, v2)
    torch.testing.assert_close(p1, p2)


def test_ekbote_loop_matrix_zero_init_and_specialization(tmp_path):
    """Verify Loop Matrix (`loop_rank=8`) matches strict weight sharing at init (`lora_b=0`),
    receives finite gradients on `lora_a`/`lora_b`/`loop_mix`, and round-trips through checkpoints."""
    torch.manual_seed(23)
    base_net = make_agent(_small_xformer_cfg(core_layers=2, loops=3, postlude_layers=1, inj_mode="norm_gate"))
    lm_net = make_agent(
        _small_xformer_cfg(core_layers=2, loops=3, postlude_layers=1, inj_mode="norm_gate", loop_rank=8)
    )
    # Copy all shared weights into lm_net; Loop Matrix `lora_b` is zero-init so outputs match exactly
    incompat = lm_net.load_state_dict(base_net.state_dict(), strict=False)
    assert not incompat.unexpected_keys
    assert all(
        k.endswith((".lora_a", ".lora_b", ".loop_mix")) for k in incompat.missing_keys
    )

    obs_s = _dummy_struct_obs(4)
    base_net.eval()
    lm_net.eval()
    with torch.no_grad():
        lb, vb, pb = base_net(obs_s)
        ll, vl, pl = lm_net(obs_s)
    torch.testing.assert_close(lb, ll, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(vb, vl, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(pb, pl, atol=1e-5, rtol=1e-5)

    # Two optimizer steps wake up lora_b -> lora_a & loop_mix and diverge from strict weight sharing
    lm_net.train()
    opt = torch.optim.Adam(lm_net.parameters(), lr=1e-2)
    for _ in range(2):
        opt.zero_grad()
        out_l, out_v, _ = lm_net(obs_s)
        (out_l.pow(2).mean() + out_v.pow(2).mean()).backward()
        opt.step()
    lm_params = dict(lm_net.named_parameters())
    assert lm_params["core.0.qkv.lora_b"].abs().sum().item() > 0
    assert lm_params["core.0.qkv.lora_a"].grad is not None and torch.isfinite(lm_params["core.0.qkv.lora_a"].grad).all()
    assert lm_params["core.0.qkv.loop_mix"].grad is not None

    ckpt_path = tmp_path / "loop_matrix.pt"
    save_agent(ckpt_path, lm_net, run="test-lm", update=2)
    reloaded, _ = load_agent(ckpt_path, "cpu")
    assert reloaded.config.loop_rank == 8
    lm_net.eval()
    with torch.no_grad():
        torch.testing.assert_close(lm_net(obs_s)[0], reloaded(obs_s)[0])


def test_legacy_checkpoint_backward_compat(tmp_path):
    """Simulate a pre-Gen-5 checkpoint missing the new AgentConfig fields and verify `load_agent`
    and `load_resume` load it with zero key mismatches and bit-identical outputs."""
    torch.manual_seed(31)
    legacy = make_agent(_small_xformer_cfg(core_layers=2, loops=3, cts=True)).eval()
    ckpt_path = tmp_path / "legacy_gen4.pt"
    save_agent(ckpt_path, legacy, run="legacy-004", update=10)

    # Strip the new Gen-5 keys from `agent_config` to mimic an older saved file on disk
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for k in ("postlude_layers", "inj_mode", "inj_gate_rank", "loop_rank"):
        payload["agent_config"].pop(k, None)
    torch.save(payload, ckpt_path)

    loaded, _ = load_agent(ckpt_path, "cpu")
    assert loaded.config.postlude_layers == 0
    assert loaded.config.inj_mode == "legacy"
    assert loaded.config.loop_rank == 0

    obs_s = _dummy_struct_obs(3)
    with torch.no_grad():
        torch.testing.assert_close(legacy(obs_s)[0], loaded(obs_s)[0])

    # Verify `load_resume` also accepts the stripped legacy checkpoint
    resumed = make_agent(_small_xformer_cfg(core_layers=2, loops=3, cts=True))
    opt = torch.optim.Adam(resumed.parameters(), lr=1e-4)
    info = load_resume(ckpt_path, resumed, opt, "cpu")
    assert info["run"] == "legacy-004"


def test_heterogeneous_league_vmap_and_cts_distill():
    """Verify `League` buckets legacy Gen-4, Gen-5 `norm_gate + postlude`, and `loop_rank=8`
    snapshots into separate `torch.vmap` stacks, and verify CTS `distill_update` transfers a
    legacy CTS teacher into a Gen-5 `norm_gate + postlude` CTS student."""
    from ppokemon_rl.distill import DistillConfig, _build_rollout_arena, distill_update

    torch.manual_seed(41)
    cts_aux = auxiliary.parse_heads("all,cts")
    teacher = make_agent(_small_xformer_cfg(core_layers=2, loops=3, cts=True, aux=cts_aux)).eval()
    student = make_agent(
        _small_xformer_cfg(
            core_layers=3,
            postlude_layers=1,
            loops=2,
            inj_mode="norm_gate",
            inj_gate_rank=8,
            cts=True,
            aux=cts_aux,
        )
    )
    lm_agent = make_agent(
        _small_xformer_cfg(
            core_layers=2,
            postlude_layers=1,
            loops=3,
            inj_mode="norm_gate",
            loop_rank=8,
            cts=True,
            aux=cts_aux,
        )
    ).eval()

    league = League("cpu", size=8)
    s0 = league.add(teacher, "gen4_legacy")
    s1 = league.add(student, "gen5_norm_gate_a")
    s1b = league.add(student, "gen5_norm_gate_b")
    s2 = league.add(lm_agent, "gen5_loop_matrix_a")
    s2b = league.add(lm_agent, "gen5_loop_matrix_b")
    assert len(league._groups) == 3

    # Explicitly exercise `torch.vmap` on every architecture bucket (including stacked S=2
    # `norm_gate + postlude` and `LoopMatrixLinear`) and verify agreement with direct forward
    obs_sb = StructuredObs.zeros((2, 3))
    obs_sb.mon_ids[..., 0:6, 0] = np.arange(1, 7)
    obs_sb.mon_feats[..., 0:6, 0:2] = 1.0
    obs_sb.extra[..., 0:6] = np.arange(6, dtype=np.float32)
    for rows, grp, ref_model in (
        ([s0.row], s0.group, teacher),
        ([s1.row, s1b.row], s1.group, student.eval()),
        ([s2.row, s2b.row], s2.group, lm_agent),
    ):
        obs_in = obs_sb.index(np.arange(len(rows))).to("cpu")
        l_v, v_v, p_v = league.forward(rows, obs_in, group=grp)
        assert l_v.shape == (len(rows), 3, N_LOGITS)
        assert torch.isfinite(l_v).all() and torch.isfinite(v_v).all() and torch.isfinite(p_v).all()
        with torch.no_grad():
            l_ref, v_ref, _ = ref_model(obs_in.row(0))
        torch.testing.assert_close(l_v[0], l_ref, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(v_v[0], v_ref, atol=1e-4, rtol=1e-4)

    # Run 1 CTS distillation chunk from legacy teacher -> Gen-5 student
    d_cfg = DistillConfig(
        device="cpu",
        amp=False,
        teams="vgc_mix",
        meta_frac=0.5,
        mutate_frac=0.2,
        pool_size=32,
        envs=4,
        rounds=6,
        threads=2,
        fast_rng=True,
        epochs=1,
        minibatch=32,
        league_frac=0.8,
        cts=True,
        aux="all,cts",
    )
    rng = random.Random(41)
    t_player = PolicyPlayer(teacher, "cpu")
    arena = _build_rollout_arena(d_cfg, t_player, t_player, False, league, rng)
    collect_cfg = Config(device="cpu", amp=False, envs=4, rounds=6, threads=2, fast_rng=True, cts=True)
    roll, c_stats = collect(arena, t_player, collect_cfg, update_league_stats=False)
    assert len(roll) > 0 and c_stats["panics"] == 0
    assert len(roll.cts_gt) == len(roll)
    assert roll.targets is not None and roll.targets.foe_item is not None

    before = [p.detach().clone() for p in student.parameters()]
    opt = torch.optim.AdamW(student.parameters(), lr=1e-3)
    u_stats = distill_update(student, teacher, opt, roll, d_cfg)
    assert all(np.isfinite(v) for v in u_stats.values())
    assert u_stats["aux_loss"] > 0.0
    assert any(not torch.equal(a, b) for a, b in zip(before, student.parameters()))


def test_league_ram_archive_and_gpu_working_set():
    """Verify RAM-backed League archive (`gpu_size` < `size`): full archive lives in CPU RAM,
    only active working set + pinned specialists are stacked into `_groups`, sampling & exploiter
    curriculum strictly select active snapshots, and adding past `gpu_size` demotes to RAM rather
    than deleting."""
    from ppokemon_rl.exploiter import ExploiterManager

    torch.manual_seed(55)
    rng = random.Random(55)
    base_a = make_agent(_small_xformer_cfg(core_layers=2, loops=2))
    base_b = make_agent(_small_xformer_cfg(core_layers=3, postlude_layers=1, loops=2, inj_mode="norm_gate"))

    league = League("cpu", size=20, exploiter_size=10, gpu_size=6, exploiter_gpu_size=3)
    mains = []
    for i in range(12):
        m = league.add(base_a if i < 6 else base_b, f"main_{i:02d}", role="main", restack=False)
        mains.append(m)
    exps = []
    for i in range(6):
        e = league.add(base_a if i < 3 else base_b, f"exp_{i:02d}", role="exploiter", restack=False)
        exps.append(e)
    sp0 = league.add(base_b, "spec_pt", role="specialist", archetype="perishtrap", restack=False)
    sp1 = league.add(base_b, "spec_tr", role="specialist", archetype="trickroom", restack=False)

    # Mark an older main snapshot as very hard (0% learner WR) so PFSP strongly favors it
    mains[0].wins, mains[0].games = 0.0, 50.0
    for m in mains[1:8]:
        m.wins, m.games = 49.0, 50.0

    league.refresh_working_set(rng)
    assert len(league.members) == 20
    assert len(league.active_members("main")) == 6
    assert len(league.active_members("exploiter")) == 3
    assert len(league.active_members("specialist")) == 2
    assert sp0.active and sp1.active
    assert all(m.active for m in mains[-4:])  # newest 4 frontier mains pinned
    assert all(e.active for e in exps[-2:])   # newest 2 frontier exploiters pinned
    assert mains[0].active                    # hardest historical main pulled from RAM via PFSP

    # Inactive snapshots are archived in RAM only (`row == -1`, `group == ()`)
    inactive = [m for m in league.members if not m.active]
    assert len(inactive) == 9
    assert all(m.row == -1 and m.group == () for m in inactive)

    # Sampling for every role & ExploiterManager curriculum ONLY pick active stacked snapshots
    for _ in range(40):
        for role in (None, "main", "exploiter", "specialist"):
            s = league.sample(rng, role=role)
            assert s.active and s.row >= 0 and s.group in league._groups
    league.reset_in_play()

    exp_mgr = ExploiterManager(base_b, "cpu", amp=False)
    learner = PolicyPlayer(base_b, "cpu")
    pair_fn = exp_mgr.make_pairing(league, learner, rng)
    for k in range(30):
        p1, p2 = pair_fn(k)
        for p in (p1, p2):
            if p is not exp_mgr.player and p is not learner:
                assert p.active and p.row >= 0
    league.reset_in_play()

    # Adding a new main snapshot demotes easiest active main to RAM instead of dropping from archive
    league.add(base_b, "main_12", role="main")
    assert len(league.members_by_role("main")) == 13  # still in RAM archive (< size=20)
    assert len(league.active_members("main")) == 6    # GPU working set stays capped at 6

    # Exercise live Arena rollout against the RAM-backed heterogeneous working set
    cfg = Config(
        arch="transformer", opponent="league", league_frac=1.0,
        teams="random", envs=4, rounds=4, threads=2, fast_rng=True,
        device="cpu", amp=False, epochs=1, minibatch=32,
    )
    arena = make_arena(cfg, learner, rng, league)
    roll, stats = collect(arena, learner, cfg)
    assert len(roll) > 0 and stats["panics"] == 0
