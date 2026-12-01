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
    agent = make_agent(_small_xformer_cfg(d_model=128, n_heads=4, loops=3)).to(device)
    league = League(device, size=4, amp=True)
    for i in range(4):
        league.add(agent, f"snap_{i}")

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
