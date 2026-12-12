"""Unit tests for Ataraxos autoregressive CTS belief modeling, dynamic damping in PPO,
and MIRAS/Yaad Huber loss in value calibration."""

from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import ppk_py
import torch

from ppokemon_rl import auxiliary, engine
from ppokemon_rl.agent import AgentConfig, make_agent, save_agent
from ppokemon_rl.arena import PolicyPlayer
from ppokemon_rl.cts import SingleEnvCTSTracker, VecCTSTracker, _norm, cts_dex_maps
from ppokemon_rl.cts_belief import (
    BeliefConfig,
    CTSBeliefTransformer,
    belief_loss,
    build_causal_targets,
    collect_belief_dataset,
    load_belief_model,
    remap_belief_state_dict_vocab,
    save_belief_model,
    train_belief_model,
)
from ppokemon_rl.engine import random_seed
from ppokemon_rl.features import FOE_BASE, FOE_STRIDE, OBS_LEN, TEAM_SIZE
from ppokemon_rl.ppo import Config, collect, make_arena, ppo_update, update_ema
from ppokemon_rl.search import MatrixSearcher, SearchConfig
from ppokemon_rl.structured import MON_KNOWN_COL, StructuredBuffers
from ppokemon_rl.teams import build_team_pool


def _tiny_belief() -> CTSBeliefTransformer:
    return CTSBeliefTransformer(
        BeliefConfig(d_model=64, n_heads=4, emb_dim=16, enc_layers=1, dec_layers=1, dropout=0.1)
    )


def test_belief_teacher_forward_backward_and_reveal_conditioning() -> None:
    torch.manual_seed(0)
    rng = random.Random(1)
    pool, _ = build_team_pool("meta", rng, pool_size=32)
    assert pool is not None
    venv = ppk_py.VecEnv.from_pool(4, pool, random_seed(rng), threads=2, fast_rng=True)
    obs_flat = np.empty((8, OBS_LEN), dtype=np.float32)
    venv.observe_into(obs_flat)
    sbuf = StructuredBuffers(4)
    raw = sbuf.observe(venv, obs_flat)
    tr = VecCTSTracker(4)
    masked, gt = tr.update_and_mask(raw, obs_flat)

    # Reveal foe 0's item & 1 move in obs to test exact reveal conditioning
    mids = torch.from_numpy(masked.mon_ids.astype(np.int64))
    mfeats = torch.from_numpy(masked.mon_feats)
    gt_it_t = torch.from_numpy(gt.foe_item.astype(np.int64))
    gt_ab_t = torch.from_numpy(gt.foe_ability.astype(np.int64))
    gt_mv_t = torch.from_numpy(gt.foe_moves.astype(np.int64))
    mids[:, 6, 1] = gt_it_t[:, 0]
    mids[:, 6, 3] = gt_mv_t[:, 0, 2]

    gt_seq, it_m, ab_m, mv_m, obs_mids = build_causal_targets(
        mids, gt_it_t, gt_ab_t, gt_mv_t, mfeats[:, 6:12, MON_KNOWN_COL],
        permute_hidden_moves=True, reveal_drop=0.0,
    )
    # Revealed item on foe 0 has loss_mask False; revealed move landed in slot 0 with mv_mask False
    assert not it_m[:, 0].any()
    assert not mv_m[:, 0, 0].any()
    assert (gt_seq.view(-1, 6, 6)[:, 0, 2] == gt_mv_t[:, 0, 2]).all()
    # Unrevealed foes have active loss masks
    assert it_m[:, 1].any() and ab_m[:, 0].any() and mv_m[:, 0, 1].any()

    model = _tiny_belief()
    obs_t = type(masked)(
        field=torch.from_numpy(masked.field),
        mon_ids=obs_mids,
        mon_feats=mfeats,
        history=torch.from_numpy(masked.history.astype(np.int64)),
        extra=torch.from_numpy(masked.extra),
    )
    it_l, ab_l, mv_l = model.forward_teacher(obs_t, gt_seq)
    loss, st = belief_loss(it_l, ab_l, mv_l, gt_seq, it_m, ab_m, mv_m, label_smoothing=0.05)
    assert torch.isfinite(loss) and 0.0 < st["loss"] < 100.0 and st["nll_mv"] < 20.0
    loss.backward()
    grad_norm = sum(float(p.grad.abs().sum().item()) for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0


def test_belief_sample_worlds_enforces_reveals_item_clause_mega_limit_and_legality() -> None:
    torch.manual_seed(7)
    rng = random.Random(7)
    pool, _ = build_team_pool("meta", rng, pool_size=16)
    assert pool is not None
    env = ppk_py.Env("fast,0000000000000007", pool.team(0), pool.team(1))
    # Advance past Team Preview so opponent leads are active
    env.step(env.legal_choices(0)[0], env.legal_choices(1)[0])

    flat = np.frombuffer(env.observation_array(0), dtype=np.float32).copy()
    tr = SingleEnvCTSTracker()
    masked = tr.observe(env, 0, flat)

    # Inject a known reveal via tracker for foe teamIndex 0
    dex = cts_dex_maps("none")
    st_opp = env.omniscient_state()["sides"][1]["mons"]
    pub_mons = [
        {
            "species": m["baseSpecies"],
            "level": m.get("level", 50),
            "gender": m.get("gender", ""),
            "teamIndex": i,
            "itemGone": False,
            "seenOnField": (i < 2),
        }
        for i, m in enumerate(st_opp)
    ]
    row_by_ti = {}
    for j in range(TEAM_SIZE):
        if masked.mon_feats[6 + j, MON_KNOWN_COL] > 0.5:
            ti = int(np.clip(flat[FOE_BASE + FOE_STRIDE * j], 0, TEAM_SIZE - 1))
            row_by_ti[ti] = j

    model = _tiny_belief().eval()
    worlds = model.sample_worlds(
        masked, pub_mons, tr, row_by_ti, n_worlds=4, temp=1.0, cts_prior="none", rng=random.Random(99),
    )
    worlds_b = model.sample_worlds(
        masked, pub_mons, tr, row_by_ti, n_worlds=4, temp=1.0, cts_prior="none", rng=random.Random(1234),
    )
    world_map1 = model.sample_worlds(
        masked, pub_mons, tr, row_by_ti, n_worlds=1, temp=1.0, cts_prior="none", rng=random.Random(555),
    )
    assert len(worlds) == 4
    # World 0 is deterministic greedy MAP regardless of RNG seed or n_worlds!
    assert worlds[0] == worlds_b[0] == world_map1[0]
    # Worlds 1..3 remain stochastic across different RNG seeds
    assert worlds[1:] != worlds_b[1:]
    for w_team in worlds:
        assert len(w_team) == len(pub_mons)
        used_items: set[str] = set()
        mega_count = 0
        for pm, cset in zip(pub_mons, w_team):
            sp_n = _norm(pm["species"])
            # 1. Item Clause + valid species Mega Stone + <= 1 Mega per team
            it_n = _norm(cset["item"])
            if it_n:
                assert it_n not in used_items, f"Item Clause violated: {it_n}"
                used_items.add(it_n)
                iid = dex.item_to_id.get(it_n, 0)
                if iid in dex.mega_stone_ids:
                    mega_count += 1
                    assert it_n in dex.mega_stones_by_species.get(sp_n, ()), (sp_n, it_n)
            # 2. Legal ability
            ab_n = _norm(cset["ability"])
            legal_abs = set(dex.legal_abilities_by_species.get(sp_n, ()))
            if legal_abs:
                assert ab_n in legal_abs, (sp_n, ab_n)
            # 3. 4 distinct legal moves
            mvs = [_norm(m) for m in cset["moves"]]
            assert len(mvs) == 4 and len(set(mvs)) == 4, (sp_n, mvs)
            legal_mvs = dex.legal_moves_by_species.get(sp_n, frozenset())
            if legal_mvs:
                assert all(m in legal_mvs for m in mvs), (sp_n, mvs)
        assert mega_count <= 1, f"Multiple Mega Stones sampled in one team: {mega_count}"


def test_belief_save_load_and_vocab_remap(tmp_path: Path) -> None:
    model = _tiny_belief()
    ckpt = tmp_path / "belief.pt"
    save_belief_model(ckpt, model, run="unit")
    loaded, meta = load_belief_model(ckpt, "cpu")
    assert meta["dex_vocab"] == engine.active_dex_vocab()
    for k, v in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[k], v)

    # Simulate M-C -> M-D shifted vocab remap
    dst_vocab = engine.active_dex_vocab()
    src_vocab = {
        ns: [""] + names[4:] for ns, names in dst_vocab.items()
    }
    old_sd = copy.deepcopy(model.state_dict())
    torch.manual_seed(42)
    for k, drop in (
        ("species_emb.weight", 3),
        ("item_emb.weight", 3),
        ("ability_emb.weight", 3),
        ("move_enc.id_emb.weight", 3),
        ("item_head.weight", 3),
        ("item_head.bias", 3),
        ("ability_head.weight", 3),
        ("ability_head.bias", 3),
        ("move_head.weight", 3),
        ("move_head.bias", 3),
    ):
        t = old_sd[k]
        old_sd[k] = torch.randn((t.shape[0] - drop,) + tuple(t.shape[1:]), dtype=t.dtype)

    remapped, info = remap_belief_state_dict_vocab(old_sd, model, src_vocab=src_vocab, dst_vocab=dst_vocab)
    assert info["remapped"] is True
    model.load_state_dict(remapped)
    # Old index 1 == dst index 4 -> exact weight transfer!
    assert torch.equal(remapped["item_head.weight"][4], old_sd["item_head.weight"][1])
    assert torch.equal(remapped["move_head.bias"][4], old_sd["move_head.bias"][1])


def test_matrix_searcher_runs_with_belief_model() -> None:
    torch.manual_seed(0)
    rng = random.Random(3)
    pool, _ = build_team_pool("meta", rng, pool_size=16)
    assert pool is not None
    env = ppk_py.Env("fast,0000000000000003", pool.team(0), pool.team(1))
    env.step(env.legal_choices(0)[0], env.legal_choices(1)[0])

    policy = make_agent(AgentConfig(
        arch="transformer", d_model=64, n_heads=4, prelude_layers=1, core_layers=1, loops=1,
        aux=auxiliary.parse_heads("all,cts"), cts=True,
    ))
    belief = _tiny_belief()
    scfg = SearchConfig(
        top_k=3, opp_top_k=3, seeds=4, worlds=2, threads=2, cts=True, cts_prior="none",
        depth2_max_alive=0, amp=False,
    )
    searcher = MatrixSearcher(policy, "cpu", scfg, rng=random.Random(11), belief_model=belief)
    res = searcher.decide(env, 0)
    assert res.choice in env.legal_choices(0)
    assert res.leaves > 0


def test_ppo_dynamic_damping_magnet_kl_and_ema() -> None:
    cfg = Config(
        device="cpu", envs=4, rounds=16, minibatch=64, threads=2,
        arch="transformer", d_model=32, n_heads=4, prelude_layers=1, core_layers=1, loops=1,
        magnet_coef=0.1, magnet_coef_end=0.01, magnet_tau=0.9,
    )
    torch.manual_seed(0)
    rng = random.Random(0)
    agent = make_agent(AgentConfig(
        arch="transformer", d_model=32, n_heads=4, prelude_layers=1, core_layers=1, loops=1,
    ))
    magnet = copy.deepcopy(agent).eval()
    learner = PolicyPlayer(agent, "cpu")
    arena = make_arena(cfg, learner, rng)
    roll, _ = collect(arena, learner, cfg)
    opt = torch.optim.Adam(agent.parameters(), lr=1e-3)
    out = ppo_update(agent, opt, roll, cfg, magnet_agent=magnet, magnet_coef=0.1)
    assert "magnet_kl" in out and np.isfinite(out["magnet_kl"]) and out["magnet_kl"] >= 0.0

    # Verify EMA moves magnet strictly toward updated agent parameters
    before = [p.detach().clone() for p in magnet.parameters()]
    update_ema(magnet, agent, tau=0.9)
    for b, m, a in zip(before, magnet.parameters(), agent.parameters()):
        assert torch.allclose(m, 0.9 * b + 0.1 * a, atol=1e-6)


def test_belief_collect_and_train_end_to_end(tmp_path: Path) -> None:
    policy = make_agent(AgentConfig(
        arch="transformer", d_model=32, n_heads=4, prelude_layers=1, core_layers=1, loops=1,
        aux=auxiliary.parse_heads("all,cts"), cts=True,
    ))
    pol_path = tmp_path / "pol.pt"
    save_agent(pol_path, policy)

    data = collect_belief_dataset(
        pol_path, battles=8, teams="meta", mutate_frac=0.0, pool_size=16,
        envs=4, threads=2, seed=5, device="cpu", sample_prob=1.0, amp=False,
    )
    assert len(data["battle_id"]) > 16
    best_p = train_belief_model(
        data, tmp_path / "belief_run",
        cfg=BeliefConfig(d_model=32, n_heads=4, enc_layers=1, dec_layers=1, dropout=0.1),
        epochs=2, batch_size=32, lr=1e-3, reveal_drop=0.15, seed=5, device="cpu", amp=False,
    )
    assert best_p.is_file()
    loaded, _ = load_belief_model(best_p, "cpu")
    assert loaded.config.d_model == 32
