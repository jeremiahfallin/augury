"""Unit and integration tests for the CTS BringValueTransformer (`bring_value.py`)."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import ppk_py
import pytest
import torch

from ppokemon_rl.actions import COMPONENTS, encode_env_actions
from ppokemon_rl.agent import AgentConfig, make_agent, save_agent
from ppokemon_rl.arena import PolicyPlayer
from ppokemon_rl.bring_value import (
    NUM_OUTCOMES,
    OUTCOME_ROLES_MY,
    OUTCOME_ROLES_OPP,
    OUTCOME_SEQ,
    SEQ4_TO_OUTCOME,
    BringConfig,
    BringValueTransformer,
    collect_bring_dataset,
    decode_preview_comps,
    is_bring6_preview_comps,
    load_bring_model,
    remap_bring_state_dict_vocab,
    save_bring_model,
    train_bring_model,
)
from ppokemon_rl.evaluate import play_match
from ppokemon_rl.search import MatrixSearcher, SearchConfig
from ppokemon_rl.structured import MON_STAT_SLICE, StructuredObs, observe_env_structured
from ppokemon_rl.teams import build_team_pool


def _make_sample_env(seed_idx: int = 0) -> tuple[ppk_py.Env, StructuredObs, np.ndarray]:
    pool, _ = build_team_pool("meta_md", random.Random(42))
    t0 = pool.team(seed_idx % len(pool))
    t1 = pool.team((seed_idx + 1) % len(pool))
    env = ppk_py.Env(f"1,2,3,{seed_idx + 1}", t0, t1)
    obs_flat = np.frombuffer(env.observation_array(0), dtype=np.float32).copy()
    s_obs = observe_env_structured(env, 0, obs_flat)
    comps = encode_env_actions(env, 0, obs_flat)
    return env, s_obs, comps


def test_90_outcome_bijection():
    assert NUM_OUTCOMES == 90
    assert OUTCOME_SEQ.shape == (90, 4)
    assert OUTCOME_ROLES_MY.shape == (90, 6)
    assert OUTCOME_ROLES_OPP.shape == (90, 6)
    assert len({tuple(row.tolist()) for row in OUTCOME_SEQ}) == 90

    # Every canonical outcome has 4 permutations mapping to the same ID
    for oid, (la, lb, ba, bb) in enumerate(OUTCOME_SEQ.tolist()):
        assert la < lb and ba < bb
        assert len({la, lb, ba, bb}) == 4
        for l0, l1 in ((la, lb), (lb, la)):
            for b0, b1 in ((ba, bb), (bb, ba)):
                assert int(SEQ4_TO_OUTCOME[l0, l1, b0, b1]) == oid

    # Real engine Team Preview has 360 legal choices = 90 outcomes x 4 exact permutations each
    env, s_obs, comps = _make_sample_env(0)
    assert len(env.legal_choices(0)) == 360
    assert is_bring6_preview_comps(comps)
    out_ids = decode_preview_comps(comps, s_obs.extra[:6])
    assert out_ids.shape == (360,)
    assert (out_ids >= 0).all()
    uniq, counts = np.unique(out_ids, return_counts=True)
    assert len(uniq) == 90
    assert np.all(counts == 4)


def test_strict_cts_zero_leakage():
    torch.manual_seed(7)
    _, s_obs, _ = _make_sample_env(2)
    model = BringValueTransformer(BringConfig(d_model=64, n_heads=4, n_layers=2, dropout=0.0)).eval()

    # Corrupt all hidden opponent attributes (item, ability, 4 moves, all foe mon_feats)
    s_mut = StructuredObs(
        field=s_obs.field.copy(),
        mon_ids=s_obs.mon_ids.copy(),
        mon_feats=s_obs.mon_feats.copy(),
        history=s_obs.history.copy(),
        extra=s_obs.extra.copy(),
    )
    s_mut.mon_ids[6:12, 1] = 17
    s_mut.mon_ids[6:12, 2] = 23
    s_mut.mon_ids[6:12, 3:7] = np.arange(1, 25, dtype=np.int16).reshape(6, 4)
    s_mut.mon_feats[6:12, :] = 123.45

    b_orig = StructuredObs.stack([s_obs])
    b_mut = StructuredObs.stack([s_mut])

    u_m_orig = model.score_marginal(b_orig, amp=False)
    u_m_mut = model.score_marginal(b_mut, amp=False)
    assert torch.equal(u_m_orig, u_m_mut), "Marginal BringValueTransformer leaked hidden foe fields!"

    base_o, val_o = model.encode_obs(b_orig.to("cpu"))
    base_m, val_m = model.encode_obs(b_mut.to("cpu"))
    my_k = torch.arange(10, dtype=torch.long).unsqueeze(0)
    u_j_orig = model.score_joint_from_base(base_o, val_o, my_k, amp=False)
    u_j_mut = model.score_joint_from_base(base_m, val_m, my_k, amp=False)
    assert torch.equal(u_j_orig, u_j_mut), "Joint BringValueTransformer leaked hidden foe fields!"


def test_slot_permutation_invariance():
    torch.manual_seed(11)
    _, s_obs, _ = _make_sample_env(3)
    model = BringValueTransformer(BringConfig(d_model=64, n_heads=4, n_layers=2, dropout=0.0)).eval()

    # Random permutations of own 0..5 and foe 6..11
    perm_my = np.array([3, 0, 5, 2, 1, 4], dtype=np.int64)
    perm_opp = np.array([4, 2, 5, 0, 3, 1], dtype=np.int64)
    inv_my = np.argsort(perm_my)
    inv_opp = np.argsort(perm_opp)

    # Apply slot permutations to StructuredObs
    s_perm = StructuredObs(
        field=s_obs.field.copy(),
        mon_ids=s_obs.mon_ids.copy(),
        mon_feats=s_obs.mon_feats.copy(),
        history=s_obs.history.copy(),
        extra=s_obs.extra.copy(),
    )
    s_perm.mon_ids[0:6] = s_obs.mon_ids[perm_my]
    s_perm.mon_ids[6:12] = s_obs.mon_ids[6 + perm_opp]
    s_perm.mon_feats[0:6] = s_obs.mon_feats[perm_my]
    s_perm.mon_feats[6:12] = s_obs.mon_feats[6 + perm_opp]
    r05 = s_obs.extra[30:102].reshape(12, 6).copy()
    r05[0:6] = r05[perm_my]
    r05[6:12] = r05[6 + perm_opp]
    s_perm.extra[30:102] = r05.reshape(72)

    # Map each original outcome ID `o` -> its equivalent outcome ID in the permuted slot indexing
    # If original slot `s` moved to new slot `inv[s]`, then bringing `{la, lb}` means bringing `{inv[la], inv[lb]}`.
    map_my = np.array([int(SEQ4_TO_OUTCOME[inv_my[a], inv_my[b], inv_my[c], inv_my[d]]) for a, b, c, d in OUTCOME_SEQ])
    map_opp = np.array([int(SEQ4_TO_OUTCOME[inv_opp[a], inv_opp[b], inv_opp[c], inv_opp[d]]) for a, b, c, d in OUTCOME_SEQ])

    u_orig = model.score_marginal(StructuredObs.stack([s_obs]), amp=False)[0]
    u_perm = model.score_marginal(StructuredObs.stack([s_perm]), amp=False)[0]
    assert torch.allclose(u_orig, u_perm[map_my], atol=1e-4), (
        f"Max marginal slot-perm diff: {(u_orig - u_perm[map_my]).abs().max().item()}"
    )

    # Also verify joint invariance on a 12x90 slice
    b_orig = StructuredObs.stack([s_obs]).to("cpu")
    b_perm = StructuredObs.stack([s_perm]).to("cpu")
    bo, vo = model.encode_obs(b_orig)
    bp, vp = model.encode_obs(b_perm)
    sub_my = torch.arange(12, dtype=torch.long)
    uj_orig = model.score_joint_from_base(bo, vo, sub_my.unsqueeze(0), amp=False)[0]  # [12, 90]
    uj_perm = model.score_joint_from_base(
        bp, vp, torch.from_numpy(map_my[:12]).unsqueeze(0), amp=False
    )[0]  # [12, 90]
    assert torch.allclose(uj_orig, uj_perm[:, map_opp], atol=1e-4), (
        f"Max joint slot-perm diff: {(uj_orig - uj_perm[:, map_opp]).abs().max().item()}"
    )


def test_choose_preview_marginal_and_nash():
    torch.manual_seed(19)
    _, s_obs, comps = _make_sample_env(4)
    model = BringValueTransformer(BringConfig(d_model=64, n_heads=4, n_layers=2, dropout=0.0)).eval()

    for mode in ("marginal", "nash"):
        res_g1 = model.choose_preview_result(s_obs, comps, mode=mode, temp=0.25, greedy=True, rng=random.Random(1), amp=False)
        res_g2 = model.choose_preview_result(s_obs, comps, mode=mode, temp=0.25, greedy=True, rng=random.Random(99), amp=False)
        assert res_g1 is not None and res_g2 is not None
        idx1, probs1, val1 = res_g1
        idx2, _, val2 = res_g2
        assert 0 <= idx1 < len(comps)
        assert idx1 == idx2  # greedy must be deterministic
        assert abs(val1 - val2) < 1e-6
        assert -1.0 <= val1 <= 1.0
        assert probs1.shape == (len(comps),)

        res_s = model.choose_preview_result(s_obs, comps, mode=mode, temp=0.25, greedy=False, rng=random.Random(7), amp=False)
        assert res_s is not None
        assert 0 <= res_s[0] < len(comps)

    # Restricted legal subset: only rows 10..29 allowed -> returned index must lie in 0..19
    sub_comps = comps[10:30]
    res_sub = model.choose_preview_result(s_obs, sub_comps, mode="nash", temp=0.25, greedy=True, amp=False)
    assert res_sub is not None
    assert 0 <= res_sub[0] < 20


def test_save_load_and_vocab_remap(tmp_path: Path):
    torch.manual_seed(23)
    _, s_obs, _ = _make_sample_env(5)
    model = BringValueTransformer(BringConfig(d_model=64, n_heads=4, n_layers=2, dropout=0.1)).eval()
    ckpt_path = tmp_path / "bring.pt"
    save_bring_model(ckpt_path, model, epoch=3, source_ckpt="dummy.pt")

    loaded, meta = load_bring_model(ckpt_path, "cpu")
    assert meta["epoch"] == 3
    u1 = model.score_marginal(StructuredObs.stack([s_obs]), amp=False)
    u2 = loaded.score_marginal(StructuredObs.stack([s_obs]), amp=False)
    assert torch.equal(u1, u2)

    # Synthetic vocab remapping test (swapping species slots 1 and 2 in src_vocab)
    src_vocab = {
        "species": ["", "sp_b", "sp_a"],
        "items": ["", "it_x"],
        "abilities": ["", "ab_x"],
        "moves": ["", "mv_x"],
        "conditions": ["", "cond_x"],
    }
    dst_vocab = {
        "species": ["", "sp_a", "sp_b", "sp_c"],
        "items": ["", "it_x"],
        "abilities": ["", "ab_x"],
        "moves": ["", "mv_x"],
        "conditions": ["", "cond_x"],
    }
    sd = model.state_dict()
    sd_small = dict(sd)
    sd_small["species_emb.weight"] = torch.tensor(
        [[0.0] * 32, [1.0] * 32, [2.0] * 32], dtype=torch.float32
    )
    remapped, info = remap_bring_state_dict_vocab(
        sd_small, model, src_vocab=src_vocab, dst_vocab=dst_vocab
    )
    assert info["remapped"] is True
    assert torch.allclose(remapped["species_emb.weight"][1], torch.full((32,), 2.0))
    assert torch.allclose(remapped["species_emb.weight"][2], torch.full((32,), 1.0))


def test_policy_player_and_searcher_integration():
    torch.manual_seed(31)
    env, s_obs, comps = _make_sample_env(6)
    agent = make_agent(AgentConfig(arch="transformer", d_model=64, n_heads=4, core_layers=1, loops=1)).eval()
    bring = BringValueTransformer(BringConfig(d_model=64, n_heads=4, n_layers=2, dropout=0.0)).eval()

    # PolicyPlayer.act_single uses BringValueTransformer at Team Preview
    player = PolicyPlayer(agent, "cpu", greedy=True, bring_model=bring, bring_mode="marginal", bring_temp=0.25)
    idx_p, _, val_p = player.act_single(s_obs, comps)
    res_b = bring.choose_preview_result(s_obs, comps, mode="marginal", temp=0.25, greedy=True, amp=False)
    assert res_b is not None
    assert idx_p == res_b[0]
    assert abs(val_p - res_b[2]) < 1e-6

    # PolicyPlayer plays full paired battles via play_match cleanly (OTS mode so sandbox stays pure)
    pool, _ = build_team_pool("meta_md", random.Random(3))
    r = play_match(player, "random", battles=4, rng=random.Random(3), envs=2, team_pool=pool, paired=True, cts=False)
    assert r["battles"] == 4 and r["panics"] == 0

    # MatrixSearcher uses BringValueTransformer at Team Preview for both marginal and nash
    for mode in ("marginal", "nash"):
        scfg = SearchConfig(
            top_k=4, seeds=2, worlds=1, search_preview=False,
            bring_mode=mode, bring_temp=0.25, greedy=True, cts=False, threads=2, amp=False,
        )
        searcher = MatrixSearcher(agent, "cpu", scfg, rng=random.Random(5), bring_model=bring)
        s_res = searcher.decide(env, 0)
        expected = bring.choose_preview_result(s_obs, comps, mode=mode, temp=0.25, greedy=True, amp=False)
        assert expected is not None
        assert s_res.index == expected[0]
        assert s_res.leaves == 0


def test_collect_and_train_smoke(tmp_path: Path):
    """End-to-end smoke test of `collect_bring_dataset` + `train_bring_model`."""
    torch.manual_seed(41)
    agent = make_agent(AgentConfig(arch="transformer", d_model=64, n_heads=4, core_layers=1, loops=1, cts=True)).eval()
    ckpt_path = tmp_path / "policy.pt"
    save_agent(ckpt_path, agent, update=1)

    try:
        data = collect_bring_dataset(
            ckpt_path,
            battles=16,
            teams="meta_md",
            mutate_frac=0.0,
            pool_size=32,
            pool_chunks=2,
            envs=4,
            threads=2,
            seed=1,
            device="cpu",
            amp=False,
        )
    except PermissionError:
        pytest.skip("CTS dex maps require access to sibling ../ppokemon-engine/supported.json outside sandbox")

    n = len(data["winner"])
    assert n == 16
    assert data["team_ids"].shape == (16, 2, 6, 10)
    assert data["team_stats"].shape == (16, 2, 6, 5)
    assert data["team_r05"].shape == (16, 2, 6, 6)
    assert data["bring"].shape == (16, 2)
    assert ((data["bring"] >= 0) & (data["bring"] < 90)).all()
    assert set(np.unique(data["winner"]).tolist()).issubset({0, 1})
    assert set(np.unique(data["exp_side"]).tolist()) == {0, 1}

    out_dir = tmp_path / "bring_run"
    best_pt = train_bring_model(
        data,
        out_dir,
        cfg=BringConfig(d_model=64, n_heads=4, n_layers=2, dropout=0.1),
        epochs=2,
        batch_size=8,
        lr=3e-4,
        val_frac=0.25,
        seed=1,
        device="cpu",
        amp=False,
        source_ckpt=str(ckpt_path),
    )
    assert best_pt.is_file()
    assert (out_dir / "history.json").is_file()
    loaded, meta = load_bring_model(best_pt, "cpu")
    assert meta["source_ckpt"] == str(ckpt_path)
    _, s_obs, comps = _make_sample_env(0)
    assert loaded.choose_preview_result(s_obs, comps, mode="nash", greedy=True, amp=False) is not None
