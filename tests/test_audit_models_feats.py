"""Regression tests for audit-models-feats fixes across structured, agent, transformer,
batched_transformer, actions, engine, teams, and limitless modules."""

from __future__ import annotations

import http.client
import io
import json
import random
from pathlib import Path
from unittest import mock

import numpy as np
import ppk_py
import pytest
import torch

from ppokemon_rl import engine as engine_mod
from ppokemon_rl import teams as teams_mod
from ppokemon_rl.actions import COMPONENTS, N_LOGITS, NULL, slot_action
from ppokemon_rl.agent import AgentConfig, choice_logits, make_agent, pad_choices, pad_flat_choices
from ppokemon_rl.batched_transformer import BatchedTransformerRunner, _bembed, required_param_keys
from ppokemon_rl.engine import new_battle
from ppokemon_rl.features import OBS_LEN
from ppokemon_rl.limitless import (
    LimitlessClient,
    RegulationValidator,
    _archetype_label,
    is_reg_md_tournament,
)
from ppokemon_rl.structured import (
    MON_ACTIVE_A_COL,
    MON_KNOWN_COL,
    MON_STAT_SLICE,
    StructuredBuffers,
    StructuredObs,
    extract_extra,
    inject_world_stats,
    legal_dex_tables,
    observe_env_structured,
)
from ppokemon_rl.teams import (
    LIMITLESS_REGMD_POOL_PATH,
    _vgc_dex,
    build_team_list,
    classify_team_archetype,
    generate_vgc_team,
    is_mega_stone_name,
    mutate_team,
)
from ppokemon_rl.transformer import LoopMatrixLinear

# ---------------------------------------------------------------------------
# 1. High #1: observe_env_structured matches Bo1 VecEnv series_over=1.0
# ---------------------------------------------------------------------------

def test_observe_env_structured_matches_vecenv_series_over():
    rng = random.Random(42)
    env = new_battle(rng)
    venv = ppk_py.VecEnv.from_env(env, 1, threads=1)

    flat_single = np.frombuffer(env.observation_array(0), dtype=np.float32)
    s_single = observe_env_structured(env, 0, flat_single)

    flat_vec = np.zeros((2, OBS_LEN), dtype=np.float32)
    venv.observe_into(flat_vec)
    s_vec = StructuredBuffers(1).observe(venv, flat_vec)

    assert float(s_single.field[35]) == 1.0
    np.testing.assert_allclose(s_single.field, s_vec.field[0], atol=0.0)

    # Explicit series override still respected
    s_bo3 = observe_env_structured(env, 0, flat_single, series=(2.0, 1.0, 0.0, 0.0))
    np.testing.assert_allclose(s_bo3.field[32:36], np.array([2.0, 1.0, 0.0, 0.0], dtype=np.float32))


# ---------------------------------------------------------------------------
# 2. High #2: inject_world_stats does not leak Illusion stats under CTS
# ---------------------------------------------------------------------------

def test_inject_world_stats_no_cts_illusion_leak():
    obs_me = StructuredObs.zeros((1,))
    obs_opp = StructuredObs.zeros((1,))

    garchomp_id, zoroark_id = 10, 20
    garchomp_stats = np.array([182.0, 115.0, 90.0, 105.0, 169.0], dtype=np.float32)
    zoroark_stats = np.array([105.0, 60.0, 120.0, 60.0, 105.0], dtype=np.float32)

    # Opponent's real team: row 0 = active Zoroark, row 1 = benched Garchomp
    obs_opp.mon_ids[0, 0, 0] = zoroark_id
    obs_opp.mon_ids[0, 0, 3:6] = [101, 102, 103]
    obs_opp.mon_feats[0, 0, MON_KNOWN_COL] = 1.0
    obs_opp.mon_feats[0, 0, MON_ACTIVE_A_COL] = 1.0
    obs_opp.mon_feats[0, 0, MON_STAT_SLICE] = zoroark_stats

    obs_opp.mon_ids[0, 1, 0] = garchomp_id
    obs_opp.mon_ids[0, 1, 3:6] = [101, 202, 203]
    obs_opp.mon_feats[0, 1, MON_KNOWN_COL] = 1.0
    obs_opp.mon_feats[0, 1, MON_STAT_SLICE] = garchomp_stats

    # Me sees active Illusion Zoroark disguised as Garchomp under CTS (even after revealing 3 moves!)
    obs_me.mon_ids[0, 6, 0] = garchomp_id
    obs_me.mon_ids[0, 6, 3:6] = [101, 102, 103]
    obs_me.mon_feats[0, 6, MON_KNOWN_COL] = 1.0
    obs_me.mon_feats[0, 6, MON_ACTIVE_A_COL] = 1.0

    # Also test fallback when species matches nobody (e.g. Imposter Ditto transformed into our species)
    obs_me.mon_ids[0, 7, 0] = 999
    obs_me.mon_feats[0, 7, MON_KNOWN_COL] = 1.0
    obs_me.mon_feats[0, 7, MON_ACTIVE_A_COL] = 1.0

    inj_np = inject_world_stats(obs_me, obs_opp)
    inj_t = inject_world_stats(obs_me.to("cpu"), obs_opp.to("cpu"))

    # Disguised Garchomp must get Garchomp's stats, NOT Zoroark's
    np.testing.assert_allclose(inj_np.mon_feats[0, 6, MON_STAT_SLICE], garchomp_stats)
    np.testing.assert_allclose(inj_t.mon_feats[0, 6, MON_STAT_SLICE].numpy(), garchomp_stats)

    # Fallback when species matches nobody still resolves by active slot
    np.testing.assert_allclose(inj_np.mon_feats[0, 7, MON_STAT_SLICE], zoroark_stats)
    np.testing.assert_allclose(inj_t.mon_feats[0, 7, MON_STAT_SLICE].numpy(), zoroark_stats)

    # Non-mutating check
    np.testing.assert_allclose(obs_me.mon_feats[0, 6, MON_STAT_SLICE], np.zeros(5, dtype=np.float32))


# ---------------------------------------------------------------------------
# 3. High #3: legal_dex_tables inherits changesFrom learnset for Floette-Mega
# ---------------------------------------------------------------------------

def test_legal_dex_tables_floette_mega_inherits_changes_from():
    fm_id = ppk_py.dex_lookup("species", "floettemega")
    fe_id = ppk_py.dex_lookup("species", "floetteeternal")
    if fm_id is None or fe_id is None:
        pytest.skip("Floette-Mega / Floette-Eternal not in active engine dex")
    mv_mask, _, _ = legal_dex_tables()
    assert mv_mask[fe_id].any()
    assert mv_mask[fm_id].any(), "Floette-Mega should inherit Floette-Eternal's learnset via changesFrom"
    np.testing.assert_array_equal(mv_mask[fm_id], mv_mask[fe_id])


# ---------------------------------------------------------------------------
# 4. High #4: _vgc_dex normalizes cosmetic forme sampling weights
# ---------------------------------------------------------------------------

def test_vgc_dex_normalizes_cosmetic_forme_weights():
    dex = _vgc_dex()
    if dex is None:
        pytest.skip("VGC dex data not available")
    vivillons = [e for e in dex.species if e.base_species == "vivillon"]
    if len(vivillons) > 1:
        # All cosmetic Vivillons have equal divided weight summing to a single species' weight (< 2.0)
        total_w = sum(e.weight for e in vivillons)
        assert total_w < 2.0, f"Vivillon cosmetic formes over-weighted: sum={total_w:.2f}"
        assert np.allclose([e.weight for e in vivillons], total_w / len(vivillons))
    alcremies = [e for e in dex.species if e.base_species == "alcremie"]
    if len(alcremies) > 1:
        total_a = sum(e.weight for e in alcremies)
        assert total_a < 2.0, f"Alcremie cosmetic formes over-weighted: sum={total_a:.2f}"
    # Tatsugiri formes stay in by_id for Dondozo archetype lookup
    assert any(t in dex.by_id for t in ("tatsugiri", "tatsugiridroopy", "tatsugiristretchy"))


# ---------------------------------------------------------------------------
# 5. Medium #5: make_agent propagates world_stats & cts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", ["mlp", "transformer"])
@pytest.mark.parametrize("ws", [False, True])
def test_make_agent_sets_world_stats_and_cts(arch: str, ws: bool):
    cfg = AgentConfig(arch=arch, d_model=32, n_heads=4, prelude_layers=1, core_layers=1,
                      loops=1, world_stats=ws, cts=True)
    agent = make_agent(cfg)
    assert agent.world_stats is ws
    assert agent.cts is True


# ---------------------------------------------------------------------------
# 6. Medium #6 & #9: Mega Stone heuristic, mutate_team item pool & zero_spe
# ---------------------------------------------------------------------------

def test_mega_stone_heuristic_and_mutate_team():
    assert not is_mega_stone_name("White Herb")
    assert not is_mega_stone_name("Eviolite")
    assert not is_mega_stone_name("Focus Sash")
    assert not is_mega_stone_name("")
    assert is_mega_stone_name("Charizardite X")
    assert is_mega_stone_name("Charizardite Y")
    assert is_mega_stone_name("Garchompite Z")
    assert is_mega_stone_name("Floettite")

    # _archetype_label must not tag White Herb / Eviolite as Mega
    team = [
        {"species": "Sneasler", "item": "White Herb", "ability": "Unburden",
         "moves": ["Close Combat", "Dire Claw", "Acrobatics", "Protect"],
         "nature": "Adamant", "evs": {"hp": 2, "atk": 32, "def": 0, "spa": 0, "spd": 0, "spe": 32}},
        {"species": "Porygon2", "item": "Eviolite", "ability": "Download",
         "moves": ["Trick Room", "Ice Beam", "Recover", "Protect"],
         "nature": "Quiet", "evs": {"hp": 32, "atk": 0, "def": 16, "spa": 18, "spd": 0, "spe": 0}},
        {"species": "Charizard", "item": "Charizardite Y", "ability": "Blaze",
         "moves": ["Heat Wave", "Solar Beam", "Protect", "Air Slash"],
         "nature": "Timid", "evs": {"hp": 2, "atk": 0, "def": 0, "spa": 32, "spd": 0, "spe": 32}},
    ]
    label = _archetype_label(team[:2], "Test Cup", 1, 1)
    assert "Mega Sneasler" not in label
    assert "Mega Porygon2" not in label

    # mutate_team: mutates White Herb / Eviolite, keeps Charizardite Y, never gives Mega Stones to non-Megas,
    # and preserves 0 Speed SP on Quiet Porygon2 across many seeds.
    pool_items = ["Focus Sash", "Life Orb", "Charizardite X", "Garchompite", "Floettite"]
    for seed in range(40):
        mut = mutate_team(team, random.Random(seed), pool_items, [], [], swap_prob=1.0)
        assert mut[0]["item"] in ("Focus Sash", "Life Orb")
        assert mut[1]["item"] in ("Focus Sash", "Life Orb")
        assert mut[2]["item"] == "Charizardite Y"
        assert mut[1]["evs"]["spe"] == 0, "Quiet 0-Speed Trick Room mon lost 0 Speed SP"


# ---------------------------------------------------------------------------
# 7. Medium #7 & Imp #10: choice_logits dense/sparse parity, BF16, empty pad
# ---------------------------------------------------------------------------

def _reference_sparse_choice_logits(logits, comps, n_legal, pair_gate, pair_emb, snap_idx=None):
    b, length, _ = comps.shape
    legal = torch.arange(length, device=comps.device) < n_legal.unsqueeze(1)
    scores = logits.gather(1, comps.reshape(b, length * COMPONENTS).long()).reshape(b, length, COMPONENTS).sum(-1)
    b_idx, l_idx = legal.nonzero(as_tuple=True)
    if b_idx.numel() > 0:
        c = comps[b_idx, l_idx].long()
        if isinstance(pair_emb, torch.nn.Embedding):
            e = pair_emb(c)
        elif snap_idx is not None:
            e = pair_emb[snap_idx[b_idx].unsqueeze(1), c]
        else:
            e = pair_emb[c]
        e = e.masked_fill((c == NULL).unsqueeze(-1), 0.0)
        s1 = e.sum(1)
        s2 = e.pow(2).sum(1)
        pair = 0.5 * ((s1.pow(2) - s2) * pair_gate[b_idx]).sum(-1)
        scores = scores.index_put((b_idx, l_idx), pair.to(scores.dtype), accumulate=True)
    return scores.masked_fill(~legal, float("-inf"))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("emb_kind", ["module", "tensor", "snaps"])
def test_choice_logits_dense_sparse_parity_and_bf16(device: str, emb_kind: str):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    dev = torch.device(device)
    torch.manual_seed(7)
    b, length, d, k = 8, 25, 16, 3
    logits = torch.randn(b, N_LOGITS, device=dev, requires_grad=True)
    pair_gate = torch.randn(b, d, device=dev, requires_grad=True)
    n_legal = torch.tensor([1, 5, 10, 25, 3, 12, 0, 7], dtype=torch.long, device=dev)
    comps = torch.full((b, length, COMPONENTS), NULL, dtype=torch.int16, device=dev)
    for bi in range(b):
        for li in range(int(n_legal[bi])):
            comps[bi, li, 0] = (bi * 7 + li) % (N_LOGITS - 1)
            comps[bi, li, 1] = (bi * 13 + li * 3) % (N_LOGITS - 1)

    snap_idx = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1], dtype=torch.long, device=dev) if emb_kind == "snaps" else None
    if emb_kind == "module":
        pair_emb = torch.nn.Embedding(N_LOGITS, d, padding_idx=NULL).to(dev)
    elif emb_kind == "tensor":
        pair_emb = torch.randn(N_LOGITS, d, device=dev, requires_grad=True)
    else:
        pair_emb = torch.randn(k, N_LOGITS, d, device=dev, requires_grad=True)

    got = choice_logits(logits, comps, n_legal, pair_gate, pair_emb, snap_idx=snap_idx)
    ref = _reference_sparse_choice_logits(logits, comps, n_legal, pair_gate, pair_emb, snap_idx=snap_idx)
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5, equal_nan=True)

    # Check backward gradients match exactly on finite entries
    mask = torch.isfinite(got)
    g_got = torch.autograd.grad(got[mask].sum(), [logits, pair_gate], retain_graph=True)
    g_ref = torch.autograd.grad(ref[mask].sum(), [logits, pair_gate], retain_graph=True)
    for a, c in zip(g_got, g_ref):
        torch.testing.assert_close(a, c, atol=1e-5, rtol=1e-5)

    # BF16 logits/pair_gate with FP32 pair_emb must not raise RuntimeError (dense & sparse!)
    got_bf16 = choice_logits(
        logits.detach().bfloat16(), comps, n_legal, pair_gate.detach().bfloat16(), pair_emb, snap_idx=snap_idx,
    )
    assert got_bf16.dtype == torch.bfloat16

    # Also test sparse threshold (> 65536) with BF16 inputs
    b_big, l_big = 256, 260
    logits_big = torch.randn(b_big, N_LOGITS, dtype=torch.bfloat16, device=dev)
    pg_big = torch.randn(b_big, d, dtype=torch.bfloat16, device=dev)
    comps_big = torch.full((b_big, l_big, COMPONENTS), NULL, dtype=torch.int16, device=dev)
    comps_big[:, 0, 0] = 0
    comps_big[:, 0, 1] = 1
    nl_big = torch.ones(b_big, dtype=torch.long, device=dev)
    emb_fp32 = torch.nn.Embedding(N_LOGITS, d, padding_idx=NULL).to(dev)
    out_big = choice_logits(logits_big, comps_big, nl_big, pg_big, emb_fp32)
    assert out_big.dtype == torch.bfloat16
    assert torch.isfinite(out_big[:, 0]).all()


def test_pad_choices_and_pad_flat_choices_empty():
    c, n = pad_choices([])
    assert c.shape == (0, 0, COMPONENTS) and c.dtype == np.int16
    assert n.shape == (0,) and n.dtype == np.int64

    flat = np.zeros((4, COMPONENTS), dtype=np.int16)
    offsets = np.array([0, 2, 4], dtype=np.int32)
    c2, n2 = pad_flat_choices(flat, offsets, np.array([], dtype=np.int64))
    assert c2.shape == (0, 0, COMPONENTS) and c2.dtype == np.int16
    assert n2.shape == (0,) and n2.dtype == np.int64


# ---------------------------------------------------------------------------
# 8. Medium #8: limitless.py movepool baseSpecies fallback, gimmick filter, retry
# ---------------------------------------------------------------------------

def test_limitless_validator_movepool_fallback_and_filters():
    val = RegulationValidator(
        species_by_id={"tatsugiridroopy": {"name": "Tatsugiri-Droopy"}},
        base_species_by_id={"tatsugiridroopy": "tatsugiri"},
        species_abilities_by_id={"tatsugiridroopy": {"commander"}},
        items_by_id={"focussash": "Focus Sash"},
        abilities_by_id={"commander": "Commander"},
        moves_by_id={"dracometeor": "Draco Meteor", "spore": "Spore"},
        movepools={"tatsugiri": frozenset({"dracometeor"})},
        strict_dex=True,
    )
    assert val.resolve_move("tatsugiridroopy", "Draco Meteor") == ("dracometeor", "Draco Meteor")
    assert val.resolve_move("tatsugiridroopy", "Spore") is None

    base = {"date": "2026-12-23T18:00:00.000Z", "players": 64}
    assert is_reg_md_tournament({**base, "format": "M-D", "name": "Alpensee Tour (Reg M-D) #89"})[0]
    for gimmick in ("M-D Camomons Cup", "Reg M-D NFE Open", "M-D UU Series", "Champions Multi-Battle"):
        ok, reason = is_reg_md_tournament({**base, "format": "M-D", "name": gimmick})
        assert not ok and reason == "gimmick_cup"


def test_limitless_client_retries_http_and_connection_errors():
    client = LimitlessClient(delay=0.0, max_retries=3)
    calls = 0

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=20.0):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise http.client.RemoteDisconnected("closed")
        if calls == 2:
            raise ConnectionResetError("reset")
        return _FakeResp(json.dumps({"ok": True}).encode("utf-8"))

    with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen), mock.patch("time.sleep"):
        res = client.get_json("/tournaments")
    assert res == {"ok": True}
    assert calls == 3


# ---------------------------------------------------------------------------
# 9. Improvements #11, #12 & Minor cleanups
# ---------------------------------------------------------------------------

def test_structured_buffers_reuses_preallocated_arrays():
    rng = random.Random(9)
    env = new_battle(rng)
    venv = ppk_py.VecEnv.from_env(env, 2, threads=1)
    flat = np.zeros((4, OBS_LEN), dtype=np.float32)
    venv.observe_into(flat)

    sbuf = StructuredBuffers(2)
    s1 = sbuf.observe(venv, flat)
    ptrs1 = (s1.field.ctypes.data, s1.mon_ids.ctypes.data, s1.mon_feats.ctypes.data,
             s1.history.ctypes.data, s1.extra.ctypes.data)
    s2 = sbuf.observe(venv, flat)
    ptrs2 = (s2.field.ctypes.data, s2.mon_ids.ctypes.data, s2.mon_feats.ctypes.data,
             s2.history.ctypes.data, s2.extra.ctypes.data)
    assert ptrs1 == ptrs2
    np.testing.assert_allclose(s2.extra, extract_extra(flat), atol=1e-6)


def test_bembed_int16_no_overflow_and_world_stats_bf16():
    # K * V = 40 * 1000 = 40000 > int16 max (32767)
    k, v, d = 40, 1000, 4
    w = torch.arange(k * v * d, dtype=torch.float32).reshape(k, v, d)
    idx = torch.full((k, 2), 999, dtype=torch.int16)
    out = _bembed(idx, w)
    assert out.shape == (k, 2, d)
    torch.testing.assert_close(out[-1, 0], w[-1, 999])

    # BF16 autocast parity for world_stats in both single and batched transformers
    cfg = AgentConfig(arch="transformer", d_model=32, n_heads=4, prelude_layers=1, core_layers=1,
                      loops=1, world_stats=True)
    m1 = make_agent(cfg).eval()
    m2 = make_agent(cfg).eval()
    # Non-zero world_stat_proj final layer so world_stats path exercises actual residual math
    with torch.no_grad():
        for m in (m1, m2):
            m.world_stat_proj[-1].weight.normal_(0.0, 0.1)
            m.world_stat_proj[-1].bias.normal_(0.0, 0.1)
    runner = BatchedTransformerRunner(
        m1, dict(m1.named_buffers()), has_movepool_tables=False,
        device=torch.device("cpu"), amp=False, compile_enabled=False,
    )
    keys = required_param_keys(m1)
    d1, d2 = dict(m1.named_parameters()), dict(m2.named_parameters())
    param_tensors = tuple(torch.stack([d1[k].detach(), d2[k].detach()], dim=0) for k in keys)
    t1, t2 = m1.compute_static_tables(), m2.compute_static_tables()
    tables = (torch.stack([t1[0].detach(), t2[0].detach()], dim=0),)
    obs = StructuredObs.zeros((2,)).to("cpu")
    obs.mon_feats[:, :, MON_KNOWN_COL] = 1.0
    obs.mon_feats[:, 6:12, MON_STAT_SLICE] = 120.0
    obs_tuple = (
        obs.field.unsqueeze(0).expand(2, -1, -1),
        obs.mon_ids.unsqueeze(0).expand(2, -1, -1, -1),
        obs.mon_feats.unsqueeze(0).expand(2, -1, -1, -1),
        obs.history.unsqueeze(0).expand(2, -1, -1, -1),
        obs.extra.unsqueeze(0).expand(2, -1, -1),
    )
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        l1, v1, _ = m1(obs)
        l2, v2, _ = m2(obs)
        lb, vb, _ = runner(obs_tuple, tables, param_tensors)
    torch.testing.assert_close(lb[0].float(), l1.float(), atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(lb[1].float(), l2.float(), atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(vb[0].float(), v1.float(), atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(vb[1].float(), v2.float(), atol=5e-2, rtol=5e-2)


def test_slot_action_validation_and_engine_oserror(monkeypatch):
    with pytest.raises(ValueError):
        slot_action("", [])
    with pytest.raises(ValueError):
        slot_action("   ", [])
    with pytest.raises(ValueError):
        slot_action("switch 0", [])
    with pytest.raises(ValueError):
        slot_action("switch 7", [])
    with pytest.raises(ValueError):
        slot_action("switch abc", [])

    # active_regulation_dir & greninja_bond_legal handle OSError gracefully
    def _deny(_self):
        raise PermissionError("access denied")

    engine_mod.active_regulation_dir.cache_clear()
    engine_mod.greninja_bond_legal.cache_clear()
    try:
        monkeypatch.setattr(Path, "is_dir", _deny)
        assert engine_mod.active_regulation_dir() is None
        assert engine_mod.greninja_bond_legal() is False
    finally:
        monkeypatch.undo()
        engine_mod.active_regulation_dir.cache_clear()
        engine_mod.greninja_bond_legal.cache_clear()

    # Standalone LoopMatrixLinear initializes lora_a cleanly (never uninitialized NaN/Inf)
    lm = LoopMatrixLinear(32, 32, n_loops=3, rank=4)
    assert torch.isfinite(lm.lora_a).all()
    assert torch.isfinite(lm(torch.randn(2, 32), loop_idx=1)).all()


def test_trickroom_generation_always_has_two_min_speed_sweepers():
    """Verify TR sweepers keep Brave/Quiet 0-Speed SP even when holding a faster Mega Stone (e.g. Tyranitarite)."""
    rng = random.Random(123)
    for _ in range(100):
        team = generate_vgc_team(rng, archetype="trickroom")
        minus_spe = [
            m for m in team
            if m["nature"] in ("Brave", "Quiet", "Relaxed", "Sassy") and m["evs"]["spe"] == 0
        ]
        assert len(minus_spe) >= 2
        assert classify_team_archetype(team) == "trickroom"


def test_vgc_mix_respects_mutate_frac_zero(monkeypatch):
    """vgc_mix must not resample Limitless OTS spreads when mutate_frac == 0.0,
    and must resample them when mutate_frac > 0.0 (matching limitless/ots_only pools)."""
    if not LIMITLESS_REGMD_POOL_PATH.is_file():
        pytest.skip("pools/teams_limitless_regmd.json not available")

    calls: list[int] = []
    orig_resample = teams_mod.resample_ots_spreads

    def _spy_resample(team, rng, **kw):
        calls.append(1)
        return orig_resample(team, rng, **kw)

    monkeypatch.setattr(teams_mod, "resample_ots_spreads", _spy_resample)

    teams_clean, _, _ = build_team_list("vgc_mix", random.Random(11), mutate_frac=0.0, pool_size=32, meta_frac=0.8)
    assert teams_clean is not None and len(teams_clean) == 32
    assert len(calls) == 0, f"vgc_mix with mutate_frac=0.0 unexpectedly resampled {len(calls)} Limitless teams"

    teams_mut, _, _ = build_team_list("vgc_mix", random.Random(11), mutate_frac=0.25, pool_size=32, meta_frac=0.8)
    assert teams_mut is not None and len(teams_mut) == 32
    assert len(calls) > 0, "vgc_mix with mutate_frac>0.0 should resample Limitless OTS spreads"

