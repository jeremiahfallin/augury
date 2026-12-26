"""Numerical parity, bit-identity, and edge-case tests for CTSBeliefTransformer KV-cache."""

from __future__ import annotations

import random

import numpy as np
import ppk_py
import pytest
import torch

from ppokemon_rl.cts import SingleEnvCTSTracker, cts_dex_maps
from ppokemon_rl.cts_belief import (
    DECODER_LEN,
    SLOTS_PER_MON,
    BeliefConfig,
    CTSBeliefTransformer,
)
from ppokemon_rl.features import FOE_BASE, FOE_STRIDE, TEAM_SIZE
from ppokemon_rl.structured import MON_KNOWN_COL, StructuredObs
from ppokemon_rl.teams import build_team_pool


def _make_belief(device: str | torch.device = "cpu") -> CTSBeliefTransformer:
    torch.manual_seed(17)
    cfg = BeliefConfig(d_model=128, n_heads=4, emb_dim=16, enc_layers=2, dec_layers=3, dropout=0.2)
    return CTSBeliefTransformer(cfg).to(device).eval()


def _sample_battle_inputs(seed: int = 7):
    rng = random.Random(seed)
    pool, _ = build_team_pool("meta", rng, pool_size=16)
    assert pool is not None
    env = ppk_py.Env("fast,0000000000000042", pool.team(0), pool.team(1))
    env.step(env.legal_choices(0)[0], env.legal_choices(1)[0])
    # Step 1 move turn so some moves/items/abilities may be revealed
    env.step(env.legal_choices(0)[0], env.legal_choices(1)[0])
    flat = np.frombuffer(env.observation_array(0), dtype=np.float32).copy()
    tracker = SingleEnvCTSTracker()
    masked = tracker.observe(env, 0, flat)
    st_opp = env.omniscient_state()["sides"][1]["mons"]
    pub_mons = [
        {
            "species": m["baseSpecies"],
            "level": m.get("level", 50),
            "gender": m.get("gender", ""),
            "teamIndex": i,
            "itemGone": bool(m.get("revealedItemGone", False)),
            "seenOnField": bool(i < 2 or int(m.get("previouslySwitchedIn") or 0) > 0),
        }
        for i, m in enumerate(st_opp)
    ]
    row_by_ti = {}
    for j in range(TEAM_SIZE):
        if masked.mon_feats[6 + j, MON_KNOWN_COL] > 0.5:
            ti = int(np.clip(flat[FOE_BASE + FOE_STRIDE * j], 0, TEAM_SIZE - 1))
            row_by_ti[ti] = j
    return masked, pub_mons, tracker, row_by_ti


def _to_obs_batch(obs: StructuredObs, device: torch.device, batch: int = 1) -> StructuredObs:
    return StructuredObs(
        field=torch.as_tensor(obs.field, dtype=torch.float32, device=device).unsqueeze(0).expand(batch, -1).contiguous(),
        mon_ids=torch.as_tensor(obs.mon_ids, dtype=torch.long, device=device).unsqueeze(0).expand(batch, -1, -1).contiguous(),
        mon_feats=torch.as_tensor(obs.mon_feats, dtype=torch.float32, device=device).unsqueeze(0).expand(batch, -1, -1).contiguous(),
        history=torch.as_tensor(obs.history, dtype=torch.long, device=device).unsqueeze(0).expand(batch, -1, -1).contiguous(),
        extra=torch.as_tensor(obs.extra, dtype=torch.float32, device=device).unsqueeze(0).expand(batch, -1).contiguous(),
    )


@pytest.mark.parametrize("ctx_mode", ["no_grad", "inference_mode"])
def test_kv_cache_step_parity_cpu_fp32(ctx_mode: str):
    """Exact numerical parity (< 1e-5 max abs diff) between decode_prefix and decode_step on CPU."""
    device = torch.device("cpu")
    model = _make_belief(device)
    masked, _, _, _ = _sample_battle_inputs(seed=7)
    obs_1 = _to_obs_batch(masked, device, batch=1)
    w = 4

    gen = torch.Generator(device=device)
    gen.manual_seed(123)
    seq = torch.zeros((w, DECODER_LEN), dtype=torch.long, device=device)
    for s in range(DECODER_LEN):
        slot = s % SLOTS_PER_MON
        vmax = ppk_py.ITEM_VOCAB if slot == 0 else (ppk_py.ABILITY_VOCAB if slot == 1 else ppk_py.MOVE_VOCAB)
        seq[:, s] = torch.randint(1, vmax, (w,), generator=gen, device=device)

    ctx = torch.inference_mode() if ctx_mode == "inference_mode" else torch.no_grad()
    with ctx:
        enc_mem_1, enc_valid_1, mv_table = model.encode(obs_1)
        enc_mem = enc_mem_1.expand(w, -1, -1).contiguous()
        enc_valid = enc_valid_1.expand(w, -1).contiguous()
        ref_full = model.decode_prefix(enc_mem, enc_valid, seq, mv_table, DECODER_LEN)

        cache = model.init_decode_cache(enc_mem_1, enc_valid_1, mv_table, max_len=DECODER_LEN, batch_size=w)
        max_diff = 0.0
        for step in range(DECODER_LEN):
            prev_tok = None if step == 0 else seq[:, step - 1]
            h_step = model.decode_step(step, prev_tok, cache)
            diff = float((h_step - ref_full[:, step, :]).abs().max().item())
            max_diff = max(max_diff, diff)
            assert diff < 1e-5, f"Step {step} mismatch: max_diff={diff}"
    assert max_diff < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("use_amp", [False, True])
def test_kv_cache_step_parity_cuda(use_amp: bool):
    """Numerical parity on CUDA in both FP32 (< 1e-5) and BF16 autocast."""
    device = torch.device("cuda")
    amp_ok = bool(use_amp and torch.cuda.is_bf16_supported())
    if use_amp and not amp_ok:
        pytest.skip("BF16 not supported on this CUDA device")
    model = _make_belief(device)
    masked, _, _, _ = _sample_battle_inputs(seed=9)
    obs_1 = _to_obs_batch(masked, device, batch=1)
    w = 8

    gen = torch.Generator(device=device)
    gen.manual_seed(456)
    seq = torch.zeros((w, DECODER_LEN), dtype=torch.long, device=device)
    for s in range(DECODER_LEN):
        slot = s % SLOTS_PER_MON
        vmax = ppk_py.ITEM_VOCAB if slot == 0 else (ppk_py.ABILITY_VOCAB if slot == 1 else ppk_py.MOVE_VOCAB)
        seq[:, s] = torch.randint(1, vmax, (w,), generator=gen, device=device)

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_ok):
        enc_mem_1, enc_valid_1, mv_table = model.encode(obs_1)
        enc_mem = enc_mem_1.expand(w, -1, -1).contiguous()
        enc_valid = enc_valid_1.expand(w, -1).contiguous()
        ref_full = model.decode_prefix(enc_mem, enc_valid, seq, mv_table, DECODER_LEN)

        cache = model.init_decode_cache(enc_mem_1, enc_valid_1, mv_table, max_len=DECODER_LEN, batch_size=w)
        tol = 3e-2 if amp_ok else 1e-5
        for step in range(DECODER_LEN):
            prev_tok = None if step == 0 else seq[:, step - 1]
            h_step = model.decode_step(step, prev_tok, cache)
            diff = float((h_step.float() - ref_full[:, step, :].float()).abs().max().item())
            assert diff < tol, f"CUDA amp={amp_ok} step {step} mismatch: {diff}"


def test_sample_worlds_bit_identical_with_and_without_kv_cache():
    """sample_worlds(use_kv_cache=True) must match use_kv_cache=False bit-for-bit (including reveals)."""
    model = _make_belief("cpu")
    masked, pub_mons, tracker, row_by_ti = _sample_battle_inputs(seed=11)

    # Inject explicit revealed item, ability, and 2 moves on foe 0 + consumed item on foe 1
    # so the test exercises interleaved fixed_tok >= 0 and hidden_tok < 0 steps!
    dex = cts_dex_maps("none")
    ti0 = int(pub_mons[0]["teamIndex"])
    ti1 = int(pub_mons[1]["teamIndex"])
    tracker._vec.rev_item[0, ti0] = dex.item_to_id["lifeorb"]
    tracker._vec.rev_ability[0, ti0] = next(iter(dex.ability_to_id.values()))
    mv_iter = iter(dex.move_to_id.values())
    tracker._vec._add_revealed_move(0, ti0, next(mv_iter))
    tracker._vec._add_revealed_move(0, ti0, next(mv_iter))
    tracker._vec.rev_item[0, ti1] = dex.item_to_id["focussash"]
    pub_mons[1]["itemGone"] = True

    w_ref = model.sample_worlds(
        masked, pub_mons, tracker, row_by_ti,
        n_worlds=6, temp=1.0, cts_prior="none", rng=random.Random(2025), amp=False,
        map_world0=True, use_kv_cache=False,
    )
    w_kv = model.sample_worlds(
        masked, pub_mons, tracker, row_by_ti,
        n_worlds=6, temp=1.0, cts_prior="none", rng=random.Random(2025), amp=False,
        map_world0=True, use_kv_cache=True,
    )
    assert w_kv == w_ref


def test_sample_worlds_kv_cache_all_revealed_fast_exit():
    """When all 36 tokens are already fixed/revealed, KV-cached path skips decoder steps cleanly."""
    model = _make_belief("cpu")
    masked, pub_mons, tracker, row_by_ti = _sample_battle_inputs(seed=13)
    dex = cts_dex_maps("none")
    it_ids = list(dex.item_to_id.values())
    ab_ids = list(dex.ability_to_id.values())
    mv_ids = list(dex.move_to_id.values())
    for k, pm in enumerate(pub_mons):
        ti = int(pm["teamIndex"])
        tracker._vec.rev_item[0, ti] = it_ids[k]
        tracker._vec.rev_ability[0, ti] = ab_ids[k]
        for m in range(4):
            tracker._vec._add_revealed_move(0, ti, mv_ids[4 * k + m])

    w_ref = model.sample_worlds(
        masked, pub_mons, tracker, row_by_ti,
        n_worlds=4, cts_prior="none", rng=random.Random(1), amp=False, use_kv_cache=False,
    )
    w_kv = model.sample_worlds(
        masked, pub_mons, tracker, row_by_ti,
        n_worlds=4, cts_prior="none", rng=random.Random(1), amp=False, use_kv_cache=True,
    )
    assert w_kv == w_ref


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_sample_worlds_bit_identical_cuda_fp32():
    """Bit-identical sampled worlds on CUDA FP32."""
    model = _make_belief("cuda")
    masked, pub_mons, tracker, row_by_ti = _sample_battle_inputs(seed=15)
    w_ref = model.sample_worlds(
        masked, pub_mons, tracker, row_by_ti,
        n_worlds=8, temp=1.0, cts_prior="none", rng=random.Random(99), amp=False,
        map_world0=True, use_kv_cache=False,
    )
    w_kv = model.sample_worlds(
        masked, pub_mons, tracker, row_by_ti,
        n_worlds=8, temp=1.0, cts_prior="none", rng=random.Random(99), amp=False,
        map_world0=True, use_kv_cache=True,
    )
    assert w_kv == w_ref
