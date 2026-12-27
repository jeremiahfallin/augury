"""Tests for opt-in `event_age_emb` age-aligned history recency embedding across
`AgentConfig`, `LoopedEntityTransformer`, and `BatchedTransformerRunner`."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from ppokemon_rl.agent import AgentConfig, load_agent, make_agent, save_agent
from ppokemon_rl.batched_transformer import BatchedTransformerRunner, required_param_keys
from ppokemon_rl.structured import HISTORY_LEN, MON_KNOWN_COL, StructuredObs
from ppokemon_rl.transformer import frozen_inference_tables


def _small_cfg(**overrides) -> AgentConfig:
    base = {
        "arch": "transformer",
        "d_model": 32,
        "n_heads": 4,
        "prelude_layers": 1,
        "core_layers": 1,
        "loops": 2,
        "postlude_layers": 1,
        "inj_mode": "norm_gate",
        "pair_dim": 8,
    }
    base.update(overrides)
    return AgentConfig(**base)


def _make_varied_history_obs(device: str | torch.device = "cpu") -> StructuredObs:
    """Batch of 4 frames with n_valid = [0, 1, 4, 16] history events."""
    obs = StructuredObs.zeros((4,), device=device)
    obs.mon_feats[:, :, MON_KNOWN_COL] = 1.0
    obs.mon_ids[:, :, 0] = 1
    obs.extra[:, 0:6] = torch.arange(6, dtype=torch.float32, device=device)

    # Row 0: empty history (n_valid = 0, e.g. Team Preview)
    # Row 1: 1 event
    obs.history[1, 0] = torch.tensor([1, 1, 0, 6, 5], dtype=torch.long, device=device)
    # Row 2: 4 events (partial ring)
    for j in range(4):
        obs.history[2, j] = torch.tensor([1, 1 + (j % 2), j % 6, 6 + (j % 6), 10 + j], dtype=torch.long, device=device)
    # Row 3: 16 events (full ring)
    for j in range(HISTORY_LEN):
        obs.history[3, j] = torch.tensor([1, 1 + (j % 2), j % 6, 6 + (j % 6), 20 + j], dtype=torch.long, device=device)
    return obs


def test_default_backwards_compat_and_checkpoint_roundtrip(tmp_path: Path):
    assert AgentConfig().event_age_emb is False

    torch.manual_seed(0)
    obs = _make_varied_history_obs("cpu")
    legacy = make_agent(_small_cfg()).eval()
    assert legacy.config.event_age_emb is False

    # Strip `event_age_emb` from saved checkpoint to simulate pre-change checkpoint
    legacy_path = tmp_path / "legacy.pt"
    save_agent(legacy_path, legacy, run="legacy")
    payload = torch.load(legacy_path, map_location="cpu", weights_only=False)
    payload["agent_config"].pop("event_age_emb", None)
    torch.save(payload, legacy_path)

    reloaded_legacy, _ = load_agent(legacy_path, "cpu")
    assert reloaded_legacy.config.event_age_emb is False
    with torch.no_grad():
        l0, v0, p0 = legacy(obs)
        l1, v1, p1 = reloaded_legacy(obs)
    torch.testing.assert_close(l0, l1, atol=0.0, rtol=0.0)
    torch.testing.assert_close(v0, v1, atol=0.0, rtol=0.0)
    torch.testing.assert_close(p0, p1, atol=0.0, rtol=0.0)

    # Round-trip with event_age_emb=True preserves flag and bit-identical outputs
    age_model = make_agent(_small_cfg(event_age_emb=True)).eval()
    age_path = tmp_path / "age.pt"
    save_agent(age_path, age_model, run="age")
    reloaded_age, _ = load_agent(age_path, "cpu")
    assert reloaded_age.config.event_age_emb is True
    with torch.no_grad():
        la0, va0, pa0 = age_model(obs)
        la1, va1, pa1 = reloaded_age(obs)
    torch.testing.assert_close(la0, la1, atol=0.0, rtol=0.0)
    torch.testing.assert_close(va0, va1, atol=0.0, rtol=0.0)
    torch.testing.assert_close(pa0, pa1, atol=0.0, rtol=0.0)


def test_event_age_recency_invariance_partial_vs_full_ring():
    """The 4 most recent events must produce identical history tokens whether they sit in
    slots 0..3 of a 4-event ring or slots 12..15 of a full 16-event ring."""
    torch.manual_seed(13)
    age_model = make_agent(_small_cfg(event_age_emb=True)).eval()
    pos_model = make_agent(_small_cfg(event_age_emb=False)).eval()
    pos_model.load_state_dict(age_model.state_dict())

    obs = StructuredObs.zeros((2,), device="cpu")
    obs.mon_feats[:, :, MON_KNOWN_COL] = 1.0
    obs.mon_ids[:, :, 0] = 3
    obs.extra[:, 0:6] = torch.arange(6, dtype=torch.float32)

    recent_4 = torch.tensor(
        [
            [1, 1, 0, 6, 12],
            [1, 2, 7, 1, 34],
            [10, 1, 2, -1, 5],
            [11, 2, 8, -1, 9],
        ],
        dtype=torch.long,
    )
    # Frame 0: partial ring with only those 4 events at slots 0..3
    obs.history[0, 0:4] = recent_4
    # Frame 1: full 16-event ring with 12 older dummy events at 0..11 and the exact same 4 at 12..15
    for j in range(12):
        obs.history[1, j] = torch.tensor([1, 1, 0, 6, 100 + j], dtype=torch.long)
    obs.history[1, 12:16] = recent_4

    with torch.no_grad():
        tok_age, valid_age, _, _, _, _ = age_model._tokenize(obs)
        tok_pos, _, _, _, _, _ = pos_model._tokenize(obs)

    # History tokens begin at index 1 + 12 = 13
    # Under event_age_emb=True: partial slots 0..3 (ages 3,2,1,0) == full slots 12..15 (ages 3,2,1,0)
    torch.testing.assert_close(tok_age[0, 13:17], tok_age[1, 25:29], atol=1e-6, rtol=1e-6)
    # Padded tail of frame 0 must be exact zeros and masked False
    assert not valid_age[0, 17:].any()
    assert (tok_age[0, 17:] == 0).all()
    # Under legacy fixed-position mode (event_age_emb=False), slots 0..3 != slots 12..15
    assert not torch.allclose(tok_pos[0, 13:17], tok_pos[1, 25:29], atol=1e-4)


def test_event_age_emb_gradient_targets_age_zero():
    """On a 1-event ring buffer, gradient should flow to recency index 0 (age 0); on a 4-event
    ring buffer, gradients should flow strictly to ages 0..3 (not 4..15)."""
    torch.manual_seed(5)
    model = make_agent(_small_cfg(event_age_emb=True)).train()
    obs = StructuredObs.zeros((1,), device="cpu")
    obs.mon_feats[:, :, MON_KNOWN_COL] = 1.0
    obs.mon_ids[:, :, 0] = 2
    obs.history[0, 0] = torch.tensor([1, 1, 0, 6, 7], dtype=torch.long)
    obs.history[0, 1] = torch.tensor([1, 2, 6, 0, 8], dtype=torch.long)
    obs.history[0, 2] = torch.tensor([1, 1, 1, 7, 9], dtype=torch.long)

    logits, val, pair = model(obs)
    loss = logits.pow(2).mean() + val.pow(2).mean() + pair.pow(2).mean()
    loss.backward()
    g = model.event_recency_emb.weight.grad
    assert g is not None
    assert g[0:3].abs().sum().item() > 0.0
    assert g[3:].abs().sum().item() == 0.0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("event_age_emb", [False, True])
@pytest.mark.parametrize("species_mode", ["legacy", "movepool"])
def test_batched_transformer_parity_and_frozen_tables(device: str, event_age_emb: bool, species_mode: str):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    dev = torch.device(device)
    torch.manual_seed(21)
    cfg = _small_cfg(event_age_emb=event_age_emb, species_mode=species_mode)
    m1 = make_agent(cfg).to(dev).eval()
    m2 = make_agent(cfg).to(dev).eval()
    obs = _make_varied_history_obs(dev)

    use_mp = species_mode == "movepool"
    runner = BatchedTransformerRunner(
        m1,
        dict(m1.named_buffers()),
        has_movepool_tables=use_mp,
        device=dev,
        amp=False,
        compile_enabled=False,
    )
    keys = required_param_keys(m1)
    d1, d2 = dict(m1.named_parameters()), dict(m2.named_parameters())
    param_tensors = tuple(torch.stack([d1[k].detach(), d2[k].detach()], dim=0) for k in keys)
    t1, t2 = m1.compute_static_tables(), m2.compute_static_tables()
    if use_mp:
        tables = tuple(torch.stack([t1[i].detach(), t2[i].detach()], dim=0) for i in range(4))
    else:
        tables = (torch.stack([t1[0].detach(), t2[0].detach()], dim=0),)
    obs_tuple = (
        obs.field.unsqueeze(0).expand(2, -1, -1),
        obs.mon_ids.unsqueeze(0).expand(2, -1, -1, -1),
        obs.mon_feats.unsqueeze(0).expand(2, -1, -1, -1),
        obs.history.unsqueeze(0).expand(2, -1, -1, -1),
        obs.extra.unsqueeze(0).expand(2, -1, -1),
    )

    with torch.no_grad():
        l1, v1, p1 = m1(obs)
        l2, v2, p2 = m2(obs)
        lb, vb, pb = runner(obs_tuple, tables, param_tensors)
        with frozen_inference_tables(m1, amp=(dev.type == "cuda")):
            lf, vf, pf = m1(obs)

    torch.testing.assert_close(lb[0], l1, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(lb[1], l2, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(vb[0], v1, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(vb[1], v2, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(pb[0], p1, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(pb[1], p2, atol=1e-4, rtol=1e-4)
    # frozen_inference_tables matches unfrozen (wider tolerance under CUDA BF16)
    tol = 5e-2 if dev.type == "cuda" else 1e-5
    torch.testing.assert_close(lf, l1, atol=tol, rtol=tol)
    torch.testing.assert_close(vf, v1, atol=tol, rtol=tol)
    torch.testing.assert_close(pf, p1, atol=tol, rtol=tol)

    # BF16 autocast parity on CUDA
    if dev.type == "cuda" and torch.cuda.is_bf16_supported():
        runner_amp = BatchedTransformerRunner(
            m1,
            dict(m1.named_buffers()),
            has_movepool_tables=use_mp,
            device=dev,
            amp=True,
            compile_enabled=False,
        )
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            l1_bf, v1_bf, p1_bf = m1(obs)
        lb_bf, vb_bf, pb_bf = runner_amp(obs_tuple, tables, param_tensors)
        torch.testing.assert_close(lb_bf[0].float(), l1_bf.float(), atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(vb_bf[0].float(), v1_bf.float(), atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(pb_bf[0].float(), p1_bf.float(), atol=5e-2, rtol=5e-2)


def test_init_student_from_teacher_event_age_flip_exact():
    """Transferring event_age_emb=False -> True with init_student_from_teacher flips
    event_recency_emb so Team Preview (n_valid=0) and full-ring states (n_valid=16) match
    the teacher bit-for-bit before any distillation step."""
    from ppokemon_rl.distill import init_student_from_teacher

    torch.manual_seed(42)
    obs = _make_varied_history_obs("cpu")
    teacher = make_agent(_small_xformer_cfg_local(event_age_emb=False)).eval()
    student = make_agent(_small_xformer_cfg_local(event_age_emb=True)).eval()
    info = init_student_from_teacher(student, teacher)
    assert info["copied"] == info["total"]
    assert info["flipped_event_recency"] is True
    torch.testing.assert_close(
        student.event_recency_emb.weight,
        teacher.event_recency_emb.weight.flip(0),
        atol=0.0,
        rtol=0.0,
    )
    with torch.no_grad():
        lt, vt, pt = teacher(obs)
        ls, vs, ps = student(obs)
    # Row 0 (n_valid=0) and Row 3 (n_valid=16) must be bit-identical
    for row in (0, 3):
        torch.testing.assert_close(ls[row], lt[row], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(vs[row], vt[row], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(ps[row], pt[row], atol=1e-6, rtol=1e-6)


def _small_xformer_cfg_local(**overrides) -> AgentConfig:
    return _small_cfg(**overrides)
