"""Tier-1 parity & unit tests for exact training speedups:
- Final-block unused-position pruning (:13 entity tokens vs full 29 tokens)
- League forced-move skip + 2-tier count-sorted split
- Batched EMA (_foreach_lerp_), finiteness gate, fused Adam, and waterfall timers
"""

from __future__ import annotations

import copy
import random
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch

from ppokemon_rl import auxiliary
from ppokemon_rl.actions import NULL
from ppokemon_rl.agent import Agent, AgentConfig, make_agent
from ppokemon_rl.arena import PolicyPlayer
from ppokemon_rl.features import OBS_LEN
from ppokemon_rl.league import League
from ppokemon_rl.ppo import (
    Config,
    assert_model_finite,
    collect,
    ht_select_rows,
    make_adam,
    make_arena,
    parse_args,
    ppo_update,
    update_ema,
)
from ppokemon_rl.structured import FIELD_DIM, StructuredObs
from ppokemon_rl.teams import build_team_pool
from ppokemon_rl.transformer import LoopedEntityTransformer, TransformerBlock, frozen_inference_tables
from ppokemon_rl.value_loss import value_mode_for_loss


@pytest.mark.parametrize("loop_rank", [0, 4])
def test_transformer_block_q_len_pruning_is_exact(loop_rank: int):
    torch.manual_seed(11)
    blk = TransformerBlock(d_model=64, n_heads=4, ffn_dim=128, loop_rank=loop_rank, n_loops=3).eval()
    x = torch.randn(5, 29, 64, requires_grad=True)
    valid = torch.ones(5, 29, dtype=torch.bool)
    valid[:, 20:] = False

    y_full = blk(x, valid, loop_idx=2, q_len=None)
    y_pruned = blk(x, valid, loop_idx=2, q_len=13)
    assert y_pruned.shape == (5, 13, 64)
    torch.testing.assert_close(y_pruned, y_full[:, :13], atol=1e-6, rtol=1e-6)

    # Gradients w.r.t. x (including K/V history tokens 13..28!) must match identically
    g_full = torch.autograd.grad(y_full[:, :13].sum(), x, retain_graph=True)[0]
    g_pruned = torch.autograd.grad(y_pruned.sum(), x)[0]
    torch.testing.assert_close(g_pruned, g_full, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("postlude_layers,inj_mode", [(0, "legacy"), (1, "norm_gate")])
def test_looped_transformer_final_pruning_matches_unpruned(
    postlude_layers: int, inj_mode: str, monkeypatch: pytest.MonkeyPatch,
):
    torch.manual_seed(19)
    cfg = AgentConfig(
        arch="transformer",
        d_model=64,
        n_heads=4,
        prelude_layers=1,
        core_layers=2,
        postlude_layers=postlude_layers,
        loops=2,
        inj_mode=inj_mode,
        pair_dim=16,
        aux=auxiliary.HEADS,
    )
    net = LoopedEntityTransformer(cfg).eval()

    obs = StructuredObs.zeros((4,))
    rs = np.random.RandomState(5)
    obs.field[:] = rs.randn(4, FIELD_DIM).astype(np.float32) * 0.2
    obs.field[:, 1] = 0
    obs.field[:, 3] = 0
    obs.mon_ids[:, 0:6, 0] = np.arange(1, 7)
    obs.mon_ids[:, 6:10, 0] = np.arange(10, 14)
    obs.mon_feats[:, 0:10, 1] = 1.0
    obs.mon_feats[:, 0:6, 0] = 1.0
    obs.mon_feats[:, 0, 2] = 1.0
    obs.mon_feats[:, 1, 3] = 1.0
    obs.mon_feats[:, 6, 2] = 1.0
    obs.mon_feats[:, 7, 3] = 1.0
    obs.extra[:, 0:6] = np.arange(6, dtype=np.float32)
    obs.extra[:, 6:14] = np.arange(1, 9, dtype=np.float32)
    obs.history[:, :5, 0] = [1, 2, 5, 10, 11]
    obs.history[:, :5, 2] = [0, 1, 6, 2, 7]
    obs.history[:, :5, 3] = [6, 7, 0, -1, 1]
    obs.history[:, :5, 4] = [12, 0, 3, 5, 7]

    # Compare pruned forward() against unpruned TransformerBlock pass
    orig_fwd = TransformerBlock.forward

    def unpruned_fwd(self, x, valid_mask, loop_idx=None, q_len=None):
        return orig_fwd(self, x, valid_mask, loop_idx=loop_idx, q_len=None)

    obs_t = obs.to("cpu")
    with torch.no_grad():
        pruned_out = net(obs_t, aux=True)
        monkeypatch.setattr(TransformerBlock, "forward", unpruned_fwd)
        ref_out = net(obs_t, aux=True)

    for a, b in zip(pruned_out[:3], ref_out[:3]):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    for k in pruned_out[3]:
        torch.testing.assert_close(pruned_out[3][k], ref_out[3][k], atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
    reason="CUDA BF16 required",
)
def test_final_pruning_cuda_bf16_parity(monkeypatch: pytest.MonkeyPatch):
    """Gist Tier-1 GPU-dtype check: verify 100% argmax parity & <=1e-3 prob diff in CUDA BF16."""
    torch.manual_seed(23)
    net = LoopedEntityTransformer(
        AgentConfig(arch="transformer", d_model=128, n_heads=4, prelude_layers=1, core_layers=2, loops=2, pair_dim=16)
    ).to("cuda").eval()
    obs = StructuredObs.zeros((16,))
    obs.mon_ids[:, 0:6, 0] = np.arange(1, 7)
    obs.mon_ids[:, 6:12, 0] = np.arange(10, 16)
    obs.mon_feats[:, :, 1] = 1.0
    obs.mon_feats[:, 0:6, 0] = 1.0
    obs.mon_feats[:, 0, 2] = 1.0
    obs.mon_feats[:, 1, 3] = 1.0
    obs.mon_feats[:, 6, 2] = 1.0
    obs.mon_feats[:, 7, 3] = 1.0
    obs.extra[:, 0:6] = np.arange(6, dtype=np.float32)
    obs.history[:, :8, 0] = 1
    obs.history[:, :8, 2] = 0
    obs.history[:, :8, 3] = 6
    obs.history[:, :8, 4] = 15
    obs_t = obs.to("cuda")

    orig_fwd = TransformerBlock.forward

    def unpruned_fwd(self, x, valid_mask, loop_idx=None, q_len=None):
        return orig_fwd(self, x, valid_mask, loop_idx=loop_idx, q_len=None)

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        l_p, v_p, p_p = net(obs_t)
        monkeypatch.setattr(TransformerBlock, "forward", unpruned_fwd)
        l_r, v_r, p_r = net(obs_t)

    probs_p = torch.softmax(l_p.float()[:, :118], dim=-1)
    probs_r = torch.softmax(l_r.float()[:, :118], dim=-1)
    assert torch.equal(probs_p.argmax(dim=-1), probs_r.argmax(dim=-1))
    assert float((probs_p - probs_r).abs().max().item()) <= 1e-3
    assert float((v_p.float() - v_r.float()).abs().max().item()) <= 5e-3
    assert float((p_p.float() - p_r.float()).abs().max().item()) <= 5e-3


def test_league_forced_move_skip_and_two_tier_split():
    torch.manual_seed(0)
    agent = Agent(AgentConfig(arch="mlp", hidden=16, emb_dim=4, pokemon_dim=8, pair_dim=0))
    league = League("cpu", size=10)
    snaps = [league.add(agent, f"s{i}", restack=False) for i in range(8)]
    league._restack()

    # Skewed counts -> 2-tier split triggers (saved = 8*60 - (2*60 + 6*2) = 348 >= 100)
    skewed_slots = [np.arange(60), np.arange(40), *[np.arange(2) for _ in range(6)]]
    tiers = League._split_tiers(snaps, skewed_slots)
    assert len(tiers) == 2
    assert sum(len(t[0]) for t in tiers) == 8

    # Flat counts -> stays single tier
    flat_slots = [np.arange(10) for _ in range(8)]
    assert len(League._split_tiers(snaps, flat_slots)) == 1

    # Forced single-choice slots (`n_legal == 1`) return 0 without hitting GPU forward
    n_slots = 12
    obs_all = np.zeros((n_slots, OBS_LEN), dtype=np.float32)
    choice_lens = [1, 1, 1, 3, 1, 2, 1, 1, 4, 1, 2, 1]
    offsets = np.zeros(n_slots + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(choice_lens)
    flat_comps = np.full((int(offsets[-1]), 4), NULL, dtype=np.int16)
    flat_comps[:, 0] = 0

    asked = {
        snaps[0]: np.array([0, 1, 2], dtype=np.int64),  # all forced (1 legal choice)
        snaps[1]: np.array([3, 4, 5], dtype=np.int64),  # mixed forced + multi
        snaps[2]: np.array([6, 7], dtype=np.int64),     # all forced
        snaps[3]: np.array([8, 9, 10, 11], dtype=np.int64),
    }
    picks = league.act_vec(obs_all, flat_comps, offsets, asked)
    assert picks[snaps[0]].tolist() == [0, 0, 0]
    assert picks[snaps[2]].tolist() == [0, 0]
    assert picks[snaps[1]][1] == 0
    assert picks[snaps[3]][1] == 0 and picks[snaps[3]][3] == 0
    for s, sl in asked.items():
        for k, slot in zip(picks[s], sl):
            assert 0 <= int(k) < choice_lens[int(slot)]


def test_update_ema_foreach_and_finiteness_gate():
    torch.manual_seed(3)
    a = Agent(AgentConfig(hidden=16, emb_dim=4, pokemon_dim=8, pair_dim=4))
    ema = copy.deepcopy(a)
    ref = copy.deepcopy(a)
    with torch.no_grad():
        for p in a.parameters():
            p.add_(0.25)
    tau = 0.9
    update_ema(ema, a, tau)
    with torch.no_grad():
        for pr, pa in zip(ref.parameters(), a.parameters()):
            pr.mul_(tau).add_(pa, alpha=1.0 - tau)
    for pe, pr in zip(ema.parameters(), ref.parameters()):
        torch.testing.assert_close(pe, pr, atol=1e-7, rtol=1e-7)

    assert_model_finite(a, "healthy")
    with torch.no_grad():
        a.policy.bias[0] = float("nan")
    with pytest.raises(RuntimeError, match="policy.bias"):
        assert_model_finite(a, "poisoned")


def test_waterfall_timings_and_fused_adam():
    cfg = Config(device="cpu", arch="transformer", d_model=32, n_heads=4, prelude_layers=1,
                 core_layers=1, loops=1, pair_dim=8, envs=4, rounds=6, minibatch=32,
                 epochs=2, threads=2, amp=False, magnet_coef=0.05)
    torch.manual_seed(0)
    rng = random.Random(0)
    agent = make_agent(AgentConfig(
        arch="transformer", d_model=32, n_heads=4, prelude_layers=1,
        core_layers=1, loops=1, pair_dim=8, aux=auxiliary.HEADS,
    ))
    magnet = copy.deepcopy(agent).eval().requires_grad_(False)
    opt = make_adam(agent.parameters(), lr=1e-3, device="cpu")
    learner = PolicyPlayer(agent, "cpu")
    arena = make_arena(cfg, learner, rng)

    wf: dict[str, float] = {}
    roll, cstats = collect(arena, learner, cfg, timings=wf)
    pstats = ppo_update(agent, opt, roll, cfg, magnet_agent=magnet, magnet_coef=0.05, timings=wf)
    expected_keys = {"wf_sim_s", "wf_encode_s", "wf_learner_s", "wf_league_s", "wf_rollout_s", "wf_prep_s", "wf_grad_s"}
    assert expected_keys == set(wf.keys())
    assert all(np.isfinite(v) and v >= 0.0 for v in wf.values())
    assert all(np.isfinite(v) for v in pstats.values())
    assert "wf_prep_s" not in pstats and "wf_sim_s" not in cstats

    if torch.cuda.is_available():
        cuda_agent = Agent(AgentConfig(hidden=16, emb_dim=4, pokemon_dim=8, pair_dim=0)).to("cuda")
        cuda_opt = make_adam(cuda_agent.parameters(), lr=1e-3, device="cuda")
        assert cuda_opt.defaults.get("fused") is True


def test_ht_select_rows_invariants_and_cli_validation():
    assert Config().ht_subsample is False
    adv = np.array([-3.0, 0.1, 2.5, -0.2, 4.0, 0.05, -0.4, 1.8, -0.3, 0.25], dtype=np.float32)
    g = torch.Generator().manual_seed(7)
    idx, w = ht_select_rows(adv, top_frac=0.35, low_frac=0.25, generator=g)
    # N=10 -> k_top=4, n_low=6, k_low=2 -> M=6, sum(w)==10.0 exact
    assert len(idx) == len(w) == 6
    assert len(set(idx.tolist())) == 6  # strictly without replacement
    assert np.isclose(float(w.sum()), float(len(adv)), atol=1e-5)
    # Top 4 highest-|adv| indices are [4, 0, 2, 7] and must all be present with weight 1.0
    assert set(idx[:4].tolist()) == {4, 0, 2, 7}
    np.testing.assert_allclose(w[:4], 1.0)
    np.testing.assert_allclose(w[4:], 6.0 / 2.0)

    with pytest.raises(ValueError, match="unbiasedness"):
        ht_select_rows(adv, top_frac=0.35, low_frac=0.0)

    with patch.object(sys, "argv", ["ppk-train", "--ht-subsample", "--ht-top-frac", "0.4", "--ht-low-frac", "0.2"]):
        cfg = parse_args()
        assert cfg.ht_subsample is True
        assert cfg.ht_top_frac == pytest.approx(0.4)
        assert cfg.ht_low_frac == pytest.approx(0.2)

    for bad in (
        ["--ht-subsample", "--ht-low-frac", "0.0"],
        ["--ht-top-frac", "1.2"],
        ["--ht-low-frac", "-0.1"],
    ):
        with patch.object(sys, "argv", ["ppk-train", *bad]), pytest.raises(SystemExit):
            parse_args()


def test_ht_subsampling_gradient_unbiasedness_all_losses():
    """Gist Tier-1 unbiasedness gate: average >= 80 HT draws vs exact full-batch gradient across
    ALL active loss terms (PPO policy, HL-Gauss value, preview entropy, floor KL, magnet KL with
    preview_magnet_mult, specialist KL, all 9 CTS+base aux heads, and omniscient priv_critic).
    Requires grad_cos >= 0.999 and grad_rel_err <= 0.05."""
    torch.manual_seed(101)
    rng = random.Random(101)
    pool, _ = build_team_pool("meta", rng, pool_size=32)

    agent = make_agent(AgentConfig(
        arch="transformer",
        d_model=32,
        n_heads=4,
        prelude_layers=1,
        core_layers=1,
        loops=1,
        pair_dim=8,
        cts=True,
        aux=auxiliary.parse_heads("all,cts"),
        value_mode=value_mode_for_loss("hl_gauss"),
        value_bins=21,
    ))
    priv_critic = make_agent(AgentConfig(
        arch="transformer",
        d_model=32,
        n_heads=4,
        prelude_layers=1,
        core_layers=1,
        loops=1,
        pair_dim=0,
        world_stats=True,
        cts=False,
        aux={},
        value_mode=value_mode_for_loss("hl_gauss"),
        value_bins=21,
    ))
    magnet = copy.deepcopy(agent).eval().requires_grad_(False)
    spec_teacher = copy.deepcopy(agent).eval().requires_grad_(False)
    with torch.no_grad():
        for p in magnet.parameters():
            p.add_(0.03)
        for p in spec_teacher.parameters():
            p.sub_(0.02)

    cfg = Config(
        device="cpu",
        amp=False,
        arch="transformer",
        cts=True,
        omniscient_critic=True,
        value_loss="hl_gauss",
        value_bins=21,
        aux="all,cts",
        aux_coef=0.15,
        envs=8,
        rounds=10,
        threads=2,
        epochs=1,
        minibatch=1_000_000,
        max_grad_norm=1e9,  # disable clipping so raw gradients are compared cleanly
        floor_coef=0.01,
        magnet_coef=0.05,
        preview_ent_coef=0.02,
        preview_magnet_mult=4.0,
        specialist_kl_coef=0.1,
        ht_subsample=True,
        ht_top_frac=0.35,
        ht_low_frac=0.25,
    )
    learner = PolicyPlayer(agent, "cpu", amp=False)
    arena = make_arena(cfg, learner, rng, team_pool=pool)
    roll, _ = collect(arena, learner, cfg, priv_critic=priv_critic)
    # Tag half the rollout with a specialist archetype to exercise specialist_kl under HT
    roll.team_arch = ["perishtrap" if i % 2 == 0 else None for i in range(len(roll))]
    # Slightly perturb agent weights so ratio != 1.0 (exercises PPO clip branch too)
    with torch.no_grad():
        for p in agent.parameters():
            p.add_(0.01 * torch.randn_like(p))

    class _NoStepOpt(torch.optim.Optimizer):
        def __init__(self, params):
            super().__init__(params, {})

        def step(self, closure=None):
            return None

    def capture_grads(top_frac: float, low_frac: float) -> tuple[torch.Tensor, torch.Tensor]:
        c = copy.copy(cfg)
        c.ht_top_frac = top_frac
        c.ht_low_frac = low_frac
        opt = _NoStepOpt(agent.parameters())
        popt = _NoStepOpt(priv_critic.parameters())
        ppo_update(
            agent, opt, roll, c,
            magnet_agent=magnet, magnet_coef=c.magnet_coef,
            specialist_teachers={"perishtrap": spec_teacher}, specialist_kl_coef=c.specialist_kl_coef,
            priv_critic=priv_critic, priv_opt=popt,
        )
        g_a = torch.cat([p.grad.detach().reshape(-1).double() for p in agent.parameters() if p.grad is not None])
        g_p = torch.cat([p.grad.detach().reshape(-1).double() for p in priv_critic.parameters() if p.grad is not None])
        return g_a, g_p

    # Exact full-batch gradient (top_frac=1.0 keeps 100% of rows at weight 1.0)
    g_full_a, g_full_p = capture_grads(1.0, 1.0)

    n_draws = 100
    sum_a = torch.zeros_like(g_full_a)
    sum_p = torch.zeros_like(g_full_p)
    torch.manual_seed(999)
    for _ in range(n_draws):
        ga, gp = capture_grads(0.35, 0.25)
        sum_a += ga
        sum_p += gp
    mean_a = sum_a / n_draws
    mean_p = sum_p / n_draws

    cos_a = float(torch.nn.functional.cosine_similarity(mean_a.unsqueeze(0), g_full_a.unsqueeze(0)).item())
    rel_a = float(((mean_a - g_full_a).norm() / g_full_a.norm()).item())
    cos_p = float(torch.nn.functional.cosine_similarity(mean_p.unsqueeze(0), g_full_p.unsqueeze(0)).item())
    rel_p = float(((mean_p - g_full_p).norm() / g_full_p.norm()).item())

    assert cos_a >= 0.999 and rel_a <= 0.05, f"agent HT bias: cos={cos_a:.6f}, rel_err={rel_a:.4f}"
    assert cos_p >= 0.999 and rel_p <= 0.05, f"priv_critic HT bias: cos={cos_p:.6f}, rel_err={rel_p:.4f}"

    # Verify multi-minibatch + multi-epoch end-to-end step with real Adam updates weights cleanly
    cfg_real = copy.copy(cfg)
    cfg_real.epochs = 2
    cfg_real.minibatch = 32
    cfg_real.max_grad_norm = 0.5
    opt_real = make_adam(agent.parameters(), lr=1e-3, device="cpu")
    popt_real = make_adam(priv_critic.parameters(), lr=1e-3, device="cpu")
    before = [p.detach().clone() for p in agent.parameters()]
    st = ppo_update(
        agent, opt_real, roll, cfg_real,
        magnet_agent=magnet, magnet_coef=cfg_real.magnet_coef,
        specialist_teachers={"perishtrap": spec_teacher}, specialist_kl_coef=cfg_real.specialist_kl_coef,
        priv_critic=priv_critic, priv_opt=popt_real,
    )
    assert 0.45 <= st["ht_kept_frac"] <= 0.60
    assert all(np.isfinite(v) for v in st.values())
    assert any(not torch.equal(a, b) for a, b in zip(before, agent.parameters()))


@pytest.mark.parametrize("species_mode", ["legacy", "movepool"])
def test_frozen_static_tables_and_league_precomputed_tables_parity(species_mode: str):
    """Frozen MoveEncoder/movepool table caching in LoopedEntityTransformer & League must match
    uncached eager forward exactly, clear on exit, and never engage under grad."""
    torch.manual_seed(31)
    net_a = LoopedEntityTransformer(AgentConfig(
        arch="transformer", d_model=64, n_heads=4, prelude_layers=1, core_layers=1, loops=1,
        pair_dim=8, cts=True, species_mode=species_mode,
    )).eval()
    net_b = copy.deepcopy(net_a)
    with torch.no_grad():
        for p in net_b.parameters():
            p.add_(0.05 * torch.randn_like(p))

    obs = StructuredObs.zeros((3,))
    obs.mon_ids[:, 0:6, 0] = np.arange(1, 7)
    obs.mon_ids[:, 0:6, 3:7] = np.arange(1, 25).reshape(6, 4)
    obs.mon_ids[:, 6:12, 0] = np.arange(10, 16)
    obs.mon_feats[:, :, 1] = 1.0
    obs.mon_feats[:, 0:6, 0] = 1.0
    obs.mon_feats[:, 0, 2] = 1.0
    obs.mon_feats[:, 1, 3] = 1.0
    obs.mon_feats[:, 6, 2] = 1.0
    obs.mon_feats[:, 7, 3] = 1.0
    obs.extra[:, 0:6] = np.arange(6, dtype=np.float32)
    obs.extra[:, 6:14] = np.arange(1, 9, dtype=np.float32)
    obs_t = obs.to("cpu")

    with torch.no_grad():
        ref_a = net_a(obs_t)
        ref_b = net_b(obs_t)
        with frozen_inference_tables(net_a, amp=False):
            assert net_a._cached_tables is not None
            cached_a = net_a(obs_t)
        assert net_a._cached_tables is None

    for x, y in zip(ref_a, cached_a):
        torch.testing.assert_close(x, y, atol=1e-6, rtol=1e-6)

    # Even if _cached_tables were populated, grad-enabled forward must recompute live tables
    net_a.train()
    with torch.no_grad():
        net_a._cached_tables = net_a.compute_static_tables()
    try:
        out_lg, out_v, _ = net_a(obs_t)
        (out_lg.sum() + out_v.sum()).backward()
        assert net_a.move_enc.num_proj.weight.grad is not None
        assert float(net_a.move_enc.num_proj.weight.grad.abs().sum().item()) > 0.0
    finally:
        net_a._cached_tables = None
    net_a.eval()

    # League precomputed stacked static tables must match individual model forwards
    league = League("cpu", size=4, amp=False)
    league.add(net_a, "s0")
    league.add(net_b, "s1")
    grp = league._groups[league._default_group]
    assert grp.tables is not None
    assert len(grp.tables) == (4 if species_mode == "movepool" else 1)
    obs_pair = StructuredObs(
        np.stack([obs.field, obs.field]),
        np.stack([obs.mon_ids, obs.mon_ids]),
        np.stack([obs.mon_feats, obs.mon_feats]),
        np.stack([obs.history, obs.history]),
        np.stack([obs.extra, obs.extra]),
    ).to("cpu")
    lg_full, v_full, p_full = league.forward([0, 1], obs_pair)
    for out_i, ref in ((0, ref_a), (1, ref_b)):
        torch.testing.assert_close(lg_full[out_i], ref[0], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(v_full[out_i], ref[1], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(p_full[out_i], ref[2], atol=1e-4, rtol=1e-4)
    # Subset / reversed order gather also matches
    lg_rev, v_rev, p_rev = league.forward([1], StructuredObs(
        obs.field[None], obs.mon_ids[None], obs.mon_feats[None], obs.history[None], obs.extra[None]
    ).to("cpu"))
    torch.testing.assert_close(lg_rev[0], ref_b[0], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(v_rev[0], ref_b[1], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(p_rev[0], ref_b[2], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "cfg_kw",
    [
        {"species_mode": "legacy", "inj_mode": "legacy", "postlude_layers": 0, "loop_rank": 0, "pair_dim": 0, "value_mode": "scalar"},
        {"species_mode": "none", "inj_mode": "norm_gate", "postlude_layers": 1, "loop_rank": 4, "pair_dim": 8, "value_mode": "bce"},
        {"species_mode": "movepool", "inj_mode": "norm_gate", "postlude_layers": 1, "loop_rank": 0, "pair_dim": 8, "value_mode": "hl_gauss", "world_stats": True},
        {"species_mode": "legacy", "hide_species": True, "inj_mode": "norm_gate", "postlude_layers": 0, "loop_rank": 0, "pair_dim": 8, "value_mode": "scalar"},
    ],
)
def test_batched_transformer_league_runner_parity_all_variants(cfg_kw: dict):
    """Explicit `(K, B)` `BatchedTransformerRunner` in `League` must match eager single-model
    forwards across all architectural flags, reuse compiled runner across restacks, and drop `aux.*`."""
    from ppokemon_rl.batched_transformer import bucket_k

    assert [bucket_k(k) for k in (1, 2, 3, 5, 9, 13, 17, 25, 49, 65)] == [1, 2, 4, 8, 12, 16, 20, 32, 64, 72]

    torch.manual_seed(53)
    acfg = AgentConfig(
        arch="transformer", d_model=48, n_heads=4, prelude_layers=1, core_layers=1, loops=2,
        cts=True, aux=auxiliary.parse_heads("all,cts"), **cfg_kw,
    )
    m0 = LoopedEntityTransformer(acfg).eval()
    m1 = copy.deepcopy(m0)
    m2 = copy.deepcopy(m0)
    with torch.no_grad():
        for m, scale in ((m1, 0.04), (m2, 0.08)):
            for p in m.parameters():
                p.add_(scale * torch.randn_like(p))

    obs = StructuredObs.zeros((3, 4))
    obs.field[:, :, 1] = 2.0
    obs.mon_ids[:, :, 0:6, 0] = np.arange(1, 7)
    obs.mon_ids[:, :, 6:12, 0] = np.arange(10, 16)
    obs.mon_ids[:, :, 0:6, 3:7] = np.arange(1, 25).reshape(6, 4)
    obs.mon_feats[:, :, :, 1] = 1.0
    obs.mon_feats[:, :, 0:6, 0] = 1.0
    obs.mon_feats[:, :, 0, 2] = 1.0
    obs.mon_feats[:, :, 1, 3] = 1.0
    obs.mon_feats[:, :, 6, 2] = 1.0
    obs.mon_feats[:, :, 7, 3] = 1.0
    obs.history[:, :, 0, :] = np.array([1, 1, 0, 6, 5])
    obs.history[:, :, 1, :] = np.array([10, 2, 6, -1, 3])
    obs.extra[:, :, 0:6] = np.arange(6, dtype=np.float32)
    obs.extra[:, :, 6:14] = np.arange(1, 9, dtype=np.float32)

    league = League("cpu", size=4, amp=False, compile=False)
    league.add(m0, "s0")
    league.add(m1, "s1")
    runner_before = league._groups[league._default_group].runner
    assert runner_before is not None
    league.add(m2, "s2")
    grp = league._groups[league._default_group]
    # Runner must persist across _restack() (prevents Inductor recompiles on league.add)
    assert grp.runner is runner_before
    # aux.* weights must be pruned from GPU League params
    assert not any(k.startswith("aux.") for k in grp.params)

    obs_t = obs.to("cpu")
    got_lg, got_v, got_p = league.forward([0, 1, 2], obs_t)
    with torch.no_grad():
        for i, m in enumerate((m0, m1, m2)):
            obs_i = StructuredObs(
                obs.field[i], obs.mon_ids[i], obs.mon_feats[i], obs.history[i], obs.extra[i]
            ).to("cpu")
            ref_lg, ref_v, ref_p = m(obs_i)
            torch.testing.assert_close(got_lg[i], ref_lg, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(got_v[i], ref_v, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(got_p[i], ref_p, atol=1e-4, rtol=1e-4)

    # Subset + non-monotonic order + single-row K=1 must also match
    obs_sub = StructuredObs(
        obs.field[[2, 0]], obs.mon_ids[[2, 0]], obs.mon_feats[[2, 0]], obs.history[[2, 0]], obs.extra[[2, 0]]
    ).to("cpu")
    sub_lg, sub_v, sub_p = league.forward([2, 0], obs_sub)
    torch.testing.assert_close(sub_lg[0], got_lg[2], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(sub_lg[1], got_lg[0], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(sub_v[0], got_v[2], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(sub_p[1], got_p[0], atol=1e-4, rtol=1e-4)
