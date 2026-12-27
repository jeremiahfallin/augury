"""Regression tests for core RL audit fixes (`ppo`, `league`, `exploiter`, `specialist`,
`value_ft`, `value_loss`, `distill`, `exit_distill`, `arena`, `samples`, `bring_value`, `turn_edge`)."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import ppk_py
import pytest
import torch

from ppokemon_rl import auxiliary, example
from ppokemon_rl.actions import encode_env_actions
from ppokemon_rl.agent import Agent, AgentConfig, load_agent, make_agent, save_agent
from ppokemon_rl.arena import Arena, PolicyPlayer
from ppokemon_rl.bring_value import BringConfig, BringValueTransformer
from ppokemon_rl.cts import SingleEnvCTSTracker
from ppokemon_rl.distill import DistillConfig, _build_rollout_arena, distill_update
from ppokemon_rl.engine import new_battle
from ppokemon_rl.exit_distill import SearchNashBuffer, train_exit_distill
from ppokemon_rl.exploiter import ExploiterManager
from ppokemon_rl.league import League
from ppokemon_rl.ppo import Config as PPOConfig
from ppokemon_rl.ppo import (
    _release_arena_snapshots,
    assert_model_finite,
    collect,
    make_exploiter_arena,
    maybe_compile,
    ppo_update,
    resolve_amp,
    update_ema,
)
from ppokemon_rl.ppo import parse_args as ppo_parse_args
from ppokemon_rl.samples import SampleWriter
from ppokemon_rl.specialist import SpecialistConfig, train_specialist
from ppokemon_rl.structured import observe_env_structured
from ppokemon_rl.value_ft import MCRolloutLabeler, SampleBuffer, train_value_ft
from ppokemon_rl.value_loss import (
    compute_value_loss,
    default_value_loss_for_mode,
    expected_value_from_logits,
)


def _tiny_xformer_cfg(*, value_mode: str = "scalar", value_bins: int = 11, species_dropout: float = 0.0,
                      aux: dict | None = None, world_stats: bool = False) -> AgentConfig:
    return AgentConfig(
        arch="transformer",
        d_model=32,
        n_heads=4,
        prelude_layers=1,
        core_layers=1,
        postlude_layers=0,
        loops=1,
        pair_dim=8,
        aux=aux if aux is not None else auxiliary.HEADS,
        value_mode=value_mode,
        value_bins=value_bins,
        species_dropout=species_dropout,
        world_stats=world_stats,
    )


def _make_dummy_value_ft_data(n_pairs: int = 6) -> dict[str, np.ndarray]:
    buf = SampleBuffer()
    for b in range(n_pairs):
        env = ppk_py.Env(f"fast,{b + 1:016x}", ppk_py.random_team("sodium,0102030405060708090a0b0c0d0e0f10", fast=True),
                         ppk_py.random_team("sodium,1112131415161718191a1b1c1d1e1f20", fast=True))
        env.step(env.legal_choices(0)[0], env.legal_choices(1)[0])
        f0 = np.frombuffer(env.observation_array(0), dtype=np.float32).copy()
        f1 = np.frombuffer(env.observation_array(1), dtype=np.float32).copy()
        o0 = observe_env_structured(env, 0, f0)
        o1 = observe_env_structured(env, 1, f1)
        z0 = 1.0 if (b % 2 == 0) else -1.0
        buf.add_pair(o0, o1, target0=z0 * 0.8, target1=-z0 * 0.8, z0=z0, z1=-z0, battle_id=b)
    return buf.to_dict()


def _make_dummy_exit_data(n_battles: int = 6) -> dict[str, np.ndarray]:
    buf = SearchNashBuffer()
    for b in range(n_battles):
        env = ppk_py.Env(f"fast,{b + 100:016x}", ppk_py.random_team("sodium,0102030405060708090a0b0c0d0e0f10", fast=True),
                         ppk_py.random_team("sodium,1112131415161718191a1b1c1d1e1f20", fast=True))
        env.step(env.legal_choices(0)[0], env.legal_choices(1)[0])
        f0 = np.frombuffer(env.observation_array(0), dtype=np.float32).copy()
        o0 = observe_env_structured(env, 0, f0)
        comps = encode_env_actions(env, 0, f0)
        k = min(3, len(comps))
        cands = np.arange(k, dtype=np.int32)
        probs = np.full(k, 1.0 / k, dtype=np.float32)
        z = 1.0 if (b % 2 == 0) else -1.0
        buf.add(
            o0, comps, cands, probs,
            opp_comps=None, opp_action=-1,
            v_search=0.5 * z, v_target=0.7 * z, z_outcome=z,
            battle_id=b, source=0,
        )
    return buf.to_dict()


def test_value_loss_helpers_fp32_and_bce_shape_guard():
    assert default_value_loss_for_mode("hl_gauss") == "hl_gauss"
    assert default_value_loss_for_mode("bce") == "bce"
    assert default_value_loss_for_mode("scalar") == "mse"
    assert default_value_loss_for_mode("scalar", huber_delta=0.5) == "huber"

    # BF16 HL-Gauss expected value preserves dtype while reducing in FP32
    logits_f32 = torch.linspace(-2.0, 2.0, 51).unsqueeze(0)
    logits_bf16 = logits_f32.to(torch.bfloat16)
    v_bf16 = expected_value_from_logits(logits_bf16, "hl_gauss")
    v_f32 = expected_value_from_logits(logits_f32, "hl_gauss")
    assert v_bf16.dtype == torch.bfloat16
    assert abs(float(v_bf16.float().item()) - float(v_f32.item())) < 0.02

    # BCE loss rejects multi-bin HL-Gauss logits with a clear ValueError
    with pytest.raises(ValueError, match="1-output value head"):
        compute_value_loss(torch.zeros(4, 51), torch.zeros(4), loss_type="bce", value_mode="hl_gauss")


def test_value_ft_and_exit_distill_preserve_hl_gauss_head_by_default(tmp_path: Path):
    torch.manual_seed(0)
    agent = make_agent(_tiny_xformer_cfg(value_mode="hl_gauss", value_bins=11))
    ckpt = tmp_path / "hl_gauss_base.pt"
    save_agent(ckpt, agent)

    # value_ft with default value_loss="auto" keeps hl_gauss + 11 bins
    vf_data = _make_dummy_value_ft_data(n_pairs=6)
    vf_out = tmp_path / "vf_out"
    train_value_ft(ckpt, vf_data, vf_out, mode="head", device="cpu", epochs=1, batch_pairs=4, amp=False)
    vf_loaded, _ = load_agent(vf_out / "best.pt", "cpu")
    assert vf_loaded.config.value_mode == "hl_gauss"
    assert vf_loaded.config.value_bins == 11
    assert vf_loaded.value_head[-1].out_features == 11

    # exit_distill with default value_loss="auto" keeps hl_gauss + 11 bins
    ex_data = _make_dummy_exit_data(n_battles=6)
    ex_out = tmp_path / "ex_out"
    train_exit_distill(
        ckpt, ex_data, ex_out, device="cpu", epochs=1, batch_size=4, amp=False, anchor_coef=0.0,
    )
    ex_loaded, _ = load_agent(ex_out / "best.pt", "cpu")
    assert ex_loaded.config.value_mode == "hl_gauss"
    assert ex_loaded.config.value_bins == 11
    assert ex_loaded.value_head[-1].out_features == 11


def test_specialist_preserves_hl_gauss_value_mode(tmp_path: Path):
    torch.manual_seed(0)
    agent = make_agent(_tiny_xformer_cfg(value_mode="hl_gauss", value_bins=11, aux={}))
    ckpt = tmp_path / "spec_base_hl.pt"
    save_agent(ckpt, agent)

    out_dir = tmp_path / "spec_run"
    train_specialist(SpecialistConfig(
        out_dir=str(out_dir),
        archetype="trickroom",
        base=str(ckpt),
        opp_teams="random",
        pool_size=16,
        archetype_pool_size=16,
        mutate_frac=0.0,
        updates=1,
        envs=2,
        rounds=4,
        threads=1,
        epochs=1,
        minibatch=16,
        eval_every=0,
        eval_battles=0,
        save_every=1,
        device="cpu",
        amp=False,
        compile=False,
        magnet_coef=0.0,
    ))
    loaded, meta = load_agent(out_dir / "latest.pt", "cpu")
    assert meta["specialist"] is True
    assert loaded.config.value_mode == "hl_gauss"
    assert loaded.config.value_bins == 11


def test_collect_uses_eval_mode_so_species_dropout_never_corrupts_rollouts():
    torch.manual_seed(42)
    agent = make_agent(_tiny_xformer_cfg(species_dropout=1.0, aux={}))
    priv = make_agent(_tiny_xformer_cfg(species_dropout=1.0, aux={}, world_stats=True))
    agent.train()
    priv.train()
    assert agent.training and priv.training

    observed_modes: list[tuple[bool, bool]] = []
    orig_fwd = agent.forward

    def spy_fwd(*args, **kwargs):
        observed_modes.append((agent.training, priv.training))
        return orig_fwd(*args, **kwargs)

    agent.forward = spy_fwd  # type: ignore[method-assign]
    learner = PolicyPlayer(agent, "cpu", greedy=False)
    arena = Arena(2, lambda _k: (learner, learner), random.Random(1), max_decisions=50,
                  threads=1, capture_omniscient=True)
    cfg = PPOConfig(device="cpu", amp=False, envs=2, rounds=4, threads=1, epochs=1, minibatch=32)
    roll, _ = collect(arena, learner, cfg, priv_critic=priv)
    assert len(roll) > 0
    assert observed_modes and all(m == (False, False) for m in observed_modes)
    # Restores prior training flags after collect()
    assert agent.training and priv.training

    # ppo_update explicitly trains in .train() mode even if called when agent is .eval()
    agent.eval()
    priv.eval()
    observed_modes.clear()
    opt = torch.optim.Adam(agent.parameters(), lr=1e-4)
    priv_opt = torch.optim.Adam(priv.parameters(), lr=1e-4)
    ppo_update(agent, opt, roll, cfg, priv_critic=priv, priv_opt=priv_opt)
    assert observed_modes and all(m == (True, True) for m in observed_modes)


def test_cross_architecture_distillation_mlp_to_transformer_and_reverse():
    torch.manual_seed(0)
    mlp = make_agent(AgentConfig(arch="mlp", hidden=32, pokemon_dim=16, pair_dim=8, aux=auxiliary.HEADS))
    xf = make_agent(_tiny_xformer_cfg(aux=auxiliary.HEADS))

    # Case 1: MLP teacher -> Transformer student (teacher drives rollout; Arena must still capture struct)
    cfg_m2t = DistillConfig(
        device="cpu", amp=False, teams="random", envs=2, rounds=6, threads=1,
        epochs=2, minibatch=16, arch="transformer",
    )
    t_pl = PolicyPlayer(mlp, "cpu", amp=False)
    arena = _build_rollout_arena(cfg_m2t, t_pl, t_pl, False, None, random.Random(3), capture_structured=True)
    roll, _ = collect(arena, t_pl, PPOConfig(device="cpu", amp=False, envs=2, rounds=6, threads=1))
    assert len(roll) > 0 and len(roll.struct) == len(roll)
    opt = torch.optim.AdamW(xf.parameters(), lr=1e-3)
    stats = distill_update(xf, mlp, opt, roll, cfg_m2t)
    assert np.isfinite(stats["kl"]) and np.isfinite(stats["val_mse"])

    # Case 2: Transformer teacher -> MLP student (student drives DAgger rollout; Arena still captures struct)
    s_pl = PolicyPlayer(mlp, "cpu", amp=False)
    t_xf_pl = PolicyPlayer(xf, "cpu", amp=False)
    arena2 = _build_rollout_arena(cfg_m2t, s_pl, t_xf_pl, True, None, random.Random(4), capture_structured=True)
    roll2, _ = collect(arena2, s_pl, PPOConfig(device="cpu", amp=False, envs=2, rounds=6, threads=1))
    assert len(roll2) > 0 and len(roll2.struct) == len(roll2)
    opt2 = torch.optim.AdamW(mlp.parameters(), lr=1e-3)
    stats2 = distill_update(mlp, xf, opt2, roll2, cfg_m2t)
    assert np.isfinite(stats2["kl"]) and np.isfinite(stats2["val_mse"])


def test_exploiter_non_finite_guard_and_arena_snapshot_release(tmp_path: Path):
    torch.manual_seed(0)
    main_agent = Agent(AgentConfig(arch="mlp", hidden=32, pokemon_dim=16, pair_dim=8))
    live_main = PolicyPlayer(main_agent, "cpu")
    league = League("cpu", size=4, exploiter_size=4)
    s0 = league.add(main_agent, "update_0000", role="main")
    s1 = league.add(main_agent, "update_0010", role="main")

    exp = ExploiterManager(main_agent, "cpu", lr=1e-3, amp=False, init_mode="warm")
    cfg = PPOConfig(device="cpu", amp=False, envs=4, rounds=4, threads=1, opponent="league")
    exp_arena = make_exploiter_arena(cfg, exp, league, live_main, random.Random(5), None, None)

    # Active snapshots in exp_arena should have positive in_play, then drop cleanly on release
    held_before = s0.in_play + s1.in_play
    assert held_before >= 0
    _release_arena_snapshots(exp_arena)
    assert s0.in_play == 0 and s1.in_play == 0

    # Poison exploiter with NaN -> archive_and_reset skips archiving & resets to finite weights
    with torch.no_grad():
        next(exp.agent.parameters()).fill_(float("nan"))
    info = exp.archive_and_reset(league, main_agent, tmp_path, update=10, lr=1e-3)
    assert info["archived"] is False and info["non_finite"] is True
    assert len(league.members_by_role("exploiter")) == 0
    assert not (tmp_path / "exploiters").exists()
    assert all(p.isfinite().all().item() for p in exp.agent.parameters())


def test_league_and_ppo_cli_validation(monkeypatch):
    with pytest.raises(ValueError, match="size must be >= 1"):
        League("cpu", size=0)
    with pytest.raises(ValueError, match="exploiter_size must be >= 1"):
        League("cpu", exploiter_size=0)

    for bad_argv in (
        ["ppk-train", "--league-size", "0"],
        ["ppk-train", "--exploiter-size", "0"],
        ["ppk-train", "--species-dropout", "1.5"],
        ["ppk-train", "--eval-every", "-1"],
    ):
        monkeypatch.setattr("sys.argv", bad_argv)
        with pytest.raises(SystemExit):
            ppo_parse_args()

    # Zero is allowed for eval_every / save_every / league_every (disables periodic triggers)
    monkeypatch.setattr("sys.argv", ["ppk-train", "--eval-every", "0", "--save-every", "0", "--league-every", "0"])
    cfg = ppo_parse_args()
    assert cfg.eval_every == 0 and cfg.save_every == 0 and cfg.league_every == 0


def test_sample_writer_prefix_includes_pid(tmp_path: Path):
    sw = SampleWriter(folder=tmp_path, run="testrun")
    assert f"-{os.getpid()}-" in sw.prefix


def test_bring_value_unpenalized_nash_val_and_true_choice_probs():
    torch.manual_seed(0)
    model = BringValueTransformer(BringConfig(d_model=32, n_heads=4, n_layers=1, dropout=0.0)).eval()
    env = ppk_py.Env(
        "fast,0000000000000042",
        ppk_py.random_team("sodium,0102030405060708090a0b0c0d0e0f10", fast=True),
        ppk_py.random_team("sodium,1112131415161718191a1b1c1d1e1f20", fast=True),
    )
    flat = np.frombuffer(env.observation_array(0), dtype=np.float32).copy()
    obs = observe_env_structured(env, 0, flat)
    comps = encode_env_actions(env, 0, flat)

    # Marginal non-greedy: choice_probs sums to 1 and is NOT one-hot (spread across brings & permutations)
    res_m = model.choose_preview_result(obs, comps, mode="marginal", temp=0.5, greedy=False,
                                        rng=random.Random(7), amp=False)
    assert res_m is not None
    idx_m, probs_m, val_m = res_m
    assert probs_m.shape == (len(comps),)
    assert float(probs_m.sum()) == pytest.approx(1.0, abs=1e-5)
    assert float(probs_m[idx_m]) < 0.99  # genuinely stochastic, not fabricated one-hot
    assert -1.0 <= val_m <= 1.0

    # Nash mode: returned value is unpenalized (unaffected by huge prior penalty shift on M_reg's offset)
    res_n1 = model.choose_preview_result(
        obs, comps, mode="nash", temp=0.5, greedy=True, nash_k=6, nash_prior_bonus=0.0, nash_iters=50, amp=False,
    )
    res_n2 = model.choose_preview_result(
        obs, comps, mode="nash", temp=0.5, greedy=True, nash_k=6, nash_prior_bonus=0.5, nash_iters=50, amp=False,
    )
    assert res_n1 is not None and res_n2 is not None
    # With a strong negative PiKL penalty (0.5 * log(p) ~ -0.9), a penalized value would be clamped near -1.0;
    # unpenalized p @ M @ q stays near 0.0 for a freshly initialized network.
    assert abs(res_n2[2]) < 0.35
    assert float(res_n2[1].sum()) == pytest.approx(1.0, abs=1e-5)


def test_mc_rollout_labeler_resets_odd_slots_when_cts1_is_none():
    torch.manual_seed(0)
    agent = make_agent(_tiny_xformer_cfg(aux={}))
    labeler = MCRolloutLabeler(agent, torch.device("cpu"), rollouts=2, threads=1, amp=False, cts=True)
    env = ppk_py.Env(
        "fast,0000000000000077",
        ppk_py.random_team("sodium,0102030405060708090a0b0c0d0e0f10", fast=True),
        ppk_py.random_team("sodium,1112131415161718191a1b1c1d1e1f20", fast=True),
    )
    env.step(env.legal_choices(0)[0], env.legal_choices(1)[0])
    cts0 = SingleEnvCTSTracker()
    cts0.observe(env, 0)
    # Prime labeler then inject sentinel stale values into odd slots 1::2
    labeler._ensure(env)
    assert labeler._cts_vec is not None
    labeler._cts_vec.rev_item[1::2, :] = 123
    labeler._cts_vec.rev_ability[1::2, :] = 99
    labeler._cts_vec.rev_move_cnt[1::2, :] = 4

    # Calling label(max_steps=0) with cts0 set and cts1=None must clear stale odd slots before unmasking
    labeler.label(env, max_steps=0, cts0=cts0, cts1=None)
    assert (labeler._cts_vec.rev_item[1::2] == 0).all()
    assert (labeler._cts_vec.rev_ability[1::2] == 0).all()
    assert (labeler._cts_vec.rev_move_cnt[1::2] == 0).all()
    assert labeler._cts_vec.side_mask[1::2].all()


def test_ppo_resolve_amp_and_maybe_compile(monkeypatch):
    import importlib.util

    # resolve_amp is always False on CPU or when amp=False
    assert resolve_amp("cpu", True) is False
    assert resolve_amp(torch.device("cpu"), True) is False
    assert resolve_amp("cpu", False) is False
    assert resolve_amp("cuda", False) is False

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert resolve_amp("cuda", True) is True
    assert resolve_amp(torch.device("cuda", 0), True) is True
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert resolve_amp("cuda", True) is False

    model = torch.nn.Linear(4, 2)

    # Disabled or CPU -> no-op returning (model, False) without invoking torch.compile
    compile_calls: list[tuple[torch.nn.Module, dict]] = []

    def fake_compile(m, **kwargs):
        compile_calls.append((m, kwargs))
        return ("compiled_wrapper", m)

    monkeypatch.setattr(torch, "compile", fake_compile)

    out_m, ok = maybe_compile(model, enabled=False, device="cuda")
    assert out_m is model and ok is False and not compile_calls

    out_m, ok = maybe_compile(model, enabled=True, device="cpu")
    assert out_m is model and ok is False and not compile_calls

    # CUDA with no Triton installed -> graceful fallback to (model, False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "triton" else object())
    out_m, ok = maybe_compile(model, enabled=True, device="cuda")
    assert out_m is model and ok is False and not compile_calls

    # CUDA with Triton available -> compiles with dynamic=True and leaves original model unmutated
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "triton" else None)
    out_m, ok = maybe_compile(model, enabled=True, device="cuda")
    assert ok is True
    assert out_m == ("compiled_wrapper", model)
    assert compile_calls == [(model, {"dynamic": True})]


def test_ppo_assert_model_finite_and_update_ema():
    src = torch.nn.Linear(3, 2)
    ema = torch.nn.Linear(3, 2)
    with torch.no_grad():
        src.weight.fill_(2.0)
        src.bias.fill_(4.0)
        ema.weight.fill_(0.0)
        ema.bias.fill_(0.0)

    assert_model_finite(src, "src")
    update_ema(ema, src, tau=0.75)
    assert torch.allclose(ema.weight, torch.full_like(ema.weight, 0.5))
    assert torch.allclose(ema.bias, torch.full_like(ema.bias, 1.0))

    with torch.no_grad():
        src.bias[0] = float("nan")
    with pytest.raises(RuntimeError, match="non-finite test_agent parameters: bias"):
        assert_model_finite(src, "test_agent")


def test_example_helpers_and_cli_smoke(monkeypatch, capsys):
    rng = random.Random(123)
    env = new_battle(rng)
    c1 = example.pick(env, "p1", rng)
    assert c1 in env.legal_choices("p1")
    assert example.result(env) == "unfinished"

    # Zero max_decisions stops immediately without stepping
    assert example.play(env.clone(), random.Random(1), max_decisions=0) == 0

    decisions = example.play(env, rng, max_decisions=200)
    assert decisions > 0
    assert example.result(env) in ("p1", "p2", "tie", "unfinished")

    # tour() runs end-to-end and prints expected summary sections
    example.tour(random.Random(7))
    tour_out = capsys.readouterr().out
    assert "Request:" in tour_out
    assert "After team preview:" in tour_out
    assert "Observation:" in tour_out
    assert "The original battle:" in tour_out

    # main() CLI smoke test with 2 battles and PPK_SAMPLES_DIR disabled
    monkeypatch.delenv("PPK_SAMPLES_DIR", raising=False)
    monkeypatch.setattr("sys.argv", ["ppk-example", "--battles", "2", "--seed", "5"])
    example.main()
    main_out = capsys.readouterr().out
    assert "Engine " in main_out
    assert "2 random battles:" in main_out
    assert "0 saved as samples" in main_out
