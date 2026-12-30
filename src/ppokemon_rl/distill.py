"""Online DAgger knowledge distillation (`ppk-distill`) for architecture scaling.

Transfers a strong trained teacher (e.g. `d=256` `xformer-exp-002`, 2,002 Elo) into a larger
student architecture (e.g. `d=384, h=12, pair_dim=48`, 7.96M params) in ~15–20 minutes on a
single GPU before launching PPO + Exploiter RL (`ppk-train --resume runs/<kd>/best.pt`).

Why online DAgger instead of offline static datasets?
  - Zero disk bloat: streams fresh `VecEnv` rollouts (~32k decisions/chunk) directly to GPU.
  - First `--dagger-start` chunks roll out with the teacher (plus optional archived exploiters
    from `--teacher-league`) for fast initial matching.
  - Remaining chunks roll out with the student (DAgger: student plays against teacher, self,
    and teacher-league while the frozen teacher labels every visited state with exact masked
    `KL(π_teacher || π_student)` + value MSE + ground-truth auxiliary targets), eliminating
    covariate shift before RL begins.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import platform
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import auxiliary
from .agent import (
    AgentConfig,
    choice_logits,
    load_agent,
    make_agent,
    pad_choices,
    remap_state_dict_vocab,
    save_agent,
)
from .arena import Arena, PolicyPlayer
from .engine import PROJECT_DIR, engine_commit
from .evaluate import play_match
from .features import check_engine
from .jepa import JEPAPredictor, jepa_alignment_loss, precompute_jepa_targets
from .league import League
from .ppo import Config as PPOConfig
from .ppo import Rollout, collect, resolve_amp
from .structured import StructuredObs, check_structured_engine
from .teams import build_species_overrides_list, build_team_pool
from .tournament import discover_run_checkpoints
from .transformer import VALID_SPECIES_MODES, frozen_inference_tables
from .value_loss import VALID_VALUE_LOSSES, compute_value_loss, value_mode_for_loss


@dataclass
class DistillConfig:
    teacher: str = ""
    run: str = ""
    teacher_league: str = ""  # optional prior run dir for extra exploiter/milestone opponents during rollouts
    league_frac: float = 0.30  # fraction of rollout battles against frozen teacher-league snapshots
    seed: int = 1
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    amp: bool = True
    teams: str = "mix"
    meta_frac: float = 0.75
    mutate_frac: float = 0.40
    mutate_swap_prob: float = 0.0
    r05_stat_sigma: float = 0.0
    r05_type_prob: float = 0.0
    cts: bool = False
    pool_size: int = 2048
    refresh_every: int = 25
    eval_teams: str = "meta"
    eval_every: int = 15
    eval_battles: int = 400
    chunks: int = 65  # ~2.1M decisions at envs=384, rounds=64
    dagger_start: int = 40  # switch from pure teacher rollouts to student DAgger rollouts after this chunk
    envs: int = 384
    rounds: int = 64
    threads: int = 0
    fast_rng: bool = True
    max_decisions: int = 400
    epochs: int = 2
    minibatch: int = 4096
    lr: float = 6e-4
    lr_end: float = 6e-5
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0
    vf_coef: float = 1.0
    aux_coef: float = 0.2
    jepa_coef: float = 0.0  # Cross-View JEPA latent alignment weight to teacher latents (0 disables; e.g. 0.1)
    jepa_pool_weight: float = 0.5  # relative weight of pooled-trunk cosine loss vs 6 foe token cosine loss
    temp: float = 1.0
    # Student architecture (default: 7.96M LoopedEntityTransformer)
    arch: str = "transformer"
    d_model: int = 384
    n_heads: int = 12
    prelude_layers: int = 1
    core_layers: int = 2
    postlude_layers: int = 0
    loops: int = 3
    inj_mode: str = "legacy"
    inj_gate_rank: int = 8
    loop_rank: int = 0
    event_age_emb: bool = False  # index event_recency_emb by age (0=most recent) instead of fixed ring slot
    init_from_teacher: bool = False  # warm-start matching weights from --teacher (flipping event_recency_emb if event_age_emb changed)
    pair_dim: int = 48
    emb_dim: int = AgentConfig.emb_dim
    pokemon_dim: int = AgentConfig.pokemon_dim
    hidden: int = AgentConfig.hidden
    aux: str = "all"
    species_mode: str = "legacy"  # "legacy", "none" (weight only), or "movepool" (CTS legal movepool/ability/mega bag)
    value_loss: str = "mse"  # "mse", "huber", "bce", or "hl_gauss"
    value_bins: int = 51
    hl_gauss_sigma: float = 0.75
    huber_delta: float = 0.5


@torch.no_grad()
def _precompute_teacher_outputs(
    teacher: torch.nn.Module,
    obs_dev: torch.Tensor | StructuredObs,
    batch_size: int,
    use_amp: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run frozen `teacher` once per chunk over all rollout rows, avoiding `cfg.epochs`x redundant forwards."""
    is_struct = isinstance(obs_dev, StructuredObs)
    total = len(obs_dev)
    step = max(1, int(batch_size))
    logits_parts: list[torch.Tensor] = []
    val_parts: list[torch.Tensor] = []
    pair_parts: list[torch.Tensor] = []
    with frozen_inference_tables(teacher, amp=use_amp):
        for start in range(0, total, step):
            end = min(total, start + step)
            sl = slice(start, end)
            sub = obs_dev.index(sl) if is_struct else obs_dev[sl]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                lg, vl, pr = teacher(sub, aux=False)
            logits_parts.append(lg.float())
            val_parts.append(vl.float())
            pair_parts.append(pr.float())
    return (
        torch.cat(logits_parts, dim=0),
        torch.cat(val_parts, dim=0),
        torch.cat(pair_parts, dim=0),
    )


def distill_update(
    student: torch.nn.Module,
    teacher: torch.nn.Module,
    opt: torch.optim.Optimizer,
    roll: Rollout,
    cfg: DistillConfig,
    *,
    jepa_pred: JEPAPredictor | None = None,
    jepa_opt: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    """Run `cfg.epochs` of exact masked policy KL + value loss + ground-truth aux + optional JEPA loss on `roll`."""
    dev = cfg.device
    use_amp = resolve_amp(dev, cfg.amp)
    comps_np, n_np = pad_choices(roll.comps)
    student_struct = bool(getattr(student, "needs_structured", False))
    teacher_struct = bool(getattr(teacher, "needs_structured", False))
    if not student_struct or not teacher_struct:
        obs_arr = roll.obs.to_array() if hasattr(roll.obs, "to_array") else np.stack(roll.obs)
        obs_flat_dev: torch.Tensor | None = torch.from_numpy(obs_arr).to(dev)
    else:
        obs_flat_dev = None
    if roll.struct and (student_struct or teacher_struct):
        s_batch = roll.struct.to_batch() if hasattr(roll.struct, "to_batch") else StructuredObs.stack(roll.struct)
        obs_struct_dev: StructuredObs | None = s_batch.to(dev)
    else:
        obs_struct_dev = None
    if (student_struct or teacher_struct) and obs_struct_dev is None:
        raise RuntimeError(
            "distill_update requires structured observations in `roll.struct` whenever either "
            "teacher or student is a structured-obs model (pass capture_structured=True to Arena)"
        )
    use_jepa = bool(
        cfg.jepa_coef > 0.0
        and jepa_pred is not None
        and jepa_opt is not None
        and student_struct
        and teacher_struct
        and obs_struct_dev is not None
    )
    priv_obs_dev: StructuredObs | None = None
    if use_jepa and len(roll.priv_struct) == len(roll):
        p_batch = (
            roll.priv_struct.to_batch()
            if hasattr(roll.priv_struct, "to_batch")
            else StructuredObs.stack(roll.priv_struct)
        )
        priv_obs_dev = p_batch.to(dev)
    comps = torch.from_numpy(comps_np).to(dev)
    n_legal = torch.from_numpy(n_np).to(dev)
    targets = roll.targets.to(dev) if roll.targets is not None else None

    student.train()
    teacher.eval()
    if use_jepa and jepa_pred is not None:
        jepa_pred.train()
    v_mode = str(getattr(student.config, "value_mode", "scalar"))
    v_loss_type = str(cfg.value_loss).lower().strip()
    stats: dict[str, list[float]] = {
        "kl": [], "val_mse": [], "val_loss": [], "top1_agree": [], "aux_loss": [],
    }
    n = len(roll)
    chunks = max(1, round(n / cfg.minibatch))
    inv_t = 1.0 / max(cfg.temp, 1e-3)

    t_obs_all = obs_struct_dev if teacher_struct else obs_flat_dev
    assert t_obs_all is not None
    t_logits_all, t_val_all, t_pair_all = _precompute_teacher_outputs(
        teacher, t_obs_all, cfg.minibatch, use_amp,
    )
    jepa_tgt_foe = jepa_tgt_pool = None
    if use_jepa:
        jepa_obs_all = priv_obs_dev if priv_obs_dev is not None else obs_struct_dev
        assert jepa_obs_all is not None
        jepa_tgt_foe, jepa_tgt_pool = precompute_jepa_targets(
            teacher, jepa_obs_all, cfg.minibatch, use_amp,
        )

    for _ in range(cfg.epochs):
        for mb in torch.randperm(n, device=dev).tensor_split(chunks):
            width = int(n_legal[mb].max())
            comps_mb = comps[mb, :width]
            n_mb = n_legal[mb]
            valid = torch.arange(width, device=dev)[None, :] < n_mb[:, None]

            s_obs = obs_struct_dev.index(mb) if student_struct else obs_flat_dev[mb]

            with torch.no_grad():
                t_scores = choice_logits(t_logits_all[mb], comps_mb, n_mb, t_pair_all[mb], teacher.pair_emb)
                t_logp = F.log_softmax(t_scores * inv_t, dim=1)
                t_probs = torch.where(valid, t_logp.exp(), torch.zeros_like(t_logp))
                t_val = t_val_all[mb]

            h_foe_s = h_pool_s = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                if targets is not None and student.aux:
                    if use_jepa:
                        s_logits, s_val, s_pair, s_aux, s_vraw, h_foe_s, h_pool_s = student(
                            s_obs, aux=True, return_v_logits=True, return_latents=True,
                        )
                    else:
                        s_logits, s_val, s_pair, s_aux, s_vraw = student(s_obs, aux=True, return_v_logits=True)
                else:
                    if use_jepa:
                        s_logits, s_val, s_pair, s_vraw, h_foe_s, h_pool_s = student(
                            s_obs, aux=False, return_v_logits=True, return_latents=True,
                        )
                    else:
                        s_logits, s_val, s_pair, s_vraw = student(s_obs, aux=False, return_v_logits=True)
                    s_aux = None
            s_scores = choice_logits(s_logits.float(), comps_mb, n_mb, s_pair.float(), student.pair_emb)
            s_logp = F.log_softmax(s_scores * inv_t, dim=1)

            # Exact masked KL(π_teacher || π_student) — safe against 0 * (-inf) padding cells!
            kl_terms = torch.where(valid, t_probs * (t_logp - s_logp), torch.zeros_like(t_logp))
            kl_loss = kl_terms.sum(dim=1).mean() * (cfg.temp ** 2)
            val_loss = compute_value_loss(
                s_vraw.float(), t_val,
                loss_type=v_loss_type, value_mode=v_mode,
                huber_delta=cfg.huber_delta, sigma_ratio=cfg.hl_gauss_sigma,
            ).mean()
            loss = kl_loss + cfg.vf_coef * val_loss

            aux_l_val = 0.0
            if s_aux is not None and targets is not None:
                s_aux_f = {k: v.float() for k, v in s_aux.items()}
                mb_tg = {k: v[mb] for k, v in targets.items()}
                aux_res = auxiliary.losses(s_aux_f, mb_tg)
                if aux_res:
                    a_tot = auxiliary.total(aux_res)
                    loss = loss + cfg.aux_coef * a_tot
                    aux_l_val = float(a_tot.item())
                    if "opp_acc" in aux_res:
                        stats.setdefault("opp_acc", []).append(float(aux_res["opp_acc"].item()))
                    if "volatility_mae" in aux_res:
                        stats.setdefault("vol_mae", []).append(float(aux_res["volatility_mae"].item()))

            if (
                use_jepa
                and jepa_pred is not None
                and h_foe_s is not None
                and h_pool_s is not None
                and jepa_tgt_foe is not None
                and jepa_tgt_pool is not None
                and isinstance(s_obs, StructuredObs)
            ):
                foe_valid = s_obs.mon_feats[:, 6:12, 1] > 0.5
                jepa_l, jepa_metrics = jepa_alignment_loss(
                    jepa_pred,
                    h_foe_s.float(),
                    h_pool_s.float(),
                    jepa_tgt_foe[mb],
                    jepa_tgt_pool[mb],
                    foe_valid,
                    pool_weight=cfg.jepa_pool_weight,
                )
                loss = loss + cfg.jepa_coef * jepa_l
                for k, v in jepa_metrics.items():
                    stats.setdefault(k, []).append(float(v.item()))

            opt.zero_grad(set_to_none=True)
            if use_jepa and jepa_opt is not None:
                jepa_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.max_grad_norm)
            opt.step()
            if use_jepa and jepa_pred is not None and jepa_opt is not None:
                torch.nn.utils.clip_grad_norm_(jepa_pred.parameters(), cfg.max_grad_norm)
                jepa_opt.step()

            with torch.no_grad():
                agree = (s_scores.argmax(dim=1) == t_scores.argmax(dim=1)).float().mean().item()
                val_mse = float(F.mse_loss(s_val.float(), t_val).item())
            stats["kl"].append(float(kl_loss.item()))
            stats["val_mse"].append(val_mse)
            stats["val_loss"].append(float(val_loss.item()))
            stats["top1_agree"].append(float(agree))
            stats["aux_loss"].append(aux_l_val)

    student.eval()
    return {k: float(np.mean(v)) for k, v in stats.items() if v}


def _build_rollout_arena(
    cfg: DistillConfig,
    actor: PolicyPlayer,
    teacher_player: PolicyPlayer,
    dagger_mode: bool,
    league: League | None,
    rng: random.Random,
    prev_field=None,
    *,
    capture_structured: bool = False,
    capture_omniscient: bool = False,
) -> Arena:
    pool, species = build_team_pool(
        cfg.teams, rng, mutate_frac=cfg.mutate_frac, pool_size=cfg.pool_size, meta_frac=cfg.meta_frac,
        swap_prob=cfg.mutate_swap_prob,
    )
    overrides = build_species_overrides_list(
        cfg.envs, species, cfg.mutate_frac, rng,
        stat_sigma=cfg.r05_stat_sigma, type_prob=cfg.r05_type_prob,
    )
    if league is not None:
        league.reset_in_play()

    def pair_fn(_battle: int):
        if league is not None and league.members and rng.random() < cfg.league_frac:
            opp = league.sample(rng)
        elif dagger_mode and rng.random() < 0.65:
            opp = teacher_player
        else:
            opp = actor
        return (actor, opp) if rng.random() < 0.5 else (opp, actor)

    arena = Arena(
        cfg.envs,
        pair_fn,
        rng,
        cfg.max_decisions,
        team_pool=pool,
        species_overrides=overrides,
        learner=actor,
        threads=cfg.threads,
        fast_rng=cfg.fast_rng,
        cts=cfg.cts,
        capture_structured=capture_structured,
        capture_omniscient=capture_omniscient,
    )
    if prev_field is not None:
        arena.field = prev_field
    return arena


def parse_args() -> DistillConfig:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    for f in dataclasses.fields(DistillConfig):
        flag = "--" + f.name.replace("_", "-")
        if isinstance(f.default, bool):
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        else:
            ap.add_argument(flag, type=type(f.default), default=f.default)
    cfg = DistillConfig(**vars(ap.parse_args()))
    if not cfg.teacher or not Path(cfg.teacher).is_file():
        ap.error(f"--teacher checkpoint not found: {cfg.teacher!r}")
    if cfg.teacher_league and not Path(cfg.teacher_league).is_dir():
        ap.error(f"--teacher-league directory not found: {cfg.teacher_league!r}")
    if cfg.postlude_layers < 0:
        ap.error("--postlude-layers must be >= 0")
    if cfg.inj_mode not in ("legacy", "norm_gate"):
        ap.error("--inj-mode must be 'legacy' or 'norm_gate'")
    if cfg.inj_gate_rank < 1:
        ap.error("--inj-gate-rank must be >= 1")
    if cfg.loop_rank < 0:
        ap.error("--loop-rank must be >= 0")
    if cfg.cts and cfg.arch != "transformer":
        ap.error("--cts requires --arch transformer")
    if cfg.event_age_emb and cfg.arch != "transformer":
        ap.error("--event-age-emb requires --arch transformer")
    if cfg.species_mode not in VALID_SPECIES_MODES:
        ap.error(f"--species-mode must be one of {', '.join(VALID_SPECIES_MODES)}")
    if cfg.species_mode != "legacy" and cfg.arch != "transformer":
        ap.error("--species-mode requires --arch transformer")
    if cfg.value_loss not in VALID_VALUE_LOSSES:
        ap.error(f"--value-loss must be one of {', '.join(VALID_VALUE_LOSSES)}")
    if cfg.jepa_coef < 0.0:
        ap.error("--jepa-coef must be >= 0")
    if cfg.jepa_pool_weight < 0.0:
        ap.error("--jepa-pool-weight must be >= 0")
    if cfg.jepa_coef > 0.0 and cfg.arch != "transformer":
        ap.error("--jepa-coef > 0 requires --arch transformer")
    if cfg.eval_every < 0:
        ap.error("--eval-every must be >= 0")
    cfg.run = cfg.run or time.strftime("distill-%Y%m%d-%H%M%S")
    return cfg


def build_student_config(cfg: DistillConfig) -> AgentConfig:
    """Construct the student's `AgentConfig` from a `DistillConfig`."""
    return AgentConfig(
        emb_dim=cfg.emb_dim,
        pokemon_dim=cfg.pokemon_dim,
        hidden=cfg.hidden,
        pair_dim=cfg.pair_dim,
        aux=auxiliary.parse_heads(cfg.aux),
        arch=cfg.arch,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        prelude_layers=cfg.prelude_layers,
        core_layers=cfg.core_layers,
        postlude_layers=cfg.postlude_layers,
        loops=cfg.loops,
        inj_mode=cfg.inj_mode,
        inj_gate_rank=cfg.inj_gate_rank,
        loop_rank=cfg.loop_rank,
        event_age_emb=cfg.event_age_emb,
        cts=cfg.cts,
        species_mode=cfg.species_mode,
        value_mode=value_mode_for_loss(cfg.value_loss),
        value_bins=cfg.value_bins,
        hl_gauss_sigma=cfg.hl_gauss_sigma,
    )


def init_student_from_teacher(
    student: torch.nn.Module,
    teacher: torch.nn.Module,
    *,
    src_vocab: dict | None = None,
) -> dict[str, int | bool]:
    """Warm-start `student` with all shape-matching tensors from `teacher`.

    When `event_age_emb` flips between teacher and student, reverses `event_recency_emb.weight`
    along dim 0 so full-ring states (`n_valid == HISTORY_LEN`) start bit-identical to the teacher.
    """
    remapped, _ = remap_state_dict_vocab(teacher.state_dict(), student, src_vocab=src_vocab)
    dst_sd = student.state_dict()
    matched = {
        k: v.detach().clone()
        for k, v in remapped.items()
        if k in dst_sd and v.shape == dst_sd[k].shape
    }
    t_age = bool(getattr(getattr(teacher, "config", None), "event_age_emb", False))
    s_age = bool(getattr(getattr(student, "config", None), "event_age_emb", False))
    flipped = False
    if t_age != s_age and "event_recency_emb.weight" in matched:
        matched["event_recency_emb.weight"] = matched["event_recency_emb.weight"].flip(0).contiguous()
        flipped = True
    student.load_state_dict(matched, strict=False)
    return {"copied": len(matched), "total": len(dst_sd), "flipped_event_recency": flipped}


def main() -> None:
    cfg = parse_args()
    check_engine()
    if cfg.arch == "transformer":
        check_structured_engine()
    run_dir = PROJECT_DIR / "runs" / cfg.run
    if run_dir.exists():
        raise SystemExit(f"{run_dir} exists; pick another --run")
    run_dir.mkdir(parents=True)

    def log(line: str) -> None:
        print(line, flush=True)
        with open(run_dir / "distill.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    if torch.device(cfg.device).type == "cuda":
        torch.set_float32_matmul_precision("high")
    use_amp = resolve_amp(cfg.device, cfg.amp)
    commit = engine_commit()

    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)

    teacher, t_info = load_agent(cfg.teacher, cfg.device)
    teacher.eval().requires_grad_(False)
    student = make_agent(build_student_config(cfg)).to(cfg.device).eval()
    init_info: dict[str, int | bool] | None = None
    if cfg.init_from_teacher:
        init_info = init_student_from_teacher(student, teacher, src_vocab=t_info.get("dex_vocab"))
    opt = torch.optim.AdamW(
        student.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, eps=1e-5,
        fused=(torch.device(cfg.device).type == "cuda"),
    )
    jepa_pred: JEPAPredictor | None = None
    jepa_opt: torch.optim.Optimizer | None = None
    if cfg.jepa_coef > 0.0:
        if not bool(getattr(teacher, "needs_structured", False)):
            raise SystemExit("--jepa-coef > 0 requires a LoopedEntityTransformer --teacher")
        jepa_pred = JEPAPredictor(cfg.d_model, int(teacher.config.d_model)).to(cfg.device)
        jepa_opt = torch.optim.AdamW(
            jepa_pred.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, eps=1e-5,
            fused=(torch.device(cfg.device).type == "cuda"),
        )

    (run_dir / "config.json").write_text(json.dumps({
        "config": dataclasses.asdict(cfg),
        "teacher_info": {k: t_info.get(k) for k in ("run", "update", "engine_commit")},
        "engine_commit": commit,
        "torch": torch.__version__,
        "amp_active": use_amp,
        "host": platform.node(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2))

    eff_depth = cfg.prelude_layers + cfg.core_layers * cfg.loops + cfg.postlude_layers
    log(f"Distill {cfg.run} on engine {commit}, device {cfg.device} ({'bf16' if use_amp else 'fp32'})"
        f"{' [CTS]' if cfg.cts else ''}")
    log(f"Teacher: {cfg.teacher} ({sum(p.numel() for p in teacher.parameters()):,} params)")
    log(f"Student: {cfg.arch} d={cfg.d_model} h={cfg.n_heads} pre={cfg.prelude_layers} "
        f"core={cfg.core_layers}x{cfg.loops} post={cfg.postlude_layers} inj={cfg.inj_mode}(r={cfg.inj_gate_rank}) "
        f"loop_rank={cfg.loop_rank} -> {eff_depth} layers, pair_dim={cfg.pair_dim} "
        f"({sum(p.numel() for p in student.parameters()):,} params)")
    if init_info is not None:
        log(f"Init from teacher: copied {init_info['copied']}/{init_info['total']} tensors "
            f"(flipped_event_recency={init_info['flipped_event_recency']})")
    if jepa_pred is not None:
        log(f"Cross-View JEPA enabled: coef={cfg.jepa_coef}, pool_weight={cfg.jepa_pool_weight} "
            f"(d={cfg.d_model}->{int(teacher.config.d_model)}, "
            f"{sum(p.numel() for p in jepa_pred.parameters()):,} pred params)")

    teacher_player = PolicyPlayer(teacher, cfg.device, amp=use_amp)
    student_player = PolicyPlayer(student, cfg.device, amp=use_amp)

    league = None
    if cfg.teacher_league:
        league = League(cfg.device, size=12, amp=use_amp, exploiter_size=12)
        n_m = n_e = 0
        for label, ckpt_path, kind in discover_run_checkpoints(
            Path(cfg.teacher_league), max_milestones=6, max_exploiters=12,
        ):
            if label.endswith(":latest"):
                continue
            sa, _ = load_agent(ckpt_path, "cpu")
            if bool(getattr(sa, "needs_structured", False)) != bool(getattr(student, "needs_structured", False)):
                continue
            role = "exploiter" if kind == "exploiter" else "main"
            league.add(sa, f"t_{label}", role=role, restack=False)
            n_e += (role == "exploiter")
            n_m += (role != "exploiter")
        league.refresh_working_set(rng)
        log(f"Loaded teacher league from {cfg.teacher_league}: {n_m} milestones, {n_e} exploiters")

    eval_pool, _ = build_team_pool(
        cfg.eval_teams, random.Random(cfg.seed + 99991),
        mutate_frac=0.0, pool_size=cfg.pool_size, meta_frac=cfg.meta_frac,
    )
    collect_cfg = PPOConfig(
        device=cfg.device, amp=cfg.amp, envs=cfg.envs, rounds=cfg.rounds,
        threads=cfg.threads, fast_rng=cfg.fast_rng, max_decisions=cfg.max_decisions,
    )

    need_struct = bool(getattr(teacher, "needs_structured", False) or getattr(student, "needs_structured", False))
    need_omni = bool(cfg.jepa_coef > 0.0 and (cfg.cts or bool(getattr(teacher, "world_stats", False))))
    dagger_active = False
    arena = _build_rollout_arena(
        cfg, teacher_player, teacher_player, False, league, rng,
        capture_structured=need_struct, capture_omniscient=need_omni,
    )
    total_dec = 0
    best_vs_teacher = -1.0
    t_start = time.perf_counter()

    for ch in range(1, cfg.chunks + 1):
        # Cosine LR decay from `lr` to `lr_end`
        frac = (ch - 1) / max(cfg.chunks - 1, 1)
        lr = cfg.lr_end + 0.5 * (cfg.lr - cfg.lr_end) * (1.0 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            g["lr"] = lr
        if jepa_opt is not None:
            for g in jepa_opt.param_groups:
                g["lr"] = lr

        want_dagger = ch > cfg.dagger_start
        need_rebuild = (want_dagger != dagger_active) or (cfg.refresh_every > 0 and ch > 1 and (ch - 1) % cfg.refresh_every == 0)
        if need_rebuild:
            dagger_active = want_dagger
            actor = student_player if dagger_active else teacher_player
            prev_field = arena.field
            del arena
            arena = _build_rollout_arena(
                cfg, actor, teacher_player, dagger_active, league, rng,
                prev_field=prev_field, capture_structured=need_struct, capture_omniscient=need_omni,
            )
            if want_dagger and ch == cfg.dagger_start + 1:
                log(f"--- Switching to DAgger student rollouts at chunk {ch} ---")

        actor = student_player if dagger_active else teacher_player
        t0 = time.perf_counter()
        roll, _ = collect(arena, actor, collect_cfg, update_league_stats=False)
        if roll.targets is None and student.aux and len(roll):
            roll.targets = auxiliary.targets(roll, arena.field)
        t1 = time.perf_counter()
        u_stats = distill_update(student, teacher, opt, roll, cfg, jepa_pred=jepa_pred, jepa_opt=jepa_opt)
        t2 = time.perf_counter()
        total_dec += len(roll)

        mode_tag = "DAgger" if dagger_active else "Teach "
        opp_str = f"  opp {u_stats['opp_acc']:.0%}" if "opp_acc" in u_stats else ""
        jepa_str = (
            f"  jepa[l={u_stats['jepa_loss']:.3f} foe={u_stats.get('jepa_foe_cos', 0.0):.2f} "
            f"pool={u_stats.get('jepa_pool_cos', 0.0):.2f}]"
            if "jepa_loss" in u_stats
            else ""
        )
        vol_str = f"  vol {u_stats['vol_mae']:.3f}" if "vol_mae" in u_stats else ""
        val_str = (
            f"vmse {u_stats['val_mse']:.4f}"
            if cfg.value_loss == "mse"
            else f"vloss({cfg.value_loss}) {u_stats['val_loss']:.4f}  vmse {u_stats['val_mse']:.4f}"
        )
        msg = (
            f"chunk {ch:3d}/{cfg.chunks} [{mode_tag}]  {len(roll):6,d} dec ({total_dec/1e6:4.2f}M)  "
            f"lr {lr:.1e}  kl {u_stats['kl']:.4f}  {val_str}  "
            f"top1 {u_stats['top1_agree']:.1%}{opp_str}{jepa_str}{vol_str}  "
            f"({t1-t0:.1f}s col + {t2-t1:.1f}s trn)"
        )

        row = {
            "chunk": ch, "mode": mode_tag.strip(), "decisions": len(roll), "total_decisions": total_dec,
            "lr": lr, "collect_s": t1 - t0, "train_s": t2 - t1, "elapsed_s": t2 - t_start, **u_stats,
        }
        if (cfg.eval_every > 0 and ch % cfg.eval_every == 0) or ch == cfg.chunks:
            e_rng = random.Random(cfg.seed + 1000 + ch)
            vs_t = play_match(student_player, teacher_player, cfg.eval_battles, e_rng,
                              envs=min(128, cfg.eval_battles), team_pool=eval_pool, threads=cfg.threads,
                              cts=cfg.cts)
            vs_h = play_match(student_player, "simple_heuristics", cfg.eval_battles, random.Random(cfg.seed + 2000 + ch),
                              envs=min(128, cfg.eval_battles), team_pool=eval_pool, threads=cfg.threads,
                              cts=cfg.cts)
            wr_t, wr_h = vs_t["win_rate"], vs_h["win_rate"]
            msg += f"  | vs_teacher {wr_t:.1%}  vs_heur {wr_h:.1%}"
            row["vs_teacher"] = wr_t
            row["vs_heur"] = wr_h
            # Save weights-only checkpoints (no optimizer state) so `ppk-train --resume` starts PPO fresh!
            if wr_t >= best_vs_teacher:
                best_vs_teacher = wr_t
                save_agent(run_dir / "best.pt", student, engine_commit=commit, run=cfg.run, update=0)
                msg += "  [best]"
            save_agent(run_dir / "latest.pt", student, engine_commit=commit, run=cfg.run, update=0)

        log(msg)
        with open(run_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    log(f"Done: {total_dec:,} decisions in {time.perf_counter() - t_start:.1f} s; "
        f"best vs_teacher={best_vs_teacher:.1%}; checkpoint in {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
