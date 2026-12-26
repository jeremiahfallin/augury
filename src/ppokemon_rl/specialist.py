"""Train an archetype-pinned VGC specialist (e.g. Mega Gengar Perish Trap or Hard Trick Room).

    uv run ppk-specialist --archetype perishtrap --base runs/xformer-md-cts-004/latest.pt \\
        --victim-dir runs/xformer-md-cts-004 --run spec-perishtrap-001

    uv run ppk-specialist --archetype trickroom --base runs/xformer-md-cts-004/latest.pt \\
        --victim-dir runs/xformer-md-cts-004 --run spec-trickroom-001

The specialist is warm-started from `--base`, always pilots pure `vgc:<archetype>` teams, and
trains asymmetrically against `--base` (plus optional PFSP milestones/exploiters from
`--victim-dir`) piloting general `--opp-teams` (default `vgc_mix`).

For `--archetype perishtrap`, an optional decaying exploration scaffold (`PerishShapingTracker`)
provides small intermediate bonuses for applying Perish Song under Shadow Tag and scoring
Perish Countdown KOs during the early updates, linearly annealing to 0.0 so the specialist
finishes on 100% pure win/loss PPO. Checkpoints are tagged with `archetype=<name>, specialist=True`
for direct plug-in via `ppk-train --specialists ...`.
"""

import argparse
import copy
import dataclasses
import json
import platform
import random
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .agent import load_agent, save_agent
from .arena import Arena, PolicyPlayer
from .engine import PROJECT_DIR, active_dex_vocab, engine_commit
from .evaluate import play_match
from .features import check_engine
from .league import League
from .ppo import (Config as PPOConfig, assert_model_finite, collect, make_adam, maybe_compile,
                  ppo_update, resolve_amp, update_ema)
from .structured import (MON_ACTIVE_A_COL, MON_ACTIVE_B_COL, MON_FAINTED_COL,
                         MON_PERISH_DURATION_COL, StructuredObs, check_structured_engine)
from .teams import (VGC_ARCHETYPES, build_archetype_team_pool, build_species_overrides_list,
                    build_team_pool)
from .tournament import discover_run_checkpoints
from .value_loss import VALID_VALUE_LOSSES, default_value_loss_for_mode


@lru_cache(maxsize=1)
def shadow_tag_ability_id() -> int | None:
    """1-indexed canonical ability ID for `'shadowtag'` in the active engine dex (or `None`)."""
    vocab = active_dex_vocab()
    if not vocab:
        return None
    abilities = vocab.get("abilities") or []
    try:
        return abilities.index("shadowtag")
    except ValueError:
        return None


class PerishShapingTracker:
    """Decaying exploration scaffold for Perish Trap specialists (strictly specialist-only).

    Reads `StructuredObs` frames to reward:
    1. Applying `Perish Song` to an opponent mon while our side has an active `Shadow Tag` mon
       (at most once per foe slot per battle so it cannot be farmed).
    2. Scoring a Perish Countdown KO (opponent mon transitions from `perish == 1` to fainted,
       at most once per foe slot per battle).

    Setting `scale = 0.0` disables reward modification while continuing to count `songs` and
    `kos` for training telemetry.
    """

    def __init__(
        self,
        *,
        song_bonus: float = 0.03,
        ko_bonus: float = 0.12,
        scale: float = 1.0,
        shadow_tag_id: int | None = None,
    ):
        self.song_bonus = float(song_bonus)
        self.ko_bonus = float(ko_bonus)
        self.scale = float(scale)
        self.shadow_tag_id = shadow_tag_ability_id() if shadow_tag_id is None else shadow_tag_id
        # (battle, side) -> (prev_foe_perish[6], prev_foe_fainted[6], scored_song, scored_ko)
        self._state: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, set[int], set[int]]] = {}
        self.songs = 0
        self.kos = 0
        self.total_bonus = 0.0

    def reset_stats(self) -> None:
        self.songs = 0
        self.kos = 0
        self.total_bonus = 0.0

    def reset_all(self) -> None:
        self._state.clear()
        self.reset_stats()

    def on_step(self, battle: int, side: int, obs: StructuredObs) -> float:
        cur_perish = np.asarray(obs.mon_feats[6:12, MON_PERISH_DURATION_COL], dtype=np.float32)
        cur_fainted = np.asarray(obs.mon_feats[6:12, MON_FAINTED_COL], dtype=np.float32) > 0.5
        own_active = (
            (np.asarray(obs.mon_feats[:6, MON_ACTIVE_A_COL], dtype=np.float32) > 0.5)
            | (np.asarray(obs.mon_feats[:6, MON_ACTIVE_B_COL], dtype=np.float32) > 0.5)
        )
        if self.shadow_tag_id is not None:
            own_ab = np.asarray(obs.mon_ids[:6, 2], dtype=np.int64)
            has_shadow_tag = bool((own_ab[own_active] == self.shadow_tag_id).any())
        else:
            has_shadow_tag = True

        key = (battle, side)
        prev = self._state.get(key)
        if prev is None:
            self._state[key] = (cur_perish.copy(), cur_fainted.copy(), set(), set())
            return 0.0

        prev_perish, prev_fainted, scored_song, scored_ko = prev
        delta = 0.0
        for j in range(6):
            if cur_perish[j] > 0.5 and prev_perish[j] <= 0.5 and has_shadow_tag and j not in scored_song:
                scored_song.add(j)
                self.songs += 1
                if self.scale > 0.0:
                    delta += self.song_bonus * self.scale
            if cur_fainted[j] and (not prev_fainted[j]) and (0.5 <= prev_perish[j] <= 1.5) and j not in scored_ko:
                scored_ko.add(j)
                self.kos += 1
                if self.scale > 0.0:
                    delta += self.ko_bonus * self.scale
        prev_perish[:] = cur_perish
        prev_fainted[:] = cur_fainted
        self.total_bonus += delta
        return delta

    def on_finish(self, battle: int, side: int) -> None:
        self._state.pop((battle, side), None)


@dataclass
class SpecialistConfig:
    run: str = ""
    out_dir: str = ""  # optional explicit output directory (overrides runs/<run>)
    archetype: str = "perishtrap"
    base: str = ""  # required warm-start checkpoint & primary victim
    victim_dir: str = ""  # optional prior run dir whose milestones/exploiters join the victim pool
    victim_base_share: float = 0.50  # fraction of battles played directly vs frozen `--base`
    opp_teams: str = "vgc_mix"  # general team pool played by the victim side
    meta_frac: float = 0.5
    pool_size: int = 2048  # victim team pool size
    archetype_pool_size: int = 1024  # specialist pure `vgc:<archetype>` team pool size
    mutate_frac: float = 0.25
    mutate_swap_prob: float = 0.08
    r05_stat_sigma: float = 0.05
    r05_type_prob: float = 0.05
    refresh_every: int = 100
    updates: int = 400
    envs: int = 256
    rounds: int = 64
    threads: int = 0
    fast_rng: bool = True
    max_decisions: int = 400
    gamma: float = 0.995
    gae_lambda: float = 0.95
    lr: float = 5e-5
    lr_end: float = 5e-6
    epochs: int = 4
    minibatch: int = 2048
    clip: float = 0.2
    ent_coef: float = 0.008
    vf_coef: float = 0.5
    aux_coef: float = 0.1
    max_grad_norm: float = 0.5
    target_kl: float = 0.05
    magnet_coef: float = 0.01
    magnet_coef_end: float = 0.002
    magnet_tau: float = 0.98
    shaping_coef: float = 1.0  # Perish Trap shaping multiplier (active only for perishtrap; 0 disables)
    shaping_updates: int = 150  # linear decay horizon for Perish Trap exploration shaping
    eval_every: int = 25
    eval_battles: int = 200
    save_every: int = 50
    seed: int = 1
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    amp: bool = True
    compile: bool = True  # torch.compile inner forward (dynamic=True) on CUDA when Triton is available
    value_loss: str = "auto"  # "auto" (match --base value_mode), "mse", "huber", "bce", or "hl_gauss"
    huber_delta: float = 0.5
    cts: bool | None = None  # default: inherit from `--base` checkpoint


def _build_specialist_arena(
    cfg: SpecialistConfig,
    learner: PolicyPlayer,
    victim_league: League,
    base_snap,
    rng: random.Random,
    cts: bool,
    panic_log: Path,
    prev_field=None,
) -> Arena:
    victim_league.reset_in_play()
    team_pool, slices, team_archs, species = build_archetype_team_pool(
        cfg.opp_teams, [cfg.archetype], rng,
        pool_size=cfg.pool_size, archetype_pool_size=cfg.archetype_pool_size,
        mutate_frac=cfg.mutate_frac, meta_frac=cfg.meta_frac, swap_prob=cfg.mutate_swap_prob,
    )
    overrides = build_species_overrides_list(
        cfg.envs, species, cfg.mutate_frac, rng,
        stat_sigma=cfg.r05_stat_sigma, type_prob=cfg.r05_type_prob,
    )

    def pairing(k: int):
        if len(victim_league.members) == 1 or rng.random() < cfg.victim_base_share:
            snap = base_snap
            snap.in_play += 1
        else:
            snap = victim_league.sample(rng)
        return (learner, snap) if k % 2 == 0 else (snap, learner)

    arena = Arena(
        cfg.envs, pairing, rng, cfg.max_decisions,
        panic_log=panic_log,
        team_pool=team_pool,
        species_overrides=overrides,
        learner=learner,
        threads=cfg.threads,
        fast_rng=cfg.fast_rng,
        cts=cts,
        team_slices=slices,
        team_archetypes=team_archs,
    )
    if prev_field is not None:
        arena.field = prev_field
    return arena


def train_specialist(cfg: SpecialistConfig) -> Path:
    """Train an archetype specialist and return the run directory containing `best.pt` and `latest.pt`."""
    if cfg.archetype not in VGC_ARCHETYPES:
        raise ValueError(f"Unknown archetype {cfg.archetype!r}; expected one of {', '.join(VGC_ARCHETYPES)}")
    if not cfg.base or not Path(cfg.base).is_file():
        raise ValueError(f"--base checkpoint not found: {cfg.base!r}")

    check_engine()
    run_name = cfg.run or time.strftime(f"spec-{cfg.archetype}-%Y%m%d-%H%M%S")
    run_dir = Path(cfg.out_dir) if cfg.out_dir else (PROJECT_DIR / "runs" / run_name)
    if run_dir.exists():
        raise SystemExit(f"{run_dir} exists; pick another --run")
    run_dir.mkdir(parents=True)

    def log(line: str) -> None:
        print(line, flush=True)
        with open(run_dir / "train.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    if torch.device(cfg.device).type == "cuda":
        torch.set_float32_matmul_precision("high")
    use_amp = resolve_amp(cfg.device, cfg.amp)

    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)

    base_agent, base_meta = load_agent(cfg.base, cfg.device)
    needs_struct = bool(getattr(base_agent, "needs_structured", False))
    if needs_struct:
        check_structured_engine()
    use_cts = bool(getattr(base_agent, "cts", False)) if cfg.cts is None else bool(cfg.cts)
    base_vmode = str(getattr(base_agent.config, "value_mode", "scalar"))
    eff_vloss = (
        default_value_loss_for_mode(base_vmode)
        if cfg.value_loss == "auto"
        else str(cfg.value_loss).lower().strip()
    )
    if eff_vloss not in VALID_VALUE_LOSSES:
        raise ValueError(f"Unknown value_loss {cfg.value_loss!r}; expected 'auto' or one of {VALID_VALUE_LOSSES}")

    agent = copy.deepcopy(base_agent).to(cfg.device).train()
    for p in agent.parameters():
        p.requires_grad_(True)
    opt = make_adam(agent.parameters(), lr=cfg.lr, device=cfg.device, eps=1e-5)
    compiled_agent, compile_active = maybe_compile(agent, enabled=cfg.compile, device=cfg.device)

    commit = engine_commit()
    log(
        f"Specialist {run_name} [archetype={cfg.archetype}] on engine {commit}, device {cfg.device} "
        f"({'bf16' if use_amp else 'fp32'}), cts={use_cts}, base={cfg.base}, opp_teams={cfg.opp_teams}"
    )
    (run_dir / "config.json").write_text(json.dumps({
        "config": dataclasses.asdict(cfg),
        "run": run_name,
        "engine_commit": commit,
        "torch": torch.__version__,
        "amp_active": use_amp,
        "cts_active": use_cts,
        "base_meta": {k: v for k, v in base_meta.items() if isinstance(v, (str, int, float, bool, type(None)))},
        "host": platform.node(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2))

    victim_league = League(cfg.device, size=32, amp=use_amp, exploiter_size=16)
    base_snap = victim_league.add(base_agent, "base", role="main", archetype=None, restack=False)
    if cfg.victim_dir:
        n_v = 0
        for label, ckpt_path, kind in discover_run_checkpoints(Path(cfg.victim_dir), max_milestones=8, max_exploiters=6):
            if label.endswith(":latest"):
                continue
            v_agent, _ = load_agent(ckpt_path, "cpu")
            if bool(getattr(v_agent, "needs_structured", False)) != needs_struct:
                continue
            victim_league.add(
                v_agent, f"v_{label}", role="exploiter" if kind == "exploiter" else "main",
                archetype=None, restack=False,
            )
            n_v += 1
        log(f"Loaded {n_v} extra victim snapshot(s) from {cfg.victim_dir} (base_share={cfg.victim_base_share:.0%})")
    victim_league.refresh_working_set(rng)

    learner = PolicyPlayer(
        agent, cfg.device, amp=use_amp, archetype=cfg.archetype,
        forward_model=compiled_agent if compile_active else None,
    )
    base_eval_player = PolicyPlayer(base_agent, cfg.device, amp=use_amp)

    eval_spec_pool, _ = build_team_pool(
        f"vgc:{cfg.archetype}", random.Random(cfg.seed + 77771),
        mutate_frac=0.0, pool_size=max(64, min(cfg.archetype_pool_size, 1024)),
    )
    eval_opp_pool, _ = build_team_pool(
        cfg.opp_teams, random.Random(cfg.seed + 88881),
        mutate_frac=0.0, pool_size=max(64, min(cfg.pool_size, 1024)), meta_frac=cfg.meta_frac,
    )

    shaping = (
        PerishShapingTracker(scale=cfg.shaping_coef)
        if (cfg.archetype == "perishtrap" and needs_struct and cfg.shaping_coef > 0.0)
        else None
    )
    if shaping is not None:
        log(f"Perish Trap exploration shaping enabled: coef={cfg.shaping_coef} -> 0.0 over {cfg.shaping_updates} updates")

    magnet_agent: torch.nn.Module | None = None
    if cfg.magnet_coef > 0.0:
        magnet_agent = copy.deepcopy(agent).eval()
        for p in magnet_agent.parameters():
            p.requires_grad_(False)

    ppo_cfg = PPOConfig(
        device=cfg.device,
        amp=cfg.amp,
        envs=cfg.envs,
        rounds=cfg.rounds,
        threads=cfg.threads,
        fast_rng=cfg.fast_rng,
        max_decisions=cfg.max_decisions,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
        lr=cfg.lr,
        lr_end=cfg.lr_end,
        epochs=cfg.epochs,
        minibatch=cfg.minibatch,
        clip=cfg.clip,
        ent_coef=cfg.ent_coef,
        vf_coef=cfg.vf_coef,
        aux_coef=cfg.aux_coef,
        max_grad_norm=cfg.max_grad_norm,
        target_kl=cfg.target_kl,
        cts=use_cts,
        value_loss=eff_vloss,
        value_bins=int(getattr(base_agent.config, "value_bins", 51)),
        hl_gauss_sigma=float(getattr(base_agent.config, "hl_gauss_sigma", 0.75)),
        huber_delta=cfg.huber_delta,
    )

    arena = _build_specialist_arena(cfg, learner, victim_league, base_snap, rng, use_cts, run_dir / "panics.jsonl")
    best_wr = -1.0
    saved_best = False
    total_decisions = 0
    t_start = time.perf_counter()

    for update in range(1, cfg.updates + 1):
        frac = (update - 1) / max(cfg.updates - 1, 1)
        lr = cfg.lr + (cfg.lr_end - cfg.lr) * frac
        magnet_t = max(0.0, cfg.magnet_coef + (cfg.magnet_coef_end - cfg.magnet_coef) * frac) if magnet_agent is not None else 0.0
        for group in opt.param_groups:
            group["lr"] = lr

        if shaping is not None:
            shaping.reset_stats()
            if cfg.shaping_updates > 0:
                s_scale = max(0.0, 1.0 - (update - 1) / cfg.shaping_updates)
            else:
                s_scale = 1.0
            shaping.scale = cfg.shaping_coef * s_scale

        t0 = time.perf_counter()
        roll, stats = collect(arena, learner, ppo_cfg, shaping_tracker=shaping)
        t1 = time.perf_counter()
        stats |= ppo_update(
            agent, opt, roll, ppo_cfg,
            magnet_agent=magnet_agent, magnet_coef=magnet_t,
            compiled_agent=compiled_agent if compile_active else None,
        )
        if magnet_agent is not None:
            update_ema(magnet_agent, agent, cfg.magnet_tau)
            stats["magnet_coef"] = magnet_t
        t2 = time.perf_counter()
        total_decisions += len(roll)
        stats |= {
            "update": update,
            "lr": lr,
            "decisions": len(roll),
            "total_decisions": total_decisions,
            "collect_s": t1 - t0,
            "train_s": t2 - t1,
            "elapsed_s": t2 - t_start,
            "victim_base_wr": base_snap.win_rate,
        }
        if shaping is not None:
            stats |= {
                "shaping_scale": shaping.scale,
                "perish_songs": shaping.songs,
                "perish_kos": shaping.kos,
                "shaping_bonus": shaping.total_bonus,
            }

        is_eval = (cfg.eval_every > 0 and update % cfg.eval_every == 0) or update == cfg.updates
        is_save = (cfg.save_every > 0 and update % cfg.save_every == 0) or update == cfg.updates
        meta_extra = {
            "update": update,
            "engine_commit": commit,
            "run": run_name,
            "archetype": cfg.archetype,
            "specialist": True,
            "base": cfg.base,
        }
        if is_eval and cfg.eval_battles > 0:
            t_ev = time.perf_counter()
            agent.eval()
            eval_rng = random.Random(f"{cfg.seed}-spec-eval-{update}")
            eval_player = PolicyPlayer(agent, cfg.device, amp=use_amp)
            res = play_match(
                eval_player, base_eval_player, cfg.eval_battles, eval_rng,
                envs=min(cfg.envs, cfg.eval_battles), max_decisions=cfg.max_decisions,
                team_pool=eval_spec_pool, opp_team_pool=eval_opp_pool,
                threads=cfg.threads, fast_rng=True, paired=True, cts=use_cts,
            )
            stats["vs_base"] = res["win_rate"]
            stats["vs_base_ci95"] = res["ci95"]
            stats["eval_s"] = time.perf_counter() - t_ev
            # Prefer post-shaping best checkpoints once shaping reaches 0; fall back on final update.
            shaping_done = (shaping is None) or (shaping.scale <= 1e-9)
            if (shaping_done and res["win_rate"] >= best_wr) or (update == cfg.updates and not saved_best):
                assert_model_finite(agent, "specialist")
                best_wr = res["win_rate"]
                saved_best = True
                save_agent(run_dir / "best.pt", agent, vs_base=best_wr, **meta_extra)

        if is_save or is_eval:
            assert_model_finite(agent, "specialist")
            if is_save:
                save_agent(run_dir / f"update_{update:04d}.pt", agent, **meta_extra)
            save_agent(run_dir / "latest.pt", agent, optimizer=opt.state_dict(), **meta_extra)

        with open(run_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(stats) + "\n")

        line = (
            f"spec[{cfg.archetype}] u={update:4d}  {len(roll):6,d} dec ({len(roll) / max(t1 - t0, 1e-6):6,.0f}/s)  "
            f"ent {stats['entropy']:.2f}  kl {stats['approx_kl']:.4f}  evar {stats['explained_var']:+.2f}"
        )
        if "train_win_rate" in stats:
            line += f"  train {stats['train_win_rate']:.1%}"
        if shaping is not None:
            line += f"  perish[s={shaping.songs} ko={shaping.kos} sc={shaping.scale:.2f}]"
        if "vs_base" in stats:
            line += f"  | vs_base {stats['vs_base']:.1%}+/-{stats['vs_base_ci95']:.1%}"
        log(line)

        if cfg.refresh_every > 0 and update % cfg.refresh_every == 0 and update < cfg.updates:
            t_ref = time.perf_counter()
            field = arena.field
            del arena
            if shaping is not None:
                shaping.reset_all()
            arena = _build_specialist_arena(
                cfg, learner, victim_league, base_snap, rng, use_cts, run_dir / "panics.jsonl", prev_field=field,
            )
            log(f"Refreshed specialist & opponent pools after update {update} ({time.perf_counter() - t_ref:.2f}s)")

    if not saved_best:
        assert_model_finite(agent, "specialist")
        save_agent(
            run_dir / "best.pt", agent,
            update=cfg.updates, engine_commit=commit, run=run_name,
            archetype=cfg.archetype, specialist=True, base=cfg.base,
        )
    log(f"Done: {total_decisions:,} decisions in {time.perf_counter() - t_start:,.0f}s; best vs_base={best_wr:.1%}; saved in {run_dir}")
    return run_dir


def parse_args() -> SpecialistConfig:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    for f in dataclasses.fields(SpecialistConfig):
        flag = "--" + f.name.replace("_", "-")
        if f.name == "cts":
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
        elif f.type is bool:
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        else:
            ap.add_argument(flag, type=type(f.default), default=f.default)
    cfg = SpecialistConfig(**vars(ap.parse_args()))
    if cfg.archetype not in VGC_ARCHETYPES:
        ap.error(f"--archetype must be one of {', '.join(VGC_ARCHETYPES)}")
    if not cfg.base or not Path(cfg.base).is_file():
        ap.error(f"--base checkpoint is required and must exist (got {cfg.base!r})")
    if cfg.victim_dir and not Path(cfg.victim_dir).is_dir():
        ap.error(f"--victim-dir not found: {cfg.victim_dir}")
    if not (0.0 <= cfg.victim_base_share <= 1.0):
        ap.error("--victim-base-share must be in [0, 1]")
    if cfg.value_loss != "auto" and cfg.value_loss not in VALID_VALUE_LOSSES:
        ap.error(f"--value-loss must be 'auto' or one of {', '.join(VALID_VALUE_LOSSES)}")
    return cfg


def main() -> None:
    cfg = parse_args()
    train_specialist(cfg)


if __name__ == "__main__":
    main()
