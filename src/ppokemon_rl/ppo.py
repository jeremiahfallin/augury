"""PPO self-play on `ppk_py.VecEnv`.

    uv run ppk-train                                     # self-play on random teams
    uv run ppk-train --teams meta --mutate-frac 0.5      # Reg M-C tournament pool + Nessie mutations
    uv run ppk-train --opponent league                   # self-play plus a PFSP checkpoint league
    uv run ppk-train --opponent simple_heuristics        # train directly against the Rust heuristic bot
    uv run ppk-train --help

Each update plays `--envs` battles in parallel on Rust worker threads (`VecEnv.step_bound`
with fused `same_step` autoresets) for `--rounds` decision rounds, then runs PPO on the
learner's decisions. In self-play the learner plays both sides and learns from both; with
`league`, `--league-frac` of battles are against frozen past snapshots (league.py); with a
built-in Rust opponent (`random`, `max_base_power`, `simple_heuristics`), Rust plays the
opponent side with randomized seats.

The reward is +1 for a win and -1 for a loss, at the side's last decision; a tie, a battle
past `--max-decisions`, or an engine panic is 0. The learning rate decays linearly from
`--lr` to `--lr-end`. The policy head adds a state-conditioned pairwise action interaction
(`--pair-dim`, Direction 4), and auxiliary heads predict the opponent's choice, HP changes,
faints, turns left, weather and terrain (auxiliary.py; `--aux`).

Every `--eval-every` updates it benchmarks against the built-in Rust `random`,
`max_base_power`, and `simple_heuristics` bots plus its previous evaluation snapshot.
Output goes to `runs/<run>/`: `config.json`, `train.log`, `metrics.jsonl`, checkpoints
(`latest.pt`, `update_NNNN.pt`), and `panics.jsonl` if any slot panicked.
"""

import argparse
import copy
import dataclasses
import json
import platform
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import auxiliary
from .agent import (Agent, AgentConfig, choice_logits, load_agent, make_agent,
                    masked_entropy, pad_choices, remap_state_dict_vocab, save_agent,
                    sync_cts_aux_widths)
from .arena import SIDES, Arena, PolicyPlayer, normalize_builtin_opponent
from .engine import PROJECT_DIR, engine_commit
from .evaluate import ALL_BASELINES, play_match
from .exploiter import ExploiterManager
from .features import check_engine
from .league import League, Snapshot
from .samples import SampleWriter
from .structured import StructuredObs, check_structured_engine
from .teams import (VGC_ARCHETYPES, build_archetype_team_pool, build_species_overrides_list,
                    build_team_pool)
from .tournament import Participant, TournamentLedger, discover_run_checkpoints, load_participant


@dataclass
class Config:
    run: str = ""  # name of the run directory (default: a timestamp)
    seed: int = 1
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    amp: bool = True  # BF16 mixed precision on CUDA when supported (--no-amp disables)
    opponent: str = "self"  # "self", "league", "random", "max_base_power"/"maxbp", "simple_heuristics"/"heuristic"
    teams: str = "random"  # "random", "meta", "mix", or a JSON team pool path
    meta_frac: float = 0.7  # with --teams mix: fraction of Reg M-C meta teams (rest are random)
    pool_size: int = 2048  # materialized TeamPool size for meta/mix/mutated pools
    mutate_frac: float = 0.0  # fraction of training teams/slots with Nessie-style set & R05 species mutations
    mutate_swap_prob: float = 0.08  # per-mon item/ability/move swap probability in set mutations
    r05_stat_sigma: float = 0.05  # R05 species baseStat multiplicative Gaussian sigma
    r05_type_prob: float = 0.05  # R05 species single-type mutation probability
    refresh_every: int = 200  # regenerate mutated TeamPool & R05 species overrides every N updates (0 disables)
    eval_teams: str = ""  # primary eval team spec (default: "meta" when --teams mix, else --teams)
    league_frac: float = 0.5  # with --opponent league: the share of battles against a snapshot
    league_every: int = 10  # take a snapshot every this many updates
    league_size: int = 50  # main snapshots kept in CPU RAM archive (and GPU if league_gpu_size=0)
    league_gpu_size: int = 0  # active main snapshots stacked in GPU VRAM (0 = all; >0 rotates via PFSP from RAM)
    anchor: str = ""  # optional fixed checkpoint path evaluated head-to-head as vs_anchor
    resume: str = ""  # optional checkpoint path to load weights (and optimizer state if present) from
    seed_league: str = ""  # comma-separated prior run dirs whose milestones & exploiters pre-populate the League
    seed_league_milestones: int = 16  # max main milestones loaded per --seed-league directory
    seed_league_exploiters: int = 32  # max exploiters loaded per --seed-league directory
    aux: str = "all"  # auxiliary heads: "all", "cts", "all,cts", "", or comma-separated list of auxiliary.ALL_HEADS
    aux_coef: float = 0.1  # the auxiliary losses' weight
    cts: bool = False  # Closed Team Sheet (CTS) mode: mask opponent items/abilities/moves until revealed
    updates: int = 300
    envs: int = 256  # concurrent VecEnv battles
    rounds: int = 64  # decision rounds per update
    threads: int = 0  # Rust VecEnv threads (0 = auto)
    fast_rng: bool = True  # use R12 xoshiro256++ PRNG for training rollouts
    max_decisions: int = 400  # a battle that hasn't ended after this many rounds is a draw
    gamma: float = 0.995
    gae_lambda: float = 0.95
    lr: float = 3e-4
    lr_end: float = 3e-5  # the learning rate at the last update (linear decay from --lr)
    epochs: int = 4
    minibatch: int = 2048  # each epoch splits the rollout into round(decisions / this) even minibatches
    clip: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.05  # stop an update's epochs early past this KL
    magnet_coef: float = 0.0  # Ataraxos dynamic damping: initial KL weight toward EMA magnet policy (0 disables)
    magnet_coef_end: float = 0.004  # final magnet KL weight annealed linearly alongside --lr -> --lr-end
    magnet_tau: float = 0.98  # EMA decay for the moving magnet policy parameters per update
    eval_every: int = 10
    eval_battles: int = 1000
    save_every: int = 25
    emb_dim: int = AgentConfig.emb_dim
    pokemon_dim: int = AgentConfig.pokemon_dim
    hidden: int = AgentConfig.hidden
    pair_dim: int = AgentConfig.pair_dim
    arch: str = AgentConfig.arch  # "mlp" or "transformer" (LoopedEntityTransformer on R17 obs)
    d_model: int = AgentConfig.d_model
    n_heads: int = AgentConfig.n_heads
    prelude_layers: int = AgentConfig.prelude_layers
    core_layers: int = AgentConfig.core_layers
    postlude_layers: int = AgentConfig.postlude_layers
    loops: int = AgentConfig.loops
    inj_mode: str = AgentConfig.inj_mode
    inj_gate_rank: int = AgentConfig.inj_gate_rank
    loop_rank: int = AgentConfig.loop_rank
    eval_loops: int = 0  # 0 = use --loops; >0 overrides recurrent depth during eval (test-time scaling)
    exploiter_frac: float = 0.0  # share of training updates for Main Exploiter + Victim Curriculum (0 disables)
    exploiter_league_share: float = 0.30  # share of M's league battles played against archived exploiters
    exploiter_size: int = 20  # max archived exploiter snapshots kept in CPU RAM archive
    exploiter_gpu_size: int = 0  # active exploiters stacked in GPU VRAM (0 = all; >0 rotates via PFSP from RAM)
    exploiter_init: str = "warm"  # "warm" (copy M each cycle) or "fresh" (random weights each cycle)
    exploiter_archive_wr: float = 0.55  # archive & reset ME when win rate vs live M >= this
    exploiter_archive_games: int = 100  # minimum battles vs live M before archiving on win rate
    exploiter_max_updates: int = 100  # max exploiter updates per cycle before archiving & resetting
    specialists: str = ""  # comma-separated specialist checkpoint paths/dirs (or 'arch=path')
    specialist_league_share: float = 0.15  # share of M's league battles played against pinned specialists
    specialist_kl_coef: float = 0.20  # initial forward KL weight KL(p_spec || p_M) on matching archetype teams (0 disables)
    specialist_kl_end: float = 0.0  # final specialist KL weight after --specialist-kl-updates
    specialist_kl_updates: int = 500  # linear decay horizon for specialist KL (0 = constant)
    specialist_pool_size: int = 1024  # pure vgc:<archetype> teams per specialist archetype packed into TeamPool
    tourney_every: int = 0  # run incremental mirrored round-robin Elo tournament every N updates (0 disables)
    tourney_battles: int = 150  # mirrored battles per pair in periodic tournaments


def resolve_amp(device: str | torch.device, amp: bool) -> bool:
    dev = torch.device(device)
    return bool(amp and dev.type == "cuda" and torch.cuda.is_bf16_supported())


class Rollout:
    """The learner's decisions from one update's battles, linked into per-side trajectories."""

    def __init__(self) -> None:
        self.obs, self.comps, self.action, self.logp, self.value = [], [], [], [], []
        self.struct: list[StructuredObs] = []
        self.cts_gt: list[tuple[np.ndarray, ...]] = []
        self.team_arch: list[str | None] = []
        self.reward, self.done, self.next, self.bootstrap = [], [], [], []
        self.open: dict[tuple[int, int], int] = {}  # (battle, side) → its latest decision
        # For the auxiliary targets (auxiliary.targets): the opponent's encoded choices and pick
        # in the same round (or None); a trajectory's last decision → the battle's observation
        # after it, and → the battle's final turn if it ended normally.
        self.opp: list[tuple[np.ndarray, int] | None] = []
        self.last_obs: dict[int, np.ndarray] = {}
        self.end_turn: dict[int, int] = {}
        self.targets: auxiliary.Targets | None = None

    def __len__(self) -> int:
        return len(self.obs)

    def add(self, battle: int, side: int, obs, comps, action, logp, value, opp=None,
            struct: StructuredObs | None = None, cts_gt: tuple[np.ndarray, ...] | None = None,
            team_arch: str | None = None) -> None:
        t = len(self.obs)
        self.obs.append(obs)
        if struct is not None:
            self.struct.append(struct)
        if cts_gt is not None:
            self.cts_gt.append(cts_gt)
        self.team_arch.append(team_arch)
        self.comps.append(comps)
        self.action.append(action)
        self.logp.append(logp)
        self.value.append(value)
        self.reward.append(0.0)
        self.done.append(False)
        self.next.append(-1)
        self.bootstrap.append(0.0)
        self.opp.append(opp)
        prev = self.open.get((battle, side))
        if prev is not None:
            self.next[prev] = t
        self.open[(battle, side)] = t

    def add_shaping(self, battle: int, side: int, delta: float) -> None:
        """Attach an intermediate shaping reward `delta` to `(battle, side)`'s previous decision."""
        if delta == 0.0:
            return
        prev = self.open.get((battle, side))
        if prev is not None:
            self.reward[prev] += float(delta)

    def finish(self, battle: int, side: int, reward: float, last_obs: np.ndarray | None = None,
               end_turn: int | None = None) -> None:
        t = self.open.pop((battle, side), None)
        if t is None:
            return
        self.reward[t] += reward
        self.done[t] = True
        if last_obs is not None:
            self.last_obs[t] = last_obs
        if end_turn is not None:
            self.end_turn[t] = end_turn

    def advantages(self, gamma: float, lam: float) -> tuple[np.ndarray, np.ndarray]:
        """GAE over each trajectory; a trajectory cut off by the end of the rollout
        bootstraps from the value of where its battle is now."""
        adv = np.zeros(len(self), dtype=np.float32)
        for t in reversed(range(len(self))):
            if self.done[t]:
                next_value = next_adv = 0.0
            elif self.next[t] >= 0:
                next_value, next_adv = self.value[self.next[t]], adv[self.next[t]]
            else:
                next_value, next_adv = self.bootstrap[t], 0.0
            delta = self.reward[t] + gamma * next_value - self.value[t]
            adv[t] = delta + gamma * lam * next_adv
        return adv, adv + np.asarray(self.value, dtype=np.float32)


def collect(
    arena: Arena,
    learner: PolicyPlayer,
    cfg: Config,
    *,
    update_league_stats: bool = True,
    on_finish=None,
    shaping_tracker=None,
) -> tuple[Rollout, dict]:
    roll = Rollout()
    battles = turns = wins = losses = draws = limits = panics = 0
    for _ in range(cfg.rounds):
        acted, finished = arena.round()
        if learner in acted:
            chosen = {
                int(slot): (c, int(k))
                for rd in acted.values()
                for slot, c, k in zip(rd.slots, rd.comps, rd.actions)
            }
            rd = acted[learner]
            for i, (slot, o, c, a, logp, value) in enumerate(zip(
                rd.slots, rd.obs, rd.comps, rd.actions, rd.extra["logp"], rd.extra["value"]
            )):
                s_int = int(slot)
                battle, side = s_int >> 1, s_int & 1
                s_row = rd.struct.row(i) if rd.struct is not None else None
                c_row = rd.cts_gt.row(i) if rd.cts_gt is not None else None
                t_arch = rd.team_arch[i] if rd.team_arch is not None else None
                if shaping_tracker is not None and s_row is not None:
                    delta = shaping_tracker.on_step(battle, side, s_row)
                    if delta != 0.0:
                        roll.add_shaping(battle, side, delta)
                roll.add(battle, side, o, c, int(a), float(logp), float(value),
                         opp=chosen.get(s_int ^ 1), struct=s_row, cts_gt=c_row, team_arch=t_arch)
        for f in finished:
            battles += 1
            turns += f.turn if f.reason != "panic" else 0
            limits += f.reason == "limit"
            panics += f.reason == "panic"
            for side in SIDES:
                if f.players[side] is not learner:
                    continue
                if shaping_tracker is not None:
                    shaping_tracker.on_finish(f.battle, side)
                reward = 0.0 if f.winner is None else (1.0 if f.winner == side else -1.0)
                roll.finish(f.battle, side, reward, f.last_obs[side],
                            f.turn if f.reason == "end" else None)
                other = f.players[1 - side]
                score = None if f.reason == "panic" else (reward + 1) / 2
                if other is not learner:  # learner vs someone else: score it
                    wins += reward > 0
                    losses += reward < 0
                    draws += reward == 0
                if isinstance(other, Snapshot):
                    other.pool.finish(other, score if update_league_stats else None)
                if on_finish is not None:
                    on_finish(other, score)
    if roll.open:  # battles still running: bootstrap from their current value
        keys = list(roll.open)
        last = [arena.observe(b, s) for b, s in keys]
        if learner.needs_structured:
            values = learner.values(arena.observe_structured(keys))
        else:
            values = learner.values(np.stack(last))
        for key, o, v in zip(keys, last, values):
            t = roll.open[key]
            roll.bootstrap[t], roll.last_obs[t] = float(v), o
    if learner.agent.aux and len(roll):
        roll.targets = auxiliary.targets(roll, arena.field)
    stats = {"battles": battles, "mean_turns": turns / max(battles - panics, 1), "decision_limit": limits,
             "panics": panics}
    if wins + losses + draws:
        stats["train_win_rate"] = (wins + 0.5 * draws) / (wins + losses + draws)
    return roll, stats


def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, tau: float) -> None:
    """In-place exponential moving average update: `ema <- tau * ema + (1 - tau) * model`."""
    alpha = 1.0 - float(tau)
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.lerp_(p, alpha)


def ppo_update(
    agent: torch.nn.Module,
    opt: torch.optim.Optimizer,
    roll: Rollout,
    cfg: Config,
    *,
    magnet_agent: torch.nn.Module | None = None,
    magnet_coef: float = 0.0,
    specialist_teachers: dict[str, torch.nn.Module] | None = None,
    specialist_kl_coef: float = 0.0,
) -> dict:
    dev = cfg.device
    use_amp = resolve_amp(dev, cfg.amp)
    adv_np, ret_np = roll.advantages(cfg.gamma, cfg.gae_lambda)
    comps_np, n_np = pad_choices(roll.comps)
    if roll.struct:
        obs_dev: torch.Tensor | StructuredObs = StructuredObs.stack(roll.struct).to(dev)
    else:
        obs_dev = torch.from_numpy(np.stack(roll.obs)).to(dev)
    comps, n_legal = torch.from_numpy(comps_np).to(dev), torch.from_numpy(n_np).to(dev)
    action = torch.tensor(roll.action, device=dev)
    old_logp = torch.tensor(roll.logp, device=dev)
    adv, ret = torch.from_numpy(adv_np).to(dev), torch.from_numpy(ret_np).to(dev)
    targets = roll.targets.to(dev) if roll.targets is not None else None

    active_arch_masks: dict[str, torch.Tensor] = {}
    spec_guided_rows = 0
    if specialist_teachers and specialist_kl_coef > 0.0 and roll.team_arch:
        for arch in specialist_teachers:
            mask_np = np.fromiter((a == arch for a in roll.team_arch), dtype=np.bool_, count=len(roll))
            cnt = int(mask_np.sum())
            if cnt > 0:
                active_arch_masks[arch] = torch.from_numpy(mask_np).to(dev)
                spec_guided_rows += cnt

    stats: dict[str, list[float]] = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [],
                                     "clip_frac": []}
    n, epochs = len(roll), 0
    # Even minibatches of about --minibatch decisions, so no short leftover one gets a full step.
    chunks = max(1, round(n / cfg.minibatch))
    for epochs in range(1, cfg.epochs + 1):
        kls = []
        for mb in torch.randperm(n, device=dev).tensor_split(chunks):
            width = int(n_legal[mb].max())
            obs_mb = obs_dev.index(mb) if isinstance(obs_dev, StructuredObs) else obs_dev[mb]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                if targets is None:
                    logits, value, pair = agent(obs_mb)
                else:
                    logits, value, pair, aux_out = agent(obs_mb, aux=True)
            logits, value, pair = logits.float(), value.float(), pair.float()
            if targets is not None:
                aux_out = {k: v.float() for k, v in aux_out.items()}
            scores = choice_logits(logits, comps[mb, :width], n_legal[mb], pair, agent.pair_emb)
            logp_all = torch.log_softmax(scores, 1)
            logp = logp_all.gather(1, action[mb].unsqueeze(1)).squeeze(1)
            entropy = masked_entropy(logp_all).mean()
            log_ratio = logp - old_logp[mb]
            ratio = log_ratio.exp()
            a = adv[mb]
            a = (a - a.mean()) / (a.std(correction=0) + 1e-8)  # correction=0: finite for 1 decision
            policy_loss = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
            value_loss = 0.5 * (value - ret[mb]).pow(2).mean()
            loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy
            if magnet_agent is not None and magnet_coef > 0.0:
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        m_logits, _, m_pair = magnet_agent(obs_mb)
                    m_scores = choice_logits(
                        m_logits.float(), comps[mb, :width], n_legal[mb], m_pair.float(), magnet_agent.pair_emb,
                    )
                    m_logp = torch.log_softmax(m_scores, 1)
                legal_m = torch.isfinite(logp_all)
                p_cur = torch.where(legal_m, logp_all.exp(), 0.0)
                kl_diff = torch.where(legal_m, logp_all - m_logp, 0.0)
                magnet_kl = (p_cur * kl_diff).sum(dim=1).mean()
                loss = loss + magnet_coef * magnet_kl
                stats.setdefault("magnet_kl", []).append(magnet_kl.item())
            if active_arch_masks and specialist_teachers is not None:
                mb_len = max(len(mb), 1)
                for arch, mask_all in active_arch_masks.items():
                    sub_pos = torch.nonzero(mask_all[mb], as_tuple=False).squeeze(1)
                    if sub_pos.numel() == 0:
                        continue
                    mb_sub = mb[sub_pos]
                    w_sub = int(n_legal[mb_sub].max())
                    obs_sub = obs_dev.index(mb_sub) if isinstance(obs_dev, StructuredObs) else obs_dev[mb_sub]
                    teacher = specialist_teachers[arch]
                    with torch.no_grad():
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                            t_logits, _, t_pair = teacher(obs_sub)
                        t_scores = choice_logits(
                            t_logits.float(), comps[mb_sub, :w_sub], n_legal[mb_sub], t_pair.float(), teacher.pair_emb,
                        )
                        t_logp = torch.log_softmax(t_scores, 1)
                    cur_logp_sub = logp_all[sub_pos, :w_sub]
                    legal_s = torch.isfinite(cur_logp_sub) & torch.isfinite(t_logp)
                    p_teacher = torch.where(legal_s, t_logp.exp(), 0.0)
                    kl_diff_s = torch.where(legal_s, t_logp - cur_logp_sub, 0.0)
                    spec_kl = (p_teacher * kl_diff_s).sum(dim=1).mean()
                    # Scale by (|sub| / |mb|) so per-decision KL weight equals `specialist_kl_coef`
                    # independent of minibatch size or archetype prevalence.
                    loss = loss + (specialist_kl_coef * (sub_pos.numel() / mb_len)) * spec_kl
                    stats.setdefault("spec_kl", []).append(spec_kl.item())
                    stats.setdefault(f"spec_kl_{arch}", []).append(spec_kl.item())
            if targets is not None:
                aux = auxiliary.losses(aux_out, {k: v[mb] for k, v in targets.items()})
                loss = loss + cfg.aux_coef * auxiliary.total(aux)
                for k, v in aux.items():
                    stats.setdefault(f"aux_{k}", []).append(v.item())

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
            opt.step()

            with torch.no_grad():
                kl = ((ratio - 1) - log_ratio).mean().item()
                kls.append(kl)
                stats["approx_kl"].append(kl)
                stats["clip_frac"].append(((ratio - 1).abs() > cfg.clip).float().mean().item())
            stats["policy_loss"].append(policy_loss.item())
            stats["value_loss"].append(value_loss.item())
            stats["entropy"].append(entropy.item())
        if np.mean(kls) > cfg.target_kl:
            break
    out = {k: float(np.mean(v)) for k, v in stats.items()}
    if specialist_teachers and specialist_kl_coef > 0.0:
        out["spec_frac"] = spec_guided_rows / max(n, 1)
    var = float(np.var(ret_np))
    out["explained_var"] = 1 - float(np.var(ret_np - np.asarray(roll.value))) / var if var > 0 else 0.0
    out["epochs"] = epochs
    return out


def load_specialists(
    spec_arg: str,
    device: str | torch.device,
    league: League | None = None,
    *,
    needs_structured: bool | None = None,
) -> tuple[list[Snapshot], dict[str, torch.nn.Module], list[str]]:
    """Load frozen archetype specialist checkpoints from a comma-separated spec string.

    Each entry may be `<ckpt.pt>`, `<run_dir>` (resolving `best.pt` else `latest.pt`), or
    `<archetype>=<path>`. Adds each specialist to `league` with `role='specialist'` and returns
    `(snapshots, teachers_by_archetype, sorted_archetypes)`.
    """
    snapshots: list[Snapshot] = []
    teachers: dict[str, torch.nn.Module] = {}
    archetypes: set[str] = set()
    for raw in [s.strip() for s in spec_arg.split(",") if s.strip()]:
        explicit_arch: str | None = None
        path_str = raw
        if "=" in raw:
            lhs, rhs = raw.split("=", 1)
            cand_arch = lhs.strip().lower()
            if cand_arch in VGC_ARCHETYPES:
                explicit_arch = cand_arch
                path_str = rhs.strip()
        p = Path(path_str)
        if p.is_dir():
            p = p / "best.pt" if (p / "best.pt").is_file() else p / "latest.pt"
        if not p.is_file():
            raise SystemExit(f"--specialists checkpoint not found: {p}")
        model, info = load_agent(p, device)
        model.eval().requires_grad_(False)
        if needs_structured is not None and bool(getattr(model, "needs_structured", False)) != bool(needs_structured):
            raise SystemExit(f"--specialists {p}: observation mode does not match learner")
        arch = (explicit_arch or str(info.get("archetype") or "")).strip().lower()
        if arch not in VGC_ARCHETYPES:
            raise SystemExit(
                f"--specialists {p}: missing/invalid archetype {arch!r}; pass '<archetype>={p}' "
                f"or train with ppk-specialist (valid: {', '.join(VGC_ARCHETYPES)})"
            )
        name = f"spec_{arch}_{p.parent.name if p.name in ('best.pt', 'latest.pt') and p.parent.name else p.stem}"
        if league is not None:
            snapshots.append(league.add(model, name, role="specialist", archetype=arch))
        teachers[arch] = model
        archetypes.add(arch)
    return snapshots, teachers, sorted(archetypes)


def make_pairing(cfg: Config, learner: PolicyPlayer, rng: random.Random, league: League | None = None):
    """`pairing(k)` for external-mode `Arena`: the k-th battle's `(p1, p2)` players."""
    def pairing(k: int):
        if league is None or rng.random() >= cfg.league_frac:
            return learner, learner
        spec_p = (
            cfg.specialist_league_share
            if (cfg.specialist_league_share > 0 and league.active_members("specialist"))
            else 0.0
        )
        exp_p = (
            cfg.exploiter_league_share
            if (cfg.exploiter_frac > 0 and cfg.exploiter_league_share > 0 and league.active_members("exploiter"))
            else 0.0
        )
        u = rng.random()
        if u < spec_p:
            snap = league.sample(rng, role="specialist")
        elif u < spec_p + exp_p:
            snap = league.sample(rng, role="exploiter")
        else:
            snap = league.sample(rng, role="main")
        return (learner, snap) if k % 2 == 0 else (snap, learner)

    return pairing


def make_arena(cfg: Config, learner: PolicyPlayer, rng: random.Random, league: League | None = None,
               samples: SampleWriter | None = None, panic_log: Path | None = None,
               team_pool=None, species_overrides=None,
               team_slices: dict[str | None, tuple[int, int]] | None = None,
               team_archetypes: list[str | None] | None = None) -> Arena:
    """Build the training `Arena` for `cfg.opponent` (external or built-in Rust policy)."""
    builtin = normalize_builtin_opponent(cfg.opponent)
    return Arena(
        cfg.envs,
        None if builtin is not None else make_pairing(cfg, learner, rng, league),
        rng,
        cfg.max_decisions,
        samples=samples,
        panic_log=panic_log,
        team_pool=team_pool,
        species_overrides=species_overrides,
        builtin_opponent=builtin,
        learner=learner,
        threads=cfg.threads,
        fast_rng=cfg.fast_rng,
        cts=cfg.cts,
        team_slices=team_slices,
        team_archetypes=team_archetypes,
    )


def build_training_arena(
    cfg: Config, learner: PolicyPlayer, rng: random.Random, league: League | None,
    samples: SampleWriter, panic_log: Path, prev_field=None,
    specialist_archetypes: list[str] | None = None,
) -> Arena:
    """Build (or rebuild) the training `Arena` with fresh team pool and R05 species overrides."""
    if league is not None:
        league.reset_in_play()
        league.refresh_working_set(rng)
    team_slices: dict[str | None, tuple[int, int]] | None = None
    team_archs: list[str | None] | None = None
    if specialist_archetypes:
        train_pool, team_slices, team_archs, pool_species = build_archetype_team_pool(
            cfg.teams, specialist_archetypes, rng,
            pool_size=cfg.pool_size, archetype_pool_size=cfg.specialist_pool_size,
            mutate_frac=cfg.mutate_frac, meta_frac=cfg.meta_frac, swap_prob=cfg.mutate_swap_prob,
        )
    else:
        train_pool, pool_species = build_team_pool(
            cfg.teams, rng, mutate_frac=cfg.mutate_frac, pool_size=cfg.pool_size,
            meta_frac=cfg.meta_frac, swap_prob=cfg.mutate_swap_prob,
        )
    overrides = build_species_overrides_list(
        cfg.envs, pool_species, cfg.mutate_frac, rng,
        stat_sigma=cfg.r05_stat_sigma, type_prob=cfg.r05_type_prob,
    )
    arena = make_arena(
        cfg, learner, rng, league, samples=samples, panic_log=panic_log,
        team_pool=train_pool, species_overrides=overrides,
        team_slices=team_slices, team_archetypes=team_archs,
    )
    arena._species_overrides = overrides  # reused by exploiter_arena when active
    arena._team_slices = team_slices
    if prev_field is not None:
        arena.field = prev_field
    return arena


def make_exploiter_arena(
    cfg: Config, exploiter: ExploiterManager, league: League, live_main: PolicyPlayer,
    rng: random.Random, team_pool, species_overrides, panic_log: Path | None = None, prev_field=None,
    base_slice: tuple[int, int] | None = None,
) -> Arena:
    """Build the Main Exploiter's `Arena` paired against `VictimCurriculum` opponents."""
    arena = Arena(
        cfg.envs,
        exploiter.make_pairing(league, live_main, rng),
        rng,
        cfg.max_decisions,
        samples=None,
        panic_log=panic_log,
        team_pool=team_pool,
        species_overrides=species_overrides,
        builtin_opponent=None,
        learner=exploiter.player,
        threads=cfg.threads,
        fast_rng=cfg.fast_rng,
        cts=cfg.cts,
        team_slices={None: base_slice} if base_slice is not None else None,
    )
    if prev_field is not None:
        arena.field = prev_field
    return arena


def load_resume(path: str | Path, agent: torch.nn.Module, opt: torch.optim.Optimizer, device: str | torch.device) -> dict:
    """Load model weights (and optimizer state if present) from a checkpoint into `agent` and `opt`.

    Allows warm-starting an OTS checkpoint into a CTS model (`cts=True` and/or additional `aux.*`
    heads) provided all backbone architectural dimensions match; in that case only newly added
    `aux.*` parameters are left at their fresh initialization and optimizer state is skipped.
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    ckpt_cfg = ckpt.get("agent_config")
    warm_aux_only = False
    if ckpt_cfg is not None:
        ckpt_cfg = dict(ckpt_cfg)
        ckpt_cfg.setdefault("pair_dim", 0)
        ckpt_cfg.setdefault("arch", "mlp")
        ckpt_cfg.setdefault("postlude_layers", 0)
        ckpt_cfg.setdefault("inj_mode", "legacy")
        ckpt_cfg.setdefault("inj_gate_rank", 8)
        ckpt_cfg.setdefault("loop_rank", 0)
        ckpt_cfg.setdefault("world_stats", False)
        ckpt_cfg.setdefault("cts", False)
        if "aux" in ckpt_cfg and ckpt_cfg["aux"]:
            ckpt_cfg["aux"] = sync_cts_aux_widths(ckpt_cfg["aux"])
        normalized = dataclasses.asdict(AgentConfig(**ckpt_cfg))
        cur_cfg = dataclasses.asdict(agent.config)
        if normalized != cur_cfg:
            norm_core = {k: v for k, v in normalized.items() if k not in ("cts", "aux")}
            cur_core = {k: v for k, v in cur_cfg.items() if k not in ("cts", "aux")}
            old_aux = dict(normalized.get("aux") or {})
            new_aux = dict(cur_cfg.get("aux") or {})
            aux_compatible = all(new_aux.get(k) == w for k, w in old_aux.items())
            if norm_core == cur_core and aux_compatible:
                warm_aux_only = True
            else:
                raise SystemExit(
                    f"--resume checkpoint config {normalized} does not match current agent config "
                    f"{cur_cfg}"
                )
    remapped_model, remap_info = remap_state_dict_vocab(
        ckpt["model"], agent, src_vocab=ckpt.get("dex_vocab"),
    )
    vocab_remapped = bool(remap_info.get("remapped"))
    if warm_aux_only:
        incompat = agent.load_state_dict(remapped_model, strict=False)
        if incompat.unexpected_keys or any(not k.startswith("aux.") for k in incompat.missing_keys):
            raise SystemExit(
                f"--resume warm-start mismatch: missing={incompat.missing_keys}, "
                f"unexpected={incompat.unexpected_keys}"
            )
        out = {
            "update": ckpt.get("update"),
            "run": ckpt.get("run"),
            "optimizer": False,
            "warm_start_missing": list(incompat.missing_keys),
        }
        if vocab_remapped:
            out["vocab_remapped"] = remap_info
        return out
    agent.load_state_dict(remapped_model)
    resumed_opt = False
    if "optimizer" in ckpt and not vocab_remapped:
        opt.load_state_dict(ckpt["optimizer"])
        resumed_opt = True
    out = {"update": ckpt.get("update"), "run": ckpt.get("run"), "optimizer": resumed_opt}
    if vocab_remapped:
        out["vocab_remapped"] = remap_info
    return out


def parse_args() -> Config:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    for f in dataclasses.fields(Config):
        flag = "--" + f.name.replace("_", "-")
        if f.type is bool:
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        else:
            ap.add_argument(flag, type=type(f.default), default=f.default)
    cfg = Config(**vars(ap.parse_args()))
    valid_opps = ("self", "league", "random", "maxbp", "max_base_power", "heuristic", "simple_heuristics")
    if cfg.opponent not in valid_opps:
        ap.error(f"--opponent must be one of {', '.join(valid_opps)}")
    if cfg.arch not in ("mlp", "transformer"):
        ap.error("--arch must be 'mlp' or 'transformer'")
    if cfg.cts and cfg.arch != "transformer":
        ap.error("--cts requires --arch transformer")
    if cfg.loops < 1:
        ap.error("--loops must be >= 1")
    if cfg.postlude_layers < 0:
        ap.error("--postlude-layers must be >= 0")
    if cfg.inj_mode not in ("legacy", "norm_gate"):
        ap.error("--inj-mode must be 'legacy' or 'norm_gate'")
    if cfg.inj_gate_rank < 1:
        ap.error("--inj-gate-rank must be >= 1")
    if cfg.loop_rank < 0:
        ap.error("--loop-rank must be >= 0")
    if cfg.eval_loops < 0:
        ap.error("--eval-loops must be >= 0")
    if not (0.0 <= cfg.exploiter_frac < 1.0):
        ap.error("--exploiter-frac must be in [0, 1)")
    if cfg.exploiter_frac > 0 and cfg.opponent != "league":
        ap.error("--exploiter-frac > 0 requires --opponent league")
    if cfg.exploiter_init not in ("warm", "fresh"):
        ap.error("--exploiter-init must be 'warm' or 'fresh'")
    if not (0.0 <= cfg.specialist_league_share <= 1.0):
        ap.error("--specialist-league-share must be in [0, 1]")
    if cfg.specialists and cfg.exploiter_frac > 0 and (cfg.specialist_league_share + cfg.exploiter_league_share) > 1.0:
        ap.error("--specialist-league-share + --exploiter-league-share must be <= 1.0")
    if cfg.specialist_kl_coef < 0.0 or cfg.specialist_kl_end < 0.0:
        ap.error("--specialist-kl-coef and --specialist-kl-end must be >= 0")
    if cfg.specialist_kl_updates < 0:
        ap.error("--specialist-kl-updates must be >= 0")
    if cfg.specialist_pool_size < 1:
        ap.error("--specialist-pool-size must be >= 1")
    if cfg.tourney_every < 0:
        ap.error("--tourney-every must be >= 0")
    if not (0.0 <= cfg.mutate_frac <= 1.0):
        ap.error("--mutate-frac must be in [0, 1]")
    if not (0.0 <= cfg.meta_frac <= 1.0):
        ap.error("--meta-frac must be in [0, 1]")
    if cfg.pool_size < 1:
        ap.error("--pool-size must be >= 1")
    if cfg.refresh_every < 0:
        ap.error("--refresh-every must be >= 0")
    if cfg.anchor and not Path(cfg.anchor).is_file():
        ap.error(f"--anchor not found: {cfg.anchor}")
    if cfg.resume and not Path(cfg.resume).is_file():
        ap.error(f"--resume not found: {cfg.resume}")
    if cfg.league_gpu_size < 0:
        ap.error("--league-gpu-size must be >= 0")
    if cfg.exploiter_gpu_size < 0:
        ap.error("--exploiter-gpu-size must be >= 0")
    if cfg.seed_league:
        for raw_dir in [s.strip() for s in cfg.seed_league.split(",") if s.strip()]:
            if not Path(raw_dir).is_dir():
                ap.error(f"--seed-league directory not found: {raw_dir}")
    try:
        auxiliary.parse_heads(cfg.aux)
    except ValueError as e:
        ap.error(f"--aux: {e}")
    cfg.run = cfg.run or time.strftime("ppo-%Y%m%d-%H%M%S")
    return cfg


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
        with open(run_dir / "train.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    if torch.device(cfg.device).type == "cuda":
        torch.set_float32_matmul_precision("high")
    use_amp = resolve_amp(cfg.device, cfg.amp)
    eval_teams_name = cfg.eval_teams or ("meta" if cfg.teams in ("mix", "vgc_mix") else cfg.teams)

    commit = engine_commit()
    team_desc = f"{cfg.teams} ("
    if cfg.teams in ("mix", "vgc_mix"):
        team_desc += f"meta {cfg.meta_frac:.0%}, "
    team_desc += f"mutate {cfg.mutate_frac:.0%}, pool {cfg.pool_size}, refresh {cfg.refresh_every})"
    log(f"Run {cfg.run} on engine {commit}, device {cfg.device} ({'bf16' if use_amp else 'fp32'}), "
        f"arch {cfg.arch}{'[CTS]' if cfg.cts else ''}, teams {team_desc}, eval_teams {eval_teams_name}, opponent {cfg.opponent}")
    (run_dir / "config.json").write_text(json.dumps({
        "config": dataclasses.asdict(cfg), "engine_commit": commit, "torch": torch.__version__,
        "amp_active": use_amp, "eval_teams_resolved": eval_teams_name,
        "host": platform.node(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))

    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    agent = make_agent(AgentConfig(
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
        cts=cfg.cts,
    ))
    agent = agent.to(cfg.device)
    opt = torch.optim.Adam(agent.parameters(), lr=cfg.lr, eps=1e-5)
    if cfg.arch == "transformer":
        eff_depth = cfg.prelude_layers + cfg.core_layers * cfg.loops + cfg.postlude_layers
        extra_bits = []
        if cfg.postlude_layers:
            extra_bits.append(f"post={cfg.postlude_layers}")
        if cfg.inj_mode != "legacy":
            extra_bits.append(f"inj={cfg.inj_mode}(r={cfg.inj_gate_rank})")
        if cfg.loop_rank > 0:
            extra_bits.append(f"loop_rank={cfg.loop_rank}")
        extra_str = (", " + ", ".join(extra_bits)) if extra_bits else ""
        log(f"Agent: {sum(p.numel() for p in agent.parameters()):,} parameters "
            f"(LoopedEntityTransformer d={cfg.d_model}, h={cfg.n_heads}, "
            f"pre={cfg.prelude_layers}, core={cfg.core_layers} x loops={cfg.loops}{extra_str} -> {eff_depth} layers, "
            f"pair_dim={cfg.pair_dim})")
    else:
        log(f"Agent: {sum(p.numel() for p in agent.parameters()):,} parameters (mlp, pair_dim={cfg.pair_dim})")

    if cfg.resume:
        info = load_resume(cfg.resume, agent, opt, cfg.device)
        warm_note = f", fresh_aux={len(info['warm_start_missing'])} tensors" if info.get("warm_start_missing") else ""
        remap = info.get("vocab_remapped")
        remap_note = (
            f", vocab_remapped(matched={remap['matched']}, added={remap['added']})"
            if remap else ""
        )
        log(f"Resumed from {cfg.resume} (run={info['run']}, update={info['update']}, "
            f"optimizer={'yes' if info['optimizer'] else 'no'}{warm_note}{remap_note})")

    anchor_player = None
    anchor_label = None
    if cfg.anchor:
        anchor_agent, anchor_meta = load_agent(cfg.anchor, cfg.device)
        anchor_player = PolicyPlayer(anchor_agent, cfg.device, amp=use_amp)
        ap = Path(cfg.anchor)
        anchor_label = f"anchor:{ap.parent.name if ap.name in ('latest.pt', 'best.pt') and ap.parent.name else ap.stem}"
        log(f"Anchor: {cfg.anchor} (run={anchor_meta.get('run', '?')}, update={anchor_meta.get('update', '?')})")

    eval_pool, _ = build_team_pool(
        eval_teams_name, random.Random(cfg.seed + 99991),
        mutate_frac=0.0, pool_size=cfg.pool_size, meta_frac=cfg.meta_frac,
    )
    eval_vgc_pool = (
        build_team_pool("vgc", random.Random(cfg.seed + 88881), mutate_frac=0.0, pool_size=2048)[0]
        if eval_teams_name != "vgc"
        else None
    )

    learner = PolicyPlayer(agent, cfg.device, amp=use_amp)
    league = None
    if cfg.opponent == "league":
        league = League(
            cfg.device,
            cfg.league_size,
            amp=use_amp,
            exploiter_size=cfg.exploiter_size,
            gpu_size=cfg.league_gpu_size,
            exploiter_gpu_size=cfg.exploiter_gpu_size,
        )
        if cfg.seed_league:
            n_seed_m = n_seed_e = 0
            seed_dirs = [Path(s.strip()) for s in cfg.seed_league.split(",") if s.strip()]
            for sdir in seed_dirs:
                for label, ckpt_path, kind in discover_run_checkpoints(
                    sdir,
                    max_milestones=max(1, cfg.seed_league_milestones),
                    max_exploiters=max(1, cfg.seed_league_exploiters),
                ):
                    if label.endswith(":latest"):
                        continue
                    seed_agent, _ = load_agent(ckpt_path, "cpu")
                    if bool(getattr(seed_agent, "needs_structured", False)) != bool(getattr(agent, "needs_structured", False)):
                        continue
                    role = "exploiter" if kind == "exploiter" else "main"
                    league.add(seed_agent, f"seed_{label}", role=role, restack=False)
                    if role == "exploiter":
                        n_seed_e += 1
                    else:
                        n_seed_m += 1
            log(f"Seeded league from {len(seed_dirs)} dir(s) ({cfg.seed_league}): "
                f"{n_seed_m} main milestones, {n_seed_e} exploiters")
        league.add(agent, "update_0000", role="main", restack=False)
        league.refresh_working_set(rng)
        if cfg.league_gpu_size > 0 or cfg.exploiter_gpu_size > 0:
            log(f"League RAM archive enabled: active GPU working set {len(league.active_members())}/{len(league.members)} "
                f"(caps main={cfg.league_gpu_size or cfg.league_size}/{cfg.league_size}, "
                f"exp={cfg.exploiter_gpu_size or cfg.exploiter_size}/{cfg.exploiter_size}, "
                f"stack={'bf16' if use_amp else 'fp32'})")

    specialist_snaps: list[Snapshot] = []
    specialist_teachers: dict[str, torch.nn.Module] = {}
    specialist_archetypes: list[str] = []
    if cfg.specialists:
        specialist_snaps, specialist_teachers, specialist_archetypes = load_specialists(
            cfg.specialists, cfg.device, league, needs_structured=bool(getattr(agent, "needs_structured", False)),
        )
        log(
            f"Loaded {len(specialist_teachers)} specialist archetype(s) {specialist_archetypes} "
            f"(league_share={cfg.specialist_league_share:.0%}, "
            f"kl={cfg.specialist_kl_coef}->{cfg.specialist_kl_end} over {cfg.specialist_kl_updates}u, "
            f"pool={cfg.specialist_pool_size}/arch)"
        )

    samples = SampleWriter(run=cfg.run)
    arena = build_training_arena(
        cfg, learner, rng, league, samples, run_dir / "panics.jsonl",
        specialist_archetypes=specialist_archetypes,
    )
    exploiter = None
    exploiter_arena = None
    exp_budget = 0.0
    if cfg.exploiter_frac > 0 and league is not None:
        exploiter = ExploiterManager(
            agent, cfg.device, lr=cfg.lr, amp=use_amp,
            init_mode=cfg.exploiter_init,
            archive_wr=cfg.exploiter_archive_wr,
            archive_min_games=cfg.exploiter_archive_games,
            max_cycle_updates=cfg.exploiter_max_updates,
        )
        base_slice = arena._team_slices[None] if getattr(arena, "_team_slices", None) else None
        exploiter_arena = make_exploiter_arena(
            cfg, exploiter, league, learner, rng,
            arena.team_pool, arena._species_overrides, run_dir / "panics.jsonl",
            prev_field=arena.field, base_slice=base_slice,
        )
        log(f"Exploiter League enabled: frac={cfg.exploiter_frac:.0%}, league_share={cfg.exploiter_league_share:.0%}, "
            f"init={cfg.exploiter_init}, archive_wr={cfg.exploiter_archive_wr:.0%}/{cfg.exploiter_archive_games}g, "
            f"max_cycle_u={cfg.exploiter_max_updates}")

    tourney_ledger = TournamentLedger(teams=eval_teams_name) if cfg.tourney_every > 0 else None
    can_refresh = cfg.refresh_every > 0 and (
        cfg.mutate_frac > 0
        or cfg.teams in ("mix", "vgc", "vgc_mix")
        or bool(specialist_archetypes)
        or (league is not None and (cfg.league_gpu_size > 0 or cfg.exploiter_gpu_size > 0))
    )
    previous = copy.deepcopy(agent)  # the snapshot the next evaluation plays against
    magnet_agent: torch.nn.Module | None = None
    if cfg.magnet_coef > 0.0:
        magnet_agent = copy.deepcopy(agent).eval()
        for p in magnet_agent.parameters():
            p.requires_grad_(False)
        log(f"Dynamic damping enabled: magnet_coef={cfg.magnet_coef}->{cfg.magnet_coef_end}, tau={cfg.magnet_tau}")
    total_decisions = 0
    t_start = time.perf_counter()

    for update in range(1, cfg.updates + 1):
        frac = (update - 1) / max(cfg.updates - 1, 1)
        lr = cfg.lr + (cfg.lr_end - cfg.lr) * frac
        magnet_coef_t = max(0.0, cfg.magnet_coef + (cfg.magnet_coef_end - cfg.magnet_coef) * frac) if magnet_agent is not None else 0.0
        if specialist_teachers and cfg.specialist_kl_coef > 0.0:
            if cfg.specialist_kl_updates > 0:
                s_frac = min(1.0, (update - 1) / cfg.specialist_kl_updates)
                spec_kl_t = max(0.0, cfg.specialist_kl_coef + (cfg.specialist_kl_end - cfg.specialist_kl_coef) * s_frac)
            else:
                spec_kl_t = cfg.specialist_kl_coef
        else:
            spec_kl_t = 0.0
        for group in opt.param_groups:
            group["lr"] = lr
        t0 = time.perf_counter()
        roll, stats = collect(arena, learner, cfg)
        t1 = time.perf_counter()
        stats |= ppo_update(
            agent, opt, roll, cfg,
            magnet_agent=magnet_agent, magnet_coef=magnet_coef_t,
            specialist_teachers=specialist_teachers if spec_kl_t > 0.0 else None,
            specialist_kl_coef=spec_kl_t,
        )
        if magnet_agent is not None:
            update_ema(magnet_agent, agent, cfg.magnet_tau)
            stats["magnet_coef"] = magnet_coef_t
        if specialist_teachers:
            stats["spec_kl_coef"] = spec_kl_t
        t2 = time.perf_counter()
        total_decisions += len(roll)
        stats |= {"update": update, "lr": lr, "decisions": len(roll), "total_decisions": total_decisions,
                  "collect_s": t1 - t0, "train_s": t2 - t1, "elapsed_s": t2 - t_start}

        if exploiter is not None and exploiter_arena is not None and league is not None:
            t_exp = time.perf_counter()
            exp_budget += cfg.exploiter_frac / (1.0 - cfg.exploiter_frac)
            ran_exp = 0
            while exp_budget >= 1.0:
                exp_budget -= 1.0
                for group in exploiter.opt.param_groups:
                    group["lr"] = lr
                exp_roll, _ = collect(
                    exploiter_arena, exploiter.player, cfg,
                    update_league_stats=False,
                    on_finish=lambda other, sc: exploiter.curriculum.record(sc, is_live=(other is learner)),
                )
                ppo_update(exploiter.agent, exploiter.opt, exp_roll, cfg)
                exploiter.cycle_updates += 1
                exploiter.total_updates += 1
                ran_exp += 1
                exploiter.curriculum.maybe_adjust()
                if reason := exploiter.should_archive():
                    ainfo = exploiter.archive_and_reset(
                        league, agent, run_dir, update, lr,
                        engine_commit=commit, run_name=cfg.run, reason=reason,
                    )
                    log(f"  [exploiter] archived {ainfo['name']} ({reason}, "
                        f"live_wr={ainfo['live_win_rate']:.1%} over {ainfo['live_games']}g, "
                        f"cycle_u={ainfo['cycle_updates']}); reset -> cycle {exploiter.cycle}")
            if ran_exp:
                stats["exploiter_s"] = time.perf_counter() - t_exp
            stats |= exploiter.metrics()
            exps = league.members_by_role("exploiter")
            if exps:
                stats["main_vs_exploiters"] = float(np.mean([m.win_rate for m in exps]))

        if league is not None:
            if update % cfg.league_every == 0:
                league.add(agent, f"update_{update:04d}", role="main")
            specs = league.members_by_role("specialist")
            if specs:
                stats["main_vs_specialists"] = float(np.mean([m.win_rate for m in specs]))
                for m in specs:
                    if m.archetype:
                        stats[f"vs_spec_{m.archetype}"] = m.win_rate
            hardest = min(league.members, key=lambda m: m.win_rate)
            stats |= {
                "league_size": len(league.members),
                "league_active": len(league.active_members()),
                "league_hardest": hardest.name,
                "league_hardest_win_rate": hardest.win_rate,
            }

        is_eval = update % cfg.eval_every == 0 or update == cfg.updates
        is_save = update % cfg.save_every == 0 or update == cfg.updates
        is_tourney = tourney_ledger is not None and (update % cfg.tourney_every == 0 or update == cfg.updates)
        eval_loops = cfg.eval_loops or None

        if is_eval:
            t_eval = time.perf_counter()
            eval_rng = random.Random(f"{cfg.seed}-eval-{update}")
            player = PolicyPlayer(agent, cfg.device, amp=use_amp, loops=eval_loops)
            # Recordable sodium eval battles feed SampleWriter when $PPK_SAMPLES_DIR is set.
            eval_fast_rng = samples.folder is None
            eval_kw = dict(envs=cfg.envs, max_decisions=cfg.max_decisions, team_pool=eval_pool,
                           threads=cfg.threads, fast_rng=eval_fast_rng, samples=samples, cts=cfg.cts)
            stats["vs_random"] = play_match(player, "random", cfg.eval_battles, eval_rng, **eval_kw)["win_rate"]
            stats["vs_maxbp"] = play_match(player, "max_base_power", cfg.eval_battles, eval_rng, **eval_kw)["win_rate"]
            stats["vs_heuristic"] = play_match(player, "simple_heuristics", cfg.eval_battles, eval_rng, **eval_kw)["win_rate"]
            stats["vs_previous"] = play_match(
                player, PolicyPlayer(previous, cfg.device, amp=use_amp, loops=eval_loops),
                cfg.eval_battles, eval_rng, **eval_kw,
            )["win_rate"]
            if anchor_player is not None:
                stats["vs_anchor"] = play_match(player, anchor_player, cfg.eval_battles,
                                                eval_rng, **eval_kw)["win_rate"]
            if eval_teams_name != "random":
                rnd_kw = {**eval_kw, "team_pool": None}
                stats["vs_heuristic_random"] = play_match(
                    player, "simple_heuristics", cfg.eval_battles, eval_rng, **rnd_kw
                )["win_rate"]
            if eval_vgc_pool is not None:
                vgc_kw = {**eval_kw, "team_pool": eval_vgc_pool}
                stats["vs_heuristic_vgc"] = play_match(
                    player, "simple_heuristics", cfg.eval_battles, eval_rng, **vgc_kw
                )["win_rate"]
            stats["eval_s"] = time.perf_counter() - t_eval
            previous = copy.deepcopy(agent)

        if is_save or is_eval or is_tourney:
            extra = {"update": update, "engine_commit": commit, "run": cfg.run}
            if is_save or is_tourney:
                save_agent(run_dir / f"update_{update:04d}.pt", agent, **extra)
            save_agent(run_dir / "latest.pt", agent, optimizer=opt.state_dict(), **extra)

        if is_tourney and tourney_ledger is not None:
            t_tr = time.perf_counter()
            tr_rng = random.Random(f"{cfg.seed}-tourney-{update}")
            parts: list[Participant] = [
                Participant(name=b, player=b, kind="builtin", arch="builtin") for b in ALL_BASELINES
            ]
            if anchor_player is not None and anchor_label is not None:
                parts.append(Participant(
                    name=anchor_label, player=anchor_player, kind="anchor",
                    arch=getattr(anchor_player.agent.config, "arch", "mlp"),
                ))
            cur_name = f"update_{update:04d}"
            seen = {p.name for p in parts}
            for label, ckpt_path, kind in discover_run_checkpoints(run_dir, max_milestones=8, max_exploiters=6):
                if label in seen or label.endswith(":latest"):
                    continue
                if label == cur_name:
                    parts.append(Participant(
                        name=cur_name,
                        player=PolicyPlayer(agent, cfg.device, amp=use_amp, loops=eval_loops),
                        kind="milestone", arch=cfg.arch, meta={"update": update},
                    ))
                else:
                    parts.append(load_participant(
                        str(ckpt_path), cfg.device, amp=use_amp, loops=eval_loops, label=label, kind=kind
                    ))
                seen.add(label)
            if cur_name not in seen:
                parts.append(Participant(
                    name=cur_name,
                    player=PolicyPlayer(agent, cfg.device, amp=use_amp, loops=eval_loops),
                    kind="milestone", arch=cfg.arch, meta={"update": update},
                ))
            tr_res = tourney_ledger.run_missing(
                parts, cfg.tourney_battles, tr_rng,
                envs=cfg.envs, max_decisions=cfg.max_decisions,
                team_pool=eval_pool, threads=cfg.threads or None,
                update=update, elapsed_s=time.perf_counter() - t_start,
                cts=cfg.cts,
            )
            tourney_ledger.save(run_dir / "tournament.json")
            if cur_name in tr_res["ratings"]:
                stats["elo"] = tr_res["ratings"][cur_name]["elo"]
                stats["elo_ci95"] = tr_res["ratings"][cur_name]["ci95"]
            stats["tourney_s"] = time.perf_counter() - t_tr

        with open(run_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(stats) + "\n")
        line = (f"update {update:4d}  {len(roll):6,d} decisions ({len(roll) / (t1 - t0):6,.0f}/s)  "
                f"battles {stats['battles']:4d}  entropy {stats['entropy']:.2f}  kl {stats['approx_kl']:.4f}  "
                f"vloss {stats['value_loss']:.3f}  evar {stats['explained_var']:+.2f}")
        if "train_win_rate" in stats:
            line += f"  train {stats['train_win_rate']:.1%}"
        if "aux_opp_acc" in stats:
            line += f"  opp {stats['aux_opp_acc']:.0%}"
        if "aux_foe_item_acc" in stats:
            line += (f"  cts[it={stats['aux_foe_item_acc']:.0%} "
                     f"ab={stats.get('aux_foe_ability_acc', 0.0):.0%} "
                     f"mv={stats.get('aux_foe_moves_r4', 0.0):.0%}]")
        if league is not None:
            n_act = len(league.active_members())
            n_tot = len(league.members)
            sz_str = f"{n_act}/{n_tot}" if n_act < n_tot else f"{n_tot}"
            line += (f"  league {sz_str} (hardest {stats['league_hardest']}: "
                     f"{stats['league_hardest_win_rate']:.0%})")
        if "main_vs_specialists" in stats or "spec_kl" in stats:
            parts_s = []
            if "main_vs_specialists" in stats:
                parts_s.append(f"wr={stats['main_vs_specialists']:.0%}")
            if "spec_kl" in stats:
                parts_s.append(f"kl={stats['spec_kl']:.2f}@{stats.get('spec_frac', 0.0):.1%}")
            line += f"  spec[{' '.join(parts_s)}]"
        if exploiter is not None:
            line += (f"  exp c{exploiter.cycle}[L={exploiter.curriculum.level:.2f} "
                     f"live={exploiter.curriculum.live_win_rate:.0%} arc={exploiter.archived}]")
        if "vs_random" in stats:
            line += (f"  | rnd {stats['vs_random']:.1%}  mbp {stats['vs_maxbp']:.1%}  "
                     f"heur {stats['vs_heuristic']:.1%}  prev {stats['vs_previous']:.1%}")
            if "vs_anchor" in stats:
                line += f"  anc {stats['vs_anchor']:.1%}"
            if "vs_heuristic_random" in stats:
                line += f"  hrnd {stats['vs_heuristic_random']:.1%}"
            if "vs_heuristic_vgc" in stats:
                line += f"  hvgc {stats['vs_heuristic_vgc']:.1%}"
        if "elo" in stats:
            line += f"  | Elo {stats['elo']:.0f}+/-{stats['elo_ci95']:.0f}"
        log(line)

        if can_refresh and update % cfg.refresh_every == 0 and update < cfg.updates:
            t_ref = time.perf_counter()
            field = arena.field
            del arena
            if exploiter_arena is not None:
                del exploiter_arena
                exploiter_arena = None
            arena = build_training_arena(
                cfg, learner, rng, league, samples, run_dir / "panics.jsonl", prev_field=field,
                specialist_archetypes=specialist_archetypes,
            )
            if exploiter is not None and league is not None:
                base_slice = arena._team_slices[None] if getattr(arena, "_team_slices", None) else None
                exploiter_arena = make_exploiter_arena(
                    cfg, exploiter, league, learner, rng,
                    arena.team_pool, arena._species_overrides, run_dir / "panics.jsonl",
                    prev_field=arena.field, base_slice=base_slice,
                )
            log(f"Refreshed training team pool & mutations after update {update} ({time.perf_counter() - t_ref:.2f}s)")
    log(f"Done: {total_decisions:,} decisions in {time.perf_counter() - t_start:,.0f} s; checkpoints in {run_dir}")


if __name__ == "__main__":
    main()
