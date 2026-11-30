"""PPO self-play: the starter agent.

    uv run ppk-train                                  # self-play
    uv run ppk-train --opponent league                # self-play plus a league of past snapshots
    uv run ppk-train --opponent random --updates 30   # a quick check that it learns
    uv run ppk-train --help

Each update plays `--envs` battles at once for `--rounds` decision rounds (a finished battle
is replaced by a new one between new random teams), then runs PPO on the learner's
decisions. In self-play the learner plays both sides and learns from both; against
`random` it plays one side, p1 and p2 in turn. With `league`, `--league-frac` of battles are
against a past snapshot instead (league.py), the learner on one side. The reward is +1 for a
win and -1 for a loss, at the side's last decision; a tie, a battle past `--max-decisions`,
or an engine panic is 0. The learning rate falls linearly from `--lr` to `--lr-end` over the
run. The network also predicts the opponent's choice, HP changes, faints, turns left,
weather and terrain (auxiliary.py; `--aux` picks the heads, `--aux ""` turns them off), and
those losses join PPO's at `--aux-coef`.

Every `--eval-every` updates it plays `--eval-battles` against a random player and against
its own snapshot from the previous evaluation (above 50% means it improved since then).

Output in runs/<run>/: config.json (with the engine commit), train.log, metrics.jsonl, checkpoints
(latest.pt, update_NNNN.pt; `uv run ppk-eval` plays them), and panics.jsonl if the engine
panicked. Battles go to the fuzz campaign through `SampleWriter` ($PPK_SAMPLES_DIR).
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
from .agent import Agent, AgentConfig, choice_logits, masked_entropy, pad_choices, save_agent
from .arena import SIDES, Arena, PolicyPlayer, RandomPlayer
from .engine import PROJECT_DIR, engine_commit
from .evaluate import play_match
from .features import check_engine
from .league import League, Snapshot
from .samples import SampleWriter


@dataclass
class Config:
    run: str = ""  # name of the run directory (default: a timestamp)
    seed: int = 1
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    opponent: str = "self"  # "self", "league" or "random"
    league_frac: float = 0.5  # with --opponent league: the share of battles against a snapshot
    league_every: int = 10  # take a snapshot every this many updates
    league_size: int = 50  # snapshots kept
    aux: str = "all"  # auxiliary heads: "all", "" (none), or a comma-separated list of auxiliary.HEADS
    aux_coef: float = 0.1  # the auxiliary losses' weight
    updates: int = 300
    envs: int = 128  # concurrent battles
    rounds: int = 64  # decision rounds per update (about 1.9 decisions per battle per round)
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
    eval_every: int = 10
    eval_battles: int = 400
    save_every: int = 25
    emb_dim: int = AgentConfig.emb_dim
    pokemon_dim: int = AgentConfig.pokemon_dim
    hidden: int = AgentConfig.hidden


class Rollout:
    """The learner's decisions from one update's battles, linked into per-side trajectories."""

    def __init__(self) -> None:
        self.obs, self.comps, self.action, self.logp, self.value = [], [], [], [], []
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

    def add(self, battle: int, side: int, obs, comps, action, logp, value, opp=None) -> None:
        t = len(self.obs)
        for lst, v in ((self.obs, obs), (self.comps, comps), (self.action, action), (self.logp, logp),
                       (self.value, value), (self.reward, 0.0), (self.done, False), (self.next, -1),
                       (self.bootstrap, 0.0), (self.opp, opp)):
            lst.append(v)
        prev = self.open.get((battle, side))
        if prev is not None:
            self.next[prev] = t
        self.open[(battle, side)] = t

    def finish(self, battle: int, side: int, reward: float, last_obs: np.ndarray | None = None,
               end_turn: int | None = None) -> None:
        t = self.open.pop((battle, side), None)
        if t is None:
            return
        self.reward[t], self.done[t] = reward, True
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


def collect(arena: Arena, learner: PolicyPlayer, cfg: Config) -> tuple[Rollout, dict]:
    roll = Rollout()
    battles = turns = wins = losses = draws = limits = panics = 0
    for _ in range(cfg.rounds):
        acted, finished = arena.round()
        if learner in acted:
            chosen = {(d.battle, d.side): (d.comps, int(k)) for decisions, idx, _ in acted.values()
                      for d, k in zip(decisions, idx) if d.comps is not None}
            ds, idx, extra = acted[learner]
            for d, a, logp, value in zip(ds, idx, extra["logp"], extra["value"]):
                roll.add(d.battle, d.side, d.obs, d.comps, int(a), float(logp), float(value),
                         opp=chosen.get((d.battle, 1 - d.side)))
        for f in finished:
            battles += 1
            turns += f.env.turn if f.reason != "panic" else 0
            limits += f.reason == "limit"
            panics += f.reason == "panic"
            for side in SIDES:
                if f.players[side] is not learner:
                    continue
                reward = 0.0 if f.winner is None else (1.0 if f.winner == side else -1.0)
                last = None if f.reason == "panic" else arena.observe_env(f.env, side)
                roll.finish(f.battle, side, reward, last, f.env.turn if f.reason == "end" else None)
                other = f.players[1 - side]
                if other is not learner:  # learner vs someone else: score it
                    wins += reward > 0
                    losses += reward < 0
                    draws += reward == 0
                if isinstance(other, Snapshot):
                    other.pool.finish(other, None if f.reason == "panic" else (reward + 1) / 2)
    if roll.open:  # battles still running: bootstrap from their current value
        keys = list(roll.open)
        last = [arena.observe(b, s) for b, s in keys]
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


def ppo_update(agent: Agent, opt: torch.optim.Optimizer, roll: Rollout, cfg: Config) -> dict:
    dev = cfg.device
    adv_np, ret_np = roll.advantages(cfg.gamma, cfg.gae_lambda)
    comps_np, n_np = pad_choices(roll.comps)
    obs = torch.from_numpy(np.stack(roll.obs)).to(dev)
    comps, n_legal = torch.from_numpy(comps_np).to(dev), torch.from_numpy(n_np).to(dev)
    action = torch.tensor(roll.action, device=dev)
    old_logp = torch.tensor(roll.logp, device=dev)
    adv, ret = torch.from_numpy(adv_np).to(dev), torch.from_numpy(ret_np).to(dev)
    targets = roll.targets.to(dev) if roll.targets is not None else None

    stats: dict[str, list[float]] = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [],
                                     "clip_frac": []}
    n, epochs = len(roll), 0
    # Even minibatches of about --minibatch decisions, so no short leftover one gets a full step.
    chunks = max(1, round(n / cfg.minibatch))
    for epochs in range(1, cfg.epochs + 1):
        kls = []
        for mb in torch.randperm(n, device=dev).tensor_split(chunks):
            width = int(n_legal[mb].max())
            if targets is None:
                logits, value = agent(obs[mb])
            else:
                logits, value, aux_out = agent(obs[mb], aux=True)
            logp_all = torch.log_softmax(choice_logits(logits, comps[mb, :width], n_legal[mb]), 1)
            logp = logp_all.gather(1, action[mb].unsqueeze(1)).squeeze(1)
            entropy = masked_entropy(logp_all).mean()
            log_ratio = logp - old_logp[mb]
            ratio = log_ratio.exp()
            a = adv[mb]
            a = (a - a.mean()) / (a.std(correction=0) + 1e-8)  # correction=0: finite for 1 decision
            policy_loss = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
            value_loss = 0.5 * (value - ret[mb]).pow(2).mean()
            loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy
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
    var = float(np.var(ret_np))
    out["explained_var"] = 1 - float(np.var(ret_np - np.asarray(roll.value))) / var if var > 0 else 0.0
    out["epochs"] = epochs
    return out


def make_pairing(cfg: Config, learner: PolicyPlayer, rng: random.Random, league: League | None = None):
    """`pairing(k)` for the Arena: the k-th battle's (p1, p2) players."""
    if cfg.opponent == "random":
        opponent = RandomPlayer(rng)
        return lambda k: (learner, opponent) if k % 2 == 0 else (opponent, learner)

    def pairing(k: int):
        if league is None or rng.random() >= cfg.league_frac:
            return learner, learner
        snap = league.sample(rng)
        return (learner, snap) if k % 2 == 0 else (snap, learner)

    return pairing


def parse_args() -> Config:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    for f in dataclasses.fields(Config):
        ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    cfg = Config(**vars(ap.parse_args()))
    if cfg.opponent not in ("self", "league", "random"):
        ap.error("--opponent must be self, league or random")
    try:
        auxiliary.parse_heads(cfg.aux)
    except ValueError as e:
        ap.error(f"--aux: {e}")
    cfg.run = cfg.run or time.strftime("ppo-%Y%m%d-%H%M%S")
    return cfg


def main() -> None:
    cfg = parse_args()
    check_engine()
    run_dir = PROJECT_DIR / "runs" / cfg.run
    if run_dir.exists():
        raise SystemExit(f"{run_dir} exists; pick another --run")
    run_dir.mkdir(parents=True)

    def log(line: str) -> None:
        print(line, flush=True)
        with open(run_dir / "train.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    commit = engine_commit()
    log(f"Run {cfg.run} on engine {commit}, device {cfg.device}")
    (run_dir / "config.json").write_text(json.dumps({
        "config": dataclasses.asdict(cfg), "engine_commit": commit, "torch": torch.__version__,
        "host": platform.node(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))

    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    agent = Agent(AgentConfig(cfg.emb_dim, cfg.pokemon_dim, cfg.hidden, auxiliary.parse_heads(cfg.aux)))
    agent = agent.to(cfg.device)
    opt = torch.optim.Adam(agent.parameters(), lr=cfg.lr, eps=1e-5)
    log(f"Agent: {sum(p.numel() for p in agent.parameters()):,} parameters")

    learner = PolicyPlayer(agent, cfg.device)
    league = None
    if cfg.opponent == "league":
        league = League(cfg.device, cfg.league_size)
        league.add(agent, "update_0000")
    arena = Arena(cfg.envs, make_pairing(cfg, learner, rng, league), rng, cfg.max_decisions,
                  samples=SampleWriter(run=cfg.run), panic_log=run_dir / "panics.jsonl")
    previous = copy.deepcopy(agent)  # the snapshot the next evaluation plays against
    total_decisions = 0
    t_start = time.perf_counter()

    for update in range(1, cfg.updates + 1):
        lr = cfg.lr + (cfg.lr_end - cfg.lr) * (update - 1) / max(cfg.updates - 1, 1)
        for group in opt.param_groups:
            group["lr"] = lr
        t0 = time.perf_counter()
        roll, stats = collect(arena, learner, cfg)
        t1 = time.perf_counter()
        stats |= ppo_update(agent, opt, roll, cfg)
        t2 = time.perf_counter()
        total_decisions += len(roll)
        stats |= {"update": update, "lr": lr, "decisions": len(roll), "total_decisions": total_decisions,
                  "collect_s": t1 - t0, "train_s": t2 - t1, "elapsed_s": t2 - t_start}
        if league is not None:
            if update % cfg.league_every == 0:
                league.add(agent, f"update_{update:04d}")
            hardest = min(league.members, key=lambda m: m.win_rate)
            stats |= {"league_size": len(league.members), "league_hardest": hardest.name,
                      "league_hardest_win_rate": hardest.win_rate}

        if update % cfg.eval_every == 0 or update == cfg.updates:
            eval_rng = random.Random(f"{cfg.seed}-eval-{update}")
            player = PolicyPlayer(agent, cfg.device)
            stats["vs_random"] = play_match(player, RandomPlayer(eval_rng), cfg.eval_battles, eval_rng,
                                            cfg.envs, cfg.max_decisions)["win_rate"]
            stats["vs_previous"] = play_match(player, PolicyPlayer(previous, cfg.device), cfg.eval_battles,
                                              eval_rng, cfg.envs, cfg.max_decisions)["win_rate"]
            previous = copy.deepcopy(agent)

        with open(run_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(stats) + "\n")
        line = (f"update {update:4d}  {len(roll):6,d} decisions ({len(roll) / (t1 - t0):5,.0f}/s)  "
                f"battles {stats['battles']:4d}  entropy {stats['entropy']:.2f}  kl {stats['approx_kl']:.4f}  "
                f"value loss {stats['value_loss']:.3f}  expl var {stats['explained_var']:+.2f}")
        if "train_win_rate" in stats:
            line += f"  train win {stats['train_win_rate']:.1%}"
        if "aux_opp_acc" in stats:
            line += f"  opp acc {stats['aux_opp_acc']:.0%}"
        if league is not None:
            line += (f"  league {len(league.members)} (hardest {stats['league_hardest']}: "
                     f"{stats['league_hardest_win_rate']:.0%})")
        if "vs_random" in stats:
            line += f"  | vs random {stats['vs_random']:.1%}, vs previous {stats['vs_previous']:.1%}"
        log(line)

        if update % cfg.save_every == 0 or update == cfg.updates:
            extra = {"update": update, "engine_commit": commit, "run": cfg.run}
            save_agent(run_dir / f"update_{update:04d}.pt", agent, **extra)
            save_agent(run_dir / "latest.pt", agent, optimizer=opt.state_dict(), **extra)
    log(f"Done: {total_decisions:,} decisions in {time.perf_counter() - t_start:,.0f} s; checkpoints in {run_dir}")


if __name__ == "__main__":
    main()
