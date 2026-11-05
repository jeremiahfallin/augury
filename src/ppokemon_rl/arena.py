"""Many battles at once, each side played by a player that decides in batches.

`Arena.round()` asks every running battle for one decision round: it collects the legal
choices of every side that has a request, hands each player all of its decisions in one
batch (one network forward for a `PolicyPlayer`), and steps every battle. A battle that ends
is replaced by a new one between new random teams.
"""

import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import ppk_py
import torch

from .actions import ChoiceEncoder
from .agent import Agent, choice_logits, pad_choices
from .auxiliary import FieldNames
from .engine import new_battle
from .samples import SampleWriter

try:  # pyo3's exception for a Rust panic: an engine bug, e.g. an unimplemented mechanic
    from pyo3_runtime import PanicException
except ImportError:  # pragma: no cover
    PanicException = ()

SIDES = (0, 1)


@dataclass
class Decision:
    battle: int  # index into Arena.envs
    side: int
    choices: list[str]
    obs: np.ndarray | None = None  # filled in for players that need it
    comps: np.ndarray | None = None


class RandomPlayer:
    """Picks a uniformly random legal choice."""

    needs_obs = False

    def __init__(self, rng: random.Random):
        self.rng = rng

    def act(self, decisions: list[Decision]) -> tuple[np.ndarray, dict]:
        return np.array([self.rng.randrange(len(d.choices)) for d in decisions]), {}


class PolicyPlayer:
    """Samples from the agent's policy (or takes its most likely choice, `greedy`)."""

    needs_obs = True

    def __init__(self, agent: Agent, device: torch.device, greedy: bool = False):
        self.agent, self.device, self.greedy = agent, device, greedy

    @torch.no_grad()
    def act(self, decisions: list[Decision]) -> tuple[np.ndarray, dict]:
        """The chosen index per decision, plus each one's log-probability and value."""
        obs = torch.from_numpy(np.stack([d.obs for d in decisions])).to(self.device)
        comps, n = pad_choices([d.comps for d in decisions])
        logits, value = self.agent(obs)
        scores = choice_logits(logits, torch.from_numpy(comps).to(self.device), torch.from_numpy(n).to(self.device))
        logp = torch.log_softmax(scores, 1)
        idx = scores.argmax(1) if self.greedy else torch.multinomial(logp.exp(), 1).squeeze(1)
        return idx.cpu().numpy(), {"logp": logp.gather(1, idx.unsqueeze(1)).squeeze(1).cpu().numpy(),
                                   "value": value.cpu().numpy()}

    @torch.no_grad()
    def values(self, obs: np.ndarray) -> np.ndarray:
        return self.agent(torch.from_numpy(obs).to(self.device))[1].cpu().numpy()


# Also a league Snapshot (league.py), which has a `pool` that decides for all snapshots at once.
Player = RandomPlayer | PolicyPlayer


@dataclass
class Finished:
    battle: int
    env: ppk_py.Env
    players: tuple[Player, Player]
    winner: int | None  # the winning side; None for a tie, the decision limit or a panic
    reason: str  # "end", "limit" (counts as a draw) or "panic" (an engine bug; also a draw)


class Arena:
    """`n` concurrent battles; `pairing(k)` gives the k-th battle's (p1, p2) players.

    After `total` battles have started, finished ones aren't replaced. A battle still going
    after `max_decisions` decision rounds is stopped as a draw. Finished battles go to
    `samples` (the fuzz campaign); a battle where the engine panics is logged to `panic_log`
    with its record and the choices that panicked.
    """

    def __init__(self, n: int, pairing: Callable[[int], tuple[Player, Player]], rng: random.Random,
                 max_decisions: int = 400, total: int | None = None, samples: SampleWriter | None = None,
                 panic_log: Path | None = None):
        self.pairing, self.rng, self.max_decisions, self.total = pairing, rng, max_decisions, total
        self.samples, self.panic_log = samples, panic_log
        self.encoder = ChoiceEncoder()
        self.field = FieldNames()  # weather and terrain names, for the auxiliary targets
        self.envs: list[ppk_py.Env | None] = [None] * n
        self.players: list[tuple[Player, Player] | None] = [None] * n
        self.decisions = [0] * n
        self.started = 0
        for i in range(n):
            self._start(i)

    def _start(self, i: int) -> None:
        if self.total is not None and self.started >= self.total:
            self.envs[i] = self.players[i] = None
            return
        self.envs[i] = new_battle(self.rng)
        self.players[i] = self.pairing(self.started)
        self.decisions[i] = 0
        self.started += 1

    @property
    def running(self) -> bool:
        return any(env is not None for env in self.envs)

    def observe(self, battle: int, side: int) -> np.ndarray:
        return self.observe_env(self.envs[battle], side)

    def observe_env(self, env: ppk_py.Env, side: int) -> np.ndarray:
        obs = np.frombuffer(env.observation_array(side), dtype=np.float32)
        self.field.learn(env, side, obs)
        return obs

    def round(self) -> tuple[dict[Player, tuple[list[Decision], np.ndarray, dict]], list[Finished]]:
        """One decision round in every running battle. Returns what each player was asked
        and chose (its decisions, chosen indices, extras), and the battles that finished."""
        asked: dict[Player, list[Decision]] = {}
        for i, env in enumerate(self.envs):
            if env is None:
                continue
            for side in SIDES:
                choices = env.legal_choices(side)
                if not choices:
                    continue
                player = self.players[i][side]
                d = Decision(i, side, choices)
                if player.needs_obs:
                    d.obs = self.observe(i, side)
                    d.comps = self.encoder.encode(env, side, d.obs, choices)
                asked.setdefault(player, []).append(d)

        acted = {}
        pools: dict = {}  # players with a `pool` (league snapshots): the pool decides for all of them at once
        for player, decisions in asked.items():
            pool = getattr(player, "pool", None)
            if pool is None:
                acted[player] = (decisions, *player.act(decisions))
            else:
                pools.setdefault(pool, {})[player] = decisions
        for pool, group in pools.items():
            for player, (idx, extra) in pool.act_many(group).items():
                acted[player] = (group[player], idx, extra)
        picks: list[list[str | None]] = [[None, None] for _ in self.envs]
        for decisions, idx, _ in acted.values():
            for d, k in zip(decisions, idx):
                picks[d.battle][d.side] = d.choices[k]

        finished = []
        for i, env in enumerate(self.envs):
            if env is None:
                continue
            try:
                env.step(*picks[i])
            except PanicException as panic:
                self._log_panic(env, picks[i], panic)
                finished.append(Finished(i, env, self.players[i], None, "panic"))
                self._start(i)
                continue
            self.decisions[i] += 1
            if env.done or self.decisions[i] >= self.max_decisions:
                winner = {"p1": 0, "p2": 1}.get(env.winner) if env.done else None
                finished.append(Finished(i, env, self.players[i], winner, "end" if env.done else "limit"))
                if env.done and self.samples:
                    self.samples.maybe_save(env)
                self._start(i)
        return acted, finished

    def _log_panic(self, env: ppk_py.Env, picks: list[str | None], panic: BaseException) -> None:
        if self.panic_log is None:
            return
        try:
            record = env.record()
        except BaseException as e:  # the env may be unusable after a panic
            record = {"seed": env.seed, "error": f"record() failed: {e}"}
        with open(self.panic_log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"panic": str(panic), "next_choices": picks, "record": record}) + "\n")
