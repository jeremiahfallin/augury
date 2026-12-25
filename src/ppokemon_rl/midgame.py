"""Mid-game starts (`--midgame-frac`): some training battles restart at turn 4-9 of a game their
slot played before.

`VecEnv` can't load a position into one slot, but a battle is exactly its seed, its teams and what
happened each round: both sides' choices, and the new seed every battle is given here. So each slot
notes those for the full games it plays, and a restarted game gets the same ones again up to the
chosen decision. The players take over there with new luck, and with everything revealed so far
already seen.

A game only restarts in the slot it was played in: a slot's species changes (`species_overrides`)
belong to the slot. Each game restarts at most once, and restarted games aren't saved.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import ppk_py

from .actions import MOVE_REQUEST, REQUEST_STATE
from .auxiliary import TURN

START_TURNS = (4, 9)  # where gen 8 loses its games against Hibiki
SAVED_PER_SLOT = 4  # so that a restarted game, which isn't saved, rarely leaves the slot without one

Archetypes = tuple[str | None, str | None]


@dataclass
class _Game:
    seed: str
    teams: list
    archetypes: Archetypes
    choices: list[np.ndarray] = field(default_factory=list)  # per round: both sides' action indices
    seeds: list[str] = field(default_factory=list)  # per round: the seed given before it
    starts: list[int] = field(default_factory=list)  # rounds to replay to reach each possible start


class MidgameStarts:
    """Notes the full games of a training `Arena`'s slots and restarts `frac` of new games from them."""

    def __init__(self, venv: ppk_py.VecEnv, archetypes: list[Archetypes], frac: float, rng: random.Random):
        n = len(archetypes)
        self.venv, self.frac, self.rng = venv, frac, rng
        self.midgame = np.zeros(n, dtype=bool)  # the slot's game was restarted
        self.replaying = np.zeros(n, dtype=bool)  # ... and hasn't reached its start yet
        self.saved: list[deque[_Game]] = [deque(maxlen=SAVED_PER_SLOT) for _ in range(n)]
        self._left = np.zeros(n, dtype=np.int64)  # rounds still to replay
        self._games = [self._note(i, a) for i, a in enumerate(archetypes)]

    def _note(self, i: int, archetypes: Archetypes) -> _Game:
        env = self.venv.env(i)
        return _Game(env.seed, env.teams, archetypes)

    def before_step(self, actions: np.ndarray) -> None:
        """Fill in the replayed battles' `actions`, note the full games' and reseed every battle."""
        seeds = [f"fast,{self.rng.getrandbits(64):016x}" for _ in self._games]
        for i in np.flatnonzero(self.replaying):
            g, at = self._games[i], -self._left[i]
            actions[2 * i:2 * i + 2], seeds[i] = g.choices[at], g.seeds[at]
        for i in np.flatnonzero(~self.midgame):
            self._games[i].choices.append(actions[2 * i:2 * i + 2].copy())
            self._games[i].seeds.append(seeds[i])
        self.venv.reseed_all(seeds)

    def after_step(self, obs: np.ndarray) -> None:
        self._left[self.replaying] -= 1
        self.replaying &= self._left > 0
        lo, hi = START_TURNS
        both_move = (obs[:, REQUEST_STATE] == MOVE_REQUEST).reshape(-1, 2).all(1)
        for i in np.flatnonzero(~self.midgame & both_move & (obs[::2, TURN] >= lo) & (obs[::2, TURN] <= hi)):
            self._games[i].starts.append(len(self._games[i].choices))

    def next_game(self, i: int, completed: bool, archetypes: Archetypes, pilots: Archetypes) -> Archetypes:
        """Slot `i`'s battle was just replaced by a full one; maybe replace that by a restarted game.

        `completed`: the old battle ended normally. `archetypes`: the new battle's teams. `pilots`:
        the teams its players specialize in. Returns the archetypes of the teams now in play."""
        old = self._games[i]
        if completed and old.starts and not self.midgame[i]:
            self.saved[i].append(old)
        self.midgame[i] = self.replaying[i] = False
        if self.saved[i] and self.rng.random() < self.frac:
            g = self.saved[i][-1]
            if all(p is None or p == a for p, a in zip(pilots, g.archetypes)):
                self.saved[i].pop()
                start = self.rng.choice(g.starts)
                g.choices, g.seeds = g.choices[:start], g.seeds[:start]
                self.venv.reset(i, g.seed, *g.teams)
                self._games[i], self._left[i] = g, start
                self.midgame[i] = self.replaying[i] = True
                return g.archetypes
        self._games[i] = self._note(i, archetypes)
        return archetypes
