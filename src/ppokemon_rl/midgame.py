"""Mid-game starts (`--midgame-frac`): some training battles restart at a mid-game or rare position
from a game their slot played before.

`VecEnv` can't load a position into one slot, but a battle is exactly its seed, its teams and what
happened each round: both sides' choices, and the new seed every battle is given here. So each slot
notes those for the full games it plays, and a restarted game gets the same ones again up to the
chosen decision. The players take over there with new luck, and with everything revealed so far
already seen.

With `--midgame-rare-frac` (default 0.75), completed full games that hit a rare tactical state
(close <=2-left endgame, Trick Room / pseudo-weather, Tailwind, Perish Song, or a >=+2 active stat
boost on turns 2-12) or where the learner lost a non-selfplay game are buffered separately and drawn
preferentially, jumping straight to the rare turn when available.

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
from .engine import active_dex_vocab
from .features import OWN_BASE, OWN_STRIDE

START_TURNS = (4, 9)  # standard mid-game window (where gen 8 loses its games against Hibiki)
RARE_TURNS = (2, 12)  # wider window for rare setups (T2-3 TR/TW/Perish/boost) and close endgames
SAVED_PER_SLOT = 4  # normal games kept per slot
RARE_PER_SLOT = 8  # rare / lost games kept per slot so normal games don't evict them

# Direct `obs` offsets from docs/OBSERVATION.md (v2):
_PSEUDO_WEATHER_COUNT = 58
_POKEMON_LEFT = 92
_SIDE_COND_COUNT = 93
_SIDE_COND_IDS = np.array([94 + 8 * k for k in range(8)], dtype=np.int64)
_ACTIVE_FLAG = np.array([OWN_BASE + OWN_STRIDE * k + 6 for k in (0, 1)], dtype=np.int64)
_ACTIVE_BOOSTS = np.array(
    [[OWN_BASE + OWN_STRIDE * k + 16 + b for b in range(5)] for k in (0, 1)], dtype=np.int64
)
_ACTIVE_VOL_COUNT = np.array([OWN_BASE + OWN_STRIDE * k + 52 for k in (0, 1)], dtype=np.int64)
_ACTIVE_VOL_IDS = np.array(
    [[OWN_BASE + OWN_STRIDE * k + 53 + 8 * j for j in range(16)] for k in (0, 1)], dtype=np.int64
)
_SC_RANGE = np.arange(8, dtype=np.int64)[None, :]
_VOL_RANGE = np.arange(16, dtype=np.int64)[None, None, :]

Archetypes = tuple[str | None, str | None]


def _resolve_rare_cond_ids() -> tuple[int | None, int | None]:
    """Resolve raw engine u16 condition IDs for `tailwind` and `perishsong` from active dex vocab."""
    try:
        conds = active_dex_vocab().get("conditions") or []
    except Exception:
        return None, None
    # `active_dex_vocab()` prepends "" at index 0; raw engine ids are 0-based (`index - 1`).
    tw = conds.index("tailwind") - 1 if "tailwind" in conds else None
    ps = conds.index("perishsong") - 1 if "perishsong" in conds else None
    return (tw if tw is not None and tw >= 0 else None), (ps if ps is not None and ps >= 0 else None)


def detect_rare_mask(
    obs: np.ndarray,
    cand_battles: np.ndarray,
    *,
    tailwind_id: int | None = None,
    perish_id: int | None = None,
) -> np.ndarray:
    """Return a boolean mask over `cand_battles` flagging rare tactical positions directly from `obs`:

    - close endgame (`pokemonLeft <= 2` on both sides, turn >= 3),
    - active pseudo-weather (Trick Room / Gravity / Magic Room / Wonder Room),
    - active Tailwind on either side,
    - active Perish Song volatile on any active Pokémon, or
    - any active Pokémon with a `>= +2` stage boost in Atk/Def/SpA/SpD/Spe.
    """
    m = len(cand_battles)
    if m == 0:
        return np.zeros(0, dtype=bool)
    rows = np.empty(2 * m, dtype=np.int64)
    rows[0::2] = 2 * cand_battles
    rows[1::2] = 2 * cand_battles + 1
    obs_c = obs[rows]

    turn = obs_c[0::2, TURN]
    left = obs_c[:, _POKEMON_LEFT].reshape(m, 2)
    rare = (turn >= 3) & (left[:, 0] <= 2) & (left[:, 1] <= 2)
    rare |= obs_c[0::2, _PSEUDO_WEATHER_COUNT] > 0

    active = obs_c[:, _ACTIVE_FLAG] > 0.5  # [2m, 2]
    boosts = obs_c[:, _ACTIVE_BOOSTS]  # [2m, 2, 5]
    has_boost = (active[:, :, None] & (boosts >= 2.0)).any(axis=(1, 2)).reshape(m, 2).any(axis=1)
    rare |= has_boost

    if tailwind_id is not None:
        sc_cnt = obs_c[:, _SIDE_COND_COUNT]
        sc_valid = _SC_RANGE < sc_cnt[:, None]
        has_tw = (sc_valid & (obs_c[:, _SIDE_COND_IDS] == tailwind_id)).any(axis=1).reshape(m, 2).any(axis=1)
        rare |= has_tw

    if perish_id is not None:
        vol_cnt = obs_c[:, _ACTIVE_VOL_COUNT]  # [2m, 2]
        vol_valid = active[:, :, None] & (_VOL_RANGE < vol_cnt[:, :, None])
        has_ps = (vol_valid & (obs_c[:, _ACTIVE_VOL_IDS] == perish_id)).any(axis=(1, 2)).reshape(m, 2).any(axis=1)
        rare |= has_ps

    return rare


@dataclass
class _Game:
    seed: str
    teams: list
    archetypes: Archetypes
    choices: list[np.ndarray] = field(default_factory=list)  # per round: both sides' action indices
    seeds: list[str] = field(default_factory=list)  # per round: the seed given before it
    starts: list[int] = field(default_factory=list)  # standard turn 4-9 starts
    rare_starts: list[int] = field(default_factory=list)  # tagged rare starts on turns 2-12


def _pop_matching(buf: deque[_Game], pilots: Archetypes) -> _Game | None:
    """Pop the newest buffered game compatible with `pilots`'s specialist archetypes."""
    for idx in range(len(buf) - 1, -1, -1):
        g = buf[idx]
        if all(p is None or p == a for p, a in zip(pilots, g.archetypes)):
            del buf[idx]
            return g
    return None


class MidgameStarts:
    """Notes the full games of a training `Arena`'s slots and restarts `frac` of new games from them."""

    def __init__(
        self,
        venv: ppk_py.VecEnv,
        archetypes: list[Archetypes],
        frac: float,
        rng: random.Random,
        *,
        rare_frac: float = 0.75,
    ):
        n = len(archetypes)
        self.venv, self.frac, self.rare_frac, self.rng = venv, frac, float(rare_frac), rng
        self.midgame = np.zeros(n, dtype=bool)  # the slot's game was restarted
        self.midgame_rare = np.zeros(n, dtype=bool)  # ... and came from a rare or lost-game start
        self.replaying = np.zeros(n, dtype=bool)  # ... and hasn't reached its start yet
        self.saved: list[deque[_Game]] = [deque(maxlen=SAVED_PER_SLOT) for _ in range(n)]
        self.saved_rare: list[deque[_Game]] = [deque(maxlen=RARE_PER_SLOT) for _ in range(n)]
        self._left = np.zeros(n, dtype=np.int64)  # rounds still to replay
        self._tailwind_id, self._perish_id = _resolve_rare_cond_ids()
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
        turn = obs[::2, TURN]
        eligible = ~self.midgame & both_move
        for i in np.flatnonzero(eligible & (turn >= lo) & (turn <= hi)):
            self._games[i].starts.append(len(self._games[i].choices))
        if self.rare_frac > 0.0:
            r_lo, r_hi = RARE_TURNS
            cand = np.flatnonzero(eligible & (turn >= r_lo) & (turn <= r_hi))
            if len(cand):
                is_rare = detect_rare_mask(
                    obs, cand, tailwind_id=self._tailwind_id, perish_id=self._perish_id,
                )
                for i in cand[is_rare]:
                    self._games[i].rare_starts.append(len(self._games[i].choices))

    def next_game(
        self,
        i: int,
        completed: bool,
        archetypes: Archetypes,
        pilots: Archetypes,
        *,
        learner_lost: bool = False,
    ) -> Archetypes:
        """Slot `i`'s battle was just replaced by a full one; maybe replace that by a restarted game.

        `completed`: the old battle ended normally. `archetypes`: the new battle's teams. `pilots`:
        the teams its players specialize in. `learner_lost`: learner lost a non-selfplay full game.
        Returns the archetypes of the teams now in play."""
        old = self._games[i]
        if completed and not self.midgame[i]:
            if self.rare_frac > 0.0 and (old.rare_starts or (learner_lost and old.starts)):
                self.saved_rare[i].append(old)
            elif old.starts:
                self.saved[i].append(old)
        self.midgame[i] = self.midgame_rare[i] = self.replaying[i] = False
        if (self.saved[i] or self.saved_rare[i]) and self.rng.random() < self.frac:
            prefer_rare = self.rare_frac > 0.0 and self.rng.random() < self.rare_frac
            order = (
                (self.saved_rare[i], self.saved[i])
                if prefer_rare
                else (self.saved[i], self.saved_rare[i])
            )
            for buf in order:
                if not buf:
                    continue
                g = _pop_matching(buf, pilots)
                if g is None:
                    continue
                use_rare = prefer_rare or not g.starts
                pool = g.rare_starts if (use_rare and g.rare_starts) else g.starts
                if not pool:
                    continue
                start = self.rng.choice(pool)
                g.choices, g.seeds = g.choices[:start], g.seeds[:start]
                self.venv.reset(i, g.seed, *g.teams)
                self._games[i], self._left[i] = g, start
                self.midgame[i] = self.replaying[i] = True
                self.midgame_rare[i] = bool(use_rare and (g.rare_starts or buf is self.saved_rare[i]))
                return g.archetypes
        self._games[i] = self._note(i, archetypes)
        return archetypes
