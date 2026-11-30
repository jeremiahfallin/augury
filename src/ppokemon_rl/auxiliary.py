"""Auxiliary heads: what the network predicts besides its policy and value.

Each target is read from the rollout, so it costs no extra battles. Each head is a linear
layer on the trunk, and its loss joins PPO's at weight `--aux-coef` (docs/DIRECTIONS.md,
direction 3; Jaxcalibur found the opponent-action head made its bot substantially stronger):

- `opp`: the opponent's choice in the same decision round, as a policy over the opponent's
  legal choices. Known when the opponent's choices were encoded (self-play and league
  battles, not against a built-in opponent) and it had a decision that round.
- `hp`: each Pokémon's HP change by the side's next decision, as a fraction of its maximum
  (the foe's from its displayed percentage).
- `faint`: whether each Pokémon has fainted by the next decision.
- `turns`: log(1 + turns until the battle ends), for battles that ended normally.
- `weather`, `terrain`: which one is up at the next decision (WEATHERS, TERRAINS, or other).

"The next decision" is the side's next decision in the same battle, or the battle's last
observation when there's none. Pokémon are matched between the two observations by team
index, because a switch reorders the slots. Under observation v2 (R07), unseen foe Pokémon
have `known == 0` and are masked out so they never collide with real team indices.
"""

from dataclasses import dataclass

import numpy as np
import ppk_py
import torch
from torch.nn import functional as F

from .actions import COMPONENTS, N_LOGITS, NULL
from .agent import choice_logits, pad_choices
from .features import (FOE_BASE, FOE_STRIDE, NO_ID, OWN_BASE, OWN_COUNT, OWN_STRIDE,
                       R07_FOE_BASE, R07_FOE_STRIDE, TEAM_SIZE)

TURN, WEATHER, TERRAIN = 0, 42, 50  # observation offsets
WEATHERS = ("", "sunnyday", "raindance", "sandstorm", "snowscape")
TERRAINS = ("", "electricterrain", "grassyterrain", "mistyterrain", "psychicterrain")
POKEMON = 2 * TEAM_SIZE

# Head name → output width. The opponent head scores choices like the policy head (NULL fixed at 0).
HEADS = {"opp": N_LOGITS - 1, "hp": POKEMON, "faint": POKEMON, "turns": 1,
         "weather": len(WEATHERS) + 1, "terrain": len(TERRAINS) + 1}
# Each loss's weight within the auxiliary loss, so that each is of order 0.1 to 1 once learning
# starts: HP changes are fractions, mostly 0, so their squared error is small.
WEIGHTS = {"opp": 1.0, "hp": 10.0, "faint": 1.0, "turns": 0.5, "weather": 1.0, "terrain": 1.0}


def parse_heads(spec: str) -> dict[str, int]:
    """`--aux`: "" (none), "all", or a comma-separated list of HEADS → {name: width}."""
    names = list(HEADS) if spec == "all" else [s for s in spec.split(",") if s]
    unknown = [n for n in names if n not in HEADS]
    if unknown:
        raise ValueError(f"unknown auxiliary heads {unknown}; the heads are {', '.join(HEADS)}")
    return {n: HEADS[n] for n in names}


class FieldNames:
    """Weather and terrain ids → classes: the name's place in WEATHERS / TERRAINS, or one past
    the end for any other. The vector holds engine ids, so the name of each id is read from
    the dict observation the first time it appears (`learn` or `learn_batch`)."""

    def __init__(self) -> None:
        self.classes = {WEATHER: {int(NO_ID): 0}, TERRAIN: {int(NO_ID): 0}}

    def learn(self, env: ppk_py.Env, side: int, obs: np.ndarray) -> None:
        if int(obs[WEATHER]) in self.classes[WEATHER] and int(obs[TERRAIN]) in self.classes[TERRAIN]:
            return
        field = env.observation(side)["field"]
        for at, key, names in ((WEATHER, "weather", WEATHERS), (TERRAIN, "terrain", TERRAINS)):
            name = field[key]
            self.classes[at].setdefault(int(obs[at]), names.index(name) if name in names else len(names))

    def learn_batch(self, venv: ppk_py.VecEnv, obs: np.ndarray) -> None:
        """Scan a `[2n, OBS_LEN]` batch and only query `venv.env(i).observation(s)` on the rare
        first appearance of an unknown weather or terrain condition id."""
        live = obs[:, OWN_COUNT] > 0  # skip zeroed built-in or quarantined rows
        if not live.any():
            return
        for at, key, names in ((WEATHER, "weather", WEATHERS), (TERRAIN, "terrain", TERRAINS)):
            known = self.classes[at]
            vals = obs[:, at]
            for cid in np.unique(vals[live]).astype(np.int64):
                c = int(cid)
                if c in known:
                    continue
                row = int(np.flatnonzero(live & (vals == c))[0])
                field = venv.env(row // 2).observation(row % 2)["field"]
                name = field[key]
                known[c] = names.index(name) if name in names else len(names)

    def classify(self, at: int, obs: np.ndarray) -> np.ndarray:
        """The class at offset `at` of each observation [N, OBS_LEN]; -1 for an id not learned."""
        known = self.classes[at]
        return np.array([known.get(int(i), -1) for i in obs[:, at]], dtype=np.int64)


_K = np.arange(TEAM_SIZE)
_OWN = OWN_BASE + OWN_STRIDE * _K
_FOE = FOE_BASE + FOE_STRIDE * _K
_FOE_KNOWN = R07_FOE_BASE + R07_FOE_STRIDE * _K
_SAME_SIDE = np.kron(np.eye(2, dtype=bool), np.ones((TEAM_SIZE, TEAM_SIZE), dtype=bool))  # [12, 12]


def pokemon(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Each observation's 12 Pokémon (own, then foe, in slot order): team index, HP fraction,
    fainted, present; each [N, 12]."""
    own_present = _K < obs[:, OWN_COUNT, None]
    foe_present = obs[:, _FOE_KNOWN] > 0  # R07: unseen foe slots are all-zero with known == 0
    present = np.concatenate([own_present, foe_present], 1)
    index = np.concatenate([obs[:, _OWN], obs[:, _FOE]], 1)  # teamIndex is at +0 in both strides
    hp = np.concatenate([obs[:, _OWN + 3] / np.maximum(obs[:, _OWN + 4], 1), obs[:, _FOE + 5] / 100], 1)
    fainted = np.concatenate([obs[:, _OWN + 5], obs[:, _FOE + 4]], 1) > 0
    return index, hp, fainted, present


def pokemon_targets(now: np.ndarray, nxt: np.ndarray, has_next: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """HP change and fainted-by-then per Pokémon from `now` to `nxt` [N, OBS_LEN], plus where
    they're known: the Pokémon is present and not fainted now, and found in `nxt`."""
    i0, hp0, f0, p0 = pokemon(now)
    i1, hp1, f1, p1 = pokemon(nxt)
    same = (i0[:, :, None] == i1[:, None, :]) & p1[:, None, :] & _SAME_SIDE  # [N, 12 now, 12 next]
    # Require a unique match (count == 1): under Illusion a disguised foe shares teamIndex with the copy.
    unique = same.sum(-1) == 1
    hp_next = (same * hp1[:, None, :]).sum(-1)
    faint = (same & f1[:, None, :]).any(-1)
    mask = p0 & ~f0 & unique & has_next[:, None]
    return np.where(mask, hp_next - hp0, 0.0).astype(np.float32), faint.astype(np.float32), mask


@dataclass
class Targets:
    """Auxiliary targets for each decision of a rollout; an unknown target is -1, NaN or masked."""

    opp_comps: np.ndarray  # [N, L, COMPONENTS]: the opponent's legal choices that round
    opp_n: np.ndarray  # [N] how many
    opp_action: np.ndarray  # [N] which it chose; -1 when unknown
    hp: np.ndarray  # [N, 12]
    faint: np.ndarray  # [N, 12]
    pokemon_mask: np.ndarray  # [N, 12] where hp and faint are known
    turns: np.ndarray  # [N] log(1 + turns left); NaN when unknown
    weather: np.ndarray  # [N] class at the next decision; -1 when unknown
    terrain: np.ndarray

    def to(self, device) -> dict[str, torch.Tensor]:
        return {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in vars(self).items()}


def targets(roll, field: FieldNames) -> Targets:
    """The targets for a nonempty `ppo.Rollout`. It holds, besides each decision's observation and its
    trajectory links: `opp` (the opponent's encoded choices and pick that round, or None),
    `last_obs` (decision → the battle's observation after it, for a decision with no later
    one in its trajectory) and `end_turn` (a normally ended trajectory's last decision → the
    battle's final turn)."""
    n = len(roll)
    obs = np.stack(roll.obs)
    nxt_index = np.asarray(roll.next)
    nxt = np.zeros_like(obs)
    has_next = nxt_index >= 0
    nxt[has_next] = obs[nxt_index[has_next]]
    for t, o in roll.last_obs.items():
        nxt[t], has_next[t] = o, True
    hp, faint, mask = pokemon_targets(obs, nxt, has_next)

    end = np.full(n, np.nan)
    for t in reversed(range(n)):  # a trajectory's links point forward
        if t in roll.end_turn:
            end[t] = roll.end_turn[t]
        elif nxt_index[t] >= 0:
            end[t] = end[nxt_index[t]]
    turns = np.log1p(np.maximum(end - obs[:, TURN], 0)).astype(np.float32)

    weather = np.where(has_next, field.classify(WEATHER, nxt), -1)
    terrain = np.where(has_next, field.classify(TERRAIN, nxt), -1)

    none = np.full((1, COMPONENTS), NULL, dtype=np.int16)  # a placeholder where the choice is unknown
    opp_comps, opp_n = pad_choices([o[0] if o is not None else none for o in roll.opp])
    opp_action = np.array([o[1] if o is not None else -1 for o in roll.opp], dtype=np.int64)
    return Targets(opp_comps, opp_n, opp_action, hp, faint, mask, turns, weather, terrain)


def losses(out: dict[str, torch.Tensor], tg: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Each head's loss on a minibatch (`out` from `agent(obs, aux=True)`, `tg` from
    `Targets.to` indexed by the minibatch), skipping a head with no known target in it. Also
    `opp_acc`, how often the opponent's likeliest choice was its pick (not a loss)."""
    res = {}
    if "opp" in out and (known := tg["opp_action"] >= 0).any():
        n = tg["opp_n"][known]
        logits = F.pad(out["opp"][known], (0, 1))
        scores = choice_logits(logits, tg["opp_comps"][known, :int(n.max())], n)
        res["opp"] = F.cross_entropy(scores, tg["opp_action"][known])
        res["opp_acc"] = (scores.argmax(1) == tg["opp_action"][known]).float().mean().detach()
    mask = tg["pokemon_mask"].float()
    if mask.any():
        count = mask.sum()
        if "hp" in out:
            res["hp"] = ((out["hp"] - tg["hp"]).pow(2) * mask).sum() / count
        if "faint" in out:
            bce = F.binary_cross_entropy_with_logits(out["faint"], tg["faint"], reduction="none")
            res["faint"] = (bce * mask).sum() / count
    if "turns" in out and (known := torch.isfinite(tg["turns"])).any():
        res["turns"] = (out["turns"].squeeze(-1)[known] - tg["turns"][known]).pow(2).mean()
    for key in ("weather", "terrain"):
        if key in out and (tg[key] >= 0).any():
            res[key] = F.cross_entropy(out[key], tg[key], ignore_index=-1)
    return res


def total(res: dict[str, torch.Tensor]) -> torch.Tensor:
    return sum(WEIGHTS[k] * v for k, v in res.items() if k in WEIGHTS)
