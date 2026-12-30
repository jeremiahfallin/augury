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
from .agent import choice_logits
from .features import (
    FOE_BASE,
    FOE_STRIDE,
    NO_ID,
    OWN_BASE,
    OWN_COUNT,
    OWN_STRIDE,
    R07_FOE_BASE,
    R07_FOE_STRIDE,
    TEAM_SIZE,
)

TURN, WEATHER, TERRAIN = 0, 42, 50  # observation offsets
WEATHERS = ("", "sunnyday", "raindance", "sandstorm", "snowscape")
TERRAINS = ("", "electricterrain", "grassyterrain", "mistyterrain", "psychicterrain")
POKEMON = 2 * TEAM_SIZE

# Head name → output width. The opponent head scores choices like the policy head (NULL fixed at 0).
HEADS = {"opp": N_LOGITS - 1, "hp": POKEMON, "faint": POKEMON, "turns": 1,
         "weather": len(WEATHERS) + 1, "terrain": len(TERRAINS) + 1}
# Optional Closed Team Sheet (CTS) set-inference heads reading off the 6 foe Pokémon tokens:
CTS_HEADS = {
    "foe_item": int(ppk_py.ITEM_VOCAB),
    "foe_ability": int(ppk_py.ABILITY_VOCAB),
    "foe_moves": int(ppk_py.MOVE_VOCAB),
}
# Optional KataGo-style terminal outcome heads (end-of-battle survival, final HP, final HP margin):
TERMINAL_HEADS = {
    "alive_end": POKEMON,
    "hp_end": POKEMON,
    "hp_margin": 1,
}
# Optional JEPAfish-style 1-turn value-volatility head: predicts expected |p_{t+1} - p_t| in [0, 1].
VOLATILITY_HEADS = {
    "volatility": 1,
}
ALL_HEADS = {**HEADS, **CTS_HEADS, **TERMINAL_HEADS, **VOLATILITY_HEADS}
# Each loss's weight within the auxiliary loss, so that each is of order 0.1 to 1 once learning
# starts: HP changes are fractions, mostly 0, so their squared error is small.
WEIGHTS = {
    "opp": 1.0, "hp": 10.0, "faint": 1.0, "turns": 0.5, "weather": 1.0, "terrain": 1.0,
    "foe_item": 1.0, "foe_ability": 1.0, "foe_moves": 1.0,
    "alive_end": 0.5, "hp_end": 3.0, "hp_margin": 1.0,
    "volatility": 4.0,
}


def parse_heads(spec: str) -> dict[str, int]:
    """`--aux`: "" (none), "all", "cts", "terminal", "volatility"/"vol", or comma-separated ALL_HEADS → {name: width}."""
    out: dict[str, int] = {}
    for tok in (s.strip() for s in spec.split(",") if s.strip()):
        if tok == "all":
            out.update(HEADS)
        elif tok == "cts":
            out.update(CTS_HEADS)
        elif tok == "terminal":
            out.update(TERMINAL_HEADS)
        elif tok in ("vol", "volatility"):
            out.update(VOLATILITY_HEADS)
        elif tok in ALL_HEADS:
            out[tok] = ALL_HEADS[tok]
        else:
            raise ValueError(
                f"unknown auxiliary head {tok!r}; choices are all, cts, terminal, volatility, {', '.join(ALL_HEADS)}"
            )
    return out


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
        return self.classify_col(at, obs[:, at])

    def classify_col(self, at: int, col: np.ndarray) -> np.ndarray:
        """Vectorized classification of a 1-D condition-ID column `[N]` using learned classes."""
        known = self.classes[at]
        vals = col.astype(np.int64, copy=False)
        out = np.full(len(vals), -1, dtype=np.int64)
        for cid, cls in known.items():
            out[vals == cid] = cls
        return out


_K = np.arange(TEAM_SIZE)
_OWN = OWN_BASE + OWN_STRIDE * _K
_FOE = FOE_BASE + FOE_STRIDE * _K
_FOE_KNOWN = R07_FOE_BASE + R07_FOE_STRIDE * _K
_SAME_SIDE = np.kron(np.eye(2, dtype=bool), np.ones((TEAM_SIZE, TEAM_SIZE), dtype=bool))  # [12, 12]

# Compact 52-column subset of `OBS_LEN` read by `targets()` (avoids copying ~1,500-col obs arrays).
_AUX_COLS = np.concatenate([
    np.array([TURN, WEATHER, TERRAIN, OWN_COUNT], dtype=np.int64),
    _OWN, _OWN + 3, _OWN + 4, _OWN + 5,
    _FOE, _FOE + 4, _FOE + 5,
    _FOE_KNOWN,
])
_C_TURN, _C_WEATHER, _C_TERRAIN, _C_OWN_COUNT = 0, 1, 2, 3
_C_OWN_IDX = slice(4, 10)
_C_OWN_HP = slice(10, 16)
_C_OWN_MAXHP = slice(16, 22)
_C_OWN_FAINT = slice(22, 28)
_C_FOE_IDX = slice(28, 34)
_C_FOE_FAINT = slice(34, 40)
_C_FOE_HP = slice(40, 46)
_C_FOE_KNOWN = slice(46, 52)


def _pokemon_compact(obs_c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    own_present = _K < obs_c[:, _C_OWN_COUNT, None]
    foe_present = obs_c[:, _C_FOE_KNOWN] > 0
    present = np.concatenate([own_present, foe_present], 1)
    index = np.concatenate([obs_c[:, _C_OWN_IDX], obs_c[:, _C_FOE_IDX]], 1)
    hp = np.concatenate([
        obs_c[:, _C_OWN_HP] / np.maximum(obs_c[:, _C_OWN_MAXHP], 1),
        obs_c[:, _C_FOE_HP] / 100,
    ], 1)
    fainted = np.concatenate([obs_c[:, _C_OWN_FAINT], obs_c[:, _C_FOE_FAINT]], 1) > 0
    return index, hp, fainted, present


def _pokemon_targets_from_parts(
    i0: np.ndarray, hp0: np.ndarray, f0: np.ndarray, p0: np.ndarray,
    i1: np.ndarray, hp1: np.ndarray, f1: np.ndarray, p1: np.ndarray,
    has_next: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    same = (i0[:, :, None] == i1[:, None, :]) & p1[:, None, :] & _SAME_SIDE  # [N, 12 now, 12 next]
    # Require a unique match (count == 1): under Illusion a disguised foe shares teamIndex with the copy.
    unique = same.sum(-1) == 1
    hp_next = (same * hp1[:, None, :]).sum(-1)
    faint = (same & f1[:, None, :]).any(-1)
    mask = p0 & ~f0 & unique & has_next[:, None]
    return np.where(mask, hp_next - hp0, 0.0).astype(np.float32), faint.astype(np.float32), mask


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
    foe_item: np.ndarray | None = None        # [N, 6] int64 (+1, 0=none)
    foe_ability: np.ndarray | None = None     # [N, 6] int64 (+1, 0=none)
    foe_moves: np.ndarray | None = None       # [N, 6, 4] int64 (+1, 0=none)
    foe_known: np.ndarray | None = None       # [N, 6] bool
    foe_unrev_item: np.ndarray | None = None  # [N, 6] bool
    foe_unrev_ability: np.ndarray | None = None  # [N, 6] bool
    alive_end: np.ndarray | None = None       # [N, 12] float32 (1=alive at battle end, 0=fainted)
    hp_end: np.ndarray | None = None          # [N, 12] float32 (final HP fraction [0, 1])
    term_mask: np.ndarray | None = None       # [N, 12] bool (present & alive now, uniquely matched at normal end)
    hp_margin: np.ndarray | None = None       # [N] float32 (final HP sum diff / brought_count in [-1, 1]; NaN if unknown)
    volatility: np.ndarray | None = None      # [N] float32 (|p_{t+1} - p_t| = |v_next - v_now| / 2 in [0, 1]; NaN if unknown)

    def slice_rows(self, idx: np.ndarray) -> "Targets":
        return Targets(
            self.opp_comps[idx],
            self.opp_n[idx],
            self.opp_action[idx],
            self.hp[idx],
            self.faint[idx],
            self.pokemon_mask[idx],
            self.turns[idx],
            self.weather[idx],
            self.terrain[idx],
            foe_item=self.foe_item[idx] if self.foe_item is not None else None,
            foe_ability=self.foe_ability[idx] if self.foe_ability is not None else None,
            foe_moves=self.foe_moves[idx] if self.foe_moves is not None else None,
            foe_known=self.foe_known[idx] if self.foe_known is not None else None,
            foe_unrev_item=self.foe_unrev_item[idx] if self.foe_unrev_item is not None else None,
            foe_unrev_ability=self.foe_unrev_ability[idx] if self.foe_unrev_ability is not None else None,
            alive_end=self.alive_end[idx] if self.alive_end is not None else None,
            hp_end=self.hp_end[idx] if self.hp_end is not None else None,
            term_mask=self.term_mask[idx] if self.term_mask is not None else None,
            hp_margin=self.hp_margin[idx] if self.hp_margin is not None else None,
            volatility=self.volatility[idx] if self.volatility is not None else None,
        )

    def valid_totals(self) -> dict[str, float]:
        """Full-rollout valid denominator totals for unbiased Horvitz-Thompson weighting."""
        totals: dict[str, float] = {
            "opp": float((self.opp_action >= 0).sum()),
            "pokemon_mask": float(self.pokemon_mask.sum()),
            "turns": float(np.isfinite(self.turns).sum()),
            "weather": float((self.weather >= 0).sum()),
            "terrain": float((self.terrain >= 0).sum()),
        }
        if self.term_mask is not None:
            totals["term_mask"] = float(self.term_mask.sum())
        if self.hp_margin is not None:
            totals["hp_margin"] = float(np.isfinite(self.hp_margin).sum())
        if self.volatility is not None:
            totals["volatility"] = float(np.isfinite(self.volatility).sum())
        if self.foe_known is not None:
            fk = self.foe_known
            totals["foe_moves"] = float(fk.sum())
            if self.foe_item is not None:
                unrev_it = self.foe_unrev_item if self.foe_unrev_item is not None else fk
                totals["foe_item"] = float(np.where(unrev_it & fk, 2.0, np.where(fk, 0.5, 0.0)).sum())
            if self.foe_ability is not None:
                unrev_ab = self.foe_unrev_ability if self.foe_unrev_ability is not None else fk
                totals["foe_ability"] = float(np.where(unrev_ab & fk, 2.0, np.where(fk, 0.5, 0.0)).sum())
        return totals

    def to(self, device) -> dict[str, torch.Tensor]:
        return {
            k: torch.from_numpy(np.ascontiguousarray(v)).to(device)
            for k, v in vars(self).items()
            if v is not None
        }


def targets(roll, field: FieldNames) -> Targets:
    """The targets for a nonempty `ppo.Rollout`. It holds, besides each decision's observation and its
    trajectory links: `opp` (the opponent's encoded choices and pick that round, or None),
    `last_obs` (decision → the battle's observation after it, for a decision with no later
    one in its trajectory) and `end_turn` (a normally ended trajectory's last decision → the
    battle's final turn)."""
    n = len(roll)
    if hasattr(roll.obs, "extract_cols"):
        obs_c = roll.obs.extract_cols(_AUX_COLS)
    else:
        obs_c = np.stack(roll.obs)[:, _AUX_COLS]
    nxt_index = np.asarray(roll.next)
    nxt_c = np.zeros_like(obs_c)
    has_next = nxt_index >= 0
    nxt_c[has_next] = obs_c[nxt_index[has_next]]
    if roll.last_obs:
        last_idx = np.fromiter(roll.last_obs.keys(), dtype=np.int64, count=len(roll.last_obs))
        last_vals = np.stack([o[_AUX_COLS] for o in roll.last_obs.values()])
        nxt_c[last_idx] = last_vals
        has_next[last_idx] = True
    i0, hp0, f0, p0 = _pokemon_compact(obs_c)
    hp, faint, mask = _pokemon_targets_from_parts(i0, hp0, f0, p0, *_pokemon_compact(nxt_c), has_next)

    end = np.full(n, np.nan)
    term_idx = np.full(n, -1, dtype=np.int64)
    for t in reversed(range(n)):  # a trajectory's links point forward
        if t in roll.end_turn:
            end[t] = roll.end_turn[t]
            if t in roll.last_obs:
                term_idx[t] = t
        elif nxt_index[t] >= 0:
            end[t] = end[nxt_index[t]]
            term_idx[t] = term_idx[nxt_index[t]]
    turns = np.log1p(np.maximum(end - obs_c[:, _C_TURN], 0)).astype(np.float32)

    has_term = term_idx >= 0
    alive_end = np.zeros((n, POKEMON), dtype=np.float32)
    hp_end = np.zeros((n, POKEMON), dtype=np.float32)
    term_mask = np.zeros((n, POKEMON), dtype=bool)
    hp_margin = np.full(n, np.nan, dtype=np.float32)
    if has_term.any():
        term_obs_c = np.zeros_like(obs_c)
        term_obs_c[has_term] = nxt_c[term_idx[has_term]]
        i_e, hp_e, f_e, p_e = _pokemon_compact(term_obs_c)
        same_e = (i0[:, :, None] == i_e[:, None, :]) & p_e[:, None, :] & _SAME_SIDE
        unique_e = same_e.sum(-1) == 1
        term_mask = p0 & ~f0 & unique_e & has_term[:, None]
        alive_bool = (same_e & ~f_e[:, None, :]).any(-1)
        hp_e_matched = (same_e * np.where(f_e, 0.0, hp_e)[:, None, :]).sum(-1)
        alive_end = np.where(term_mask, alive_bool.astype(np.float32), 0.0)
        hp_end = np.where(term_mask, np.clip(hp_e_matched, 0.0, 1.0), 0.0).astype(np.float32)
        own_cnt = np.maximum(term_obs_c[:, _C_OWN_COUNT], 1.0)
        own_hp_sum = np.where(p_e[:, :TEAM_SIZE] & ~f_e[:, :TEAM_SIZE], hp_e[:, :TEAM_SIZE], 0.0).sum(1)
        foe_faint_cnt = (p_e[:, TEAM_SIZE:] & f_e[:, TEAM_SIZE:]).sum(1)
        foe_alive_cnt = (p_e[:, TEAM_SIZE:] & ~f_e[:, TEAM_SIZE:]).sum(1)
        foe_unseen_alive = np.maximum(own_cnt - foe_faint_cnt - foe_alive_cnt, 0.0)
        foe_hp_sum = np.where(p_e[:, TEAM_SIZE:] & ~f_e[:, TEAM_SIZE:], hp_e[:, TEAM_SIZE:], 0.0).sum(1) + foe_unseen_alive
        margin_val = np.clip((own_hp_sum - foe_hp_sum) / own_cnt, -1.0, 1.0).astype(np.float32)
        hp_margin = np.where(has_term, margin_val, np.nan).astype(np.float32)

    weather = np.where(has_next, field.classify_col(WEATHER, nxt_c[:, _C_WEATHER]), -1)
    terrain = np.where(has_next, field.classify_col(TERRAIN, nxt_c[:, _C_TERRAIN]), -1)

    # JEPAfish-style 1-turn value volatility: |p_{t+1} - p_t| = |v_next - v_now| / 2 in [0, 1].
    volatility = np.full(n, np.nan, dtype=np.float32)
    if len(roll.value) == n:
        vals_v = np.asarray(roll.value, dtype=np.float32)
        v_next = np.full(n, np.nan, dtype=np.float32)
        has_nxt_dec = nxt_index >= 0
        if has_nxt_dec.any():
            v_next[has_nxt_dec] = vals_v[nxt_index[has_nxt_dec]]
        done_arr = np.asarray(roll.done, dtype=bool)
        rew_arr = np.asarray(roll.reward, dtype=np.float32)
        boot_arr = np.asarray(roll.bootstrap, dtype=np.float32)
        for t in range(n):
            if has_nxt_dec[t]:
                continue
            if done_arr[t]:
                if t in roll.end_turn:
                    v_next[t] = float(np.clip(rew_arr[t], -1.0, 1.0))
            elif t in roll.last_obs:
                v_next[t] = float(np.clip(boot_arr[t], -1.0, 1.0))
        valid_v = np.isfinite(v_next) & np.isfinite(vals_v)
        volatility[valid_v] = np.clip(np.abs(v_next[valid_v] - vals_v[valid_v]) * 0.5, 0.0, 1.0)

    opp_n = np.ones(n, dtype=np.int64)
    opp_action = np.full(n, -1, dtype=np.int64)
    max_opp = 1
    for i, o in enumerate(roll.opp):
        if o is not None:
            L = len(o[0])
            opp_n[i] = L
            opp_action[i] = o[1]
            if L > max_opp:
                max_opp = L
    opp_comps = np.full((n, max_opp, COMPONENTS), NULL, dtype=np.int16)
    for i, o in enumerate(roll.opp):
        if o is not None:
            c = o[0]
            opp_comps[i, :len(c)] = c

    cts_list = getattr(roll, "cts_gt", None)
    if cts_list and len(cts_list) == n:
        if hasattr(cts_list, "to_batch"):
            cb = cts_list.to_batch()
            foe_item = cb.foe_item.astype(np.int64, copy=False)
            foe_ability = cb.foe_ability.astype(np.int64, copy=False)
            foe_moves = cb.foe_moves.astype(np.int64, copy=False)
            foe_known = cb.foe_known.astype(bool, copy=False)
            foe_unrev_item = cb.unrev_item.astype(bool, copy=False)
            foe_unrev_ability = cb.unrev_ability.astype(bool, copy=False)
        else:
            foe_item = np.stack([c[0] for c in cts_list]).astype(np.int64)
            foe_ability = np.stack([c[1] for c in cts_list]).astype(np.int64)
            foe_moves = np.stack([c[2] for c in cts_list]).astype(np.int64)
            foe_known = np.stack([c[3] for c in cts_list]).astype(bool)
            foe_unrev_item = np.stack([c[4] for c in cts_list]).astype(bool)
            foe_unrev_ability = np.stack([c[5] for c in cts_list]).astype(bool)
    else:
        foe_item = foe_ability = foe_moves = foe_known = foe_unrev_item = foe_unrev_ability = None

    return Targets(
        opp_comps, opp_n, opp_action, hp, faint, mask, turns, weather, terrain,
        foe_item=foe_item, foe_ability=foe_ability, foe_moves=foe_moves,
        foe_known=foe_known, foe_unrev_item=foe_unrev_item, foe_unrev_ability=foe_unrev_ability,
        alive_end=alive_end, hp_end=hp_end, term_mask=term_mask, hp_margin=hp_margin,
        volatility=volatility,
    )


def losses(
    out: dict[str, torch.Tensor],
    tg: dict[str, torch.Tensor],
    *,
    row_weights: torch.Tensor | None = None,
    denom_scale: float = 1.0,
    full_totals: dict[str, float] | None = None,
) -> dict[str, torch.Tensor]:
    """Each head's loss on a minibatch (`out` from `agent(obs, aux=True)`, `tg` from
    `Targets.to` indexed by the minibatch), skipping a head with no known target in it. Also
    `opp_acc`, how often the opponent's likeliest choice was its pick (not a loss).

    When `row_weights` (`[B]`) and `full_totals` are supplied (Horvitz-Thompson subsampling),
    each per-row loss is weighted by `row_weights` and divided by `full_totals[head] * denom_scale`
    (`denom_scale = m_mb / M`) so gradients remain strictly unbiased estimators of the full rollout.
    """
    use_ht = row_weights is not None
    if use_ht and full_totals is None:
        raise ValueError("auxiliary.losses with row_weights requires full_totals")
    res = {}
    if "opp" in out and (known := tg["opp_action"] >= 0).any():
        n = tg["opp_n"][known]
        logits = F.pad(out["opp"][known], (0, 1))
        scores = choice_logits(logits, tg["opp_comps"][known, :int(n.max())], n)
        if use_ht:
            assert row_weights is not None and full_totals is not None
            ce_opp = F.cross_entropy(scores, tg["opp_action"][known], reduction="none")
            denom = full_totals["opp"] * denom_scale
            if denom > 0.0:
                res["opp"] = (ce_opp * row_weights[known]).sum() / denom
            w_opp = row_weights[known]
            res["opp_acc"] = (
                ((scores.argmax(1) == tg["opp_action"][known]).float() * w_opp).sum() / w_opp.sum().clamp_min(1e-8)
            ).detach()
        else:
            res["opp"] = F.cross_entropy(scores, tg["opp_action"][known])
            res["opp_acc"] = (scores.argmax(1) == tg["opp_action"][known]).float().mean().detach()
    mask = tg["pokemon_mask"].float()
    if mask.any():
        if use_ht:
            assert row_weights is not None and full_totals is not None
            w_mask = mask * row_weights.unsqueeze(1)
            denom = full_totals["pokemon_mask"] * denom_scale
            if denom > 0.0:
                if "hp" in out:
                    res["hp"] = ((out["hp"] - tg["hp"]).pow(2) * w_mask).sum() / denom
                if "faint" in out:
                    bce = F.binary_cross_entropy_with_logits(out["faint"], tg["faint"], reduction="none")
                    res["faint"] = (bce * w_mask).sum() / denom
        else:
            count = mask.sum()
            if "hp" in out:
                res["hp"] = ((out["hp"] - tg["hp"]).pow(2) * mask).sum() / count
            if "faint" in out:
                bce = F.binary_cross_entropy_with_logits(out["faint"], tg["faint"], reduction="none")
                res["faint"] = (bce * mask).sum() / count
    if "turns" in out and (known := torch.isfinite(tg["turns"])).any():
        se = (out["turns"].squeeze(-1)[known] - tg["turns"][known]).pow(2)
        if use_ht:
            assert row_weights is not None and full_totals is not None
            denom = full_totals["turns"] * denom_scale
            if denom > 0.0:
                res["turns"] = (se * row_weights[known]).sum() / denom
        else:
            res["turns"] = se.mean()
    for key in ("weather", "terrain"):
        if key in out and (known := tg[key] >= 0).any():
            if use_ht:
                assert row_weights is not None and full_totals is not None
                ce_k = F.cross_entropy(out[key][known], tg[key][known], reduction="none")
                denom = full_totals[key] * denom_scale
                if denom > 0.0:
                    res[key] = (ce_k * row_weights[known]).sum() / denom
            else:
                res[key] = F.cross_entropy(out[key], tg[key], ignore_index=-1)

    if "term_mask" in tg and (tmask := tg["term_mask"].float()).any():
        if use_ht:
            assert row_weights is not None and full_totals is not None
            w_tmask = tmask * row_weights.unsqueeze(1)
            denom = full_totals.get("term_mask", 0.0) * denom_scale
            if denom > 0.0:
                if "alive_end" in out and "alive_end" in tg:
                    bce_a = F.binary_cross_entropy_with_logits(out["alive_end"], tg["alive_end"], reduction="none")
                    res["alive_end"] = (bce_a * w_tmask).sum() / denom
                if "hp_end" in out and "hp_end" in tg:
                    pred_he = torch.sigmoid(out["hp_end"])
                    res["hp_end"] = ((pred_he - tg["hp_end"]).pow(2) * w_tmask).sum() / denom
        else:
            tcount = tmask.sum()
            if "alive_end" in out and "alive_end" in tg:
                bce_a = F.binary_cross_entropy_with_logits(out["alive_end"], tg["alive_end"], reduction="none")
                res["alive_end"] = (bce_a * tmask).sum() / tcount
            if "hp_end" in out and "hp_end" in tg:
                pred_he = torch.sigmoid(out["hp_end"])
                res["hp_end"] = ((pred_he - tg["hp_end"]).pow(2) * tmask).sum() / tcount
    if "hp_margin" in out and "hp_margin" in tg and (known := torch.isfinite(tg["hp_margin"])).any():
        pred_hm = torch.tanh(out["hp_margin"].squeeze(-1)[known])
        se_hm = (pred_hm - tg["hp_margin"][known]).pow(2)
        if use_ht:
            assert row_weights is not None and full_totals is not None
            denom = full_totals.get("hp_margin", 0.0) * denom_scale
            if denom > 0.0:
                res["hp_margin"] = (se_hm * row_weights[known]).sum() / denom
        else:
            res["hp_margin"] = se_hm.mean()

    if "volatility" in out and "volatility" in tg and (known := torch.isfinite(tg["volatility"])).any():
        pred_vol = torch.sigmoid(out["volatility"].squeeze(-1)[known])
        tgt_vol = tg["volatility"][known]
        se_vol = (pred_vol - tgt_vol).pow(2)
        ae_vol = (pred_vol - tgt_vol).abs()
        if use_ht:
            assert row_weights is not None and full_totals is not None
            denom = full_totals.get("volatility", 0.0) * denom_scale
            if denom > 0.0:
                res["volatility"] = (se_vol * row_weights[known]).sum() / denom
            w_vol = row_weights[known]
            res["volatility_mae"] = ((ae_vol * w_vol).sum() / w_vol.sum().clamp_min(1e-8)).detach()
        else:
            res["volatility"] = se_vol.mean()
            res["volatility_mae"] = ae_vol.mean().detach()

    # CTS set-inference auxiliary heads (only active when both head and CTS targets are present)
    if "foe_known" in tg and tg["foe_known"].any():
        fk = tg["foe_known"]  # [B, 6] bool
        if "foe_item" in out and "foe_item" in tg:
            logits_it = out["foe_item"]  # [B, 6, ITEM_VOCAB]
            y_it = tg["foe_item"].clamp(0, logits_it.shape[-1] - 1)
            ce_it = F.cross_entropy(logits_it.reshape(-1, logits_it.shape[-1]), y_it.reshape(-1), reduction="none").reshape_as(y_it)
            unrev_it = tg["foe_unrev_item"] if "foe_unrev_item" in tg else fk
            w_it = torch.where(unrev_it & fk, 2.0, torch.where(fk, 0.5, 0.0))
            if w_it.sum() > 0:
                if use_ht:
                    assert row_weights is not None and full_totals is not None
                    denom = full_totals.get("foe_item", 0.0) * denom_scale
                    if denom > 0.0:
                        res["foe_item"] = (ce_it * w_it * row_weights.unsqueeze(1)).sum() / denom
                else:
                    res["foe_item"] = (ce_it * w_it).sum() / w_it.sum()
                eval_m = (unrev_it & fk) if (unrev_it & fk).any() else fk
                res["foe_item_acc"] = (logits_it.argmax(-1)[eval_m] == y_it[eval_m]).float().mean().detach()
        if "foe_ability" in out and "foe_ability" in tg:
            logits_ab = out["foe_ability"]  # [B, 6, ABILITY_VOCAB]
            y_ab = tg["foe_ability"].clamp(0, logits_ab.shape[-1] - 1)
            ce_ab = F.cross_entropy(logits_ab.reshape(-1, logits_ab.shape[-1]), y_ab.reshape(-1), reduction="none").reshape_as(y_ab)
            unrev_ab = tg["foe_unrev_ability"] if "foe_unrev_ability" in tg else fk
            w_ab = torch.where(unrev_ab & fk, 2.0, torch.where(fk, 0.5, 0.0))
            if w_ab.sum() > 0:
                if use_ht:
                    assert row_weights is not None and full_totals is not None
                    denom = full_totals.get("foe_ability", 0.0) * denom_scale
                    if denom > 0.0:
                        res["foe_ability"] = (ce_ab * w_ab * row_weights.unsqueeze(1)).sum() / denom
                else:
                    res["foe_ability"] = (ce_ab * w_ab).sum() / w_ab.sum()
                eval_m = (unrev_ab & fk) if (unrev_ab & fk).any() else fk
                res["foe_ability_acc"] = (logits_ab.argmax(-1)[eval_m] == y_ab[eval_m]).float().mean().detach()
        if "foe_moves" in out and "foe_moves" in tg:
            logits_mv = out["foe_moves"]  # [B, 6, MOVE_VOCAB]
            v_mv = logits_mv.shape[-1]
            y_ids = tg["foe_moves"].clamp(0, v_mv - 1)  # [B, 6, 4]
            multi_hot = torch.zeros_like(logits_mv)
            multi_hot.scatter_(2, y_ids, (y_ids > 0).to(logits_mv.dtype))
            multi_hot[:, :, 0] = 0.0  # ID 0 = empty slot, never a move
            # Exact calibrated per-move NLL (sum over vocab / 4) -> sigmoid(logit) = P(move in set)
            bce_mv = F.binary_cross_entropy_with_logits(logits_mv, multi_hot, reduction="none")
            bce_mv[:, :, 0] = 0.0
            per_mon_nll = bce_mv.sum(dim=-1) / 4.0  # [B, 6]
            fk_f = fk.to(logits_mv.dtype)
            if use_ht:
                assert row_weights is not None and full_totals is not None
                denom = full_totals.get("foe_moves", 0.0) * denom_scale
                if denom > 0.0:
                    res["foe_moves"] = (per_mon_nll * fk_f * row_weights.unsqueeze(1)).sum() / denom
            else:
                res["foe_moves"] = (per_mon_nll * fk_f).sum() / fk_f.sum().clamp_min(1.0)
            with torch.no_grad():
                scores_mv = logits_mv.clone()
                scores_mv[:, :, 0] = -1e9
                top4 = scores_mv.topk(4, dim=-1).indices  # [B, 6, 4]
                hits = multi_hot.gather(2, top4).sum(dim=-1)  # [B, 6]
                denom = multi_hot.sum(dim=-1).clamp_min(1.0)
                has_mv = fk & (multi_hot.sum(dim=-1) > 0.5)
                if has_mv.any():
                    res["foe_moves_r4"] = (hits[has_mv] / denom[has_mv]).mean()
    return res


def total(res: dict[str, torch.Tensor]) -> torch.Tensor:
    return sum(WEIGHTS[k] * v for k, v in res.items() if k in WEIGHTS)
