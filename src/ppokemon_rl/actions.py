"""Legal choices as sums of logits from one flat vector (plus optional pairwise interactions).

The engine exposes legal choices directly as int16 part codes (`Env.legal_actions`,
`VecEnv.legal_actions_into` / `step_round`), matching Showdown choice strings such as
`"move rockslide -1 mega, switch 3"` or, at team preview, `"team 3, 5, 1, 2"`.

Each choice becomes up to `COMPONENTS` (4) indices into `N_LOGITS` (119) component slots:
- move or switch request: one per active slot, from that slot's `SLOT_ACTIONS` (47) actions
  (move 0-3 of its request x target none/-2/-1/+1/+2 x mega or not, switch 1-6, pass);
- team preview: one per picked Pokémon and the position it's picked for (6 x 4).

Unused components point at `NULL` (118), whose logit and pairwise embedding are fixed at 0.
The policy is a softmax over exactly the legal choices, so it never picks an illegal one.
"""

import numpy as np
import ppk_py

from .features import MOVE_REQUESTS, REQUEST_STATE, TEAM_SIZE

TARGETS = {"-2": 1, "-1": 2, "+1": 3, "1": 3, "+2": 4, "2": 4}  # 0: no target
MOVE_ACTIONS = 4 * 5 * 2
SWITCH = MOVE_ACTIONS  # switch N is SWITCH + N - 1
PASS = SWITCH + TEAM_SIZE
SLOT_ACTIONS = PASS + 1  # 47
PICKS = 4  # team preview: Pokémon brought (the first two lead)
PREVIEW = 2 * SLOT_ACTIONS  # Pokémon p (1-6) picked at position q: PREVIEW + (p - 1) * PICKS + q
NULL = PREVIEW + TEAM_SIZE * PICKS
N_LOGITS = NULL + 1  # 119
COMPONENTS = 4

TEAM_PREVIEW, SWITCH_REQUEST, MOVE_REQUEST = 1, 2, 3

_SLOT_OFFSETS = np.array([0, SLOT_ACTIONS, 0, 0], dtype=np.int16)
_PREVIEW_POS = np.arange(PICKS, dtype=np.int16)


def encode_action_rows(rows: np.ndarray, is_preview: bool) -> np.ndarray:
    """Convert engine R06 int16 action rows `[L, 4]` into policy component indices `[L, 4]`.

    Matches `ChoiceEncoder.encode` exactly, without strings or dict observations:
    - move/switch: part code c in 0..46 at slot s -> s * SLOT_ACTIONS + c, -1 -> NULL
    - team preview: pick p in 1..6 at pos q -> PREVIEW + (p - 1) * PICKS + q, -1 -> NULL
    """
    rows = np.asarray(rows, dtype=np.int16).reshape(-1, COMPONENTS)
    if len(rows) == 0:
        return np.empty((0, COMPONENTS), dtype=np.int16)
    valid = rows >= 0
    if is_preview:
        encoded = PREVIEW + (rows - 1) * PICKS + _PREVIEW_POS
    else:
        encoded = rows + _SLOT_OFFSETS
    return np.where(valid, encoded, NULL).astype(np.int16, copy=False)


def encode_vec_rows(rows: np.ndarray, offsets: np.ndarray, is_preview: np.ndarray) -> np.ndarray:
    """Vectorized conversion of a whole `VecEnv` round's flat action rows `[R, 4]` (`int16`).

    `offsets` has length `2n + 1` (row offsets into `rows`), `is_preview` has length `2n`
    (bool per `(env, side)` pair). Returns `[R, 4]` int16 component indices in one pass.
    """
    total = int(offsets[-1])
    if total == 0:
        return np.empty((0, COMPONENTS), dtype=np.int16)
    r = rows[:total]
    counts = offsets[1:] - offsets[:-1]
    row_preview = np.repeat(is_preview, counts)
    valid = r >= 0
    normal = r + _SLOT_OFFSETS
    preview = PREVIEW + (r - 1) * PICKS + _PREVIEW_POS
    return np.where(valid, np.where(row_preview[:, None], preview, normal), NULL).astype(np.int16, copy=False)


def encode_env_actions(env: ppk_py.Env, side: int, obs: np.ndarray) -> np.ndarray:
    """Encode a single `Env`'s legal actions for `side` directly from `env.legal_actions(side)`."""
    raw = env.legal_actions(side)
    rows = np.frombuffer(raw, dtype=np.int16).reshape(-1, COMPONENTS)
    return encode_action_rows(rows, int(obs[REQUEST_STATE]) == TEAM_PREVIEW)


def is_preview_mask(comps, n_legal):
    """Boolean mask `[B]` identifying multi-choice Team Preview rows (`comps: [B, K, 4]`, `n_legal: [B]`).

    Works identically on NumPy arrays and PyTorch tensors (preserving device).
    """
    if comps.shape[1] == 0:
        return n_legal < 0
    return (
        (n_legal > 1)
        & (comps[:, 0, 0] >= PREVIEW)
        & (comps[:, 0, 0] < NULL)
        & (comps[:, 0, 3] >= PREVIEW)
        & (comps[:, 0, 3] < NULL)
    )


def slot_action(part: str, moves: list[str]) -> int:
    """One active slot's part of a choice string, e.g. `"move rockslide -1 mega"`; `moves` is
    that slot's request's moves in order."""
    words = part.split()
    if not words:
        raise ValueError(f"choice {part!r}: empty action")
    if words == ["pass"]:
        return PASS
    if words[0] == "switch" and len(words) == 2:
        if not words[1].isdigit():
            raise ValueError(f"choice {part!r}: invalid switch slot {words[1]!r}")
        slot_num = int(words[1])
        if not (1 <= slot_num <= TEAM_SIZE):
            raise ValueError(f"choice {part!r}: switch slot {slot_num} out of range 1..{TEAM_SIZE}")
        return SWITCH + slot_num - 1
    if words[0] == "move" and len(words) >= 2:
        if words[1].isdigit() and words[1] not in moves:
            # Index form of a locked move ("move 1"): no target.
            move = int(words[1]) - 1
            if not (0 <= move < len(moves)):
                raise ValueError(f"choice {part!r}: move index {words[1]} out of range for {moves}")
        else:
            try:
                move = moves.index(words[1])
            except ValueError:
                raise ValueError(f"choice {part!r}: {words[1]!r} isn't in the request's moves {moves}") from None
        rest = words[2:]
        mega = 1 if rest and rest[-1] == "mega" else 0
        rest = rest[:len(rest) - mega]
        if len(rest) > 1 or (rest and rest[0] not in TARGETS):
            raise ValueError(f"choice {part!r}: can't read its target")
        target = TARGETS[rest[0]] if rest else 0
        return (move * 5 + target) * 2 + mega
    raise ValueError(f"choice {part!r}: not a move, switch or pass")


def _preview_components(choice: str) -> tuple[int, ...]:
    picks = [int(p) for p in choice.removeprefix("team ").split(",")]
    if not choice.startswith("team ") or len(picks) > PICKS:
        raise ValueError(f"team preview choice {choice!r}: expected `team a, b, c, d`")
    comps = [PREVIEW + (p - 1) * PICKS + q for q, p in enumerate(picks)]
    return tuple(comps + [NULL] * (COMPONENTS - len(comps)))


class ChoiceEncoder:
    """String-based choice encoder (kept for parity tests with Showdown choice strings)."""

    def __init__(self) -> None:
        self.move_names: dict[int, str] = {}
        self._preview: dict[str, tuple[int, ...]] = {}

    def request_moves(self, env: ppk_py.Env, side: int, obs: np.ndarray) -> list[list[str]]:
        """Each active slot's request moves, by name, in request order."""
        ids = [[int(obs[at + 1 + 3 * j]) for j in range(int(obs[at]))] for at in MOVE_REQUESTS]
        if any(i not in self.move_names for slot in ids for i in slot):
            request = env.observation(side)["request"]
            for slot_ids, active in zip(ids, request["active"]):
                for i, move in zip(slot_ids, active["moves"], strict=True):
                    self.move_names[i] = move["id"]
        return [[self.move_names[i] for i in slot] for slot in ids]

    def encode(self, env: ppk_py.Env, side: int, obs: np.ndarray, choices: list[str]) -> np.ndarray:
        state = int(obs[REQUEST_STATE])
        if state == TEAM_PREVIEW:
            out = np.empty((len(choices), COMPONENTS), dtype=np.int16)
            for row, choice in enumerate(choices):
                comps = self._preview.get(choice)
                if comps is None:
                    comps = self._preview[choice] = _preview_components(choice)
                out[row] = comps
            return out
        moves = self.request_moves(env, side, obs) if state == MOVE_REQUEST else [[], []]
        seen: list[dict[str, int]] = [{}, {}]
        rows = []
        for choice in choices:
            parts = choice.split(", ")
            if len(parts) > len(MOVE_REQUESTS):
                raise ValueError(f"choice {choice!r}: more parts than active slots")
            row = [NULL] * COMPONENTS
            for slot, part in enumerate(parts):
                action = seen[slot].get(part)
                if action is None:
                    action = seen[slot][part] = slot * SLOT_ACTIONS + slot_action(part, moves[slot])
                row[slot] = action
            rows.append(row)
        return np.array(rows, dtype=np.int16).reshape(len(choices), COMPONENTS)
