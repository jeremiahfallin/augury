"""Legal choices as sums of logits from one flat vector, which is what the policy outputs.

The engine's legal choices are Showdown choice strings, such as
`"move rockslide -1 mega, switch 3"` or, at team preview, `"team 3, 5, 1, 2"`. The policy
outputs `N_LOGITS` logits, and a choice's logit is the sum of its components, up to
`COMPONENTS` indices into them:

- move or switch request: one per active slot, from that slot's `SLOT_ACTIONS` actions
  (move 1-4 of its request x target none/-2/-1/+1/+2 x mega or not, switch 1-6, pass);
- team preview: one per picked Pokémon and the position it's picked for (6 x 4).

Unused components point at `NULL`, whose logit is always 0. The policy is a softmax over
exactly the legal choices, so it never picks an illegal one.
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


def slot_action(part: str, moves: list[str]) -> int:
    """One active slot's part of a choice, e.g. `"move rockslide -1 mega"`; `moves` is that
    slot's request's moves in order."""
    words = part.split()
    if words == ["pass"]:
        return PASS
    if words[0] == "switch" and len(words) == 2:
        return SWITCH + int(words[1]) - 1
    if words[0] == "move" and len(words) >= 2:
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
    """Encodes a decision's legal choices as an int16 array [len(choices), COMPONENTS].

    Move choices name moves ("move rockslide"), while the observation vector holds the
    request's moves as engine ids, in request order. The encoder learns which name each id
    is from the dict observation the first time it meets the id (that call is ~50x slower
    than `observation_array`), and after that only reads the vector.
    """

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
        # The choices are every legal combination of a few options per slot: read each option once.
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
