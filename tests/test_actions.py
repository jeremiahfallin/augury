"""Every legal choice encodes, distinct choices stay distinct, and moves land on the right slot."""

import numpy as np
import pytest
import torch

from ppokemon_rl import actions as A
from ppokemon_rl.agent import Agent, choice_logits, pad_choices


def test_slot_actions():
    moves = ["protect", "rockslide"]
    assert A.slot_action("pass", moves) == A.PASS
    assert A.slot_action("switch 3", moves) == A.SWITCH + 2
    assert A.slot_action("move protect", moves) == 0
    assert A.slot_action("move rockslide mega", moves) == (1 * 5 + 0) * 2 + 1
    assert A.slot_action("move rockslide -1", moves) == (1 * 5 + 2) * 2
    assert A.slot_action("move rockslide +2 mega", moves) == (1 * 5 + 4) * 2 + 1
    with pytest.raises(ValueError):
        A.slot_action("move earthquake", moves)
    with pytest.raises(ValueError):
        A.slot_action("shift", moves)


def test_every_legal_choice_encodes(states):
    enc = A.ChoiceEncoder()
    kinds = set()
    for env, side, obs in states:
        choices = env.legal_choices(side)
        comps = enc.encode(env, side, obs, choices)
        assert comps.shape == (len(choices), A.COMPONENTS)
        assert ((comps >= 0) & (comps < A.N_LOGITS)).all()
        assert len({tuple(row) for row in comps}) == len(choices), "two choices got the same encoding"
        kinds.add(int(obs[1]))
        if obs[1] == A.MOVE_REQUEST:
            request = env.observation(side)["request"]
            for choice, row in zip(choices, comps):
                for slot, part in enumerate(choice.split(", ")):
                    if part.startswith("move "):
                        move = (int(row[slot]) - slot * A.SLOT_ACTIONS) // 10
                        assert request["active"][slot]["moves"][move]["id"] == part.split()[1]
    assert kinds == {A.TEAM_PREVIEW, A.SWITCH_REQUEST, A.MOVE_REQUEST}
    assert len(enc.move_names) > 100


def test_policy_is_a_distribution_over_legal_choices(states):
    enc = A.ChoiceEncoder()
    batch = states[:64]
    comps, n = pad_choices([enc.encode(env, side, obs, env.legal_choices(side)) for env, side, obs in batch])
    logits, value = Agent()(torch.from_numpy(np.stack([o for _, _, o in batch])))
    probs = torch.softmax(choice_logits(logits, torch.from_numpy(comps), torch.from_numpy(n)), 1)
    assert torch.allclose(probs.sum(1), torch.ones(len(batch)))
    assert (probs[torch.arange(comps.shape[1]) >= torch.from_numpy(n)[:, None]] == 0).all()
    assert value.shape == (len(batch),)
