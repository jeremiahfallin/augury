"""Every legal choice encodes identically via strings and engine int16 rows, and pairwise
scoring produces valid distributions with finite gradients."""

import numpy as np
import pytest
import torch

from ppokemon_rl import actions as A
from ppokemon_rl.agent import Agent, AgentConfig, choice_logits, pad_choices


def test_slot_actions():
    moves = ["protect", "rockslide"]
    assert A.slot_action("pass", moves) == A.PASS
    assert A.slot_action("switch 3", moves) == A.SWITCH + 2
    assert A.slot_action("move protect", moves) == 0
    assert A.slot_action("move rockslide mega", moves) == (1 * 5 + 0) * 2 + 1
    assert A.slot_action("move rockslide -1", moves) == (1 * 5 + 2) * 2
    assert A.slot_action("move rockslide +2 mega", moves) == (1 * 5 + 4) * 2 + 1
    assert A.slot_action("move 1", moves) == 0  # locked-move index form
    with pytest.raises(ValueError):
        A.slot_action("move earthquake", moves)
    with pytest.raises(ValueError):
        A.slot_action("shift", moves)


def test_int_action_rows_match_string_encoder(states):
    enc = A.ChoiceEncoder()
    kinds = set()
    for env, side, obs in states:
        choices = env.legal_choices(side)
        from_str = enc.encode(env, side, obs, choices)
        from_int = A.encode_env_actions(env, side, obs)
        np.testing.assert_array_equal(from_int, from_str)
        assert from_int.shape == (len(choices), A.COMPONENTS)
        assert ((from_int >= 0) & (from_int < A.N_LOGITS)).all()
        assert len({tuple(row) for row in from_int}) == len(choices), "two choices got the same encoding"
        kinds.add(int(obs[1]))
    assert kinds == {A.TEAM_PREVIEW, A.SWITCH_REQUEST, A.MOVE_REQUEST}
    assert len(enc.move_names) > 100


def test_encode_vec_rows_matches_per_env(states):
    batch = states[:32]
    row_blocks = []
    offsets = [0]
    is_preview = []
    expected = []
    for env, side, obs in batch:
        raw = np.frombuffer(env.legal_actions(side), dtype=np.int16).reshape(-1, A.COMPONENTS)
        row_blocks.append(raw)
        offsets.append(offsets[-1] + len(raw))
        prev = int(obs[A.REQUEST_STATE]) == A.TEAM_PREVIEW
        is_preview.append(prev)
        expected.append(A.encode_action_rows(raw, prev))
    flat_rows = np.concatenate(row_blocks, axis=0)
    flat_comps = A.encode_vec_rows(flat_rows, np.array(offsets, dtype=np.int32), np.array(is_preview, dtype=bool))
    np.testing.assert_array_equal(flat_comps, np.concatenate(expected, axis=0))


@pytest.mark.parametrize("pair_dim", [0, 32])
def test_policy_distribution_and_pairwise_gradients(states, pair_dim):
    batch = states[:64]
    comps, n = pad_choices([A.encode_env_actions(env, side, obs) for env, side, obs in batch])
    agent = Agent(AgentConfig(pair_dim=pair_dim))
    logits, value, pair = agent(torch.from_numpy(np.stack([o for _, _, o in batch])))
    scores = choice_logits(logits, torch.from_numpy(comps), torch.from_numpy(n), pair, agent.pair_emb)
    probs = torch.softmax(scores, 1)
    assert torch.allclose(probs.sum(1), torch.ones(len(batch)))
    assert (probs[torch.arange(comps.shape[1]) >= torch.from_numpy(n)[:, None]] == 0).all()
    assert value.shape == (len(batch),)

    loss = -torch.log_softmax(scores, 1)[:, 0].mean() + value.pow(2).mean()
    loss.backward()
    if pair_dim > 0:
        assert agent.pair_gate.weight.grad is not None and agent.pair_gate.weight.grad.abs().sum() > 0
        assert agent.pair_emb.weight.grad is not None and agent.pair_emb.weight.grad.abs().sum() > 0
        assert (agent.pair_emb.weight[A.NULL] == 0).all()
