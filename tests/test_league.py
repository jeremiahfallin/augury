import random

import numpy as np
import torch

from ppokemon_rl.agent import Agent
from ppokemon_rl.arena import Arena, PolicyPlayer
from ppokemon_rl.league import League


def agents(n: int) -> list[Agent]:
    torch.manual_seed(0)
    out = [Agent() for _ in range(n)]
    for a in out:  # a trained-looking policy, not the near-uniform initial one
        torch.nn.init.normal_(a.policy.weight, std=0.5)
        if a.pair_gate is not None:
            torch.nn.init.normal_(a.pair_gate.weight, std=0.5)
    return out


def test_batched_forward_matches_each_snapshot(states):
    members = agents(3)
    league = League("cpu")
    for i, a in enumerate(members):
        league.add(a, f"s{i}")
    obs = torch.from_numpy(np.stack([o for _, _, o in states[200:216]])).view(4, 4, -1)
    rows = [2, 0, 1, 2]
    logits, value, pair = league.forward(rows, obs)
    for i, row in enumerate(rows):
        ref_logits, ref_value, ref_pair = members[row](obs[i])
        torch.testing.assert_close(logits[i], ref_logits, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(value[i], ref_value, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(pair[i], ref_pair, rtol=1e-4, atol=1e-5)


def test_snapshots_play_in_the_arena():
    members = agents(2)
    league = League("cpu")
    snaps = [league.add(a, f"s{i}") for i, a in enumerate(members)]
    learner = PolicyPlayer(members[0], "cpu")
    arena = Arena(6, lambda k: (learner, snaps[k % 2]) if k % 3 else (snaps[k % 2], learner),
                  random.Random(0), threads=2)
    seen = set()
    for _ in range(30):
        acted, _ = arena.round()
        for player, rd in acted.items():
            seen.add(player)
            assert len(rd.actions) == len(rd.slots) == len(rd.comps)
            assert all(0 <= int(k) < len(c) for c, k in zip(rd.comps, rd.actions))
    assert seen == {learner, *snaps}


def test_pfsp_weights_and_eviction():
    league = League("cpu", size=3)
    a = Agent()
    s0, s1 = league.add(a, "s0"), league.add(a, "s1")
    w = league.weights()
    np.testing.assert_allclose(w, [0.5, 0.5])  # no results yet: equal

    rng = random.Random(0)
    for _ in range(20):  # the learner beats s0 and loses to s1
        s0.in_play = s1.in_play = 1
        league.finish(s0, 1.0)
        league.finish(s1, 0.0)
    assert s0.in_play == s1.in_play == 0
    assert s0.win_rate > 0.9 and s1.win_rate < 0.1
    w = league.weights()
    assert w[1] > 50 * w[0]
    picks = [league.sample(rng) for _ in range(200)]
    assert picks.count(s1) > 180 and s1.in_play == picks.count(s1)
    s0.in_play = s1.in_play = 0

    s2 = league.add(a, "s2")
    s3 = league.add(a, "s3")  # over size: drop the one the learner beats most with no battle in play
    assert league.members == [s1, s2, s3]
    assert [m.row for m in league.members] == [0, 1, 2]
    s1.in_play = s2.in_play = 0
    s3.in_play = 1
    league.add(a, "s4")  # s1 has the lowest learner win rate, s2 is idle, s3 is in play
    assert [m.name for m in league.members] == ["s1", "s3", "s4"]
