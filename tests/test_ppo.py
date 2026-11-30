import random

import numpy as np
import pytest
import torch

from ppokemon_rl.agent import Agent, load_agent, save_agent
from ppokemon_rl.arena import PolicyPlayer, RandomPlayer
from ppokemon_rl.evaluate import play_match
from ppokemon_rl.features import OBS_LEN
from ppokemon_rl.league import League
from ppokemon_rl.ppo import Config, Rollout, collect, make_arena, ppo_update


def test_gae_follows_each_sides_trajectory():
    roll = Rollout()
    obs, comps = np.zeros(1), np.zeros((1, 4))
    # Battle 0: p1 decides at t=0, 2, 4 and wins; p2 decides at t=1, 3 and loses.
    # Battle 1: p1 decides at t=5 and is still playing at the end of the rollout.
    for t, (battle, side, value) in enumerate([(0, 0, 0.1), (0, 1, -0.2), (0, 0, 0.3), (0, 1, 0.0), (0, 0, 0.5),
                                              (1, 0, 0.2)]):
        roll.add(battle, side, obs, comps, 0, 0.0, value)
    roll.finish(0, 0, 1.0)
    roll.finish(0, 1, -1.0)
    roll.bootstrap[5] = 0.7
    gamma, lam = 0.9, 0.8
    adv, ret = roll.advantages(gamma, lam)

    d4 = 1.0 - 0.5
    d2 = gamma * 0.5 - 0.3
    d0 = gamma * 0.3 - 0.1
    np.testing.assert_allclose(adv[[4, 2, 0]], [d4, d2 + gamma * lam * d4, d0 + gamma * lam * (d2 + gamma * lam * d4)],
                               rtol=1e-6)
    d3 = -1.0 - 0.0
    d1 = gamma * 0.0 + 0.2
    np.testing.assert_allclose(adv[[3, 1]], [d3, d1 + gamma * lam * d3], rtol=1e-6)
    np.testing.assert_allclose(adv[5], gamma * 0.7 - 0.2, rtol=1e-6)
    np.testing.assert_allclose(ret, adv + np.array([0.1, -0.2, 0.3, 0.0, 0.5, 0.2]), rtol=1e-6)


@pytest.mark.parametrize("opponent", ["self", "league", "random", "max_base_power", "simple_heuristics"])
def test_one_update(opponent):
    cfg = Config(device="cpu", envs=8, rounds=40, minibatch=128, opponent=opponent, threads=2)
    torch.manual_seed(0)
    rng = random.Random(0)
    agent = Agent()
    learner = PolicyPlayer(agent, "cpu")
    league = None
    if opponent == "league":
        league = League("cpu")
        snap = league.add(Agent(), "past")
    arena = make_arena(cfg, learner, rng, league)
    roll, stats = collect(arena, learner, cfg)
    assert stats["battles"] > 0 and stats["panics"] == 0
    assert any(roll.done) and sum(r != 0 for r in roll.reward) > 0
    if opponent != "self":
        assert 0 <= stats["train_win_rate"] <= 1
    if opponent == "league":  # results against the snapshot reach the league
        assert snap.games > 0
        assert snap.in_play == sum(snap in players for players in arena.players if players)
    before = [p.detach().clone() for p in agent.parameters()]
    out = ppo_update(agent, torch.optim.Adam(agent.parameters(), lr=1e-3), roll, cfg)
    assert all(np.isfinite(v) for v in out.values())
    assert any(not torch.equal(a, b) for a, b in zip(before, agent.parameters()))


def test_update_with_a_rollout_one_past_the_minibatch():
    """A rollout one decision longer than --minibatch must not leave a 1-decision minibatch,
    whose advantage std is NaN."""
    cfg = Config(device="cpu", envs=4, rounds=20, threads=2)
    torch.manual_seed(0)
    rng = random.Random(0)
    agent = Agent()
    learner = PolicyPlayer(agent, "cpu")
    roll, _ = collect(make_arena(cfg, learner, rng), learner, cfg)
    cfg.minibatch = len(roll) - 1
    out = ppo_update(agent, torch.optim.Adam(agent.parameters(), lr=1e-3), roll, cfg)
    assert all(np.isfinite(v) for v in out.values())
    assert all(torch.isfinite(p).all() for p in agent.parameters())


def test_match_and_checkpoint(tmp_path):
    agent = Agent()
    save_agent(tmp_path / "a.pt", agent, engine_commit="x")
    loaded, info = load_agent(tmp_path / "a.pt")
    assert info["engine_commit"] == "x"
    obs = torch.randn(3, OBS_LEN).abs()
    a_out, b_out = agent(obs), loaded(obs)
    assert all(torch.equal(x, y) for x, y in zip(a_out, b_out))
    rng = random.Random(1)
    player = PolicyPlayer(loaded, "cpu")
    # Built-in Rust baseline opponent
    r_builtin = play_match(player, "simple_heuristics", 12, rng, envs=5, threads=2)
    assert r_builtin["wins"] + r_builtin["losses"] + r_builtin["draws"] == 12
    # Python-side opponent (checkpoint vs checkpoint / RandomPlayer)
    r_py = play_match(player, RandomPlayer(rng), 12, rng, envs=5, threads=2)
    assert r_py["wins"] + r_py["losses"] + r_py["draws"] == 12
