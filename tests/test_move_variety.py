"""The two settings that keep rarely tried moves in play: the floor under every legal choice
(--floor-coef) and the higher upper PPO clip (--clip-high). Both are off by default."""

from __future__ import annotations

import copy
import math
import random
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch

from ppokemon_rl.agent import Agent, choice_logits, pad_choices, uniform_kl
from ppokemon_rl.arena import PolicyPlayer
from ppokemon_rl.ppo import Config, collect, make_arena, parse_args, ppo_update


@pytest.fixture(scope="module")
def played():
    """An agent that all but never picks move slot 1 with its first Pokémon, and its games."""
    torch.manual_seed(0)
    agent = Agent()
    with torch.no_grad():
        agent.policy.bias[10:20] -= 12.0
    cfg = Config(device="cpu", amp=False, envs=8, rounds=30, threads=2, seed=0, epochs=1, minibatch=1_000_000)
    learner = PolicyPlayer(agent, "cpu")
    roll, _ = collect(make_arena(cfg, learner, random.Random(0)), learner, cfg)
    return agent, roll, cfg


def _update(played, **settings):
    """One ppo_update of a copy of the agent → (the copy, the stats)."""
    agent, roll, cfg = played
    agent, cfg = copy.deepcopy(agent), copy.copy(cfg)
    for k, v in settings.items():
        assert hasattr(cfg, k)
        setattr(cfg, k, v)
    torch.manual_seed(1)
    return agent, ppo_update(agent, torch.optim.Adam(agent.parameters(), lr=1e-3), roll, cfg)


def _logp(agent, roll) -> torch.Tensor:
    comps, n_legal = map(torch.from_numpy, pad_choices(roll.comps))
    with torch.no_grad():
        logits, _, pair = agent(torch.from_numpy(np.stack(roll.obs)))
        return torch.log_softmax(choice_logits(logits, comps, n_legal, pair, agent.pair_emb), 1)


def test_uniform_kl_by_hand():
    inf = float("inf")
    logp = torch.tensor([[0.25, 0.25, 0.25, 0.25], [0.7, 0.2, 0.1, 0.0], [1.0, 0.0, 0.0, 0.0],
                         [0.0, 0.0, 0.0, 0.0]]).log()
    assert (logp[1:] == -inf).sum() == 8  # illegal choices (including an empty all-illegal row)
    want = -(math.log(0.7) + math.log(0.2) + math.log(0.1)) / 3 - math.log(3)
    torch.testing.assert_close(uniform_kl(logp), torch.tensor([0.0, want, 0.0, 0.0]))
    logp64 = torch.tensor([[0.7, 0.2, 0.1, 0.0]], dtype=torch.float64).log()
    torch.testing.assert_close(uniform_kl(logp64), torch.tensor([want], dtype=torch.float64), atol=1e-12, rtol=1e-12)


def test_floor_pulls_on_a_choice_the_entropy_bonus_has_given_up_on():
    """The pull is p - 1/n per legal logit, however small p is; an illegal choice gets none."""
    scores = torch.tensor([[0.0, -40.0, 0.0, -float("inf")]], requires_grad=True)
    uniform_kl(torch.log_softmax(scores, 1)).sum().backward()
    torch.testing.assert_close(scores.grad, torch.tensor([[1 / 6, -1 / 3, 1 / 6, 0.0]]))


def test_floor_raises_the_chance_of_a_shut_out_move(played):
    agent, roll, _ = played
    shut_out = _logp(agent, roll).exp()
    shut_out = (shut_out > 0) & (shut_out < 1e-4)
    assert shut_out.sum() > 100
    off, st_off = _update(played, epochs=10, ent_coef=0.0, target_kl=1e9)
    on, st_on = _update(played, epochs=10, ent_coef=0.0, target_kl=1e9, floor_coef=1.0)
    change = (_logp(on, roll) - _logp(off, roll))[shut_out]
    assert change.mean() > 0.2
    assert "floor_kl" not in st_off and st_on["floor_kl"] > 0


@pytest.mark.parametrize("ratio, clip_high, gained, clipped", [
    (1.24, 0.0, 1.2, 1.0),  # past the usual limit: a move that worked gets no further push
    (1.24, 0.28, 1.24, 0.0),  # inside the higher limit: it still does
    (1.40, 0.28, 1.28, 1.0),  # the higher limit holds
    (0.76, 0.28, 0.76, 1.0),  # the lower limit stays at 1 - clip
])
def test_clip_high_moves_only_the_upper_limit(played, ratio, clip_high, gained, clipped):
    agent, roll, cfg = played
    adv, _ = roll.advantages(cfg.gamma, cfg.gae_lambda)
    a = (adv - adv.mean()) / adv.std()
    lost = 0.8 if ratio < 0.8 else ratio  # what a move that went badly counts for
    want = -np.where(a > 0, gained * a, lost * a).mean()
    shifted = copy.copy(roll)
    now = _logp(agent, roll).gather(1, torch.tensor(roll.action).unsqueeze(1)).squeeze(1)
    shifted.logp = (now - math.log(ratio)).tolist()
    _, st = _update((agent, shifted, cfg), clip_high=clip_high)
    assert st["policy_loss"] == pytest.approx(want, abs=1e-4)
    assert st["clip_frac"] == clipped


@pytest.fixture
def one_thread():
    """With several threads, repeating the same update can differ in the last digits."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_off_by_default(played, one_thread):
    assert Config().floor_coef == 0.0 and Config().clip_high == 0.0
    a, st_a = _update(played, epochs=2)
    b, st_b = _update(played, epochs=2, clip_high=0.2)  # the same limit as --clip
    assert st_a == st_b and "floor_kl" not in st_a
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters(), strict=True))


def test_floor_excludes_team_preview(played):
    """--floor-coef must keep battle moves alive without inflating 90-choice Team Preview entropy."""
    from ppokemon_rl.actions import is_preview_mask
    from ppokemon_rl.ppo import Rollout

    agent, roll, cfg = played
    comps_np, n_np = pad_choices(roll.comps)
    tp_idx = [i for i, is_tp in enumerate(is_preview_mask(comps_np, n_np)) if is_tp]
    assert len(tp_idx) >= 4
    tp_only = Rollout()
    for i in tp_idx:
        tp_only.add(i, 0, roll.obs[i], roll.comps[i], roll.action[i], roll.logp[i], roll.value[i])
        tp_only.finish(i, 0, 1.0 if i % 2 == 0 else -1.0)
    a_off, st_off = _update((agent, tp_only, cfg), epochs=2, ent_coef=0.0, target_kl=1e9, floor_coef=0.0)
    a_on, st_on = _update((agent, tp_only, cfg), epochs=2, ent_coef=0.0, target_kl=1e9, floor_coef=1.0)
    assert "floor_kl" not in st_off and "floor_kl" not in st_on
    for p0, p1 in zip(a_off.parameters(), a_on.parameters(), strict=True):
        torch.testing.assert_close(p0, p1, atol=0.0, rtol=0.0)


def test_flags():
    with patch.object(sys, "argv", ["ppk-train", "--floor-coef", "0.001", "--clip-high", "0.28"]):
        cfg = parse_args()
    assert (cfg.floor_coef, cfg.clip_high) == (0.001, 0.28)
    for bad in (["--floor-coef", "-0.001"], ["--clip-high", "-0.1"], ["--clip-high", "0.1"]):
        with patch.object(sys, "argv", ["ppk-train", *bad]), pytest.raises(SystemExit):
            parse_args()
