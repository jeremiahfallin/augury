import random

import numpy as np
import torch

from ppokemon_rl.agent import Agent, AgentConfig, load_agent, save_agent
from ppokemon_rl.arena import PolicyPlayer
from ppokemon_rl.auxiliary import (HEADS, TERRAIN, TERRAINS, WEATHER, WEATHERS, FieldNames, parse_heads,
                                   pokemon_targets)
from ppokemon_rl.features import (FOE_BASE, FOE_COUNT, FOE_STRIDE, OBS_LEN, OWN_BASE, OWN_COUNT, OWN_STRIDE,
                                  R07_FOE_BASE, R07_FOE_STRIDE)
from ppokemon_rl.league import League
from ppokemon_rl.ppo import Config, collect, make_arena, ppo_update


def observation(own, foe):
    """own: (team index, hp, max hp, fainted) per slot; foe: (team index, hp %, fainted) or None (unseen)."""
    o = np.zeros(OBS_LEN, np.float32)
    o[OWN_COUNT], o[FOE_COUNT] = len(own), len(foe)
    for k, (i, hp, maxhp, fainted) in enumerate(own):
        b = OWN_BASE + OWN_STRIDE * k
        o[b], o[b + 3], o[b + 4], o[b + 5] = i, hp, maxhp, fainted
    for k, entry in enumerate(foe):
        if entry is None:
            continue
        i, pct, fainted = entry
        b = FOE_BASE + FOE_STRIDE * k
        o[b], o[b + 5], o[b + 4] = i, pct, fainted
        o[R07_FOE_BASE + R07_FOE_STRIDE * k] = 1.0  # R07 known flag
    return o


def test_pokemon_targets_follow_team_index_and_ignore_unseen_foes():
    # Include an unseen foe slot (None -> all zeros, known=0) alongside teamIndex=0 to verify
    # unseen entries never collide with teamIndex=0.
    now = observation([(3, 100, 100, 0), (5, 50, 100, 0), (0, 0, 80, 1), (1, 90, 90, 0)],
                      [(0, 100, 0), (4, 60, 0), None, None])
    nxt = observation([(5, 20, 100, 0), (3, 100, 100, 0), (0, 0, 80, 1)],
                      [(4, 0, 1), (0, 75, 0), None, None])
    hp, faint, mask = pokemon_targets(np.stack([now, now]), np.stack([nxt, nxt]), np.array([True, False]))
    np.testing.assert_array_equal(mask[0], [1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0])
    np.testing.assert_allclose(hp[0, [0, 1, 6, 7]], [0.0, -0.3, -0.25, -0.6], atol=1e-6)
    np.testing.assert_array_equal(faint[0, [0, 1, 6, 7]], [0, 0, 0, 1])
    assert not mask[1].any()  # no next observation


def test_pokemon_targets_mask_out_illusion_duplicate_team_index():
    """Under Illusion two foe entries can share a visible teamIndex; they must be masked out."""
    now = observation([(0, 100, 100, 0)], [(2, 100, 0), (3, 80, 0)])
    nxt = observation([(0, 90, 100, 0)], [(2, 70, 0), (2, 75, 0)])  # Illusion copy shares teamIndex 2
    hp, _, mask = pokemon_targets(now[None], nxt[None], np.array([True]))
    assert mask[0, 0] and not mask[0, 6]
    assert np.abs(hp).max() <= 1.0


def test_field_names_from_the_dict_observation(states):
    field = FieldNames()
    seen = set()
    for env, side, obs in states:
        field.learn(env, side, obs)
        f = env.observation(side)["field"]
        w, t = (field.classify(at, obs[None])[0] for at in (WEATHER, TERRAIN))
        assert w == (WEATHERS.index(f["weather"]) if f["weather"] in WEATHERS else len(WEATHERS))
        assert t == (TERRAINS.index(f["terrain"]) if f["terrain"] in TERRAINS else len(TERRAINS))
        seen |= {("weather", w), ("terrain", t)}
    assert len(seen) > 3  # some weather or terrain besides none came up


def test_self_play_targets_and_update():
    cfg = Config(device="cpu", envs=8, rounds=40, minibatch=128, aux="all", threads=2)
    torch.manual_seed(0)
    rng = random.Random(0)
    agent = Agent(AgentConfig(aux=parse_heads(cfg.aux)))
    learner = PolicyPlayer(agent, "cpu")
    arena = make_arena(cfg, learner, rng)
    roll, _ = collect(arena, learner, cfg)
    tg, n = roll.targets, len(roll)
    assert tg is not None and len(tg.opp_action) == n

    # In self-play the opponent's pick is the learner's decision on the other side that round.
    by_comps = {id(c): t for t, c in enumerate(roll.comps)}
    known = [t for t in range(n) if roll.opp[t] is not None]
    assert len(known) > 0.6 * n
    for t in known:
        comps, pick = roll.opp[t]
        other = by_comps[id(comps)]
        assert other != t and roll.action[other] == pick == tg.opp_action[t]
        assert tg.opp_n[t] == len(comps)

    assert tg.pokemon_mask.mean() > 0.3
    assert set(np.unique(tg.faint)) <= {0.0, 1.0} and tg.faint[tg.pokemon_mask].sum() > 0
    assert np.abs(tg.hp).max() <= 1 and (tg.hp[~tg.pokemon_mask] == 0).all()
    ended = np.isfinite(tg.turns)
    assert ended.sum() > 0 and (tg.turns[ended] >= 0).all()
    for t in roll.end_turn:  # a trajectory's last decision: no more than its last turn left
        assert ended[t] and tg.turns[t] <= np.log1p(1)
    assert ((tg.weather >= -1) & (tg.weather <= len(WEATHERS))).all() and (tg.weather >= 0).mean() > 0.9

    heads = {k: v.detach().clone() for k, v in agent.aux.state_dict().items()}
    out = ppo_update(agent, torch.optim.Adam(agent.parameters(), lr=1e-3), roll, cfg)
    assert {f"aux_{k}" for k in HEADS} | {"aux_opp_acc"} <= set(out)
    assert all(np.isfinite(v) for v in out.values())
    assert all(not torch.equal(v, agent.aux.state_dict()[k]) for k, v in heads.items())


def test_aux_agent_checkpoints_and_league(tmp_path):
    agent = Agent(AgentConfig(aux=parse_heads("opp,turns")))
    save_agent(tmp_path / "a.pt", agent)
    loaded, _ = load_agent(tmp_path / "a.pt")
    obs = torch.randn(3, OBS_LEN).abs()
    for a, b in zip(agent(obs, aux=True)[3].values(), loaded(obs, aux=True)[3].values()):
        torch.testing.assert_close(a, b)
    league = League("cpu")
    league.add(agent, "s0")
    logits, value, pair = league.forward([0], obs[None])
    ref_logits, ref_value, ref_pair = agent(obs)
    torch.testing.assert_close(logits[0], ref_logits, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(value[0], ref_value, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(pair[0], ref_pair, rtol=1e-4, atol=1e-5)
