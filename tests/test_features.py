"""The encoder's idea of the observation layout agrees with the engine's dict observation."""

import numpy as np
import torch

from ppokemon_rl import features as F


def test_layout_matches_engine():
    F.check_engine()


def test_counts_and_ids_match_the_dict_view(states):
    checked = 0
    for env, side, obs in states[::7]:
        view = env.observation(side)
        own, foe = view["self"]["pokemon"], view["foe"]["pokemon"]
        assert obs[F.OWN_COUNT] == len(own)
        assert obs[F.FOE_COUNT] == len(foe)
        assert obs[58] == len(view["field"]["pseudoWeather"])
        assert obs[93] == len(view["self"]["sideConditions"])
        assert obs[1253] == len(view["foe"]["sideConditions"])
        assert (obs[42] != F.NO_ID) == (view["field"]["weather"] != "")
        for i, p in enumerate(own):
            at = F.OWN_BASE + F.OWN_STRIDE * i
            assert (obs[at + 3], obs[at + 4]) == (p["hp"], p["maxhp"])
            assert obs[at + 28] == len(p["types"])
            assert obs[at + 35] == len(p["moves"])
            assert obs[at + 52] == len(p["volatiles"])
            assert (obs[at + 33] != F.NO_ID) == (p["ability"] != "")
            assert (obs[at + 34] != F.NO_ID) == (p["item"] != "")
            for j, m in enumerate(p["moves"]):
                assert (obs[at + 37 + 4 * j], obs[at + 38 + 4 * j]) == (m["pp"], m["maxpp"])
        for i, p in enumerate(foe):
            at = F.FOE_BASE + F.FOE_STRIDE * i
            assert obs[at + 17] == 1.0, "Regulation M-C uses open team sheets"
            assert obs[at + 23] == len(p["moves"])
            assert obs[at + 4] == p["fainted"]
        request = view["request"]
        if request and request["type"] == "move":
            assert obs[9] == len(request["active"])
            for at, active in zip(F.MOVE_REQUESTS, request["active"]):
                assert obs[at] == len(active["moves"])
        checked += 1
    assert checked > 50


def test_encoder_output(states):
    enc = F.ObsEncoder()
    obs = torch.from_numpy(np.stack([o for _, _, o in states[:256]]))
    g, own, foe = enc(obs)
    assert g.shape == (256, enc.dims[0]) and own.shape == (256, 6, enc.dims[1]) and foe.shape == (256, 6, enc.dims[2])
    for t in (g, own, foe):
        assert torch.isfinite(t).all()
    # An absent Pokémon (after team preview only 4 are brought) encodes to all zeros.
    absent = torch.arange(6) >= obs[:, F.OWN_COUNT, None]
    assert absent.any()
    assert (own[absent] == 0).all()
    assert (own[~absent].abs().sum(-1) > 0).all()


def test_ids_wrap_into_the_tables():
    enc = F.ObsEncoder()
    obs = torch.zeros(2, F.OBS_LEN)
    obs[:, F.OWN_COUNT] = 1
    obs[0, F.OWN_BASE + 1] = 5
    obs[1, F.OWN_BASE + 1] = 5 + F.VOCAB["species"] - 1  # past the table: shares 5's row
    _, own, _ = enc(obs)
    assert torch.equal(own[0], own[1])
