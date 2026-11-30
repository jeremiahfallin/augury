"""The encoder's idea of the v2 observation layout agrees with the engine's dict observation."""

import random

import numpy as np
import ppk_py
import torch

from ppokemon_rl import features as F
from ppokemon_rl.engine import random_seed
from ppokemon_rl.teams import sample_species_overrides


def test_layout_matches_engine():
    F.check_engine()


def test_counts_and_ids_match_the_dict_view(states):
    checked = 0
    saw_unseen_foe = False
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
            # R05: own base stats at 1487 + 6*i
            bs_at = F.OVR_OWN_BASE + F.OVR_OWN_STRIDE * i
            assert obs[bs_at:bs_at + 6].tolist() == p["baseStats"]
        for i, p in enumerate(foe):
            at = F.FOE_BASE + F.FOE_STRIDE * i
            r07 = F.R07_FOE_BASE + F.R07_FOE_STRIDE * i
            ovr = F.OVR_FOE_BASE + F.OVR_FOE_STRIDE * i
            known = bool(p.get("known", False))
            assert (obs[r07] > 0) == known
            if not known:
                saw_unseen_foe = True
                assert np.all(obs[at:at + F.FOE_STRIDE] == 0.0)
                assert np.all(obs[ovr:ovr + F.OVR_FOE_STRIDE] == 0.0)
                assert np.all(obs[r07:r07 + F.R07_FOE_STRIDE] == 0.0)
                continue
            assert obs[at + 17] == 1.0, "Regulation M-C uses open team sheets"
            assert obs[at + 23] == len(p["moves"])
            assert obs[at + 4] == p["fainted"]
            assert (obs[at + 8] > 0) == (p["status"] != "")
            assert obs[ovr] == len(p["types"])
            assert obs[ovr + 5:ovr + 11].tolist() == p["baseStats"]
            assert (obs[r07 + 1] > 0) == (bool(p.get("lastMove")))
        request = view["request"]
        if request and request["type"] == "move":
            assert obs[9] == len(request["active"])
            for at, active in zip(F.MOVE_REQUESTS, request["active"]):
                assert obs[at] == len(active["moves"])
        checked += 1
    assert checked > 50
    assert saw_unseen_foe, "v2 (R07) should hide unrevealed foe bench slots"


def test_encoder_output(states):
    enc = F.ObsEncoder()
    obs = torch.from_numpy(np.stack([o for _, _, o in states[:256]]))
    g, own, foe = enc(obs)
    assert g.shape == (256, enc.dims[0]) and own.shape == (256, 6, enc.dims[1]) and foe.shape == (256, 6, enc.dims[2])
    for t in (g, own, foe):
        assert torch.isfinite(t).all()
    # Absent own Pokémon (after team preview only 4 are brought) encode to all zeros.
    absent = torch.arange(6) >= obs[:, F.OWN_COUNT, None]
    assert absent.any()
    assert (own[absent] == 0).all()
    assert (own[~absent].abs().sum(-1) > 0).all()
    # Unseen foe Pokémon (R07 known == 0) encode to all zeros.
    foe_known = obs[:, [F.R07_FOE_BASE + F.R07_FOE_STRIDE * k for k in range(6)]] > 0
    assert (~foe_known).any()
    assert (foe[~foe_known] == 0).all()
    assert (foe[foe_known].abs().sum(-1) > 0).all()


def test_ids_wrap_into_the_tables():
    enc = F.ObsEncoder()
    obs = torch.zeros(2, F.OBS_LEN)
    obs[:, F.OWN_COUNT] = 1
    obs[0, F.OWN_BASE + 1] = 5
    obs[1, F.OWN_BASE + 1] = 5 + F.VOCAB["species"] - 1  # past the table: shares 5's row
    _, own, _ = enc(obs)
    assert torch.equal(own[0], own[1])


def test_r07_foe_shifted_ids_match_own_embedding_rows():
    """R07 stores foe lastMove/currentAbility/currentSpecies as id+1 (0=none); shift=-1 must
    map them to the same embedding rows as own ids."""
    enc = F.ObsEncoder()
    obs = torch.zeros(2, F.OBS_LEN)
    # Mark foe slot 0 known on both rows; set lastMove = 0 (none) vs lastMove = 1 (move id 0).
    obs[:, F.R07_FOE_BASE] = 1.0
    obs[0, F.R07_FOE_BASE + 1] = 0.0
    obs[1, F.R07_FOE_BASE + 1] = 1.0  # move id 0
    _, _, foe = enc(obs)
    assert not torch.equal(foe[0, 0], foe[1, 0])


def test_species_overrides_appear_in_encoder():
    rng = random.Random(7)
    t1 = ppk_py.random_team(random_seed(rng))
    t2 = ppk_py.random_team(random_seed(rng))
    seed = random_seed(rng)
    plain = ppk_py.Env(seed, t1, t2)
    species = {m["species"] for m in t1 + t2}
    ovr = sample_species_overrides(species, rng, stat_sigma=0.25, type_prob=0.5)
    mutated = ppk_py.Env(seed, t1, t2, species_overrides=ovr)
    obs_a = torch.from_numpy(np.frombuffer(plain.observation_array(0), dtype=np.float32).copy())[None]
    obs_b = torch.from_numpy(np.frombuffer(mutated.observation_array(0), dtype=np.float32).copy())[None]
    enc = F.ObsEncoder()
    _, own_a, foe_a = enc(obs_a)
    _, own_b, foe_b = enc(obs_b)
    assert not torch.equal(own_a, own_b)
    assert not torch.equal(foe_a, foe_b)
