"""The local-Showdown mirror (`showdown.py`), offline: no server and no poke-env needed."""

import json
import random

import pytest

from ppokemon_rl.engine import new_battle
from ppokemon_rl.showdown import Mirror, MirrorError, canonical_request, pack_team, parse_mirror_line, validator_refuses

SIDES = (0, 1)

# Sets and what Showdown's own `Teams.pack` (sim/teams.ts at the engine's SHOWDOWN_PIN) makes
# of them: three from `random_team`, and one with a nickname, a gender, IVs, shiny and level 100.
SETS = [
    {"ability": "Intimidate", "adjustLevel": None, "evs": {"atk": 2, "def": 27, "hp": 9, "spa": 0, "spd": 6, "spe": 22},
     "gender": "", "item": "Life Orb", "ivs": {}, "level": 50, "moves": ["Reversal", "Air Slash"],
     "name": "Squawkabilly", "nature": "Relaxed", "species": "Squawkabilly-Yellow"},
    {"ability": "Flash Fire", "adjustLevel": None, "evs": {"atk": 4, "def": 13, "hp": 0, "spa": 13, "spd": 30, "spe": 5},
     "gender": "", "item": "King's Rock", "ivs": {}, "level": 50, "moves": ["Bulldoze", "Heat Crash", "Fire Fang"],
     "name": "Arcanine", "nature": "Quirky", "species": "Arcanine"},
    {"ability": "Levitate", "adjustLevel": None, "evs": {"atk": 13, "def": 14, "hp": 10, "spa": 9, "spd": 13, "spe": 7},
     "gender": "", "item": "Rocky Helmet", "ivs": {}, "level": 50,
     "moves": ["Endure", "Electro Ball", "Rain Dance", "Dark Pulse"], "name": "Rotom", "nature": "Impish",
     "species": "Rotom-Heat"},
    {"name": "Bob", "species": "Indeedee-F", "item": "Psychic Seed", "ability": "Psychic Surge",
     "moves": ["Follow Me", "Trick Room", "Expanding Force"], "nature": "Quiet", "evs": {"hp": 32, "def": 2, "spa": 32},
     "ivs": {"spe": 0, "atk": 31}, "gender": "F", "shiny": True, "level": 100},
]
PACKED = [
    "Squawkabilly|SquawkabillyYellow|LifeOrb|Intimidate|Reversal,AirSlash|Relaxed|9,2,27,,6,22||||50|",
    "Arcanine||KingsRock|FlashFire|Bulldoze,HeatCrash,FireFang|Quirky|,4,13,13,30,5||||50|",
    "Rotom|RotomHeat|RockyHelmet|Levitate|Endure,ElectroBall,RainDance,DarkPulse|Impish|10,13,14,9,13,7||||50|",
    "Bob|IndeedeeF|PsychicSeed|PsychicSurge|FollowMe,TrickRoom,ExpandingForce|Quiet|32,,2,32,,|F|,,,,,0|S||",
]


def test_pack_team_matches_showdown():
    for s, packed in zip(SETS, PACKED):
        assert pack_team([s]) == packed
    assert pack_team(SETS) == "]".join(PACKED)


def showdown_request(canonical: dict | None) -> dict:
    """A request shaped like the server's `|request|` (extra keys, false flags left out) whose
    canonical form is `canonical`."""
    if canonical is None:
        return {"wait": True, "side": {"id": "p1", "pokemon": []}, "rqid": 7}
    if canonical["type"] == "teamPreview":
        return {"teamPreview": True, "maxChosenTeamSize": canonical["maxChosenTeamSize"], "side": {}, "rqid": 1}
    if canonical["type"] == "switch":
        return {"forceSwitch": canonical["forceSwitch"], "side": {}, "noCancel": True, "rqid": 9}
    active = []
    for a in canonical["active"]:
        moves = [{"move": m["id"].title(), "id": m["id"], "pp": 8, "maxpp": 8, "target": m["target"],
                  "disabled": m["disabled"]} for m in a["moves"]]
        entry = {"moves": moves}
        entry.update({k: True for k in ("trapped", "maybeTrapped", "canMegaEvo") if a[k]})
        active.append(entry)
    return {"active": active, "side": {}, "rqid": 3}


def played_battle(seed: int):
    """A random battle played to the end, and its record."""
    rng = random.Random(seed)
    env = new_battle(rng)
    while not env.done and env.turn < 200:
        env.step(*(rng.choice(c) if (c := env.legal_choices(side)) else None for side in SIDES))
    return env, env.record()


@pytest.mark.parametrize("seed", range(5))
def test_mirror_follows_a_battle(seed):
    source, rec = played_battle(seed)
    replay = new_battle(random.Random(seed))  # the same battle again, to compare decision by decision
    mirror = Mirror({"formatid": rec["formatid"], "seed": rec["seed"], "p1": rec["p1"], "p2": rec["p2"]})
    for choices in rec["choices"]:
        for side in SIDES:
            assert mirror.env.observation(side) == replay.observation(side)
            if replay.legal_choices(side):
                mirror.check(side, showdown_request(replay.observation(side)["request"]))
        mirror.commit(choices)
        replay.step(choices["p1"], choices["p2"])
    assert mirror.env.done == source.done and mirror.env.winner == source.winner
    assert mirror.env.observation_array(0) == source.observation_array(0)
    assert mirror.record() == rec
    assert mirror.commits == len(rec["choices"]) and mirror.checks > 0


def test_mirror_catches_a_different_request():
    _, rec = played_battle(0)
    mirror = Mirror({"seed": rec["seed"], "p1": rec["p1"], "p2": rec["p2"]})
    mirror.commit(rec["choices"][0])  # past team preview
    side = 0 if mirror.env.legal_choices(0) else 1
    req = showdown_request(mirror.env.observation(side)["request"])
    mirror.check(side, req)
    if req.get("active"):
        req["active"][0]["moves"][0]["disabled"] = not req["active"][0]["moves"][0]["disabled"]
    else:
        req = {"wait": True}
    with pytest.raises(MirrorError, match="request differs"):
        mirror.check(side, req)


def test_mirror_reports_a_refused_choice():
    _, rec = played_battle(1)
    mirror = Mirror({"seed": rec["seed"], "p1": rec["p1"], "p2": rec["p2"]})
    with pytest.raises(MirrorError, match="refused"):
        mirror.commit({"p1": "move nonsense", "p2": rec["choices"][0]["p2"]})


def test_mirror_falls_back_to_the_raw_input():
    _, rec = played_battle(2)
    mirror = Mirror({"seed": rec["seed"], "p1": rec["p1"], "p2": rec["p2"]})
    first = rec["choices"][0]
    # A canonical string Showdown can't replay either (like "move struggle"), and the raw input it got.
    mirror.commit({"p1": "move struggle", "p2": first["p2"], "raw": {"p1": first["p1"], "p2": first["p2"]}})
    assert mirror.raw_commits == 1 and mirror.commits == 1
    assert mirror.record()["choices"][0] == first
    with pytest.raises(MirrorError, match="raw inputs"):
        mirror.commit({"p1": "move nonsense", "p2": None, "raw": {"p1": "move nonsense 3"}})


def test_canonical_request_of_a_wait():
    assert canonical_request({"wait": True, "side": {}}) is None
    assert canonical_request(None) is None


def test_validator_refuses_battle_bond_greninja():
    from ppokemon_rl.engine import greninja_bond_legal

    greninja = {"species": "Greninja", "ability": "Battle Bond", "moves": ["Surf"]}
    assert validator_refuses(SETS[:2] + [greninja]) is (not greninja_bond_legal())
    assert not validator_refuses(SETS[:2] + [dict(greninja, ability="Protean")])
    assert not validator_refuses(SETS)


def test_parse_mirror_line():
    data = {"p1": "move 1 -2, switch 3", "p2": None}
    line = f"|ppkmirror|choices|{json.dumps(data)}"
    assert parse_mirror_line(line.split("|")) == ("choices", data)
    assert parse_mirror_line(["", "move", "p1a: Rotom", "Dark Pulse", "p2a: Arcanine"]) is None
