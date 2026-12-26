"""Unit tests for the Limitless VGC Reg M-D scraper and OTS spread resampling."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import ppk_py
import pytest

from ppokemon_rl.limitless import (
    RegulationValidator,
    convert_limitless_decklist,
    is_reg_md_tournament,
    scrape_limitless_regmd,
    standing_weight,
    team_ots_signature,
)
from ppokemon_rl.teams import (
    LIMITLESS_REGMD_POOL_PATH,
    MAX_STAT_POINTS,
    MAX_TOTAL_POINTS,
    STATS,
    build_team_list,
    build_team_pool,
    is_ots_only_pool,
    load_teams_json,
    resample_ots_spreads,
)


def _sample_limitless_decklist() -> list[dict[str, Any]]:
    return [
        {
            "id": "whimsicott",
            "name": "Whimsicott",
            "item": "Focus Sash",
            "ability": "Prankster",
            "attacks": ["Protect", "Tailwind", "Moonblast", "Encore"],
            "nature": "Timid",
            "tera": None,
        },
        {
            "id": "charizard",
            "name": "Charizard",
            "item": "Charizardite Y",
            "ability": "Blaze",
            "attacks": ["Protect", "Heat Wave", "Solar Beam", "Weather Ball"],
            "nature": "Modest",
            "tera": None,
        },
        {
            "id": "garchomp",
            "name": "Garchomp",
            "item": "Life Orb",
            "ability": "Rough Skin",
            "attacks": ["Protect", "Rock Slide", "Dragon Claw", "Stomping Tantrum"],
            "nature": "Jolly",
            "tera": None,
        },
        {
            "id": "floette-eternal",
            "name": "Eternal Flower Floette",
            "item": "Floettite",
            "ability": "Flower Veil",
            "attacks": ["Protect", "Moonblast", "Dazzling Gleam", "Light of Ruin"],
            "nature": "Modest",
            "tera": None,
        },
        {
            "id": "indeedee-f",
            "name": "Indeedee ♀",
            "item": "Rocky Helmet",
            "ability": "Psychic Surge",
            "attacks": ["Psychic", "Follow Me", "Trick Room", "Protect"],
            "nature": "Relaxed",
            "tera": None,
        },
        {
            "id": "kingambit",
            "name": "Kingambit",
            "item": "Assault Vest",
            "ability": "Defiant",
            "attacks": ["Kowtow Cleave", "Sucker Punch", "Iron Head", "Low Kick"],
            "nature": "Adamant",
            "tera": None,
        },
    ]


def test_is_reg_md_tournament_filters():
    base = {"date": "2026-12-23T18:00:00.000Z", "players": 64}
    assert is_reg_md_tournament({**base, "format": "M-D", "name": "Alpensee Tour (Reg M-D) #89"})[0]
    assert is_reg_md_tournament({**base, "format": "CUSTOM", "name": "Friday Fight Night 87 M-D"})[0]
    assert is_reg_md_tournament({**base, "format": "CUSTOM", "name": "GLORY OF CHAMPIONS #4 - REGULATION M-D"})[0]

    assert not is_reg_md_tournament({**base, "format": "M-D", "name": "Side Quest: Monocup"})[0]
    assert not is_reg_md_tournament({**base, "format": "CUSTOM", "name": "Off Meta Fight Club #16"})[0]
    assert not is_reg_md_tournament({**base, "format": "M-C", "name": "Regional Practice"})[0]
    assert not is_reg_md_tournament({**base, "format": "CUSTOM", "name": "Mystery Event"})[0]
    assert not is_reg_md_tournament({**base, "format": "M-D", "players": 8, "name": "Tiny M-D"})[0]
    assert not is_reg_md_tournament({**base, "format": "M-D", "date": "2026-11-15T00:00:00.000Z", "name": "Old M-D"})[0]


def test_convert_limitless_decklist_and_clauses():
    validator = RegulationValidator.load()
    rng = random.Random(123)
    dl = _sample_limitless_decklist()

    team, reason = convert_limitless_decklist(dl, validator, rng)
    assert reason == "ok" and team is not None and len(team) == 6
    species = [m["species"] for m in team]
    assert "Floette-Eternal" in species
    assert "Indeedee-F" in species
    for mon, raw in zip(team, dl):
        assert mon["nature"] == raw["nature"]
        assert mon["level"] == 50
        assert all(mon["ivs"][s] == 31 for s in STATS)
        ev_vals = [mon["evs"][s] for s in STATS]
        assert all(0 <= v <= MAX_STAT_POINTS for v in ev_vals)
        assert sum(ev_vals) == MAX_TOTAL_POINTS
    # Relaxed Indeedee-F must keep 0 Speed SP
    indeedee = next(m for m in team if m["species"] == "Indeedee-F")
    assert indeedee["evs"]["spe"] == 0

    # Item Clause violation rejected
    dup_item = [dict(m) for m in dl]
    dup_item[1]["item"] = dup_item[0]["item"]
    bad_t, bad_r = convert_limitless_decklist(dup_item, validator, rng)
    assert bad_t is None and bad_r == "item_clause"

    # Species Clause violation rejected
    dup_sp = [dict(m) for m in dl]
    dup_sp[1]["id"] = "whimsicott"
    dup_sp[1]["name"] = "Whimsicott"
    bad_t2, bad_r2 = convert_limitless_decklist(dup_sp, validator, rng)
    assert bad_t2 is None and bad_r2 == "species_clause"


def test_resample_ots_spreads_varies_evs_preserves_ots():
    validator = RegulationValidator.load()
    base_team, reason = convert_limitless_decklist(_sample_limitless_decklist(), validator, random.Random(1))
    assert reason == "ok" and base_team is not None

    seen_spreads: set[tuple[tuple[int, ...], ...]] = set()
    for seed in range(15):
        res = resample_ots_spreads(base_team, random.Random(seed + 100), preserve_nature=True)
        for orig, new in zip(base_team, res):
            assert new["species"] == orig["species"]
            assert new["item"] == orig["item"]
            assert new["ability"] == orig["ability"]
            assert new["moves"] == orig["moves"]
            assert new["nature"] == orig["nature"]
            assert all(new["ivs"][s] == 31 for s in STATS)
            ev_vals = [new["evs"][s] for s in STATS]
            assert all(0 <= v <= MAX_STAT_POINTS for v in ev_vals)
            assert sum(ev_vals) == MAX_TOTAL_POINTS
        indeedee = next(m for m in res if m["species"] == "Indeedee-F")
        assert indeedee["evs"]["spe"] == 0
        seen_spreads.add(tuple(tuple(m["evs"][s] for s in STATS) for m in res))
    assert len(seen_spreads) >= 8


def test_scrape_limitless_mock_dedup_and_custom_guard():
    dl1 = _sample_limitless_decklist()
    dl1_reordered = list(reversed(dl1))
    dl2 = [dict(m) for m in dl1]
    dl2[0] = {**dl2[0], "attacks": ["Protect", "Tailwind", "Moonblast", "Helping Hand"]}

    bad_custom_dl = [
        {"id": "koraidon", "name": "Koraidon", "item": "Clear Amulet", "ability": "Orichalcum Pulse",
         "attacks": ["Collision Course", "Flare Blitz", "Flame Charge", "Protect"], "nature": "Jolly"}
    ] * 6

    class _FakeClient:
        def list_vgc_tournaments(self, **_kw):
            return [
                {"id": "t_md", "game": "VGC", "format": "M-D", "name": "Reg M-D Open", "date": "2026-12-23T18:00:00.000Z", "players": 64},
                {"id": "t_bad_custom", "game": "VGC", "format": "CUSTOM", "name": "Champions Cup", "date": "2026-12-22T18:00:00.000Z", "players": 32},
            ]

        def get_standings(self, tid: str):
            if tid == "t_md":
                return [
                    {"placing": 1, "record": {"wins": 8, "losses": 1, "ties": 0}, "decklist": dl1},
                    {"placing": 5, "record": {"wins": 6, "losses": 2, "ties": 0}, "decklist": dl1_reordered},
                    {"placing": 9, "record": {"wins": 5, "losses": 3, "ties": 0}, "decklist": dl2},
                    {"placing": 60, "record": {"wins": 0, "losses": 2, "ties": 0}, "decklist": dl2},
                ]
            return [{"placing": i + 1, "record": {"wins": 3, "losses": 2, "ties": 0}, "decklist": bad_custom_dl} for i in range(6)]

    payload = scrape_limitless_regmd(
        client=_FakeClient(),  # type: ignore[arg-type]
        validator=RegulationValidator.load(),
        min_players=16,
        min_wins=1,
        verbose=False,
    )
    assert payload["ots_only"] is True
    assert len(payload["teams"]) == 2
    assert payload["archetypes"][0]["occurrences"] == 2
    assert payload["archetypes"][0]["weight"] > payload["archetypes"][1]["weight"]
    assert team_ots_signature(payload["teams"][0]) != team_ots_signature(payload["teams"][1])
    assert standing_weight({"placing": 1, "record": {"wins": 8, "losses": 0, "ties": 0}}, 64) > standing_weight(
        {"placing": 32, "record": {"wins": 2, "losses": 4, "ties": 0}}, 64
    )


def test_ots_only_pool_resampling_in_build_team_list(tmp_path: Path):
    validator = RegulationValidator.load()
    t1, r1 = convert_limitless_decklist(_sample_limitless_decklist(), validator, random.Random(10))
    assert r1 == "ok" and t1 is not None
    pool_path = tmp_path / "ots_pool.json"
    pool_path.write_text(json.dumps({
        "ots_only": True,
        "archetypes": [{"label": "test", "weight": 1.0}],
        "teams": [t1],
    }), encoding="utf-8")
    assert is_ots_only_pool(pool_path)

    # Clean eval (mutate_frac=0.0) preserves static spreads verbatim
    clean_teams, _, _ = build_team_list(str(pool_path), random.Random(1), mutate_frac=0.0, pool_size=8)
    assert clean_teams is not None and len(clean_teams) == 8
    assert all(t[0]["evs"] == t1[0]["evs"] for t in clean_teams)

    # Training (mutate_frac>0.0) resamples spreads across drawn copies while preserving OTS
    train_teams, _, _ = build_team_list(str(pool_path), random.Random(2), mutate_frac=0.25, pool_size=24)
    assert train_teams is not None and len(train_teams) == 24
    distinct_evs = {tuple(t[0]["evs"][s] for s in STATS) for t in train_teams}
    assert len(distinct_evs) >= 4
    for t in train_teams:
        assert [m["species"] for m in t] == [m["species"] for m in t1]
        assert [m["moves"] for m in t] == [m["moves"] for m in t1]


def test_scraped_limitless_pool_if_present():
    if not LIMITLESS_REGMD_POOL_PATH.is_file():
        pytest.skip("pools/teams_limitless_regmd.json not yet scraped")
    assert is_ots_only_pool(LIMITLESS_REGMD_POOL_PATH)
    teams, weights = load_teams_json(LIMITLESS_REGMD_POOL_PATH)
    assert len(teams) >= 100
    assert len(weights) == len(teams) and all(w > 0 for w in weights)
    for team in teams:
        assert len(team) == 6
        for m in team:
            assert m["level"] == 50
            assert all(m["ivs"][s] == 31 for s in STATS)
            ev_vals = [m["evs"][s] for s in STATS]
            assert all(0 <= v <= MAX_STAT_POINTS for v in ev_vals) and sum(ev_vals) <= MAX_TOTAL_POINTS
    tp, species = build_team_pool("limitless", random.Random(7), mutate_frac=0.35, pool_size=128)
    assert tp is not None and len(tp) == 128 and len(species) >= 20
    mix_tp, _ = build_team_pool("vgc_mix", random.Random(8), mutate_frac=0.35, pool_size=128, meta_frac=0.6)
    assert mix_tp is not None and len(mix_tp) == 128
    env = ppk_py.Env("fast,01", teams[0], teams[1])
    assert env.request_state(0) == "teampreview"
