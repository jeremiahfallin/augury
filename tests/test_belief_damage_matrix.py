"""Focused unit tests for `belief.py` damage calculation, modifiers, and multi-turn Bayesian updates."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ppokemon_rl.belief import (
    _EV_MOVE,
    MonBelief,
    SpreadBeliefTracker,
    _estimate_damage_range,
    _lookup_move_by_name,
    _TurnSnapshot,
    boost_mult,
    build_candidate_pool_and_prior,
    type_effectiveness,
)


def _base_dmg_kwargs(**overrides):
    kw = {
        "bp": 100,
        "move_type": "Normal",
        "cat": 0,
        "is_spread": False,
        "n_targets": 1,
        "atk_stat": 150,
        "atk_boost": 0,
        "def_stat": 100,
        "def_boost": 0,
        "atk_types": ["Fighting"],  # non-STAB by default
        "def_types": ["Normal"],
        "atk_item": "",
        "atk_item_gone": False,
        "def_item": "",
        "def_item_gone": False,
        "atk_ability": "",
        "def_ability": "",
        "atk_status": "",
        "weather": "",
        "terrain": "",
        "def_screen": False,
    }
    kw.update(overrides)
    return kw


def test_type_effectiveness_chart_matrix():
    # Single-type super-effective, neutral, resist, immunity
    assert type_effectiveness("Fire", ["Grass"]) == pytest.approx(2.0)
    assert type_effectiveness("Fire", ["Normal"]) == pytest.approx(1.0)
    assert type_effectiveness("Fire", ["Water"]) == pytest.approx(0.5)
    assert type_effectiveness("Ground", ["Flying"]) == pytest.approx(0.0)
    assert type_effectiveness("Electric", ["Ground"]) == pytest.approx(0.0)
    assert type_effectiveness("Normal", ["Ghost"]) == pytest.approx(0.0)
    assert type_effectiveness("Fighting", ["Ghost"]) == pytest.approx(0.0)
    assert type_effectiveness("Ghost", ["Normal"]) == pytest.approx(0.0)
    assert type_effectiveness("Dragon", ["Fairy"]) == pytest.approx(0.0)
    assert type_effectiveness("Psychic", ["Dark"]) == pytest.approx(0.0)
    assert type_effectiveness("Poison", ["Steel"]) == pytest.approx(0.0)

    # Dual-type 4x, 0.25x, canceling 2x * 0.5x = 1x, and immunity overriding weakness
    assert type_effectiveness("Ice", ["Dragon", "Ground"]) == pytest.approx(4.0)
    assert type_effectiveness("Grass", ["Fire", "Flying"]) == pytest.approx(0.25)
    assert type_effectiveness("Water", ["Fire", "Water"]) == pytest.approx(1.0)
    assert type_effectiveness("Ground", ["Steel", "Flying"]) == pytest.approx(0.0)

    # Unknown/empty move type or empty defender type entry safely defaults to 1.0
    assert type_effectiveness("", ["Grass"]) == pytest.approx(1.0)
    assert type_effectiveness("Stellar", ["Dragon"]) == pytest.approx(1.0)
    assert type_effectiveness("Fire", ["Grass", ""]) == pytest.approx(2.0)


def test_boost_mult_full_range_and_clamping():
    expected = {
        -6: 2.0 / 8.0,
        -5: 2.0 / 7.0,
        -4: 2.0 / 6.0,
        -3: 2.0 / 5.0,
        -2: 2.0 / 4.0,
        -1: 2.0 / 3.0,
        0: 1.0,
        1: 1.5,
        2: 2.0,
        3: 2.5,
        4: 3.0,
        5: 3.5,
        6: 4.0,
    }
    for stage, val in expected.items():
        assert boost_mult(stage) == pytest.approx(val)
    # Out-of-bounds stages clamp to [-6, +6]
    assert boost_mult(-9) == pytest.approx(0.25)
    assert boost_mult(12) == pytest.approx(4.0)


def test_spread_075x_modifier():
    single = _estimate_damage_range(**_base_dmg_kwargs(is_spread=False, n_targets=1))
    spread_one = _estimate_damage_range(**_base_dmg_kwargs(is_spread=True, n_targets=1))
    spread_two = _estimate_damage_range(**_base_dmg_kwargs(is_spread=True, n_targets=2))
    assert single is not None and spread_one is not None and spread_two is not None
    # Spread hitting only 1 target has no 0.75x penalty
    assert spread_one == single
    # Spread hitting 2+ targets applies exact 0.75x multiplier
    assert spread_two[1] == pytest.approx(round(single[1] * 0.75), abs=1)
    assert spread_two[0] < single[0]


def test_weather_modifiers_sun_rain_sandstorm_snow():
    # Sun boosts Fire 1.5x and weakens Water 0.5x
    fire_clear = _estimate_damage_range(**_base_dmg_kwargs(move_type="Fire", cat=1))
    fire_sun = _estimate_damage_range(**_base_dmg_kwargs(move_type="Fire", cat=1, weather="sunnyday"))
    fire_rain = _estimate_damage_range(**_base_dmg_kwargs(move_type="Fire", cat=1, weather="raindance"))
    assert fire_clear and fire_sun and fire_rain
    assert fire_sun[1] == pytest.approx(round(fire_clear[1] * 1.5), abs=1)
    assert fire_rain[1] == pytest.approx(round(fire_clear[1] * 0.5), abs=1)

    water_clear = _estimate_damage_range(**_base_dmg_kwargs(move_type="Water", cat=1))
    water_rain = _estimate_damage_range(**_base_dmg_kwargs(move_type="Water", cat=1, weather="raindance"))
    water_sun = _estimate_damage_range(**_base_dmg_kwargs(move_type="Water", cat=1, weather="sunnyday"))
    assert water_clear and water_rain and water_sun
    assert water_rain[1] == pytest.approx(round(water_clear[1] * 1.5), abs=1)
    assert water_sun[1] == pytest.approx(round(water_clear[1] * 0.5), abs=1)

    # Sandstorm boosts Rock-type SpD by 1.5x (special only, not physical or non-Rock)
    spec_rock_clear = _estimate_damage_range(**_base_dmg_kwargs(move_type="Psychic", cat=1, def_types=["Rock"]))
    spec_rock_sand = _estimate_damage_range(**_base_dmg_kwargs(move_type="Psychic", cat=1, def_types=["Rock"], weather="sandstorm"))
    phys_rock_clear = _estimate_damage_range(**_base_dmg_kwargs(move_type="Psychic", cat=0, def_types=["Rock"]))
    phys_rock_sand = _estimate_damage_range(**_base_dmg_kwargs(move_type="Psychic", cat=0, def_types=["Rock"], weather="sandstorm"))
    spec_norm_clear = _estimate_damage_range(**_base_dmg_kwargs(move_type="Psychic", cat=1, def_types=["Normal"]))
    spec_norm_sand = _estimate_damage_range(**_base_dmg_kwargs(move_type="Psychic", cat=1, def_types=["Normal"], weather="sandstorm"))
    assert spec_rock_clear and spec_rock_sand
    assert spec_rock_sand[1] < spec_rock_clear[1]
    assert spec_rock_sand[1] == pytest.approx(round(spec_rock_clear[1] / 1.5), abs=2)
    assert phys_rock_sand == phys_rock_clear
    assert spec_norm_sand == spec_norm_clear

    # Snow boosts Ice-type Def by 1.5x (physical only, not special or non-Ice)
    phys_ice_clear = _estimate_damage_range(**_base_dmg_kwargs(move_type="Normal", cat=0, def_types=["Ice"]))
    phys_ice_snow = _estimate_damage_range(**_base_dmg_kwargs(move_type="Normal", cat=0, def_types=["Ice"], weather="snow"))
    spec_ice_clear = _estimate_damage_range(**_base_dmg_kwargs(move_type="Normal", cat=1, def_types=["Ice"]))
    spec_ice_snow = _estimate_damage_range(**_base_dmg_kwargs(move_type="Normal", cat=1, def_types=["Ice"], weather="snow"))
    assert phys_ice_clear and phys_ice_snow
    assert phys_ice_snow[1] < phys_ice_clear[1]
    assert phys_ice_snow[1] == pytest.approx(round(phys_ice_clear[1] / 1.5), abs=2)
    assert spec_ice_snow == spec_ice_clear


def test_terrain_modifiers_grassy_electric_psychic_misty():
    # Grassy / Electric / Psychic boost matching type by 1.3x for grounded attackers only
    for terrain_name, mtype in (
        ("grassyterrain", "Grass"),
        ("electricterrain", "Electric"),
        ("psychicterrain", "Psychic"),
    ):
        base = _estimate_damage_range(**_base_dmg_kwargs(move_type=mtype, cat=1, atk_types=["Normal"], def_types=["Normal"]))
        boosted = _estimate_damage_range(
            **_base_dmg_kwargs(move_type=mtype, cat=1, atk_types=["Normal"], def_types=["Normal"], terrain=terrain_name)
        )
        flying_atk = _estimate_damage_range(
            **_base_dmg_kwargs(move_type=mtype, cat=1, atk_types=["Flying"], def_types=["Normal"], terrain=terrain_name)
        )
        levitate_atk = _estimate_damage_range(
            **_base_dmg_kwargs(
                move_type=mtype, cat=1, atk_types=["Normal"], def_types=["Normal"],
                atk_ability="Levitate", terrain=terrain_name,
            )
        )
        assert base and boosted and flying_atk and levitate_atk
        assert boosted[1] > base[1]
        assert boosted[1] == pytest.approx(round(base[1] * 1.3), abs=2)
        assert flying_atk == base
        assert levitate_atk == base

    # Misty Terrain halves Dragon move BP against grounded defenders only
    drg_base = _estimate_damage_range(**_base_dmg_kwargs(move_type="Dragon", cat=1, atk_types=["Normal"], def_types=["Normal"]))
    drg_misty = _estimate_damage_range(
        **_base_dmg_kwargs(move_type="Dragon", cat=1, atk_types=["Normal"], def_types=["Normal"], terrain="mistyterrain")
    )
    drg_flying_def = _estimate_damage_range(
        **_base_dmg_kwargs(move_type="Dragon", cat=1, atk_types=["Normal"], def_types=["Flying"], terrain="mistyterrain")
    )
    assert drg_base and drg_misty and drg_flying_def
    assert drg_misty[1] == pytest.approx(round(drg_base[1] * 0.5), abs=2)
    assert drg_flying_def == drg_base


def test_damage_modifying_abilities():
    # 1. Explicitly modeled abilities: Huge Power & Thick Fat
    phys_base = _estimate_damage_range(**_base_dmg_kwargs(cat=0))
    phys_huge = _estimate_damage_range(**_base_dmg_kwargs(cat=0, atk_ability="Huge Power"))
    spec_base = _estimate_damage_range(**_base_dmg_kwargs(cat=1))
    spec_huge = _estimate_damage_range(**_base_dmg_kwargs(cat=1, atk_ability="Huge Power"))
    assert phys_base and phys_huge and spec_base and spec_huge
    assert phys_huge[1] == pytest.approx(phys_base[1] * 2, abs=3)
    assert spec_huge == spec_base  # Huge Power only doubles physical Attack

    fire_base = _estimate_damage_range(**_base_dmg_kwargs(move_type="Fire", cat=1))
    fire_tf = _estimate_damage_range(**_base_dmg_kwargs(move_type="Fire", cat=1, def_ability="Thick Fat"))
    ice_base = _estimate_damage_range(**_base_dmg_kwargs(move_type="Ice", cat=1))
    ice_tf = _estimate_damage_range(**_base_dmg_kwargs(move_type="Ice", cat=1, def_ability="Thick Fat"))
    water_base = _estimate_damage_range(**_base_dmg_kwargs(move_type="Water", cat=1))
    water_tf = _estimate_damage_range(**_base_dmg_kwargs(move_type="Water", cat=1, def_ability="Thick Fat"))
    assert fire_base and fire_tf and ice_base and ice_tf
    assert fire_tf[1] == pytest.approx(round(fire_base[1] * 0.5), abs=2)
    assert ice_tf[1] == pytest.approx(round(ice_base[1] * 0.5), abs=2)
    assert water_tf == water_base

    # 2. Complex/conditional abilities are intentionally skipped (return None so belief updates never bias)
    for atk_ab in ("Tough Claws", "Technician"):
        assert _estimate_damage_range(**_base_dmg_kwargs(atk_ability=atk_ab)) is None
    for def_ab in ("Multiscale", "Ice Scales", "Fur Coat"):
        assert _estimate_damage_range(**_base_dmg_kwargs(def_ability=def_ab)) is None


def _make_snapshot(
    *,
    turn: int,
    own_hp: int = 180,
    own_maxhp: int = 180,
    own_spe: int = 130,
    own_atk: int = 160,
    own_def: int = 110,
    own_spa: int = 160,
    own_spd: int = 110,
    foe_hp_pct: int = 100,
    foe_bs: tuple[int, ...] = (90, 120, 90, 120, 90, 95),
    foe_types: list[str] | None = None,
    own_types: list[str] | None = None,
    foe_ability: str = "Pressure",
    own_ability: str = "Pressure",
    canon_history: list[tuple[int, int, int, int, int]] | None = None,
) -> _TurnSnapshot:
    return _TurnSnapshot(
        turn=turn,
        weather="",
        terrain="",
        trick_room=False,
        own_tailwind=False,
        foe_tailwind=False,
        own_reflect=False,
        own_lightscreen=False,
        own_auroraveil=False,
        foe_reflect=False,
        foe_lightscreen=False,
        foe_auroraveil=False,
        own_mons={
            0: {
                "teamIndex": 0,
                "active": True,
                "fainted": False,
                "hp": own_hp,
                "maxhp": own_maxhp,
                "stats": {"atk": own_atk, "def": own_def, "spa": own_spa, "spd": own_spd, "spe": own_spe},
                "boosts": {},
                "item": "",
                "itemGone": True,
                "ability": own_ability,
                "status": "",
                "types": own_types or ["Normal"],
                "volatiles": {},
            }
        },
        foe_mons={
            0: {
                "teamIndex": 0,
                "active": True,
                "fainted": False,
                "hp_pct": foe_hp_pct,
                "baseStats": foe_bs,
                "boosts": {},
                "item": "",
                "itemGone": True,
                "ability": foe_ability,
                "status": "",
                "types": foe_types or ["Normal"],
                "volatiles": {},
                "species": "TestMon",
            }
        },
        canon_history=list(canon_history or []),
    )


def _tracker_with_foe(
    foe_bs: tuple[int, ...] = (90, 120, 90, 120, 90, 95),
    moves: list[str] | None = None,
) -> SpreadBeliefTracker:
    tr = SpreadBeliefTracker()
    cands, log_w = build_candidate_pool_and_prior(
        foe_bs, "", "Pressure", moves or ["flamethrower", "dragonclaw", "protect", "icebeam"],
    )
    tr._beliefs[0] = MonBelief(team_index=0, species="TestMon", candidates=cands, log_weights=log_w)
    return tr


def test_multihit_moves_skipped_in_damage_updates():
    tr = _tracker_with_foe(moves=["rockblast", "flamethrower", "protect", "icebeam"])
    rock_blast = _lookup_move_by_name("rockblast")
    assert rock_blast is not None and rock_blast.multihit

    prev = _make_snapshot(turn=1, own_hp=180)
    curr = _make_snapshot(
        turn=2,
        own_hp=110,
        canon_history=[(_EV_MOVE, 1, 0, 0, rock_blast.move_id)],
    )
    p_before = tr.beliefs[0].probs.copy()
    tr._process_turn(prev, curr)
    assert tr.beliefs[0].damage_updates == 0
    assert np.allclose(tr.beliefs[0].probs, p_before)


def test_critical_hit_band_applies_soft_likelihood_without_zeroing_true_spread():
    foe_bs = (90, 120, 90, 120, 90, 95)
    tr = _tracker_with_foe(foe_bs=foe_bs, moves=["flamethrower", "icebeam", "protect", "dragonpulse"])
    flamethrower = _lookup_move_by_name("flamethrower")
    assert flamethrower is not None

    # Find a low-SpA candidate (spa EV == 0) and compute a 1.5x critical-hit damage from it
    b = tr.beliefs[0]
    low_idx = next(i for i, c in enumerate(b.candidates) if c.evs[3] == 0 and c.plus != "spa")
    low_spa = b.candidates[low_idx].raw_stat(foe_bs, "spa")
    lo, hi = _estimate_damage_range(
        bp=flamethrower.bp, move_type=flamethrower.move_type, cat=flamethrower.cat,
        is_spread=False, n_targets=1, atk_stat=low_spa, atk_boost=0,
        def_stat=110, def_boost=0, atk_types=["Normal"], def_types=["Normal"],
        atk_item="", atk_item_gone=True, def_item="", def_item_gone=True,
        atk_ability="Pressure", def_ability="Pressure", atk_status="",
        weather="", terrain="", def_screen=False,
    )
    crit_dmg = int(round(0.5 * (lo + hi) * 1.5))

    prev = _make_snapshot(turn=1, own_hp=250, own_maxhp=250, foe_bs=foe_bs)
    curr = _make_snapshot(
        turn=2, own_hp=250 - crit_dmg, own_maxhp=250, foe_bs=foe_bs,
        canon_history=[(_EV_MOVE, 1, 0, 0, flamethrower.move_id)],
    )
    tr._process_turn(prev, curr)

    # Damage update ran; the crit-hit candidate retained finite, non-zero probability (> 0.15 floor vs non-crit)
    assert b.damage_updates == 1
    assert math.isclose(float(b.probs.sum()), 1.0, abs_tol=1e-6)
    assert float(b.probs[low_idx]) > 1e-4


def test_multiturn_tracker_pruning_speed_offense_and_defense():
    """Verify multi-turn Bayesian updates sharpen Speed, Offense (Case A), and Bulk (Case B) cumulatively."""
    foe_bs = (90, 60, 90, 125, 90, 95)
    tr = _tracker_with_foe(foe_bs=foe_bs, moves=["flamethrower", "icebeam", "protect", "dragonpulse"])
    b = tr.beliefs[0]

    flamethrower = _lookup_move_by_name("flamethrower")
    thunderbolt = _lookup_move_by_name("thunderbolt")
    assert flamethrower is not None and thunderbolt is not None

    # True hidden foe spread: max SpA + max Speed Timid (hp=2, spa=32, spe=32, +spe/-atk -> fast & frail, high SpA)
    true_idx = next(i for i, c in enumerate(b.candidates) if c.evs[5] == 32 and c.evs[3] == 32 and c.plus == "spe")
    true_cand = b.candidates[true_idx]
    true_hp = true_cand.raw_stat(foe_bs, "hp")
    true_spa = true_cand.raw_stat(foe_bs, "spa")
    true_spd = true_cand.raw_stat(foe_bs, "spd")

    # Turn 1 -> 2: Foe outspeeds our 135-Speed mon AND hits us with Flamethrower (Case A: high SpA damage)
    _f_lo, f_hi = _estimate_damage_range(
        bp=flamethrower.bp, move_type=flamethrower.move_type, cat=flamethrower.cat,
        is_spread=False, n_targets=1, atk_stat=true_spa, atk_boost=0,
        def_stat=105, def_boost=0, atk_types=["Normal"], def_types=["Normal"],
        atk_item="", atk_item_gone=True, def_item="", def_item_gone=True,
        atk_ability="Pressure", def_ability="Pressure", atk_status="",
        weather="", terrain="", def_screen=False,
    )
    obs_foe_dmg = f_hi  # top roll cleanly distinguishes max-SpA from 0-SpA spreads

    # Use a non-damaging priority-0 own move (Taunt) so neither side is protected and speed pair is clean (prio 0 vs 0)
    taunt = _lookup_move_by_name("taunt")
    assert taunt is not None
    h1 = [(_EV_MOVE, 1, 0, 0, flamethrower.move_id), (_EV_MOVE, 0, 0, 0, taunt.move_id)]

    s1 = _make_snapshot(turn=1, own_hp=250, own_maxhp=250, own_spe=135, own_spd=105, foe_hp_pct=100, foe_bs=foe_bs)
    s2 = _make_snapshot(
        turn=2, own_hp=250 - obs_foe_dmg, own_maxhp=250, own_spe=135, own_spd=105,
        foe_hp_pct=100, foe_bs=foe_bs, canon_history=h1,
    )
    ent_0 = b.entropy()
    tr._process_turn(s1, s2)
    assert b.speed_updates == 1
    assert b.damage_updates == 1
    assert b.spe_lb > 135
    ent_1 = b.entropy()
    assert ent_1 < ent_0

    # Turn 2 -> 3: Our mon hits foe with Thunderbolt (Case B: frail hp=2 / spd=0 foe takes large HP% drop)
    _o_lo, o_hi = _estimate_damage_range(
        bp=thunderbolt.bp, move_type=thunderbolt.move_type, cat=thunderbolt.cat,
        is_spread=False, n_targets=1, atk_stat=180, atk_boost=0,
        def_stat=true_spd, def_boost=0, atk_types=["Normal"], def_types=["Normal"],
        atk_item="", atk_item_gone=True, def_item="", def_item_gone=True,
        atk_ability="Pressure", def_ability="Pressure", atk_status="",
        weather="", terrain="", def_screen=False,
    )
    foe_pct_drop = int(round(100.0 * o_hi / true_hp))
    h2 = h1 + [(_EV_MOVE, 1, 0, 0, taunt.move_id), (_EV_MOVE, 0, 0, 0, thunderbolt.move_id)]
    s3 = _make_snapshot(
        turn=3, own_hp=250 - obs_foe_dmg, own_maxhp=250, own_spe=135, own_spa=180, own_spd=105,
        foe_hp_pct=100 - foe_pct_drop, foe_bs=foe_bs, canon_history=h2,
    )
    s2.own_mons[0]["stats"]["spa"] = 180
    tr._process_turn(s2, s3)

    assert b.speed_updates == 2
    assert b.damage_updates == 2
    assert math.isclose(float(b.probs.sum()), 1.0, abs_tol=1e-6)
    # Cumulative posterior concentrates strongly on fast + high-SpA + frail spreads matching true_cand
    fast_off_mass = sum(
        float(b.probs[i])
        for i, c in enumerate(b.candidates)
        if c.raw_stat(foe_bs, "spe") > 135 and c.evs[3] >= 18
    )
    assert fast_off_mass > 0.85, f"expected >0.85 mass on fast offensive spreads, got {fast_off_mass:.3f}"
    assert b.entropy() <= ent_1 + 1e-6


def test_complex_def_ability_prevents_corrupted_damage_update():
    """Complex defense abilities (e.g., Multiscale / Ice Scales / Fur Coat) cleanly skip Case B updates."""
    foe_bs = (90, 60, 90, 125, 90, 95)
    thunderbolt = _lookup_move_by_name("thunderbolt")
    assert thunderbolt is not None

    for def_ab in ("Multiscale", "Ice Scales", "Fur Coat"):
        tr = _tracker_with_foe(foe_bs=foe_bs)
        s1 = _make_snapshot(turn=1, foe_hp_pct=100, foe_bs=foe_bs, foe_ability=def_ab)
        s2 = _make_snapshot(
            turn=2, foe_hp_pct=60, foe_bs=foe_bs, foe_ability=def_ab,
            canon_history=[(_EV_MOVE, 0, 0, 0, thunderbolt.move_id)],
        )
        p_before = tr.beliefs[0].probs.copy()
        tr._process_turn(s1, s2)
        assert tr.beliefs[0].damage_updates == 0
        assert np.allclose(tr.beliefs[0].probs, p_before)
