"""Unit tests for honest OTS Bayesian spread tracking (`belief.py`)."""

from __future__ import annotations

import random

import numpy as np
import ppk_py

from ppokemon_rl.belief import (
    SpreadBeliefTracker,
    build_candidate_pool_and_prior,
    calc_hp,
    calc_stat,
    effective_speed,
)
from ppokemon_rl.search import MatrixSearcher, SearchConfig
from ppokemon_rl.transformer import AgentConfig, LoopedEntityTransformer


def _make_set(species: str, item: str, ability: str, moves: list[str], evs: dict[str, int], nature: str) -> dict:
    return {
        "species": species,
        "item": item,
        "ability": ability,
        "moves": moves,
        "evs": evs,
        "nature": nature,
        "level": 50,
    }


def test_champions_stat_formula_matches_engine():
    t0 = ppk_py.random_team("fast,0000000000000011")
    t1 = ppk_py.random_team("fast,0000000000000022")
    env = ppk_py.Env("fast,0000000000000033", t0, t1)
    obs = env.observation(0)
    foe_bs = obs["foe"]["pokemon"][0]["baseStats"]  # public Pokédex baseStats

    for sp in (0, 2, 16, 32):
        for plus, minus in (("spe", "spa"), ("atk", "spe")):
            c = env.clone()
            c.set_spreads(1, [{"evs": [sp, sp, sp, sp, sp, sp], "plus": plus, "minus": minus}] * 6)
            m = c.omniscient_state()["sides"][1]["mons"][0]
            assert m["maxhp"] == calc_hp(foe_bs[0], sp)
            l50 = m["baseStats"]
            for i, nm in enumerate(("atk", "def", "spa", "spd", "spe"), start=1):
                nat = 1.1 if nm == plus else (0.9 if nm == minus else 1.0)
                assert l50[nm] == calc_stat(foe_bs[i], sp, nat), f"mismatch on {nm} sp={sp} +{plus}/-{minus}"

    # Effective speed sanity (Scarf + Tailwind + Paralysis + Weather)
    assert effective_speed(100, 0, item="choicescarf") == 150
    assert effective_speed(100, 0, tailwind=True) == 200
    assert effective_speed(100, 0, status="par") == 50
    assert effective_speed(100, 0, ability="chlorophyll", weather="sunnyday") == 200
    assert effective_speed(100, 1) == 150


def test_ots_priors_respect_items_moves_and_special_garchomp():
    # 1. Choice Scarf Basculegion (base spe 78): overwhelmingly max-Speed
    cands, log_w = build_candidate_pool_and_prior(
        (120, 112, 65, 80, 75, 78), "Choice Scarf", "Adaptability",
        ["flipturn", "wavecrash", "lastrespects", "aquajet"],
    )
    p = np.exp(log_w)
    fast_mass = sum(float(p[i]) for i, c in enumerate(cands) if c.evs[5] >= 28)
    assert fast_mass > 0.85, f"Scarf fast mass too low: {fast_mass:.3f}"
    # Physical offense (atk > 0, spa == 0)
    map_c = cands[int(np.argmax(p))]
    assert map_c.evs[1] >= 18 and map_c.evs[3] == 0

    # 2. Focus Sash Venusaur (base spe 80): overwhelmingly max-Speed + SpA
    cands, log_w = build_candidate_pool_and_prior(
        (80, 82, 83, 100, 100, 80), "Focus Sash", "Chlorophyll",
        ["sludgebomb", "earthpower", "sleeppowder", "protect"],
    )
    p = np.exp(log_w)
    assert sum(float(p[i]) for i, c in enumerate(cands) if c.evs[5] >= 28) > 0.85
    map_c = cands[int(np.argmax(p))]
    assert map_c.evs[3] >= 24 and map_c.evs[1] == 0

    # 3. Special Garchomp (Garchompite Z, base Atk 130 > SpA 80, but all special moves!)
    cands, log_w = build_candidate_pool_and_prior(
        (108, 130, 95, 80, 85, 102), "Garchompite Z", "Rough Skin",
        ["dracometeor", "earthpower", "fireblast", "protect"],
    )
    p = np.exp(log_w)
    map_c = cands[int(np.argmax(p))]
    assert map_c.evs[3] >= 18 and map_c.evs[1] == 0, f"Special Garchomp should invest SpA, got {map_c}"

    # 4. Bulky support Incineroar (Sitrus Berry)
    cands, log_w = build_candidate_pool_and_prior(
        (95, 115, 90, 80, 90, 60), "Sitrus Berry", "Intimidate",
        ["fakeout", "partingshot", "willowisp", "flareblitz"],
    )
    p = np.exp(log_w)
    bulky_mass = sum(float(p[i]) for i, c in enumerate(cands) if c.evs[0] >= 24)
    assert bulky_mass > 0.75, f"Support Incineroar bulky mass too low: {bulky_mass:.3f}"


def test_tracker_never_peeks_at_hidden_opponent_spreads():
    """Two envs differing ONLY in hidden opponent EVs/nature must produce bit-identical Turn-1 beliefs."""
    t0 = ppk_py.random_team("fast,0000000000000101")
    t1 = ppk_py.random_team("fast,0000000000000102")
    e_a = ppk_py.Env("fast,0000000000000103", t0, t1)
    e_b = ppk_py.Env("fast,0000000000000103", t0, t1)
    e_a.set_spreads(1, [{"evs": [2, 32, 0, 0, 0, 32], "plus": "spe", "minus": "spa"}] * 6)
    e_b.set_spreads(1, [{"evs": [32, 0, 32, 0, 2, 0], "plus": "def", "minus": "spe"}] * 6)
    # Advance Team Preview identically
    e_a.step("team 1, 2, 3, 4", "team 1, 2, 3, 4")
    e_b.step("team 1, 2, 3, 4", "team 1, 2, 3, 4")

    tr_a, tr_b = SpreadBeliefTracker(), SpreadBeliefTracker()
    # Observe Team Preview first so all 6 OTS beliefs are initialized, then Turn 1
    e_a0 = ppk_py.Env("fast,0000000000000103", t0, t1)
    e_b0 = ppk_py.Env("fast,0000000000000103", t0, t1)
    e_a0.set_spreads(1, [{"evs": [2, 32, 0, 0, 0, 32], "plus": "spe", "minus": "spa"}] * 6)
    e_b0.set_spreads(1, [{"evs": [32, 0, 32, 0, 2, 0], "plus": "def", "minus": "spe"}] * 6)
    tr_a.observe(e_a0, 0)
    tr_b.observe(e_b0, 0)
    e_a0.step("team 1, 2, 3, 4", "team 1, 2, 3, 4")
    e_b0.step("team 1, 2, 3, 4", "team 1, 2, 3, 4")
    tr_a.observe(e_a0, 0)
    tr_b.observe(e_b0, 0)
    assert len(tr_a.beliefs) == 6
    for ti in range(6):
        assert np.array_equal(tr_a.beliefs[ti].log_weights, tr_b.beliefs[ti].log_weights)


def test_speed_order_and_damage_updates_sharpen_posterior():
    """Verify live move-order and clean single-hit damage narrow the opponent's spread belief."""
    # Construct two controlled 4-mon-capable teams where our mon has exact intermediate Speed (130),
    # and the opponent's mon (base spe 85, e.g. Rillaboom/Nidoking-speed tier -> raw spe 105..150)
    # either outspeeds (spe=32, Jolly -> 150 > 130) or underspeeds (spe=0, Brave -> 94 < 130).
    own_team = [
        _make_set("Charizard", "Heavy-Duty Boots", "Blaze", ["airslash", "flamethrower", "protect", "dragonpulse"],
                  {"hp": 32, "atk": 0, "def": 16, "spa": 0, "spd": 8, "spe": 10}, "Modest"),  # spe = 100+20+10 = 130
        _make_set("Incineroar", "Heavy-Duty Boots", "Blaze", ["darkestlariat", "protect", "taunt", "helpinghand"],
                  {"hp": 32, "atk": 0, "def": 16, "spa": 0, "spd": 18, "spe": 0}, "Impish"),
        _make_set("Archaludon", "Heavy-Duty Boots", "Sturdy", ["flashcannon", "dragonpulse", "protect", "bodypress"],
                  {"hp": 32, "atk": 0, "def": 16, "spa": 18, "spd": 0, "spe": 0}, "Modest"),
        _make_set("Whimsicott", "Heavy-Duty Boots", "Infiltrator", ["moonblast", "energyball", "protect", "tailwind"],
                  {"hp": 32, "atk": 0, "def": 16, "spa": 0, "spd": 18, "spe": 0}, "Calm"),
        _make_set("Pelipper", "Heavy-Duty Boots", "Keen Eye", ["scald", "airslash", "protect", "tailwind"],
                  {"hp": 32, "atk": 0, "def": 16, "spa": 18, "spd": 0, "spe": 0}, "Bold"),
        _make_set("Primarina", "Heavy-Duty Boots", "Torrent", ["moonblast", "scald", "protect", "haze"],
                  {"hp": 32, "atk": 0, "def": 16, "spa": 18, "spd": 0, "spe": 0}, "Modest"),
    ]
    opp_fast = [
        _make_set("Volcarona", "Heavy-Duty Boots", "Flame Body", ["flamethrower", "bugbuzz", "protect", "gigadrain"],
                  {"hp": 2, "atk": 0, "def": 0, "spa": 32, "spd": 0, "spe": 32}, "Timid"),  # spe=167 > 130, spa=187
        _make_set("Toxapex", "Heavy-Duty Boots", "Limber", ["scald", "sludgebomb", "protect", "haze"],
                  {"hp": 32, "atk": 0, "def": 16, "spa": 0, "spd": 18, "spe": 0}, "Bold"),
        _make_set("Garchomp", "Heavy-Duty Boots", "Sand Veil", ["dragonclaw", "earthquake", "protect", "rockslide"],
                  {"hp": 2, "atk": 32, "def": 0, "spa": 0, "spd": 0, "spe": 32}, "Jolly"),
        _make_set("Gholdengo", "Heavy-Duty Boots", "Good as Gold", ["shadowball", "flashcannon", "protect", "nastyplot"],
                  {"hp": 2, "atk": 0, "def": 0, "spa": 32, "spd": 0, "spe": 32}, "Timid"),
        _make_set("Rillaboom", "Heavy-Duty Boots", "Overgrow", ["woodhammer", "uturn", "protect", "knockoff"],
                  {"hp": 32, "atk": 32, "def": 0, "spa": 0, "spd": 0, "spe": 2}, "Adamant"),
        _make_set("Venusaur", "Heavy-Duty Boots", "Overgrow", ["sludgebomb", "energyball", "protect", "earthpower"],
                  {"hp": 2, "atk": 0, "def": 0, "spa": 32, "spd": 0, "spe": 32}, "Modest"),
    ]
    opp_slow = [dict(m) for m in opp_fast]
    opp_slow[0] = _make_set(
        "Volcarona", "Heavy-Duty Boots", "Flame Body", ["flamethrower", "bugbuzz", "protect", "gigadrain"],
        {"hp": 32, "atk": 0, "def": 32, "spa": 0, "spd": 2, "spe": 0}, "Bold",  # spe=120 < 130, spa=155
    )

    def _run_one_turn(opp_team):
        env = ppk_py.Env("fast,0000000000000777", own_team, opp_team)
        tr = SpreadBeliefTracker()
        tr.observe(env, 0)
        env.step("team 1, 2, 3, 4", "team 1, 2, 3, 4")
        tr.observe(env, 0)
        p_before = tr.beliefs[0].probs.copy()
        # Turn 1: Charizard uses airslash on Toxapex (+2, neutral!), Incineroar protects;
        # Volcarona uses flamethrower on Charizard (+1, 2x resisted -> solid ~55-75 dmg!), Toxapex protects.
        env.step("move dragonpulse +1, move protect", "move flamethrower +1, move protect")
        tr.observe(env, 0)
        return tr, p_before

    tr_fast, p0_fast = _run_one_turn(opp_fast)
    tr_slow, p0_slow = _run_one_turn(opp_slow)

    b_fast = tr_fast.beliefs[0]
    b_slow = tr_slow.beliefs[0]
    assert np.allclose(p0_fast, p0_slow)  # identical Turn-1 prior!
    assert b_fast.speed_updates >= 1
    assert b_slow.speed_updates >= 1

    # Fast Volcarona outsped 130-Speed Charizard -> mass on spe > 130 surges!
    volc_bs = (85, 60, 65, 135, 105, 100)
    fast_mass_after_fast = sum(
        float(b_fast.probs[i]) for i, c in enumerate(b_fast.candidates) if c.raw_stat(volc_bs, "spe") > 130
    )
    fast_mass_after_slow = sum(
        float(b_slow.probs[i]) for i, c in enumerate(b_slow.candidates) if c.raw_stat(volc_bs, "spe") > 130
    )
    assert fast_mass_after_fast > 0.90, f"expected >0.90 fast mass, got {fast_mass_after_fast:.3f}"
    assert fast_mass_after_slow < 0.25, f"expected <0.25 fast mass when undersped, got {fast_mass_after_slow:.3f}"

    # Damage update also fired (Volcarona Bug Buzz on Charizard + Charizard Dragon Pulse if not protected)
    assert b_fast.damage_updates >= 1 or b_slow.damage_updates >= 1


def test_matrix_searcher_with_belief_tracking_runs_cleanly():
    cfg_m = AgentConfig(arch="transformer", d_model=64, n_heads=4, loops=1, aux={"opp": 42})
    agent = LoopedEntityTransformer(cfg_m).eval()
    scfg = SearchConfig(
        top_k=4, opp_top_k=4, seeds=4, worlds=2, crn=True,
        determinize=True, determinize_spreads=True, belief_tracking=True,
        diverse_candidates=True, depth2_max_alive=2, search_preview=False,
        threads=2, amp=False,
    )
    sr = MatrixSearcher(agent, "cpu", scfg, rng=random.Random(1))
    env = ppk_py.Env(
        "fast,0000000000000999",
        ppk_py.random_team("fast,0000000000000991"),
        ppk_py.random_team("fast,0000000000000992"),
    )
    obs0 = env.observation(0)
    foe_species_by_ti = {
        int(fm.get("teamIndex", idx)): str(fm.get("species") or "")
        for idx, fm in enumerate(obs0["foe"]["pokemon"])
        if fm.get("known")
    }

    tracked_turns: list[int] = []
    for _ in range(10):
        if env.done:
            break
        ch0 = env.legal_choices(0)
        ch1 = env.legal_choices(1)
        c0 = sr.decide(env, 0, ch0).choice if ch0 else None
        c1 = ch1[0] if ch1 else None
        if sr._belief_trackers:
            tr = next(iter(sr._belief_trackers.values()))
            if tr._prev is not None:
                tracked_turns.append(tr._prev.turn)
        env.step(c0, c1)

    assert len(sr._belief_trackers) == 1
    tracker = next(iter(sr._belief_trackers.values()))
    # Verify real battle turn progression was observed by the tracker
    assert len(tracked_turns) >= 2
    assert tracked_turns == sorted(tracked_turns)
    assert tracked_turns[-1] > tracked_turns[0], f"expected tracker turn progression, got {tracked_turns}"

    # Verify all 6 opposing OTS Pokémon are tracked with valid normalized posteriors
    assert len(tracker.beliefs) == 6
    summary = tracker.summary()
    for ti, belief in tracker.beliefs.items():
        probs = belief.probs
        assert probs.shape == (len(belief.candidates),)
        assert np.all(np.isfinite(probs)) and np.all(probs >= 0.0)
        assert abs(float(probs.sum()) - 1.0) < 1e-6
        assert belief.species == foe_species_by_ti[ti]
        assert summary[ti]["species"] == foe_species_by_ti[ti]

    # Verify sampled spreads are legal Champions spreads consistent with each tracked foe's candidate pool
    worlds = tracker.sample_spreads_for_worlds(n_worlds=3, rng=random.Random(7), n_mons=6)
    assert len(worlds) == 3
    for w_idx, world in enumerate(worlds):
        assert len(world) == 6
        for ti, sp in enumerate(world):
            evs = sp["evs"]
            assert len(evs) == 6
            assert all(0 <= int(v) <= 32 for v in evs)
            assert sum(int(v) for v in evs) <= 66
            cand_keys = {(tuple(c.evs), c.plus, c.minus) for c in tracker.beliefs[ti].candidates}
            assert (tuple(evs), sp["plus"], sp["minus"]) in cand_keys
            if w_idx == 0:
                assert sp == tracker.beliefs[ti].map_spread().to_dict()
