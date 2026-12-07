"""Unit & integration tests for Closed Team Sheet (CTS) tracking, aux heads, PPO, and search."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import ppk_py
import pytest
import torch

from ppokemon_rl import auxiliary, ppo
from ppokemon_rl.agent import AgentConfig, load_agent, make_agent, save_agent
from ppokemon_rl.arena import Arena, PolicyPlayer
from ppokemon_rl.cts import (
    SingleEnvCTSTracker,
    VecCTSTracker,
    cts_dex_maps,
    sample_cts_world_sets,
)
from ppokemon_rl.evaluate import play_match
from ppokemon_rl.league import League
from ppokemon_rl.search import MatrixSearcher, SearchConfig, eval_search_match
from ppokemon_rl.structured import MON_KNOWN_COL, observe_env_structured
from ppokemon_rl.teams import build_team_pool


def _tiny_cts_transformer(*, cts: bool = True, aux_spec: str = "all,cts"):
    torch.manual_seed(0)
    return make_agent(AgentConfig(
        arch="transformer",
        d_model=32,
        n_heads=4,
        prelude_layers=1,
        core_layers=1,
        loops=2,
        pair_dim=16,
        aux=auxiliary.parse_heads(aux_spec),
        cts=cts,
    ))


def _make_team_variant(variant: int) -> list[dict]:
    """Two teams with identical 6 species (non-banner abilities!) and totally different sets/spreads."""
    if variant == 0:
        return [
            {"species": "Dragonite", "item": "Choice Band", "ability": "Multiscale",
             "moves": ["Extreme Speed", "Outrage", "Earthquake", "Low Kick"],
             "evs": {"hp": 4, "atk": 252, "spe": 252}, "nature": "Adamant", "level": 50},
            {"species": "Gholdengo", "item": "Life Orb", "ability": "Good as Gold",
             "moves": ["Make It Rain", "Shadow Ball", "Nasty Plot", "Protect"],
             "evs": {"hp": 4, "spa": 252, "spe": 252}, "nature": "Timid", "level": 50},
            {"species": "Kingambit", "item": "Assault Vest", "ability": "Defiant",
             "moves": ["Kowtow Cleave", "Sucker Punch", "Iron Head", "Low Kick"],
             "evs": {"hp": 252, "atk": 252, "spd": 4}, "nature": "Adamant", "level": 50},
            {"species": "Archaludon", "item": "Assault Vest", "ability": "Stamina",
             "moves": ["Electro Shot", "Flash Cannon", "Draco Meteor", "Body Press"],
             "evs": {"hp": 252, "def": 100, "spd": 156}, "nature": "Modest", "level": 50},
            {"species": "Garchomp", "item": "Clear Amulet", "ability": "Rough Skin",
             "moves": ["Earthquake", "Dragon Claw", "Stomping Tantrum", "Protect"],
             "evs": {"atk": 252, "spd": 4, "spe": 252}, "nature": "Jolly", "level": 50},
            {"species": "Primarina", "item": "Leftovers", "ability": "Liquid Voice",
             "moves": ["Hyper Voice", "Moonblast", "Haze", "Protect"],
             "evs": {"hp": 252, "def": 100, "spa": 156}, "nature": "Modest", "level": 50},
        ]
    return [
        {"species": "Dragonite", "item": "Loaded Dice", "ability": "Inner Focus",
         "moves": ["Scale Shot", "Tailwind", "Haze", "Protect"],
         "evs": {"hp": 252, "def": 100, "spd": 156}, "nature": "Careful", "level": 50},
        {"species": "Gholdengo", "item": "Choice Specs", "ability": "Good as Gold",
         "moves": ["Power Gem", "Thunderbolt", "Trick", "Dazzling Gleam"],
         "evs": {"hp": 252, "def": 156, "spa": 100}, "nature": "Modest", "level": 50},
        {"species": "Kingambit", "item": "Focus Sash", "ability": "Defiant",
         "moves": ["Swords Dance", "Protect", "Brick Break", "Night Slash"],
         "evs": {"atk": 252, "def": 4, "spe": 252}, "nature": "Jolly", "level": 50},
        {"species": "Archaludon", "item": "Power Herb", "ability": "Sturdy",
         "moves": ["Dragon Pulse", "Thunderbolt", "Protect", "Snarl"],
         "evs": {"hp": 4, "spa": 252, "spe": 252}, "nature": "Timid", "level": 50},
        {"species": "Garchomp", "item": "Focus Sash", "ability": "Sand Veil",
         "moves": ["Draco Meteor", "Earth Power", "Flamethrower", "Rock Slide"],
         "evs": {"hp": 4, "spa": 252, "spe": 252}, "nature": "Timid", "level": 50},
        {"species": "Primarina", "item": "Sitrus Berry", "ability": "Torrent",
         "moves": ["Hydro Pump", "Dazzling Gleam", "Icy Wind", "Perish Song"],
         "evs": {"hp": 252, "def": 252, "spd": 4}, "nature": "Bold", "level": 50},
    ]


def test_cts_zero_leakage_at_team_preview_and_progressive_reveal():
    rng = random.Random(101)
    pool, _ = build_team_pool("meta", rng)
    t1 = pool.team(0)
    t2 = _make_team_variant(0)
    env = ppk_py.Env("1,2,3,4", t1, t2)

    tracker = SingleEnvCTSTracker()
    flat_tp = np.frombuffer(env.observation_array(0), dtype=np.float32).copy()
    raw_tp = observe_env_structured(env, 0, flat_tp)
    masked_tp = tracker.observe(env, 0, flat_tp)

    # At Team Preview: all 6 foe species & types are public, while EVERY item/ability/move is strictly 0!
    assert (raw_tp.mon_ids[6:12, 1] > 0).all()
    assert (raw_tp.mon_ids[6:12, 2] > 0).all()
    assert (raw_tp.mon_ids[6:12, 3:7] > 0).all()
    assert (masked_tp.mon_ids[6:12, 0] == raw_tp.mon_ids[6:12, 0]).all()
    assert (masked_tp.mon_ids[6:12, 7:10] == raw_tp.mon_ids[6:12, 7:10]).all()
    assert (masked_tp.mon_ids[6:12, 1:7] == 0).all()
    # Own side 0..5 is completely untouched
    assert np.array_equal(masked_tp.mon_ids[0:6], raw_tp.mon_ids[0:6])

    # Send out Dragonite (slot 0) + Gholdengo (slot 1) on p2 (neither has a switch-in banner ability)
    env.step("team 1234", "team 1234")
    flat_t1 = np.frombuffer(env.observation_array(0), dtype=np.float32).copy()
    masked_t1 = tracker.observe(env, 0, flat_t1)
    assert (masked_t1.mon_ids[6:12, 1:7] == 0).all()

    # Have p2's Gholdengo use Protect and Dragonite switch to Amoonguss
    c1 = next(c for c in env.legal_choices(1) if "switch 4" in c and "protect" in c)
    c0 = env.legal_choices(0)[0]
    env.step(c0, c1)
    flat_t2 = np.frombuffer(env.observation_array(0), dtype=np.float32).copy()
    masked_t2 = tracker.observe(env, 0, flat_t2)

    dex = cts_dex_maps()
    prot_id = dex.move_to_id["protect"]
    # Gholdengo (teamIndex 1) revealed ONLY Protect; its other 3 moves stay 0!
    ri, ra, rm = tracker.revealed_for_team_index(1)
    assert ri == 0 and ra == 0
    assert rm == [prot_id]
    # Verify masked_t2 shows Protect for Gholdengo and 0 for unrevealed moves
    found_gholdengo = False
    for j in range(6):
        if masked_t2.mon_feats[6 + j, MON_KNOWN_COL] > 0.5:
            sp_id = int(masked_t2.mon_ids[6 + j, 0])
            if dex.id_to_species.get(sp_id) == "gholdengo":
                found_gholdengo = True
                assert int(masked_t2.mon_ids[6 + j, 3]) == prot_id
                assert (masked_t2.mon_ids[6 + j, 4:7] == 0).all()
    assert found_gholdengo


def test_cts_showdown_line_ingestion_and_switch_tracking():
    t1 = _make_team_variant(0)
    t2 = _make_team_variant(0)
    env = ppk_py.Env("11,12,13,14", t1, t2)
    tracker = SingleEnvCTSTracker()
    tracker.observe(env, 0)  # populate species -> teamIndex map at Team Preview

    dex = cts_dex_maps()
    # Dragonite (ti=0) enters p2a, Gholdengo (ti=1) enters p2b
    tracker.ingest_showdown_line("|switch|p2a: Dragonite|Dragonite, L50, M|100/100", "p2")
    tracker.ingest_showdown_line("|switch|p2b: Gholdengo|Gholdengo, L50|100/100", "p2")
    tracker.ingest_showdown_line("|-damage|p2b: Gholdengo|90/100|[from] item: Life Orb", "p2")
    # Now Primarina (ti=5) switches into p2a and heals with Leftovers — must attribute to ti=5, NOT ti=0!
    tracker.ingest_showdown_line("|switch|p2a: Primarina|Primarina, L50, F|100/100", "p2")
    tracker.ingest_showdown_line("|-heal|p2a: Primarina|100/100|[from] item: Leftovers", "p2")
    tracker.ingest_showdown_line("|-ability|p2a: Primarina|Liquid Voice", "p2")

    ri0, ra0, _ = tracker.revealed_for_team_index(0)
    ri1, _, _ = tracker.revealed_for_team_index(1)
    ri5, ra5, _ = tracker.revealed_for_team_index(5)
    assert ri0 == 0 and ra0 == 0
    assert ri1 == dex.item_to_id["lifeorb"]
    assert ri5 == dex.item_to_id["leftovers"]
    assert ra5 == dex.ability_to_id["liquidvoice"]


def test_cts_aux_heads_ppo_update_and_ots_warm_start(tmp_path: Path):
    # 1. Save an OTS 6-head checkpoint and verify OTS -> CTS warm-start loads backbone cleanly
    ots_agent = _tiny_cts_transformer(cts=False, aux_spec="all")
    ckpt_path = tmp_path / "ots_base.pt"
    save_agent(ckpt_path, ots_agent, update=50, run="ots-test")

    cts_agent = _tiny_cts_transformer(cts=True, aux_spec="all,cts")
    opt = torch.optim.Adam(cts_agent.parameters(), lr=1e-3)
    info = ppo.load_resume(ckpt_path, cts_agent, opt, "cpu")
    assert info["optimizer"] is False
    assert sorted(info["warm_start_missing"]) == [
        "aux.foe_ability.bias", "aux.foe_ability.weight",
        "aux.foe_item.bias", "aux.foe_item.weight",
        "aux.foe_moves.bias", "aux.foe_moves.weight",
    ]
    for k, v in ots_agent.state_dict().items():
        assert torch.allclose(cts_agent.state_dict()[k], v), f"mismatch on {k}"

    # Save and reload CTS checkpoint verifying `.cts` flag round-trips
    cts_ckpt = tmp_path / "cts_saved.pt"
    save_agent(cts_ckpt, cts_agent, update=1, run="cts-test")
    reloaded, _ = load_agent(cts_ckpt, "cpu")
    assert reloaded.cts is True
    assert set(reloaded.aux.keys()) == set(auxiliary.ALL_HEADS.keys())

    # 2. Run CTS collect() + ppo_update() with mixed OTS+CTS League snapshots (separate vmap buckets!)
    rng = random.Random(202)
    pool, _ = build_team_pool("meta", rng)
    cfg = ppo.Config(
        arch="transformer", d_model=32, n_heads=4, prelude_layers=1, core_layers=1, loops=2,
        pair_dim=16, aux="all,cts", aux_coef=0.15, cts=True, opponent="league",
        envs=8, rounds=8, epochs=2, minibatch=64, threads=2, device="cpu", amp=False,
    )
    learner = PolicyPlayer(cts_agent, "cpu", amp=False)
    league = League("cpu", size=4, amp=False)
    league.add(ots_agent, "seed_ots", role="main")
    league.add(cts_agent, "update_0000", role="main")
    arena = ppo.make_arena(cfg, learner, rng, league, team_pool=pool)

    # Verify Arena's initial structured obs has all foe items/abilities/moves masked to 0!
    init_s = arena._ensure_structured()
    assert (init_s.mon_ids[:, 6:12, 1:7] == 0).all()

    roll, _ = ppo.collect(arena, learner, cfg)
    assert len(roll) > 0
    assert len(roll.cts_gt) == len(roll)
    assert roll.targets is not None and roll.targets.foe_item is not None

    before_w = cts_agent.aux["foe_moves"].weight.detach().clone()
    stats = ppo.ppo_update(cts_agent, opt, roll, cfg)
    for k in ("aux_foe_item", "aux_foe_ability", "aux_foe_moves",
              "aux_foe_item_acc", "aux_foe_ability_acc", "aux_foe_moves_r4"):
        assert k in stats and np.isfinite(stats[k]), f"missing/non-finite {k}: {stats}"
    assert not torch.allclose(cts_agent.aux["foe_moves"].weight, before_w)

    # 3. Verify asymmetric CTS-vs-OTS play_match runs cleanly
    ots_player = PolicyPlayer(ots_agent.eval(), "cpu", amp=False)
    r_asym = play_match(learner, ots_player, battles=4, rng=random.Random(203), envs=4,
                        team_pool=pool, threads=2, cts=True, opp_cts=False)
    assert r_asym["battles"] == 4 and r_asym["panics"] == 0


def test_cts_search_bit_identical_zero_leakage_and_matches():
    t_me = _make_team_variant(0)
    t_opp_a = _make_team_variant(0)
    t_opp_b = _make_team_variant(1)

    env_a = ppk_py.Env("31,32,33,34", t_me, t_opp_a)
    env_b = ppk_py.Env("31,32,33,34", t_me, t_opp_b)
    # Same leads (Dragonite + Gholdengo) on both sides; DIFFERENT hidden bench picks on p2 (3,4 vs 5,6)!
    env_a.step("team 1234", "team 1234")
    env_b.step("team 1234", "team 1256")
    st_a_before = env_a.omniscient_state()

    agent = _tiny_cts_transformer(cts=True, aux_spec="all,cts").eval()
    cfg = SearchConfig(
        top_k=4, opp_top_k=5, opp_screen_k=10, opp_screen_seeds=2,
        seeds=4, worlds=2, crn=True, diverse_candidates=True,
        determinize=True, determinize_spreads=True, belief_tracking=True,
        cts=True, cts_belief_temp=1.0, opp_source="blend",
        depth2_max_alive=2, depth2_cells=2, depth2_k=4, depth2_seeds=2,
        search_preview=False, threads=2, amp=False,
    )

    # Warm Team Preview observations identically (as happens in a real battle)
    sa = MatrixSearcher(agent, "cpu", cfg, rng=random.Random(303))
    sb = MatrixSearcher(agent, "cpu", cfg, rng=random.Random(303))
    ra = sa.decide(env_a, side=0)
    rb = sb.decide(env_b, side=0)

    # Zero-leakage proof: completely different opponent items, abilities, moves, spreads, AND bench
    # must produce BIT-IDENTICAL CTS search output!
    assert env_a.omniscient_state() == st_a_before
    assert ra.choice in env_a.legal_choices(0)
    assert ra.leaves > 0
    assert ra.choice == rb.choice
    assert np.allclose(ra.probs, rb.probs, atol=1e-6)
    assert np.allclose(ra.payoff_matrix, rb.payoff_matrix, atol=1e-6)

    # End-to-end CTS Search matches vs Rust heuristic & vs OTS PolicyPlayer
    pool, _ = build_team_pool("meta", random.Random(304))
    res_h = eval_search_match(sa, "simple_heuristics", battles=2, rng=random.Random(305), team_pool=pool)
    assert res_h["panics"] == 0 and res_h["decisions"] > 0

    opp_pol = PolicyPlayer(agent, "cpu", greedy=True, amp=False)
    res_p = eval_search_match(sa, opp_pol, battles=2, rng=random.Random(306), team_pool=pool, opp_cts=True)
    assert res_p["panics"] == 0 and res_p["decisions"] > 0


def test_cts_pluggable_priors_none_and_custom_json(tmp_path: Path):
    import json

    dex_meta = cts_dex_maps("meta")
    dex_none = cts_dex_maps("none")
    assert len(dex_meta.meta_sets_by_species) > 0
    assert dex_none.meta_sets_by_species == {}
    assert dex_none.species_items == {}
    assert dex_none.species_abilities == {}
    assert dex_none.species_moves == {}
    assert dex_none.item_to_id == dex_meta.item_to_id
    assert dex_none.ability_to_id == dex_meta.ability_to_id
    assert dex_none.move_to_id == dex_meta.move_to_id

    # Custom Reg M-D style JSON pool loads ONLY its own sets (no Reg M-C leakage)
    custom_team = _make_team_variant(1)
    custom_path = tmp_path / "reg_md_sample.json"
    custom_path.write_text(json.dumps({"teams": [custom_team]}), encoding="utf-8")
    dex_custom = cts_dex_maps(custom_path)
    assert set(dex_custom.meta_sets_by_species.keys()) == {
        "dragonite", "gholdengo", "kingambit", "archaludon", "garchomp", "primarina",
    }
    assert dex_custom.species_items["dragonite"] == ["loadeddice"]
    assert dex_custom.species_abilities["dragonite"] == ["innerfocus"]

    # World sampling with cts_prior="none" honors revealed moves, Item Clause, and runs inside MatrixSearcher
    t1 = _make_team_variant(0)
    t2 = _make_team_variant(1)
    env = ppk_py.Env("41,42,43,44", t1, t2)
    env.step("team 1234", "team 1234")
    tracker = SingleEnvCTSTracker()
    tracker.observe(env, 0)
    public_mons = [
        {"species": m["species"], "level": 50, "gender": "", "teamIndex": i, "itemGone": False, "seenOnField": i < 2}
        for i, m in enumerate(t2)
    ]
    sampled = sample_cts_world_sets(public_mons, tracker, random.Random(7), cts_prior="none")
    assert len(sampled) == 6
    items_used = [m["item"] for m in sampled if m["item"]]
    assert len(items_used) == len(set(items_used)), "Item Clause violated under cts_prior='none'"
    assert all(len(m["moves"]) == 4 for m in sampled)

    agent = _tiny_cts_transformer(cts=True, aux_spec="all,cts").eval()
    scfg = SearchConfig(
        top_k=3, opp_top_k=3, seeds=4, worlds=2, crn=True,
        cts=True, cts_prior="none", search_preview=False, threads=2, amp=False,
    )
    res = MatrixSearcher(agent, "cpu", scfg, rng=random.Random(8)).decide(env, side=0)
    assert res.choice in env.legal_choices(0) and res.leaves > 0

    # Verify non-repeating mix & competitive synthetic vgc_mix pools + exact legal-dex grounding under cts_prior="none"
    assert "multiscale" in dex_none.legal_abilities_by_species.get("dragonite", ())
    assert "extremespeed" in dex_none.legal_moves_by_species.get("dragonite", frozenset())
    assert "garchompite" in dex_none.mega_stones_by_species.get("garchomp", ())
    assert all(
        m["ability"] in dex_none.legal_abilities_by_species.get(m["species"].lower().replace("-", ""), (m["ability"],))
        for m in sampled
    )
    pool_mix, sp_mix = build_team_pool("mix", random.Random(9), mutate_frac=0.6, pool_size=64, meta_frac=0.25)
    assert pool_mix is not None and len(pool_mix) == 64 and len(sp_mix) >= 20
    pool_vgc, sp_vgc = build_team_pool("vgc_mix", random.Random(10), mutate_frac=0.4, pool_size=64, meta_frac=0.4)
    assert pool_vgc is not None and len(pool_vgc) == 64 and len(sp_vgc) >= 50
    for k in range(10):
        tm = pool_vgc.team(k)
        assert len(tm) == 6
        assert all(len(mon["moves"]) == 4 for mon in tm)
        its = [mon["item"] for mon in tm if mon.get("item")]
        assert len(its) == len(set(its)), "VGC Item Clause violated in synthetic vgc_mix team"

    # Regression test: flat R07 `NO_ID + 1 == 65536` sentinel in lastMove/currentAbility must not overflow int16!
    from ppokemon_rl.features import R07_FOE_BASE, R07_FOE_STRIDE

    flat_sentinel = np.frombuffer(env.observation_array(0), dtype=np.float32).copy()
    flat_sentinel[R07_FOE_BASE + 1] = 65536.0
    flat_sentinel[R07_FOE_BASE + 2] = 65536.0
    s_sent = tracker.observe(env, 0, flat_sentinel)
    assert int(s_sent.mon_ids[6, 2]) == 0 and int(s_sent.mon_ids[6, 3]) == 0
