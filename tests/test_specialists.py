"""Tests for Gen-5 archetype team pools, pinned League specialists, Perish Trap shaping,
masked specialist forward-KL transfer, and asymmetric paired evaluation."""

import random
from pathlib import Path

import numpy as np
import ppk_py
import pytest
import torch

from ppokemon_rl.agent import AgentConfig, load_agent, make_agent, save_agent
from ppokemon_rl.arena import Arena, PolicyPlayer
from ppokemon_rl.evaluate import play_match
from ppokemon_rl.league import League
from ppokemon_rl.ppo import Config as PPOConfig, collect, load_specialists, make_pairing, ppo_update
from ppokemon_rl.specialist import PerishShapingTracker, SpecialistConfig, shadow_tag_ability_id, train_specialist
from ppokemon_rl.structured import (MON_FAINTED_COL, MON_PERISH_DURATION_COL, MON_PERISH_PRESENT_COL,
                                    observe_env_structured)
from ppokemon_rl.teams import (MAX_STAT_POINTS, MAX_TOTAL_POINTS, REGMD_META_POOL_PATH,
                               build_archetype_team_pool, build_team_pool, classify_team_archetype,
                               generate_vgc_team, load_teams_json, parse_vgc_archetype_spec)


def _tiny_cts_agent(seed: int = 0) -> torch.nn.Module:
    torch.manual_seed(seed)
    return make_agent(AgentConfig(
        arch="transformer",
        d_model=32,
        n_heads=2,
        prelude_layers=1,
        core_layers=1,
        loops=1,
        pair_dim=8,
        cts=True,
    ))


def test_perish_trap_and_trick_room_generation_legality():
    assert parse_vgc_archetype_spec("vgc:perishtrap") == "perishtrap"
    assert parse_vgc_archetype_spec("vgc:trickroom") == "trickroom"
    assert parse_vgc_archetype_spec("vgc_mix") is None
    with pytest.raises(ValueError):
        parse_vgc_archetype_spec("vgc:nonexistent_arch")

    rng = random.Random(123)
    pt_teams = [generate_vgc_team(rng, archetype="perishtrap") for _ in range(30)]
    tr_teams = [generate_vgc_team(rng, archetype="trickroom") for _ in range(30)]

    for t in pt_teams:
        assert len(t) == 6
        assert len({m["species"] for m in t}) == 6
        assert len({m["item"] for m in t if m["item"]}) == 6
        for m in t:
            assert len(m["moves"]) == 4 and len(set(m["moves"])) == 4
            evs = m["evs"]
            assert all(0 <= v <= MAX_STAT_POINTS for v in evs.values())
            assert sum(evs.values()) <= MAX_TOTAL_POINTS
        # Champions Reg M-D Perish Trap guarantees Mega Gengar + Perish Song + Protect + backup + stalls
        assert any(
            m["species"] == "Gengar" and m["item"] == "Gengarite"
            and "Perish Song" in m["moves"] and "Protect" in m["moves"]
            for m in t
        )
        assert sum("Perish Song" in m["moves"] for m in t) >= 2
        assert any("Fake Out" in m["moves"] for m in t)
        assert any(("Follow Me" in m["moves"] or "Rage Powder" in m["moves"]) for m in t)
        assert classify_team_archetype(t) == "perishtrap"

    for t in tr_teams:
        assert len(t) == 6
        assert len({m["species"] for m in t}) == 6
        assert len({m["item"] for m in t if m["item"]}) == 6
        assert any("Trick Room" in m["moves"] for m in t)
        assert any(
            ("Follow Me" in m["moves"] or "Rage Powder" in m["moves"] or "Fake Out" in m["moves"])
            for m in t
        )
        assert sum(m["nature"] in ("Brave", "Quiet", "Relaxed", "Sassy") for m in t) >= 2
        assert classify_team_archetype(t) == "trickroom"

    # Real Reg M-D pool: true Hard TR and real Perish Trap teams classify cleanly
    if REGMD_META_POOL_PATH.is_file():
        md_teams, _ = load_teams_json(REGMD_META_POOL_PATH)
        tags = [classify_team_archetype(t) for t in md_teams]
        assert tags.count("trickroom") >= 1
        assert tags[:20].count("perishtrap") == 0
        for team, tag in zip(md_teams, tags):
            if tag == "perishtrap":
                assert any("Perish Song" in (m.get("moves") or ()) for m in team)

    # All 60 teams must load cleanly into Rust VecEnv with zero validation errors
    pool = ppk_py.TeamPool(pt_teams + tr_teams)
    venv = ppk_py.VecEnv.from_pool(8, pool, "1,2,3,4")
    assert venv is not None


def test_build_archetype_team_pool_slices_and_tags():
    rng = random.Random(7)
    pool, slices, archs, species = build_archetype_team_pool(
        "vgc_mix", ["perishtrap", "trickroom"], rng,
        pool_size=32, archetype_pool_size=12, meta_frac=0.5,
    )
    assert len(pool) == 32 + 12 + 12
    assert slices == {None: (0, 32), "perishtrap": (32, 44), "trickroom": (44, 56)}
    assert len(archs) == len(pool)
    assert all(a == "perishtrap" for a in archs[32:44])
    assert all(a == "trickroom" for a in archs[44:56])
    assert len(species) > 20


def test_arena_archetype_binding_and_resets():
    rng = random.Random(99)
    learner_agent = _tiny_cts_agent(1)
    spec_agent = _tiny_cts_agent(2)
    learner = PolicyPlayer(learner_agent, "cpu")
    league = League("cpu", size=4, exploiter_size=2, specialist_size=4)
    league.add(learner_agent, "main_0", role="main")
    spec_snap = league.add(spec_agent, "spec_pt", role="specialist", archetype="perishtrap")
    assert spec_snap.archetype == "perishtrap"
    assert league.specialist_archetypes() == ["perishtrap"]

    pool, slices, archs, _ = build_archetype_team_pool(
        "vgc_mix", ["perishtrap"], rng, pool_size=24, archetype_pool_size=12, meta_frac=0.5,
    )
    # Alternate seats: specialist plays both p1 (side 0) and p2 (side 1)
    arena = Arena(
        8,
        lambda k: (learner, spec_snap) if k % 2 == 0 else (spec_snap, learner),
        rng,
        max_decisions=60,
        team_pool=pool,
        team_slices=slices,
        team_archetypes=archs,
        cts=True,
    )

    spec_sides_seen: set[int] = set()
    total_finished = 0
    for _ in range(40):
        # Verify every active battle binds the specialist to a Mega Gengar Perish Trap team
        for b in range(arena.n):
            p0, p1 = arena.players[b]
            teams = arena.venv.env(b).teams
            for s, p in enumerate((p0, p1)):
                if p is spec_snap:
                    spec_sides_seen.add(s)
                    assert arena.slot_archetype(b, s) == "perishtrap"
                    assert any(m["species"] == "Gengar" and m["item"] == "Gengarite" for m in teams[s])
        acted, finished = arena.round()
        total_finished += len(finished)
        if learner in acted:
            rd = acted[learner]
            assert rd.team_arch is not None and len(rd.team_arch) == len(rd.slots)
            # CTS masking still hides opponent items/abilities/moves on Turn 0
            assert rd.struct is not None
        assert all(f.reason != "panic" for f in finished)

    assert spec_sides_seen == {0, 1}
    assert total_finished >= 1


def test_perish_shaping_tracker_live_env():
    t1 = [
        {"species": "Gengar", "item": "Gengarite", "ability": "Cursed Body",
         "moves": ["Perish Song", "Protect", "Shadow Ball", "Sludge Bomb"],
         "evs": {"hp": 32, "spd": 2, "spe": 32}, "nature": "Timid", "level": 50},
        {"species": "Incineroar", "item": "Sitrus Berry", "ability": "Intimidate",
         "moves": ["Fake Out", "Protect", "Flare Blitz", "Parting Shot"],
         "evs": {"hp": 32, "def": 32, "spd": 2}, "nature": "Impish", "level": 50},
        {"species": "Politoed", "item": "Leftovers", "ability": "Drizzle",
         "moves": ["Perish Song", "Protect", "Scald", "Helping Hand"],
         "evs": {"hp": 32, "def": 32, "spd": 2}, "nature": "Bold", "level": 50},
        {"species": "Indeedee-F", "item": "Rocky Helmet", "ability": "Psychic Surge",
         "moves": ["Follow Me", "Protect", "Trick Room", "Psychic"],
         "evs": {"hp": 32, "def": 32, "spd": 2}, "nature": "Relaxed", "level": 50},
    ]
    t2 = [
        {"species": "Rillaboom", "item": "Assault Vest", "ability": "Grassy Surge",
         "moves": ["Fake Out", "Wood Hammer", "Grassy Glide", "U-turn"],
         "evs": {"hp": 32, "atk": 32, "spd": 2}, "nature": "Adamant", "level": 50},
        {"species": "Arcanine", "item": "Safety Goggles", "ability": "Intimidate",
         "moves": ["Protect", "Flare Blitz", "Will-O-Wisp", "Snarl"],
         "evs": {"hp": 32, "def": 32, "spd": 2}, "nature": "Impish", "level": 50},
        {"species": "Torkoal", "item": "Charcoal", "ability": "Drought",
         "moves": ["Protect", "Eruption", "Heat Wave", "Earth Power"],
         "evs": {"hp": 32, "spa": 32, "spd": 2}, "nature": "Quiet", "level": 50},
        {"species": "Sinistcha", "item": "Mental Herb", "ability": "Hospitality",
         "moves": ["Protect", "Rage Powder", "Trick Room", "Matcha Gotcha"],
         "evs": {"hp": 32, "def": 32, "spd": 2}, "nature": "Relaxed", "level": 50},
    ]
    assert shadow_tag_ability_id() is not None
    tracker = PerishShapingTracker(song_bonus=0.03, ko_bonus=0.12, scale=1.0)
    zero_tracker = PerishShapingTracker(song_bonus=0.03, ko_bonus=0.12, scale=0.0)

    def _obs(env: ppk_py.Env):
        flat = np.frombuffer(env.observation_array(0), dtype=np.float32).copy()
        return observe_env_structured(env, 0, flat)

    env = ppk_py.Env("42,42,42,42", t1, t2)
    env.step("team 1234", "team 1234")
    s0 = _obs(env)
    assert tracker.on_step(0, 0, s0) == 0.0
    assert zero_tracker.on_step(0, 0, s0) == 0.0

    # Turn 1: Mega Gengar uses Perish Song under Shadow Tag -> both foes get perish=3
    env.step("move 1 mega, move 2", "move 2 +1, move 1")
    s1 = _obs(env)
    assert s1.mon_feats[6, MON_PERISH_PRESENT_COL] == pytest.approx(1.0)
    assert s1.mon_feats[6, MON_PERISH_DURATION_COL] == pytest.approx(3.0)
    assert tracker.on_step(0, 0, s1) == pytest.approx(0.06)
    assert zero_tracker.on_step(0, 0, s1) == 0.0
    assert tracker.songs == 2 and zero_tracker.songs == 2

    # Turn 2 & Turn 3: countdown 2 -> 1; no double-counting
    env.step("move 2, move 2", "move 2 +1, move 1")
    s2 = _obs(env)
    assert s2.mon_feats[6, MON_PERISH_DURATION_COL] == pytest.approx(2.0)
    assert tracker.on_step(0, 0, s2) == 0.0
    assert zero_tracker.on_step(0, 0, s2) == 0.0

    env.step("switch 3, switch 4", "move 2 +1, move 1")
    s3 = _obs(env)
    assert s3.mon_feats[6, MON_PERISH_DURATION_COL] == pytest.approx(1.0)
    assert tracker.on_step(0, 0, s3) == 0.0
    assert zero_tracker.on_step(0, 0, s3) == 0.0

    # Turn 4: both foes faint from Perish countdown 1 -> 0
    env.step("move 2, move 2", "move 2 +1, move 1")
    s4 = _obs(env)
    assert s4.mon_feats[6, MON_FAINTED_COL] == pytest.approx(1.0)
    assert s4.mon_feats[7, MON_FAINTED_COL] == pytest.approx(1.0)
    assert tracker.on_step(0, 0, s4) == pytest.approx(0.24)
    assert zero_tracker.on_step(0, 0, s4) == 0.0
    assert tracker.kos == 2 and zero_tracker.kos == 2

    tracker.on_finish(0, 0)
    assert (0, 0) not in tracker._state


def test_specialist_trainer_and_masked_kl_integration(tmp_path: Path):
    base_agent = _tiny_cts_agent(10)
    base_path = tmp_path / "base.pt"
    save_agent(base_path, base_agent, run="base_test", update=0)

    spec_dir = tmp_path / "spec_perish"
    out_dir = train_specialist(SpecialistConfig(
        run="spec_perish_test",
        out_dir=str(spec_dir),
        archetype="perishtrap",
        base=str(base_path),
        opp_teams="vgc_mix",
        pool_size=24,
        archetype_pool_size=12,
        mutate_frac=0.0,
        refresh_every=0,
        updates=2,
        envs=8,
        rounds=8,
        epochs=1,
        minibatch=32,
        eval_every=2,
        eval_battles=6,
        save_every=2,
        shaping_coef=1.0,
        shaping_updates=1,
        seed=5,
        device="cpu",
        amp=False,
    ))
    assert out_dir == spec_dir
    assert (spec_dir / "best.pt").is_file()
    assert (spec_dir / "latest.pt").is_file()
    _, meta = load_agent(spec_dir / "best.pt", "cpu")
    assert meta["archetype"] == "perishtrap"
    assert meta["specialist"] is True

    # Load specialist into main League + run masked forward-KL transfer in ppo_update
    main_agent = _tiny_cts_agent(20)
    main_opt = torch.optim.Adam(main_agent.parameters(), lr=1e-3)
    league = League("cpu", size=4, exploiter_size=2, specialist_size=4)
    league.add(main_agent, "update_0000", role="main")
    snaps, teachers, arches = load_specialists(str(spec_dir), "cpu", league, needs_structured=True)
    assert len(snaps) == 1 and snaps[0].role == "specialist" and snaps[0].archetype == "perishtrap"
    assert arches == ["perishtrap"] and "perishtrap" in teachers

    rng = random.Random(33)
    ppo_cfg = PPOConfig(
        device="cpu",
        amp=False,
        opponent="league",
        league_frac=0.5,
        specialist_league_share=0.5,
        envs=8,
        rounds=10,
        epochs=1,
        minibatch=32,
        cts=True,
    )
    # Give learner pure perishtrap pool so matching rows are guaranteed in a tiny rollout
    pool, slices, team_archs, _ = build_archetype_team_pool(
        "vgc:perishtrap", ["perishtrap"], rng, pool_size=12, archetype_pool_size=12,
    )
    learner = PolicyPlayer(main_agent, "cpu")
    arena = Arena(
        8, make_pairing(ppo_cfg, learner, rng, league), rng, max_decisions=60,
        team_pool=pool, team_slices=slices, team_archetypes=team_archs, cts=True,
    )
    roll, _ = collect(arena, learner, ppo_cfg)
    assert len(roll) > 0
    assert all(a == "perishtrap" for a in roll.team_arch)

    stats = ppo_update(
        main_agent, main_opt, roll, ppo_cfg,
        specialist_teachers=teachers, specialist_kl_coef=0.25,
    )
    assert "spec_kl" in stats and np.isfinite(stats["spec_kl"]) and stats["spec_kl"] >= 0.0
    assert stats["spec_frac"] == pytest.approx(1.0)
    assert all(torch.isfinite(p).all() for p in main_agent.parameters())

    # Verify strict masking: when roll.team_arch has no matching archetype, spec_kl is skipped
    roll_nomatch = roll
    roll_nomatch.team_arch = [None] * len(roll)
    stats_none = ppo_update(
        main_agent, main_opt, roll_nomatch, ppo_cfg,
        specialist_teachers=teachers, specialist_kl_coef=0.25,
    )
    assert "spec_kl" not in stats_none
    assert stats_none["spec_frac"] == pytest.approx(0.0)


def test_asymmetric_play_match_paired_and_unpaired():
    rng = random.Random(44)
    a = PolicyPlayer(_tiny_cts_agent(1), "cpu", greedy=True)
    b = PolicyPlayer(_tiny_cts_agent(2), "cpu", greedy=True)
    pt_pool, _ = build_team_pool("vgc:perishtrap", random.Random(1), pool_size=12)
    tr_pool, _ = build_team_pool("vgc:trickroom", random.Random(2), pool_size=12)

    r_paired = play_match(
        a, b, 8, rng, envs=4, max_decisions=80,
        team_pool=pt_pool, opp_team_pool=tr_pool, paired=True, cts=True,
    )
    assert r_paired["battles"] == 8
    assert r_paired["pairs"] == 4
    assert r_paired["panics"] == 0

    r_builtin = play_match(
        a, "random", 8, rng, envs=4, max_decisions=80,
        team_pool=pt_pool, opp_team_pool=tr_pool, paired=True, cts=True,
    )
    assert r_builtin["battles"] == 8
    assert r_builtin["pairs"] == 4
    assert r_builtin["panics"] == 0

    r_unpaired = play_match(
        a, b, 6, rng, envs=4, max_decisions=80,
        team_pool=pt_pool, opp_team_pool=tr_pool, paired=False, cts=True,
    )
    assert r_unpaired["battles"] == 6
    assert r_unpaired["panics"] == 0
