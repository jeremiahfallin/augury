"""Tournament team pools (`pools/teams_meta.json`) and Nessie-style set + R05 species mutations."""

import random

import ppk_py
import pytest

from ppokemon_rl.agent import Agent
from ppokemon_rl.arena import PolicyPlayer
from ppokemon_rl.ppo import Config, collect, make_arena
from ppokemon_rl.samples import SampleWriter
from ppokemon_rl.teams import (META_POOL_PATH, REGMD_META_POOL_PATH, STATS, active_meta_pool_path,
                               build_species_overrides_list, build_team_pool, generate_vgc_team,
                               load_teams_json, sample_species_overrides)


def test_meta_pool_loads_and_builds_teampool():
    teams, weights = load_teams_json(META_POOL_PATH)
    assert len(teams) == 20
    assert len(weights) == 20 and all(w > 0 for w in weights)
    pool, species = build_team_pool("meta", random.Random(0), mutate_frac=0.0, pool_size=40)
    assert pool is not None and len(pool) == 40
    assert len(species) >= 15

    mix_pool, mix_species = build_team_pool("mix", random.Random(0), mutate_frac=0.0, pool_size=100, meta_frac=0.7)
    assert mix_pool is not None and len(mix_pool) == 100
    assert len(mix_species) > len(species)


@pytest.mark.parametrize("spec", ["meta", "mix", "random"])
def test_mutated_pool_and_overrides_play_in_arena(spec):
    rng = random.Random(3)
    pool, species = build_team_pool(spec, rng, mutate_frac=0.5, pool_size=32)
    assert pool is not None and len(pool) == 32
    overrides = build_species_overrides_list(6, species, 0.5, rng)
    assert overrides is not None
    assert sum(o is not None for o in overrides) == 3
    assert sum(o is None for o in overrides) == 3

    cfg = Config(device="cpu", envs=6, rounds=25, threads=2, teams=spec, mutate_frac=0.5)
    learner = PolicyPlayer(Agent(), "cpu")
    arena = make_arena(cfg, learner, rng, team_pool=pool, species_overrides=overrides)
    roll, stats = collect(arena, learner, cfg)
    assert len(roll) > 0 and stats["panics"] == 0


def test_sample_writer_skips_unrecordable_mutated_env(tmp_path):
    rng = random.Random(5)
    t1 = ppk_py.random_team("sodium,01")
    t2 = ppk_py.random_team("sodium,02")
    ovr = sample_species_overrides({m["species"] for m in t1 + t2}, rng)
    mutated = ppk_py.Env("sodium,03", t1, t2, species_overrides=ovr)
    plain = ppk_py.Env("sodium,03", t1, t2)
    writer = SampleWriter(folder=tmp_path, rate=1.0, rng=rng)
    assert writer.maybe_save(mutated) is None
    assert writer.skipped == 1 and writer.saved == 0
    saved_path = writer.maybe_save(plain)
    assert saved_path is not None and saved_path.exists()
    assert writer.saved == 1


def test_generate_vgc_team_champions_legality():
    rng = random.Random(17)
    for _ in range(50):
        team = generate_vgc_team(rng)
        assert len(team) == 6
        items = [m["item"] for m in team if m.get("item")]
        assert len(items) == len(set(items)), "Item Clause violated"
        for m in team:
            assert m["level"] == 50
            assert len(m["moves"]) == 4 and len(set(m["moves"])) == 4
            assert all(m["ivs"].get(s) == 31 for s in STATS), f"Champions requires all 31 IVs: {m}"
            ev_vals = [m["evs"].get(s, 0) for s in STATS]
            assert all(0 <= v <= 32 for v in ev_vals) and sum(ev_vals) <= 66


def test_regmd_meta_pool_loads_and_plays():
    assert REGMD_META_POOL_PATH.is_file()
    teams, weights = load_teams_json(REGMD_META_POOL_PATH)
    assert len(teams) >= 500
    assert len(weights) == len(teams) and all(w > 0 for w in weights)
    assert active_meta_pool_path() == REGMD_META_POOL_PATH
    for team in teams:
        assert len(team) == 6
        for m in team:
            assert m["level"] == 50
            assert all(m["ivs"].get(s) == 31 for s in STATS)
            ev_vals = [m["evs"].get(s, 0) for s in STATS]
            assert all(0 <= v <= 32 for v in ev_vals) and sum(ev_vals) <= 66
    # Verify TeamPool loads every team and engine constructs battles across sampled pairs cleanly
    full_tp = ppk_py.TeamPool(teams)
    assert len(full_tp) == len(teams)
    for i in range(0, min(len(teams), 40), 2):
        env = ppk_py.Env(f"fast,{i + 1:02x}", teams[i], teams[i + 1])
        assert env.request_state(0) == "teampreview"
    pool, species = build_team_pool("vgc_mix", random.Random(7), mutate_frac=0.35, pool_size=128, meta_frac=0.55)
    assert pool is not None and len(pool) == 128
    assert "Regidrago" in species and "Heatran" in species and "Dondozo" in species
