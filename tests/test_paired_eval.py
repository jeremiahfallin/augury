"""Unit tests for paired team-and-seat-swapped evaluation across Arena, eval, search, and Showdown."""

from __future__ import annotations

import ast
import math
import random
from pathlib import Path

import ppk_py
import pytest

from ppokemon_rl.agent import Agent, AgentConfig
from ppokemon_rl.arena import Arena, PolicyPlayer, RandomPlayer, summarize_match
from ppokemon_rl.evaluate import play_match
from ppokemon_rl.search import MatrixSearcher, SearchConfig, eval_search_match
from ppokemon_rl.showdown import paired_team_index, summarize_showdown_results, team_fingerprint
from ppokemon_rl.teams import build_team_pool


def _team_sig(env: ppk_py.Env) -> tuple[tuple, tuple]:
    st = env.omniscient_state()

    def _side(s: int) -> tuple:
        return tuple(
            (
                m["baseSpecies"],
                m.get("item"),
                m.get("baseAbility"),
                tuple(mv["id"] for mv in (m.get("baseMoves") or ())),
            )
            for m in st["sides"][s]["mons"]
        )

    return _side(0), _side(1)


@pytest.mark.parametrize("use_pool", [True, False])
@pytest.mark.parametrize("battles,envs", [(6, 10), (10, 4), (7, 4), (1, 4)])
def test_arena_paired_external_swaps_teams_and_seats(use_pool: bool, battles: int, envs: int):
    rng = random.Random(101)
    pool, _ = build_team_pool("meta", rng, pool_size=20) if use_pool else (None, set())
    a = RandomPlayer(random.Random(1))
    b = RandomPlayer(random.Random(2))

    arena = Arena(
        envs, lambda k: (a, b) if k % 2 == 0 else (b, a), rng,
        max_decisions=200, total=battles, team_pool=pool, threads=2, paired_matchups=True,
    )
    pair_legs: dict[int, list[tuple[int, tuple[str, ...], tuple[str, ...]]]] = {}
    for i in range(arena.n):
        if arena.slot_active[i]:
            pid = arena._slot_pair_id[i]
            assert pid is not None
            s0, s1 = _team_sig(arena.venv.env(i))
            a_side = 0 if arena.players[i][0] is a else 1
            pair_legs.setdefault(pid, []).append((a_side, s0, s1))

    finished_total = 0
    while arena.running:
        _, finished = arena.round()
        finished_total += len(finished)
        for f in finished:
            if arena.slot_active[f.battle]:
                pid = arena._slot_pair_id[f.battle]
                assert pid is not None
                s0, s1 = _team_sig(arena.venv.env(f.battle))
                a_side = 0 if arena.players[f.battle][0] is a else 1
                pair_legs.setdefault(pid, []).append((a_side, s0, s1))

    assert finished_total == battles
    n_pairs = battles // 2
    for m in range(n_pairs):
        legs = pair_legs[m]
        assert len(legs) == 2
        # Same (p1_team, p2_team) in both legs, while `a` swaps p1 <-> p2 (hence plays both teams!)
        assert {legs[0][0], legs[1][0]} == {0, 1}
        assert legs[0][1] == legs[1][1]
        assert legs[0][2] == legs[1][2]
    if battles % 2 == 1:
        assert len(pair_legs[n_pairs]) == 1


@pytest.mark.parametrize("use_pool", [True, False])
@pytest.mark.parametrize("battles,envs", [(6, 10), (10, 4), (7, 4), (1, 4)])
def test_arena_paired_builtin_swaps_teams_and_seats(use_pool: bool, battles: int, envs: int):
    rng = random.Random(202)
    pool, _ = build_team_pool("meta", rng, pool_size=20) if use_pool else (None, set())
    learner = RandomPlayer(random.Random(3))

    arena = Arena(
        envs, None, rng,
        max_decisions=200, total=battles, team_pool=pool,
        builtin_opponent="random", learner=learner, threads=2, paired_matchups=True,
    )
    pair_legs: dict[int, list[tuple[int, tuple[str, ...], tuple[str, ...]]]] = {}
    for i in range(arena.n):
        if arena.slot_active[i]:
            pid = arena._slot_pair_id[i]
            assert pid is not None
            s0, s1 = _team_sig(arena.venv.env(i))
            l_side = 0 if arena.players[i][0] is learner else 1
            pair_legs.setdefault(pid, []).append((l_side, s0, s1))

    finished_total = 0
    while arena.running:
        _, finished = arena.round()
        finished_total += len(finished)
        for f in finished:
            if arena.slot_active[f.battle]:
                pid = arena._slot_pair_id[f.battle]
                assert pid is not None
                s0, s1 = _team_sig(arena.venv.env(f.battle))
                l_side = 0 if arena.players[f.battle][0] is learner else 1
                pair_legs.setdefault(pid, []).append((l_side, s0, s1))

    assert finished_total == battles
    n_pairs = battles // 2
    for m in range(n_pairs):
        legs = pair_legs[m]
        assert len(legs) == 2
        assert {legs[0][0], legs[1][0]} == {0, 1}
        assert legs[0][1] == legs[1][1]
        assert legs[0][2] == legs[1][2]
    if battles % 2 == 1:
        assert len(pair_legs[n_pairs]) == 1


def test_play_match_paired_and_unpaired():
    rng = random.Random(7)
    pool, _ = build_team_pool("meta", rng, pool_size=20)
    a = RandomPlayer(random.Random(10))
    b = RandomPlayer(random.Random(11))

    r_paired = play_match(a, b, 8, random.Random(12), envs=6, team_pool=pool, threads=2, paired=True)
    assert r_paired["battles"] == 8
    assert r_paired["paired"] is True
    assert r_paired["pairs"] == 4
    assert r_paired["pair_wins"] + r_paired["pair_splits"] + r_paired["pair_losses"] == 4
    assert math.isfinite(r_paired["ci95"])

    r_builtin = play_match(a, "random", 8, random.Random(13), envs=6, team_pool=pool, threads=2, paired=True)
    assert r_builtin["battles"] == 8
    assert r_builtin["paired"] is True
    assert r_builtin["pairs"] == 4

    r_unpaired = play_match(a, b, 8, random.Random(14), envs=6, team_pool=pool, threads=2, paired=False)
    assert r_unpaired["battles"] == 8
    assert r_unpaired["paired"] is False
    assert "pairs" not in r_unpaired


def test_eval_search_match_paired():
    rng = random.Random(31)
    pool, _ = build_team_pool("meta", rng, pool_size=20)
    mlp = Agent(AgentConfig(arch="mlp", hidden=64, pokemon_dim=32)).eval()
    cfg = SearchConfig(top_k=3, seeds=2, worlds=1, determinize=False, determinize_spreads=False,
                       threads=2, amp=False)
    searcher = MatrixSearcher(mlp, "cpu", cfg, rng=random.Random(32))

    r_builtin = eval_search_match(searcher, "random", 4, random.Random(33), team_pool=pool, paired=True)
    assert r_builtin["battles"] == 4 and r_builtin["paired"] is True and r_builtin["pairs"] == 2
    assert math.isfinite(r_builtin["ci95"])

    opp = PolicyPlayer(mlp, "cpu", greedy=True, amp=False)
    r_pol = eval_search_match(searcher, opp, 4, random.Random(34), team_pool=pool, paired=True)
    assert r_pol["battles"] == 4 and r_pol["paired"] is True and r_pol["pairs"] == 2
    assert math.isfinite(r_pol["ci95"])


def test_summarize_match_paired_ci_shrinks_on_splits():
    # All 50 pairs split 1-1 -> 50% win rate with 0.0 paired CI (vs ~9.8% binomial CI).
    splits = {i: [1.0, 0.0] for i in range(50)}
    r_split = summarize_match(50, 50, 0, pair_scores=splits, paired=True)
    assert r_split["win_rate"] == pytest.approx(0.5)
    assert r_split["ci95"] == pytest.approx(0.0)
    assert r_split["pairs"] == 50 and r_split["pair_splits"] == 50

    # 45 splits (1-1) + 5 sweeps (2-0) -> 55% win rate, tight paired CI (~4.2% vs ~9.8% binomial)
    mixed = {i: ([1.0, 1.0] if i < 5 else [1.0, 0.0]) for i in range(50)}
    r_mix = summarize_match(55, 45, 0, pair_scores=mixed, paired=True)
    binom_ci = 1.96 * math.sqrt(0.55 * 0.45 / 100)
    assert r_mix["win_rate"] == pytest.approx(0.55)
    assert r_mix["pair_wins"] == 5 and r_mix["pair_splits"] == 45 and r_mix["pair_losses"] == 0
    assert r_mix["ci95"] < 0.5 * binom_ci


def test_showdown_paired_fingerprints_and_foulplay_index_parity():
    # 1. team_fingerprint ignores cosmetic nickname/shiny differences while keeping sets exact
    t_a = [{
        "name": "Pika", "species": "Pikachu", "item": "Light Ball", "ability": "Static",
        "moves": ["Fake Out", "Volt Tackle"], "nature": "Jolly",
        "evs": {"atk": 32, "spe": 32, "hp": 2}, "ivs": {"hp": 31}, "level": 50, "shiny": True,
    }]
    t_a_alt = [{
        "species": "Pikachu", "item": "Light Ball", "ability": "Static",
        "moves": ["Fake Out", "Volt Tackle"], "nature": "Jolly",
        "evs": {"hp": 2, "atk": 32, "def": 0, "spa": 0, "spd": 0, "spe": 32},
        "level": 50,
    }]
    t_b = [{**t_a_alt[0], "species": "Raichu"}]
    assert team_fingerprint(t_a) == team_fingerprint(t_a_alt)
    assert team_fingerprint(t_a) != team_fingerprint(t_b)

    # 2. summarize_showdown_results handles swapped pairs, out-of-order finishes, mirrors, and desyncs
    ha, hb = "aaaa", "bbbb"
    rows = [
        {"battle": "b1", "won": True, "failure": None, "our_team_hash": ha, "opp_team_hash": hb},
        {"battle": "b2", "won": False, "failure": None, "our_team_hash": hb, "opp_team_hash": ha},
        # Mirror team pair (ha vs ha): should pair the two battles together
        {"battle": "b3", "won": True, "failure": None, "our_team_hash": ha, "opp_team_hash": ha},
        {"battle": "b4", "won": False, "failure": None, "our_team_hash": ha, "opp_team_hash": ha},
        # Desynced battle ignored
        {"battle": "b5", "won": False, "failure": "desync", "our_team_hash": ha, "opp_team_hash": hb},
    ]
    s = summarize_showdown_results(rows)
    assert s["counted"] == 4 and s["desyncs"] == 1
    assert s["paired"] is True and s["pairs"] == 2
    assert s["pair_splits"] == 2 and s["ci95"] == pytest.approx(0.0)
    assert s["paired_ci"] is True

    # 3. paired_team_index in server/foulplay/run_bo1.py matches showdown.py bit-for-bit
    fp_src = Path(__file__).resolve().parents[1] / "server" / "foulplay" / "run_bo1.py"
    tree = ast.parse(fp_src.read_text(encoding="utf-8"))
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "paired_team_index")
    ns: dict = {"hashlib": __import__("hashlib")}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(fp_src), "exec"), ns)
    fp_paired_team_index = ns["paired_team_index"]

    weights = [2.518, 2.148, 2.068, 2.042, 1.5, 0.9]
    for seed in (1, 42, 999):
        for pair_idx in range(25):
            for slot in (0, 1):
                assert fp_paired_team_index(seed, pair_idx, slot, weights) == paired_team_index(
                    seed, pair_idx, slot, weights
                )
