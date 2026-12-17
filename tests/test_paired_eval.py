"""Unit tests for paired team-and-seat-swapped evaluation across Arena, eval, search, and Showdown."""

from __future__ import annotations

import ast
import math
import random
from pathlib import Path

import ppk_py
import pytest

from ppokemon_rl.agent import Agent, AgentConfig
from ppokemon_rl.arena import (
    Arena,
    PolicyPlayer,
    RandomPlayer,
    merge_match_results,
    split_paired_battles,
    strip_cli_flags,
    summarize_match,
)
from ppokemon_rl.evaluate import play_match
from ppokemon_rl.ppo import Config as PPOConfig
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


def test_split_paired_battles_and_strip_cli_flags():
    assert split_paired_battles(1000, 4, paired=True) == [250, 250, 250, 250]
    assert split_paired_battles(1000, 3, paired=True) == [334, 334, 332]
    assert split_paired_battles(6, 4, paired=True) == [2, 2, 2]
    assert split_paired_battles(7, 2, paired=True) == [5, 2]
    assert split_paired_battles(1000, 4, paired=False) == [250, 250, 250, 250]
    assert split_paired_battles(0, 4, paired=True) == []

    argv = ["ckpt.pt", "--battles", "1000", "--workers=4", "--search", "--seed", "1001", "--teams=meta"]
    stripped = strip_cli_flags(argv, {"--battles", "--workers", "--seed"})
    assert stripped == ["ckpt.pt", "--search", "--teams=meta"]


def test_merge_match_results_exact_paired_ci():
    w1_scores = {0: [1.0, 1.0], 1: [1.0, 0.0], 2: [1.0, 0.0]}
    w2_scores = {0: [1.0, 1.0], 1: [0.0, 1.0], 2: [0.0, 0.0]}
    w1 = {
        **summarize_match(4, 2, 0, pair_scores=w1_scores, paired=True),
        "_pair_means": [1.0, 0.5, 0.5],
        "decisions": 30,
        "avg_ms_per_decision": 100.0,
        "avg_leaves_per_decision": 500.0,
        "seconds": 12.0,
    }
    w2 = {
        **summarize_match(3, 3, 0, pair_scores=w2_scores, paired=True),
        "_pair_means": [1.0, 0.5, 0.0],
        "decisions": 10,
        "avg_ms_per_decision": 200.0,
        "avg_leaves_per_decision": 900.0,
        "seconds": 10.0,
    }
    merged = merge_match_results([w1, w2], wall_seconds=12.5)
    combined_scores = {**w1_scores, **{k + 3: v for k, v in w2_scores.items()}}
    expected = summarize_match(7, 5, 0, pair_scores=combined_scores, paired=True)
    assert merged["battles"] == 12
    assert merged["win_rate"] == pytest.approx(expected["win_rate"])
    assert merged["ci95"] == pytest.approx(expected["ci95"])
    assert merged["pairs"] == 6
    assert merged["pair_wins"] == 2 and merged["pair_splits"] == 3 and merged["pair_losses"] == 1
    assert merged["avg_ms_per_decision"] == pytest.approx(125.0)
    assert merged["avg_leaves_per_decision"] == pytest.approx(600.0)
    assert merged["seconds"] == pytest.approx(12.5)


def test_eval_defaults_at_least_1000():
    assert PPOConfig().eval_battles >= 1000


def test_showdown_parallel_helpers(tmp_path: Path):
    import json
    from ppokemon_rl import showdown as sd

    assert sd.DEFAULT_SHOWDOWN_BATTLES >= 1000
    assert sd.resolve_challenge_targets("hibiki", 0) == ["hibiki1", "hibiki2", "hibiki3", "hibiki4"]
    assert sd.resolve_challenge_targets("hibiki1", 0) == ["hibiki1"]
    assert sd.resolve_challenge_targets("hibiki1", 4) == ["hibiki1", "hibiki2", "hibiki3", "hibiki4"]
    assert sd.resolve_challenge_targets("hibiki1,hibiki2,hibiki3", 0) == ["hibiki1", "hibiki2", "hibiki3"]
    assert sd.challenge_label(["hibiki1", "hibiki2", "hibiki3", "hibiki4"]) == "hibikix4"
    assert sd.resolve_showdown_workers("", 0, 1000, search=True) == ([], 4)
    assert sd.resolve_showdown_workers("", 0, 1000, search=False) == ([], 1)

    w1 = tmp_path / "_workers" / "w1"
    w2 = tmp_path / "_workers" / "w2"
    w1.mkdir(parents=True)
    w2.mkdir(parents=True)
    rows1 = [
        {"battle": "b1", "won": True, "failure": None, "our_team_hash": "a1", "opp_team_hash": "b1"},
        {"battle": "b2", "won": False, "failure": None, "our_team_hash": "b1", "opp_team_hash": "a1"},
    ]
    rows2 = [
        {"battle": "b3", "won": True, "failure": None, "our_team_hash": "a2", "opp_team_hash": "b2"},
        {"battle": "b4", "won": True, "failure": None, "our_team_hash": "b2", "opp_team_hash": "a2"},
    ]
    (w1 / "battles.jsonl").write_text("\n".join(json.dumps(r) for r in rows1) + "\n", encoding="utf-8")
    (w2 / "battles.jsonl").write_text("\n".join(json.dumps(r) for r in rows2) + "\n", encoding="utf-8")
    (w1 / "summary.json").write_text(json.dumps({
        "counted": 2, "wins": 1, "losses": 1, "ties": 0, "desyncs": 0,
        "search_decisions": 20, "avg_search_ms": 100.0, "avg_search_leaves": 500.0,
        "poke_env_parse_errors": {"ours": 0}, "seconds": 10.0,
    }), encoding="utf-8")
    (w2 / "summary.json").write_text(json.dumps({
        "counted": 2, "wins": 2, "losses": 0, "ties": 0, "desyncs": 0,
        "search_decisions": 20, "avg_search_ms": 200.0, "avg_search_leaves": 700.0,
        "poke_env_parse_errors": {"ours": 1}, "seconds": 12.0,
    }), encoding="utf-8")
    merged = sd.merge_showdown_worker_outputs(
        tmp_path,
        [w1, w2],
        [{"worker": 1, "opponent": "hibiki1", "seed": 1001, "rc": 0},
         {"worker": 2, "opponent": "hibiki2", "seed": 1002, "rc": 0}],
        wall_s=12.3,
    )
    assert merged["counted"] == 4 and merged["wins"] == 3 and merged["losses"] == 1
    assert merged["pairs"] == 2 and merged["pair_wins"] == 1 and merged["pair_splits"] == 1
    assert merged["paired_ci"] is True
    assert merged["avg_search_ms"] == pytest.approx(150.0)
    assert merged["avg_search_leaves"] == pytest.approx(600.0)
    assert merged["poke_env_parse_errors"] == {"ours": 1}
    assert len((tmp_path / "battles.jsonl").read_text(encoding="utf-8").splitlines()) == 4


def test_mirror_player_ots_rejection_before_teampreview_does_not_stall(tmp_path: Path):
    """Regression test: if opponent rejects OTS before teamPreview |request| arrives,
    MirrorPlayer must still send exactly one teampreview order instead of deadlocking."""
    pytest.importorskip("poke_env")
    import asyncio
    from types import SimpleNamespace
    from ppokemon_rl.showdown_bench import MirrorPlayer

    sent: list[tuple[str, str]] = []

    class DummyClient:
        async def send_message(self, msg: str, room: str = "") -> None:
            sent.append((room, msg))

    class DummyBattle:
        def __init__(self, tag: str):
            self.battle_tag = tag
            self.teampreview = False
            self.finished = False
            self._wait = False
            self.player_role = "p1"
            self.last_request = {"teamPreview": True}

        def parse_request(self, req: dict, _strict: bool = False) -> None:
            self.teampreview = bool(req.get("teamPreview"))
            self.last_request = req

        def parse_message(self, _msg: list[str]) -> None:
            pass

    player = object.__new__(MirrorPlayer)
    player._accept_open_team_sheet = True
    player._format = "gen9championsvgc2026regmd"
    player._strict_battle_tracking = False
    player.MESSAGES_TO_IGNORE = set()
    player.parse_errors = 0
    player.out = tmp_path
    player.save_replays = "none"
    player.cts_ingest = None
    player.cts_cleanup = None
    player.mirrors = {}
    player.failures = {}
    player.sent = {}
    player._pending_lines = {}
    player._ots_rejected = set()
    player._preview_sent = set()
    player.results = []
    player.ps_client = DummyClient()
    player.logger = SimpleNamespace(debug=lambda *a, **k: None, warning=lambda *a, **k: None,
                                    log=lambda *a, **k: None, critical=lambda *a, **k: None)

    tag = "battle-gen9championsvgc2026regmd-999"
    battle = DummyBattle(tag)
    player._battles = {tag: battle}

    async def _get_battle(_room: str):
        return battle

    player._get_battle = _get_battle
    player._order = lambda _b: SimpleNamespace(message="/choose team 1234")

    async def _run():
        # Message 1: opponent rejects OTS BEFORE |request| sets battle.teampreview=True
        await player._handle_battle_message([[f">{tag}"], ["hibiki4 rejected open team sheets."]])
        assert sent == []
        # Message 2: |request|{"teamPreview": true} arrives — must trigger teampreview once!
        await player._handle_battle_message([[f">{tag}"], ["", "request", '{"teamPreview": true}']])
        assert sent == [(tag, "/choose team 1234")]
        # Duplicate rejection line later must NOT send a second teampreview order
        await player._handle_battle_message([[f">{tag}"], ["hibiki4 rejected open team sheets."]])
        assert len(sent) == 1

    asyncio.run(_run())
