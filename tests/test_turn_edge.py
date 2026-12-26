"""Tests for the turn-by-turn comparison of saved games (`turn_edge.py`)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from ppokemon_rl.actions import encode_env_actions
from ppokemon_rl.agent import AgentConfig, make_agent, save_agent
from ppokemon_rl.arena import RandomPlayer
from ppokemon_rl.showdown import Mirror
from ppokemon_rl.structured import StructuredObs
from ppokemon_rl.turn_edge import EvenPlay, Rated, ground_table, main, rate_games, reached_table, read_game


def play_random_game(seed: int) -> tuple[dict, list[int]]:
    """A finished random game as `ppk-showdown --save-replays` stores it, and the turn of each step."""
    raw = json.loads((Path(__file__).resolve().parent.parent / "pools" / "teams_regmd.json").read_text(encoding="utf-8"))["teams"]
    teams = [item["team"] if isinstance(item, dict) else item for item in raw[:6]]
    rng = random.Random(seed)
    t1, t2 = rng.sample(teams, 2)
    mirror = Mirror({"seed": f"sodium,{rng.randbytes(16).hex()}", "p1": {"team": t1}, "p2": {"team": t2}})
    turns = []
    while not mirror.env.done:
        legal = [mirror.env.legal_choices(s) for s in (0, 1)]
        turns.append(mirror.env.turn)
        mirror.commit({f"p{s + 1}": rng.choice(c) if c else None for s, c in enumerate(legal)})
    our_side = seed % 2
    winner = mirror.env.winner
    return {"battle": f"battle-{seed}", "our_side": our_side,
            "won": (winner == f"p{our_side + 1}") if winner else None,
            "turns": mirror.env.turn, "record": mirror.record()}, turns


# A win that led all along, a loss that was even until turn 4, a loss that was over before turn 4,
# and a win from behind.
GAMES = [
    Rated("a", 1.0, 5, {1: 0.6, 4: 0.8}),
    Rated("b", 0.0, 6, {1: 0.5, 4: 0.5}),
    Rated("c", 0.0, 3, {1: 0.4}),
    Rated("d", 1.0, 9, {1: 0.5, 4: 0.3}),
]


def test_reached_table_compares_arrival_chance_with_results():
    one, four = reached_table(GAMES, [1, 4])
    assert (one["turn"], one["games"]) == (1, 4)
    assert one["chance"] == pytest.approx(0.5)
    assert one["result"] == pytest.approx(0.5)
    # Game c ended before turn 4, so it isn't in that row.
    assert (four["turn"], four["games"]) == (4, 3)
    assert four["chance"] == pytest.approx(1.6 / 3)
    assert four["result"] == pytest.approx(2 / 3)
    assert four["gap"] == pytest.approx(0.4 / 3)
    # result - chance is 0.2, -0.5, 0.7: sd 0.602771..., so 1.96 * sd / sqrt(3)
    assert four["ci95"] == pytest.approx(0.68210, abs=1e-4)


def test_reached_table_leaves_out_turns_nobody_reached():
    assert [r["turn"] for r in reached_table(GAMES, [1, 4, 12])] == [1, 4]


def test_ground_table_splits_the_final_score_into_windows():
    rows = ground_table(GAMES, [1, 4])
    assert [r["window"] for r in rows] == ["preview", "turns 1-3", "turn 4+"]
    # From an even 50% to turn 1; then to turn 4, or to the result if the game was over; then to the end.
    assert [r["change"] for r in rows] == pytest.approx([0.0, -0.1, 0.1])
    assert [r["games"] for r in rows] == [4, 4, 3]
    score = sum(g.result for g in GAMES) / len(GAMES)
    assert sum(r["change"] for r in rows) == pytest.approx(score - 0.5)


def test_read_game_stops_at_the_first_decision_of_each_turn():
    blob, step_turns = play_random_game(3)
    last = max(step_turns)
    game = read_game(blob, [1, 2, last, last + 1], cts=True)
    assert sorted(game.positions) == [1, 2, last]
    for turn, pos in game.positions.items():
        assert pos.env.turn == turn
        assert (pos.env.request_state(0), pos.env.request_state(1)) == ("move", "move")
    assert game.result == float(blob["won"])
    assert game.our_side == blob["our_side"]


def test_read_game_counts_a_tie_as_half():
    blob, _ = play_random_game(3)
    assert read_game(blob | {"won": None}, [1], cts=False).result == 0.5


def last_position(seed: int):
    blob, step_turns = play_random_game(seed)
    game = read_game(blob, sorted(set(step_turns) - {0}), cts=False)
    return game.positions[max(game.positions)]


def brute_force(env, n: int, rng: random.Random) -> float:
    """Side 0's score over `n` random playouts of `env`, one at a time."""
    total = 0.0
    for _ in range(n):
        e = env.clone()
        e.reseed(f"sodium,{rng.randbytes(16).hex()}")
        while not e.done:
            legal = [e.legal_choices(s) for s in (0, 1)]
            e.step(*(rng.choice(c) if c else None for c in legal))
        total += {"p1": 1.0, "p2": 0.0}.get(e.winner, 0.5)
    return total / n


def test_even_play_matches_playouts_and_keeps_positions_apart():
    rng = random.Random(5)
    ends = [last_position(s) for s in range(12)]
    truth = np.array([brute_force(p.env, 150, rng) for p in ends])
    assert truth.max() - truth.min() > 0.5, "the sample needs both winning and losing positions"
    # Five per batch, so the last batch isn't full.
    even = EvenPlay(RandomPlayer(random.Random(6)), rollouts=150, batch=5, seed=7)
    got = even(ends)
    assert got.shape == (12,)
    # Two estimates from 150 playouts each differ by 0.058 at most (one sd).
    assert np.abs(got - truth).max() < 0.25
    assert np.abs(got - truth).mean() < 0.08


class Recorder:
    """Takes the first legal choice and keeps what it was shown on the first call."""

    needs_structured = True

    def __init__(self):
        self.first = None
        self.choices: list[np.ndarray] = []

    def act_vec(self, obs, flat_comps, offsets, slots):
        if self.first is None:
            self.first = (obs, slots.copy())
            self.choices = [flat_comps[offsets[s]:offsets[s + 1]].copy() for s in slots]
        return np.zeros(len(slots), dtype=np.int32), {}


def test_even_play_shows_each_side_only_what_was_revealed():
    blob, step_turns = play_random_game(4)
    turn = max(step_turns)
    pos = read_game(blob, [turn], cts=True).positions[turn]
    seen = [pos.trackers[s].snapshot().observe(pos.env, s) for s in (0, 1)]
    recorder = Recorder()
    EvenPlay(recorder, rollouts=2, batch=1, cts=True, seed=1)([pos])
    obs, slots = recorder.first
    assert isinstance(obs, StructuredObs)
    assert len(slots) > 0
    for row, slot in enumerate(slots):
        np.testing.assert_array_equal(obs.mon_ids[row], seen[slot % 2].mon_ids)
        np.testing.assert_array_equal(obs.mon_feats[row], seen[slot % 2].mon_feats)
    # It isn't trivially equal: with open sheets the same position shows more.
    recorder = Recorder()
    EvenPlay(recorder, rollouts=2, batch=1, cts=False, seed=1)([pos])
    obs, slots = recorder.first
    assert any((obs.mon_ids[row] != seen[slot % 2].mon_ids).any() for row, slot in enumerate(slots))


def test_even_play_offers_each_side_its_own_moves():
    ends = [last_position(s) for s in range(3)]
    recorder = Recorder()
    EvenPlay(recorder, rollouts=2, batch=4, seed=1)(ends)
    slots = recorder.first[1]
    assert {s // 4 for s in slots} == {0, 1, 2}  # two playouts of two sides per position
    for slot, choices in zip(slots, recorder.choices):
        env, side = ends[slot // 4].env, int(slot % 2)
        own = encode_env_actions(env, side, np.frombuffer(env.observation_array(side), dtype=np.float32))
        np.testing.assert_array_equal(choices, own)


def test_rate_games_turns_side_0s_chance_into_ours():
    class Fixed:
        cts, batch = False, 1

        def __call__(self, positions):
            return np.full(len(positions), 0.8)

    blobs = [play_random_game(s)[0] for s in range(4)]
    assert {b["our_side"] for b in blobs} == {0, 1}
    rated, skipped = rate_games(iter(blobs), Fixed(), [1])
    assert skipped == 0
    for blob, game in zip(blobs, rated):
        assert game.battle == blob["battle"]
        assert game.chances == {1: pytest.approx(0.8 if blob["our_side"] == 0 else 0.2)}


def test_main_reports_from_our_side_and_saves_every_game(tmp_path: Path, capsys, monkeypatch):
    monkeypatch.setattr("ppokemon_rl.agent.active_dex_vocab", lambda: None)
    replays = tmp_path / "replays"
    replays.mkdir()
    blobs = [play_random_game(s)[0] for s in range(3)]
    # The same game seen from the other seat: chances and results must mirror.
    blobs.append(blobs[0] | {"battle": "battle-mirror", "our_side": 1 - blobs[0]["our_side"],
                             "won": not blobs[0]["won"]})
    for b in blobs:
        (replays / f"{b['battle']}.json").write_text(json.dumps(b), encoding="utf-8")
    (replays / "battle-broken.json").write_text(json.dumps({"battle": "x", "record": {"error": "boom"}}),
                                                encoding="utf-8")
    torch.manual_seed(0)
    ckpt = tmp_path / "tiny.pt"
    save_agent(ckpt, make_agent(AgentConfig(arch="transformer", d_model=16, n_heads=2, prelude_layers=1,
                                            core_layers=1, postlude_layers=0, loops=1, pair_dim=8)),
               dex_vocab=None)
    out = tmp_path / "edge.json"
    main([str(replays), "--checkpoint", str(ckpt), "--turns", "1,3", "--rollouts", "64",
          "--device", "cpu", "--out", str(out)])

    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["skipped"] == 1
    games = {g["battle"]: g for g in saved["games"]}
    assert len(games) == 4
    a, b = games[blobs[0]["battle"]], games["battle-mirror"]
    assert a["result"] + b["result"] == 1.0
    assert a["chances"]["1"] + b["chances"]["1"] == pytest.approx(1.0, abs=0.35)
    assert [r["turn"] for r in saved["reached"]] == [1, 3]
    text = capsys.readouterr().out
    assert "preview" in text
    assert "1 unreadable" in text
