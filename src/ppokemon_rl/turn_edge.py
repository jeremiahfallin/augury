"""Where saved Showdown games are won and lost, turn by turn.

    uv run python -m ppokemon_rl.turn_edge runs/<bench>/replays --checkpoint runs/<run>/latest.pt

Needs games saved with `ppk-showdown --save-replays all` (losses alone would bias every number).

Sorting games by their final length mixes cause and effect: a game ends when someone wins. So this
looks at each game from a fixed turn instead. It rolls the position out many times with `--checkpoint`
playing both sides, which gives our win chance if both sides played like us from there, and compares
that with what happened:

- "On reaching turn k": the average chance on arrival against the actual score. A low chance means we
  were already behind; a score below the chance means we were outplayed from turn k on.
- "Ground gained": the final score minus 50%, split into the change over each stretch of turns. The
  preview row starts from 50% because paired benchmarks swap teams, so it needs complete pairs.

If both sides did play the same way, every gap and every change after preview would average zero. The
95% intervals treat games as independent; team-swapped pairs make them slightly too wide.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import ppk_py
import torch

from .actions import COMPONENTS, TEAM_PREVIEW, encode_vec_rows
from .agent import load_agent
from .arena import MAX_ROWS_PER_SIDE, Player, PolicyPlayer
from .cts import SingleEnvCTSTracker, VecCTSTracker
from .engine import engine_commit, random_seed
from .features import OBS_LEN, REQUEST_STATE, check_engine
from .structured import StructuredBuffers, StructuredObs, check_structured_engine, extract_extra
from .transformer import frozen_inference_tables

DEFAULT_TURNS = (1, 4, 6, 8, 10)
MAX_ROUNDS = 400  # decision rounds per playout, as in `play_match`; an unfinished one counts as a tie


@dataclass
class Position:
    """A point where both sides choose moves, with what each side has seen of the other's sets."""
    env: ppk_py.Env
    trackers: tuple[SingleEnvCTSTracker, SingleEnvCTSTracker] | None


@dataclass
class Game:
    battle: str
    our_side: int
    result: float  # our score: 1, 0.5 or 0
    turns: int
    positions: dict[int, Position] = field(default_factory=dict)


@dataclass
class Rated:
    battle: str
    result: float
    turns: int
    chances: dict[int, float]  # turn -> our win chance on reaching it, if both sides played like us


def read_game(blob: dict, turns: list[int], cts: bool) -> Game:
    """Replays a saved game and keeps the first decision of each turn in `turns` that it reached."""
    rec = blob["record"]
    teams = [rec[p]["team"] if isinstance(rec[p], dict) else rec[p] for p in ("p1", "p2")]
    env = ppk_py.Env(rec["seed"], *teams)
    won = blob["won"]
    game = Game(blob["battle"], int(blob["our_side"]), 0.5 if won is None else float(won), int(blob["turns"]))
    trackers = (SingleEnvCTSTracker(), SingleEnvCTSTracker()) if cts else None
    wanted = set(turns)
    for choice in rec["choices"]:
        if trackers is not None:
            for side, tracker in enumerate(trackers):
                tracker.observe(env, side)
        if env.turn in wanted and env.request_state(0) == env.request_state(1) == "move":
            wanted.discard(env.turn)
            game.positions[env.turn] = Position(
                env.clone(), None if trackers is None else (trackers[0].snapshot(), trackers[1].snapshot()))
        env.step(choice.get("p1"), choice.get("p2"))
    return game


class EvenPlay:
    """Side 0's win chance from given positions when `player` plays both sides, by `rollouts`
    playouts each. `batch` positions run at once and share the network's forward passes."""

    def __init__(self, player: Player, *, rollouts: int = 8, batch: int = 96, cts: bool = False, seed: int = 1):
        self.player, self.rollouts, self.batch, self.cts = player, rollouts, batch, cts
        self.rng = random.Random(seed)
        self.unfinished = 0
        self.structured = bool(getattr(player, "needs_structured", False))
        n = batch * rollouts
        self.venvs: list[ppk_py.VecEnv] = []
        self.obs = np.zeros((batch, 2 * rollouts, OBS_LEN), dtype=np.float32)
        self.rows = np.zeros((batch, 2 * rollouts * MAX_ROWS_PER_SIDE, COMPONENTS), dtype=np.int16)
        self.offsets = np.zeros((batch, 2 * rollouts + 1), dtype=np.int32)
        self.ended = np.zeros((batch, rollouts), dtype=np.uint8)
        self.winners = np.zeros((batch, rollouts), dtype=np.int8)
        self.turns = np.zeros((batch, rollouts), dtype=np.int32)
        self.sbuf = StructuredBuffers(n) if self.structured else None
        self.tracker = VecCTSTracker(n) if (cts and self.structured) else None

    def __call__(self, positions: list[Position]) -> np.ndarray:
        if not positions:
            return np.zeros(0)
        agent = getattr(self.player, "agent", None) if isinstance(self.player, PolicyPlayer) else None
        amp = bool(getattr(self.player, "amp", False)) if isinstance(self.player, PolicyPlayer) else False
        with frozen_inference_tables(agent, amp=amp):
            parts = [self._batch(positions[i:i + self.batch]) for i in range(0, len(positions), self.batch)]
        return np.concatenate(parts)

    def _fork(self, k: int, pos: Position) -> None:
        if k == len(self.venvs):
            venv = ppk_py.VecEnv.from_env(pos.env, self.rollouts, threads=1)
            venv.bind(obs=self.obs[k], rows=self.rows[k], offsets=self.offsets[k], ended=self.ended[k],
                      winners=self.winners[k], turns=self.turns[k])
            self.venvs.append(venv)
        venv = self.venvs[k]
        venv.fork_from(pos.env, seeds=random_seed(self.rng), fast_rng=True)
        venv.observe_into(self.obs[k])
        venv.legal_actions_into(self.rows[k], self.offsets[k])
        if self.tracker is not None:
            assert pos.trackers is not None, "closed-sheet playouts need positions read with cts=True"
            slots = np.arange(k * self.rollouts, (k + 1) * self.rollouts)
            self.tracker.seed_from_single(*pos.trackers, side=0, slot_indices=slots)

    def _observe(self, live: list[int]) -> StructuredObs:
        assert self.sbuf is not None
        b, width = self.sbuf, 2 * self.rollouts
        for k in live:
            s = slice(k * width, (k + 1) * width)
            self.venvs[k].observe_structured_into(b.field[s], b.mon_ids_i32[s], b.mon_feats[s], b.history_i32[s])
        flat = self.obs.reshape(-1, OBS_LEN)
        obs = StructuredObs(b.field, b.mon_ids_i32.astype(np.int16), b.mon_feats,
                            b.history_i32.astype(np.int16), extract_extra(flat))
        return obs if self.tracker is None else self.tracker.update_and_mask(obs, flat)[0]

    def _batch(self, positions: list[Position]) -> np.ndarray:
        n, width = len(positions), 2 * self.rollouts
        for k, pos in enumerate(positions):
            self._fork(k, pos)
        score = np.full((n, self.rollouts), 0.5)
        done = np.zeros((n, self.rollouts), dtype=bool)
        flat_obs = self.obs.reshape(-1, OBS_LEN)
        for _ in range(MAX_ROUNDS):
            live = [k for k in range(n) if not done[k].all()]
            if not live:
                break
            comps, counts = [], np.zeros(self.batch * width, dtype=np.int64)
            for k in live:
                comps.append(encode_vec_rows(self.rows[k], self.offsets[k],
                                             self.obs[k][:, REQUEST_STATE] == TEAM_PREVIEW))
                counts[k * width:(k + 1) * width] = np.diff(self.offsets[k])
            offsets = np.concatenate([[0], np.cumsum(counts)])
            to_move = np.zeros(self.batch * width, dtype=bool)
            to_move[:n * width] = np.repeat(~done.reshape(-1), 2)
            to_move &= counts > 0
            actions = np.full(self.batch * width, -1, dtype=np.int32)
            actions[to_move] = 0
            # The trackers must see every round, also one where nobody has a real choice.
            obs = self._observe(live) if self.structured else None
            asked = np.flatnonzero(to_move & (counts > 1))
            if len(asked):
                shown = flat_obs[asked] if obs is None else obs.slice_rows(asked)
                actions[asked] = self.player.act_vec(shown, np.concatenate(comps), offsets, asked)[0]
            for k in live:
                venv = self.venvs[k]
                venv.step_bound(actions[k * width:(k + 1) * width])
                failed = np.frombuffer(venv.failed(), dtype=np.uint8) != 0
                if failed.any():
                    venv.take_errors()
                    self.unfinished += int((failed & ~done[k]).sum())
                ended = (self.ended[k] != 0) & ~done[k] & ~failed
                w = self.winners[k][ended]
                score[k][ended] = np.where(w == 0, 1.0, np.where(w == 1, 0.0, 0.5))
                done[k] |= ended | failed
        self.unfinished += int((~done).sum())
        return score.mean(axis=1)


def _mean_ci(xs: list[float]) -> tuple[float, float]:
    a = np.asarray(xs, dtype=np.float64)
    return float(a.mean()), float(1.96 * a.std(ddof=1) / math.sqrt(len(a))) if len(a) > 1 else math.nan


def reached_table(games: list[Rated], turns: list[int]) -> list[dict[str, Any]]:
    """Per turn, over the games that reached it: our chance on arrival, our score, and the gap."""
    rows = []
    for t in turns:
        there = [g for g in games if t in g.chances]
        if not there:
            continue
        gap, ci = _mean_ci([g.result - g.chances[t] for g in there])
        rows.append({"turn": t, "games": len(there), "chance": _mean_ci([g.chances[t] for g in there])[0],
                     "result": _mean_ci([g.result for g in there])[0], "gap": gap, "ci95": ci})
    return rows


def ground_table(games: list[Rated], turns: list[int]) -> list[dict[str, Any]]:
    """The score minus 50% as a sum of changes in win chance: at preview, over each stretch of turns
    and from the last turn in `turns` to the end. A finished game stays at its result, so each change
    is an average over all games; `games` counts those still going when the stretch began."""
    marks = sorted(turns)
    names = ["preview"] + [f"turns {a}-{b - 1}" if b - a > 1 else f"turn {a}" for a, b in itertools.pairwise(marks)]
    names.append(f"turn {marks[-1]}+")
    paths = [[0.5, *(g.chances.get(t, g.result) for t in marks), g.result] for g in games]
    rows = []
    for i, name in enumerate(names):
        change, ci = _mean_ci([p[i + 1] - p[i] for p in paths])
        going = len(games) if i == 0 else sum(marks[i - 1] in g.chances for g in games)
        rows.append({"window": name, "games": going, "change": change, "ci95": ci})
    return rows


def _blobs(dirs: list[Path], limit: int) -> Iterator[dict]:
    files = [f for d in dirs for f in sorted(d.glob("*.json"))]
    for f in files[:limit or None]:
        yield json.loads(f.read_text(encoding="utf-8"))


def rate_games(blobs: Iterator[dict], even: EvenPlay, turns: list[int], *, log_every: int = 500) -> tuple[list[Rated], int]:
    """Every readable game with our chances at `turns`, and how many games couldn't be read."""
    rated: list[Rated] = []
    skipped = 0
    pending: list[tuple[Game, int]] = []
    t0 = time.perf_counter()

    def flush() -> None:
        chances = even([g.positions[t] for g, t in pending])
        for (g, t), p in zip(pending, chances):
            by_id[id(g)].chances[t] = float(p if g.our_side == 0 else 1.0 - p)
        pending.clear()
        by_id.clear()

    by_id: dict[int, Rated] = {}
    for blob in blobs:
        rec = blob.get("record")
        if not isinstance(rec, dict) or "choices" not in rec:
            skipped += 1
            continue
        game = read_game(blob, turns, even.cts)
        by_id[id(game)] = Rated(game.battle, game.result, game.turns, {})
        rated.append(by_id[id(game)])
        pending += [(game, t) for t in sorted(game.positions)]
        if len(pending) >= 4 * even.batch:
            flush()
        if len(rated) % log_every == 0:
            print(f"  {len(rated)} games ({time.perf_counter() - t0:.0f}s)", flush=True)
    if pending:
        flush()
    return rated, skipped


def format_report(report: dict) -> str:
    def pts(x):
        return f"{100 * x:+6.1f}"
    lines = [f"{len(report['games'])} games, our score {100 * report['score']:.1f}%",
             "", "On reaching a turn    games   our chance*   our score      gap"]
    for r in report["reached"]:
        lines.append(f"  turn {r['turn']:<14d} {r['games']:6d} {100 * r['chance']:11.1f}% {100 * r['result']:10.1f}% "
                     f"{pts(r['gap'])} +/- {100 * r['ci95']:.1f}")
    lines += ["", "Ground gained (points)  games   change"]
    for r in report["ground"]:
        lines.append(f"  {r['window']:<19s} {r['games']:7d} {pts(r['change'])} +/- {100 * r['ci95']:.1f}")
    lines += ["", f"* if both sides played like {report['checkpoint']} from there ({report['rollouts']} playouts each)"]
    if report["skipped"]:
        lines.append(f"{report['skipped']} unreadable games left out")
    if report["unfinished_playouts"]:
        lines.append(f"{report['unfinished_playouts']} playouts didn't finish and count as ties")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("replays", nargs="+", type=Path, help="folders of games saved with --save-replays all")
    ap.add_argument("--checkpoint", required=True, help="the checkpoint that played the games")
    ap.add_argument("--turns", default=",".join(map(str, DEFAULT_TURNS)))
    ap.add_argument("--rollouts", type=int, default=8, help="playouts per position")
    ap.add_argument("--batch", type=int, default=96, help="positions rolled out at once")
    ap.add_argument("--sample", action="store_true", help="playouts sample moves instead of taking the likeliest")
    ap.add_argument("--cts", action=argparse.BooleanOptionalAction, default=None,
                    help="closed team sheets (default: as the checkpoint was trained)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N games")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, help="report file (default: turn_edge.json next to the first folder)")
    args = ap.parse_args(argv)

    check_engine()
    check_structured_engine()
    torch.manual_seed(args.seed)
    agent, _ = load_agent(args.checkpoint, args.device)
    cts = bool(getattr(agent, "cts", False)) if args.cts is None else args.cts
    turns = sorted({int(t) for t in args.turns.split(",")})
    even = EvenPlay(PolicyPlayer(agent, args.device, greedy=not args.sample, amp=True),
                    rollouts=args.rollouts, batch=args.batch, cts=cts, seed=args.seed)
    rated, skipped = rate_games(_blobs(args.replays, args.limit), even, turns)
    if not rated:
        raise SystemExit(f"No readable games in {', '.join(map(str, args.replays))}")
    report = {
        "checkpoint": args.checkpoint, "replays": [str(d) for d in args.replays], "engine_commit": engine_commit(),
        "turns": turns, "rollouts": args.rollouts, "greedy": not args.sample, "cts": cts, "seed": args.seed,
        "score": sum(g.result for g in rated) / len(rated), "skipped": skipped,
        "unfinished_playouts": even.unfinished,
        "reached": reached_table(rated, turns), "ground": ground_table(rated, turns),
        "games": [{"battle": g.battle, "result": g.result, "turns": g.turns, "chances": g.chances} for g in rated],
    }
    out = args.out or args.replays[0].parent / "turn_edge.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(format_report(report))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
