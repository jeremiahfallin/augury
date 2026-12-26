"""Rate a checkpoint against a fixed panel of earlier generations on several team pools (`ppk-panel`).

    uv run ppk-panel runs/<run>/latest.pt                          # every pool in panels/regmd.json
    uv run ppk-panel runs/<run>/latest.pt --pools random           # random teams only
    uv run ppk-panel runs/<distill>/best.pt --pools random \\
        --compare-to 004 --max-drop 5                              # exit 1 if it lost > 5 points

Generations beat each other in circles, so a win over the last one says little, and one Elo number
hides it. The score here is the average win rate over the same pinned opponents, per team pool. It
is compared with a reference (a panel member or any checkpoint) only on opponents both have played.

- Pinned: the panel file lists its members with their files' SHA-256; a changed file is refused.
- Fair: against one opponent, every checkpoint gets the same team matchups.
- Cached: `<out>/matches-<pool>.jsonl` keeps every match, keyed by both files' contents, the teams,
  the settings and the engine commit, so a rerun plays only what's new. The key doesn't cover this
  project's own code: use `--fresh` after changing how battles are played or observed.

Pools share nothing, so on a big machine start one process per pool (`--pools random &` ...), then
run once without `--pools` to print the whole report from the saved matches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ppk_py
import torch

from .arena import Player, normalize_builtin_opponent
from .engine import PROJECT_DIR, engine_commit
from .evaluate import play_match
from .features import check_engine
from .teams import build_team_list, expand_weighted, load_teams_json
from .tournament import load_participant

DEFAULT_PANEL = PROJECT_DIR / "panels" / "regmd.json"
RESULT_KEYS = ("battles", "wins", "losses", "draws", "panics", "win_rate", "ci95")


@dataclass(frozen=True)
class Entrant:
    """A player identified by content: `id` is its file's SHA-256, or a built-in policy's name."""
    name: str
    id: str
    path: Path | None = None  # None for a built-in policy


@dataclass(frozen=True)
class Panel:
    name: str
    battles: int
    seed: int
    greedy: bool
    cts: bool
    pool_size: int
    members: tuple[Entrant, ...]
    baselines: tuple[Entrant, ...]
    pools: dict[str, dict[str, Any]]
    compare_to: tuple[str, ...]


def file_sha256(path: str | Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _project_path(path: str | Path) -> Path:
    return PROJECT_DIR / path  # an absolute path stays as it is


def load_panel(path: str | Path) -> Panel:
    """Read a panel file and check that every member is still the file that was pinned."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    members = []
    for m in data["members"]:
        file = _project_path(m["path"])
        if not file.is_file():
            raise FileNotFoundError(f"panel member {m['name']} is missing: {file}")
        if (sha := file_sha256(file)) != m["sha256"]:
            raise ValueError(f"panel member {m['name']} is not the pinned checkpoint: {file} has SHA-256 "
                             f"{sha}, the panel expects {m['sha256']}")
        members.append(Entrant(m["name"], sha, file))
    baselines = []
    for name in data["baselines"]:
        if (builtin := normalize_builtin_opponent(name)) is None:
            raise ValueError(f"unknown baseline {name!r}")
        baselines.append(Entrant(builtin, builtin))
    return Panel(
        name=data["name"], battles=int(data["battles"]), seed=int(data["seed"]),
        greedy=bool(data["greedy"]), cts=bool(data["cts"]), pool_size=int(data["pool_size"]),
        members=tuple(members), baselines=tuple(baselines),
        pools={p["name"]: p for p in data["pools"]}, compare_to=tuple(data["compare_to"]),
    )


def build_panel_teams(pool: dict[str, Any], seed: int, pool_size: int) -> list[list[dict]]:
    """A pool entry's teams, drawn by their weights: `teams` is a `build_team_list` spec, or with
    `rows` a team file of which only `[start, end)` is used."""
    rng = random.Random(f"{seed}-{pool['name']}-teams")
    if "rows" in pool:
        teams, weights = load_teams_json(_project_path(pool["teams"]))
        rows = slice(*pool["rows"])
        return expand_weighted(teams[rows], weights[rows], pool_size, rng)
    teams, _, _ = build_team_list(pool["teams"], rng, pool_size=pool_size, materialize_random=True)
    return teams


def teams_fingerprint(teams: list[list[dict]]) -> str:
    return hashlib.sha256(json.dumps(teams, sort_keys=True).encode()).hexdigest()


def match_rng(seed: int, pool: str, opponent: str) -> random.Random:
    """Draws a match's teams and battle seeds. It doesn't depend on the checkpoint being rated, so
    all of them get the same matchups; it differs per opponent, so an average's matches are
    independent."""
    return random.Random(f"{seed}-{pool}-{opponent}")


def average(results: list[dict]) -> tuple[float, float]:
    """Mean win rate over opponents (each counts the same) and its 95% interval."""
    n = len(results)
    if n == 0:
        return float("nan"), float("nan")
    return sum(r["win_rate"] for r in results) / n, math.sqrt(sum(r["ci95"] ** 2 for r in results)) / n


def change(row: dict[str, dict], reference: dict[str, dict]) -> tuple[float, float, list[str]] | None:
    """How much better `row` does than `reference` on the opponents both have played: the
    difference, its 95% interval and those opponents. The interval ignores that both got the same
    matchups, so it's slightly too wide."""
    shared = [name for name in row if name in reference]
    if not shared:
        return None
    a, ci_a = average([row[name] for name in shared])
    b, ci_b = average([reference[name] for name in shared])
    return a - b, math.hypot(ci_a, ci_b), shared


class PanelRunner:
    """Plays checkpoints against the panel, reusing matches already in `<out>/matches-<pool>.jsonl`."""

    def __init__(self, panel: Panel, out: Path, device: str, *, envs: int = 512,
                 threads: int | None = None, fresh: bool = False):
        self.panel, self.out, self.device = panel, Path(out), device
        self.envs, self.threads, self.fresh = envs, threads, fresh
        self.engine = engine_commit()
        self.matches: dict[str, dict] = {}
        self._entrants: dict[str, Entrant] = {}
        self._players: dict[str, Player | str] = {}
        self._pools: dict[str, tuple[ppk_py.TeamPool, str]] = {}

    def entrant(self, ref: str | Path) -> Entrant:
        """A panel member by name, or any checkpoint by path (a member's copy counts as the member)."""
        key = str(ref)
        if key not in self._entrants:
            by_name = {m.name: m for m in self.panel.members}
            if key in by_name:
                self._entrants[key] = by_name[key]
            else:
                path = Path(ref)
                sha = file_sha256(path)
                name = path.parent.name if path.stem in ("latest", "best") else f"{path.parent.name}/{path.stem}"
                self._entrants[key] = next((m for m in self.panel.members if m.id == sha),
                                           Entrant(name, sha, path))
        return self._entrants[key]

    def _player(self, e: Entrant) -> Player | str:
        if e.path is None:
            return e.id
        if e.id not in self._players:
            self._players[e.id] = load_participant(str(e.path), self.device, greedy=self.panel.greedy).player
            if file_sha256(e.path) != e.id:
                raise RuntimeError(f"{e.path} changed during the evaluation; copy it first if it's still training")
        return self._players[e.id]

    def _log(self, pool: str) -> Path:
        return self.out / f"matches-{pool}.jsonl"

    def _pool(self, name: str) -> tuple[ppk_py.TeamPool, str]:
        """The pool's teams and their fingerprint; its saved matches are read along with it."""
        if name not in self._pools:
            if self._log(name).is_file() and not self.fresh:
                for line in self._log(name).read_text(encoding="utf-8").splitlines():
                    record = json.loads(line)
                    self.matches[record["key"]] = record["result"]
            teams = build_panel_teams(self.panel.pools[name], self.panel.seed, self.panel.pool_size)
            self._pools[name] = ppk_py.TeamPool(teams), teams_fingerprint(teams)
        return self._pools[name]

    def match(self, a: Entrant, b: Entrant, pool: str) -> dict:
        """`a`'s result against `b`."""
        p = self.panel
        team_pool, teams = self._pool(pool)
        key = json.dumps({"a": a.id, "b": b.id, "teams": teams, "pool": pool, "battles": p.battles,
                          "seed": p.seed, "greedy": p.greedy, "cts": p.cts, "engine": self.engine},
                         sort_keys=True)
        if key not in self.matches:
            t0 = time.perf_counter()
            torch.manual_seed(p.seed)
            r = play_match(self._player(a), self._player(b), p.battles, match_rng(p.seed, pool, b.name),
                           envs=self.envs, team_pool=team_pool, threads=self.threads, paired=True, cts=p.cts)
            result = {k: r[k] for k in RESULT_KEYS}
            self.out.mkdir(parents=True, exist_ok=True)
            with open(self._log(pool), "a", encoding="utf-8") as f:
                f.write(json.dumps({"a": a.name, "b": b.name, "pool": pool, "result": result, "key": key}) + "\n")
            self.matches[key] = result
            print(f"  played {a.name} vs {b.name} on {pool}: {_points(r['win_rate'], r['ci95'])} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
        return self.matches[key]

    def row(self, checkpoint: str | Path, pool: str) -> dict[str, dict]:
        """A checkpoint's result against every panel member and baseline but itself."""
        a = self.entrant(checkpoint)
        return {b.name: self.match(a, b, pool)
                for b in (*self.panel.members, *self.panel.baselines) if b.id != a.id}


def _points(p: float, ci: float) -> str:
    return f"{100 * p:5.1f}% +/- {100 * ci:.1f}"


def rate(runner: PanelRunner, checkpoint: str | Path, pools: list[str], compare_to: list[str]) -> dict:
    """The report: per pool, results by opponent, the panel average, and changes from references."""
    cand = runner.entrant(checkpoint)
    baselines = [b.name for b in runner.panel.baselines]
    report: dict[str, Any] = {
        "panel": runner.panel.name, "checkpoint": str(checkpoint), "name": cand.name,
        "checkpoint_sha256": cand.id, "engine_commit": runner.engine,
        "battles_per_match": runner.panel.battles, "pools": {},
    }
    for pool in pools:
        row = runner.row(checkpoint, pool)
        members = {k: r for k, r in row.items() if k not in baselines}
        mean, ci = average(list(members.values()))
        changes: dict[str, dict] = {}
        for ref in compare_to:
            if runner.entrant(ref).id == cand.id:
                continue
            ref_row = runner.row(ref, pool)
            parts = {"panel": members} | {b: {b: row[b]} for b in baselines}
            changes[runner.entrant(ref).name] = {
                part: {"change": c[0], "ci95": c[1], "opponents": c[2]}
                for part, results in parts.items() if (c := change(results, ref_row)) is not None
            }
        report["pools"][pool] = {
            "in_training": runner.panel.pools[pool]["in_training"], "opponents": row,
            "average": {"win_rate": mean, "ci95": ci}, "changes": changes,
        }
    return report


def format_report(report: dict) -> str:
    lines = [f"{report['name']} on panel {report['panel']} ({report['battles_per_match']} paired battles per match)"]
    for pool, d in report["pools"].items():
        lines += ["", f"{pool} teams ({'in' if d['in_training'] else 'not in'} training)"]
        lines += [f"  {name:20s} {_points(r['win_rate'], r['ci95'])}" + (f"  {r['panics']} panics" if r["panics"] else "")
                  for name, r in d["opponents"].items()]
        lines.append(f"  {'panel average':20s} {_points(d['average']['win_rate'], d['average']['ci95'])}")
        for ref, parts in d["changes"].items():
            lines.append(f"  vs {ref}: " + ", ".join(
                f"{part} {100 * c['change']:+.1f} +/- {100 * c['ci95']:.1f}" for part, c in parts.items()))
    return "\n".join(lines)


def find_drops(report: dict, max_drop: float) -> list[str]:
    """The changes that are losses of more than `max_drop` points."""
    return [f"{pool} teams: {part} {100 * c['change']:+.1f} points vs {ref}"
            for pool, d in report["pools"].items()
            for ref, parts in d["changes"].items()
            for part, c in parts.items() if -100 * c["change"] > max_drop]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoint")
    ap.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    ap.add_argument("--pools", nargs="+", help="only these of the panel's team pools")
    ap.add_argument("--compare-to", nargs="+",
                    help="panel members or checkpoint paths to compare with (default: the panel file's)")
    ap.add_argument("--max-drop", type=float, default=None,
                    help="exit 1 if the panel average or a baseline's win rate is more than this many "
                         "points below a reference's, on any of the pools")
    ap.add_argument("--out", type=Path, default=None, help="default: runs/panel-<name>")
    ap.add_argument("--fresh", action="store_true", help="replay matches that are already saved")
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--threads", type=int, default=0, help="Rust VecEnv threads (0 = auto)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    check_engine()
    panel = load_panel(args.panel)
    pools = args.pools or list(panel.pools)
    if unknown := [p for p in pools if p not in panel.pools]:
        ap.error(f"unknown pools {unknown}; the panel has {list(panel.pools)}")
    out = args.out or PROJECT_DIR / "runs" / f"panel-{panel.name}"
    runner = PanelRunner(panel, out, args.device, envs=args.envs, threads=args.threads or None, fresh=args.fresh)

    report = rate(runner, args.checkpoint, pools, list(args.compare_to or panel.compare_to))
    print("\n" + format_report(report))
    drops = find_drops(report, args.max_drop) if args.max_drop is not None else []
    report |= {"max_drop": args.max_drop, "drops": drops}

    suffix = "" if set(pools) == set(panel.pools) else "-" + "-".join(pools)
    path = out / f"{report['name'].replace('/', '-')}-{report['checkpoint_sha256'][:8]}{suffix}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {path}")
    for d in drops:
        print(f"FAIL {d} (allowed: {args.max_drop:g})")
    return 1 if drops else 0


if __name__ == "__main__":
    raise SystemExit(main())
