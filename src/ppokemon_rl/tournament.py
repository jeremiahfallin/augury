"""Round-robin Elo tournament evaluator (`ppk-tourney`) and persistent ledger.

Plays mirrored head-to-head matches across any mix of neural checkpoints (MLPs and
LoopedEntityTransformers side-by-side!), frozen exploiters, fixed anchors, and built-in
Rust baselines (`random`, `max_base_power`, `simple_heuristics`), then solves exact
Bradley-Terry Elo ratings with 95% Fisher confidence intervals.

Standalone CLI examples:
    uv run ppk-tourney runs/mix-league-001/latest.pt runs/xformer-001/latest.pt --teams meta
    uv run ppk-tourney --run-dir runs/xformer-001 --teams meta --battles 200
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import ppk_py
import torch

from .agent import load_agent
from .arena import Player, PolicyPlayer, RandomPlayer, normalize_builtin_opponent
from .engine import engine_commit
from .evaluate import ALL_BASELINES, play_match
from .features import check_engine
from .teams import build_team_pool

ELO_SCALE = 400.0 / math.log(10.0)


@dataclass
class Participant:
    name: str
    player: Player | str
    kind: str = "checkpoint"  # builtin | anchor | milestone | exploiter | live | checkpoint
    arch: str = "unknown"
    meta: dict[str, Any] = field(default_factory=dict)


def solve_bradley_terry(
    names: list[str],
    results: dict[tuple[str, str], tuple[float, float]],
    *,
    anchor: str | None = "random",
    anchor_elo: float = 1000.0,
    prior: float = 0.05,
    max_iter: int = 500,
    tol: float = 1e-8,
) -> dict[str, dict[str, float]]:
    """Compute Bradley-Terry Elo ratings + 95% Fisher CIs via Hunter's MM algorithm.

    `results[(a, b)] = (a_score, total_games)` where `a_score = wins + 0.5 * draws`
    (entries are treated symmetrically; if both `(a, b)` and `(b, a)` exist they are summed).
    Adds a tiny symmetric `prior` (`0.05` virtual wins & losses against a neutral virtual player)
    so undefeated or winless participants stay finite without distorting normal matchups.
    """
    n = len(names)
    if n == 0:
        return {}
    if n == 1:
        return {names[0]: {"elo": anchor_elo, "ci95": 0.0, "games": 0.0, "score": 0.0, "win_rate": 0.5}}

    idx = {name: i for i, name in enumerate(names)}
    W = np.zeros((n, n), dtype=np.float64)
    N = np.zeros((n, n), dtype=np.float64)
    for (a, b), (score, games) in results.items():
        if a not in idx or b not in idx or a == b or games <= 0:
            continue
        i, j = idx[a], idx[b]
        W[i, j] += score
        W[j, i] += max(0.0, games - score)
        N[i, j] += games
        N[j, i] += games

    # Hunter (2004) MM updates with weak virtual-anchor prior for guaranteed finiteness.
    gamma = np.ones(n, dtype=np.float64)
    wins_vec = W.sum(axis=1) + prior
    for _ in range(max_iter):
        denom = (N / (gamma[:, None] + gamma[None, :])).sum(axis=1) + (2.0 * prior) / (gamma + 1.0)
        new_gamma = np.maximum(wins_vec / np.maximum(denom, 1e-12), 1e-9)
        # Keep geometric mean at 1.0 so the virtual prior remains centered around the pool average.
        new_gamma /= math.exp(float(np.mean(np.log(new_gamma))))
        if float(np.max(np.abs(np.log(new_gamma) - np.log(gamma)))) < tol:
            gamma = new_gamma
            break
        gamma = new_gamma

    theta = np.log(gamma)
    if anchor and anchor in idx:
        anchor_i = idx[anchor]
        shift = anchor_elo - ELO_SCALE * theta[anchor_i]
    else:
        anchor_i = -1
        shift = anchor_elo - ELO_SCALE * float(np.mean(theta))
    elos = ELO_SCALE * theta + shift

    # Fisher information matrix in log-strength coordinates theta_i = ln(gamma_i)
    p = gamma[:, None] / (gamma[:, None] + gamma[None, :])
    np.fill_diagonal(p, 0.0)
    info_pair = N * p * (1.0 - p)
    p0 = gamma / (gamma + 1.0)
    H = -info_pair
    diag = info_pair.sum(axis=1) + 2.0 * prior * p0 * (1.0 - p0)
    np.fill_diagonal(H, diag)

    ci95 = np.zeros(n, dtype=np.float64)
    if anchor_i >= 0:
        keep = [i for i in range(n) if i != anchor_i]
        H_sub = H[np.ix_(keep, keep)] + 1e-9 * np.eye(len(keep))
        try:
            cov = np.linalg.inv(H_sub)
            se = np.sqrt(np.maximum(np.diag(cov), 0.0))
            for pos, i in enumerate(keep):
                ci95[i] = 1.96 * ELO_SCALE * se[pos]
        except np.linalg.LinAlgError:
            pass
    else:
        # Pin mean rating via Moore-Penrose pseudoinverse projected onto the zero-mean subspace
        # so the weak virtual-anchor diagonal prior doesn't leak global shift variance into CI95.
        try:
            P = np.eye(n, dtype=np.float64) - np.full((n, n), 1.0 / n, dtype=np.float64)
            cov = P @ np.linalg.pinv(P @ H @ P) @ P
            ci95 = 1.96 * ELO_SCALE * np.sqrt(np.maximum(np.diag(cov), 0.0))
        except np.linalg.LinAlgError:
            pass

    out: dict[str, dict[str, float]] = {}
    for i, name in enumerate(names):
        g = float(N[i].sum())
        s = float(W[i].sum())
        out[name] = {
            "elo": round(float(elos[i]), 1),
            "ci95": round(float(ci95[i]), 1),
            "games": int(round(g)),
            "score": round(s, 1),
            "win_rate": round(s / g, 4) if g > 0 else 0.5,
        }
    return out


class TournamentLedger:
    """Persistent incremental round-robin tournament state (`tournament.json`).

    Caches completed pairwise matches so periodic in-training tournaments only play pairs
    involving newly added milestones / exploiters (or pairs below `battles_per_pair`).
    """

    def __init__(
        self,
        teams: str = "meta",
        anchor: str = "random",
        anchor_elo: float = 1000.0,
        *,
        cts: bool | None = None,
        greedy: bool | None = None,
    ):
        self.teams = teams
        self.anchor = anchor
        self.anchor_elo = anchor_elo
        self.cts = cts
        self.greedy = greedy
        self.participants: dict[str, dict[str, Any]] = {}
        # Pairwise directed stats keyed by canonical sorted pair (a, b) with a < b:
        # {"wins": a_wins, "losses": b_wins, "draws": draws, "panics": panics}
        self.matches: dict[tuple[str, str], dict[str, int]] = {}
        self.history: list[dict[str, Any]] = []
        self.updated_at: float = 0.0

    def register(self, p: Participant) -> None:
        self.participants[p.name] = {
            "name": p.name,
            "kind": p.kind,
            "arch": p.arch,
            **p.meta,
        }

    def pair_games(self, a: str, b: str) -> int:
        key = (a, b) if a < b else (b, a)
        m = self.matches.get(key)
        return (m["wins"] + m["losses"] + m["draws"]) if m else 0

    def record(self, a: str, b: str, wins: int, losses: int, draws: int, panics: int = 0) -> None:
        if a == b:
            return
        key = (a, b) if a < b else (b, a)
        cur = self.matches.setdefault(key, {"wins": 0, "losses": 0, "draws": 0, "panics": 0})
        cur["wins"] += int(wins if a < b else losses)
        cur["losses"] += int(losses if a < b else wins)
        cur["draws"] += int(draws)
        cur["panics"] += int(panics)

    def _bt_inputs(self) -> dict[tuple[str, str], tuple[float, float]]:
        out: dict[tuple[str, str], tuple[float, float]] = {}
        for (a, b), m in self.matches.items():
            g = m["wins"] + m["losses"] + m["draws"]
            if g > 0:
                out[(a, b)] = (m["wins"] + 0.5 * m["draws"], float(g))
        return out

    def ratings(self) -> dict[str, dict[str, float]]:
        names = list(self.participants)
        anchor = self.anchor if self.anchor in self.participants else None
        return solve_bradley_terry(names, self._bt_inputs(), anchor=anchor, anchor_elo=self.anchor_elo)

    def run_missing(
        self,
        participants: list[Participant],
        battles_per_pair: int,
        rng: random.Random,
        *,
        envs: int = 128,
        max_decisions: int = 400,
        team_pool: ppk_py.TeamPool | None = None,
        threads: int | None = None,
        update: int | None = None,
        elapsed_s: float | None = None,
        force_names: set[str] | None = None,
        paired: bool = True,
        cts: bool | None = None,
        verbose: bool = False,
    ) -> dict[str, Any]:
        """Play every unordered pair that has fewer than `battles_per_pair` games (and re-play any
        pair touching `force_names`, e.g. a mutable `live` agent). Updates Elo ratings & history."""
        for p in participants:
            self.register(p)

        force = force_names or set()
        if force:
            for key in list(self.matches):
                if key[0] in force or key[1] in force:
                    del self.matches[key]

        t0 = time.perf_counter()
        pairs_played = 0
        battles_played = 0
        for i in range(len(participants)):
            for j in range(i + 1, len(participants)):
                pa, pb = participants[i], participants[j]
                # Both built-in Rust policies: only run if one is `random` (via RandomPlayer wrapper)
                if isinstance(pa.player, str) and isinstance(pb.player, str):
                    if pa.player == "random":
                        a_play, b_play, swapped = RandomPlayer(rng), pb.player, False
                    elif pb.player == "random":
                        a_play, b_play, swapped = RandomPlayer(rng), pa.player, True
                    else:
                        continue
                elif isinstance(pa.player, str):
                    a_play, b_play, swapped = pb.player, pa.player, True
                else:
                    a_play, b_play, swapped = pa.player, pb.player, False

                have = self.pair_games(pa.name, pb.name)
                need = battles_per_pair - have
                if need <= 0:
                    continue
                match_rng = random.Random(f"{rng.getrandbits(64)}-{pa.name}-{pb.name}")
                if cts is None:
                    a_cts = bool(getattr(getattr(a_play, "agent", None), "cts", False))
                    b_cts = bool(getattr(getattr(b_play, "agent", None), "cts", False))
                else:
                    a_cts = bool(cts)
                    b_cts = bool(cts)
                r = play_match(
                    a_play, b_play, need, match_rng,
                    envs=envs, max_decisions=max_decisions,
                    team_pool=team_pool, threads=threads, paired=paired,
                    cts=a_cts, opp_cts=b_cts,
                )
                if swapped:
                    self.record(pa.name, pb.name, r["losses"], r["wins"], r["draws"], r["panics"])
                else:
                    self.record(pa.name, pb.name, r["wins"], r["losses"], r["draws"], r["panics"])
                pairs_played += 1
                battles_played += need
                if verbose:
                    wr = (r["losses"] + 0.5 * r["draws"]) / need if swapped else r["win_rate"]
                    print(f"  {pa.name:20s} vs {pb.name:20s}: {wr:5.1%} ({need} battles)", flush=True)

        self.updated_at = time.time()
        rat = self.ratings()
        if update is not None:
            self.history.append({
                "update": int(update),
                "elapsed_s": round(float(elapsed_s), 1) if elapsed_s is not None else None,
                "ratings": {k: v["elo"] for k, v in rat.items()},
            })
        return {
            "pairs_played": pairs_played,
            "battles_played": battles_played,
            "seconds": round(time.perf_counter() - t0, 2),
            "ratings": rat,
        }

    def to_dict(self) -> dict[str, Any]:
        rat = self.ratings()
        # Sort standings by Elo descending
        standings = []
        for name, r in rat.items():
            meta = self.participants.get(name, {})
            standings.append({
                "name": name,
                "kind": meta.get("kind", "checkpoint"),
                "arch": meta.get("arch", "unknown"),
                "update": meta.get("update"),
                "elo": r["elo"],
                "ci95": r["ci95"],
                "games": r["games"],
                "win_rate": r["win_rate"],
            })
        standings.sort(key=lambda x: -x["elo"])
        order = [s["name"] for s in standings]

        # Build dense N x N win-rate and game-count matrices in standings order
        matrix: list[list[float | None]] = []
        games_mat: list[list[int]] = []
        for a in order:
            row_wr: list[float | None] = []
            row_g: list[int] = []
            for b in order:
                if a == b:
                    row_wr.append(None)
                    row_g.append(0)
                    continue
                if a < b:
                    m = self.matches.get((a, b))
                    w, losses, d = (m["wins"], m["losses"], m["draws"]) if m else (0, 0, 0)
                else:
                    m = self.matches.get((b, a))
                    w, losses, d = (m["losses"], m["wins"], m["draws"]) if m else (0, 0, 0)
                g = w + losses + d
                row_wr.append(round((w + 0.5 * d) / g, 4) if g > 0 else None)
                row_g.append(g)
            matrix.append(row_wr)
            games_mat.append(row_g)

        return {
            "teams": self.teams,
            "cts": self.cts,
            "greedy": self.greedy,
            "anchor": self.anchor,
            "anchor_elo": self.anchor_elo,
            "updated_at": self.updated_at,
            "engine_commit": engine_commit(),
            "standings": standings,
            "order": order,
            "matrix": matrix,
            "games_matrix": games_mat,
            "matches": [
                {"a": a, "b": b, **m} for (a, b), m in sorted(self.matches.items())
            ],
            "history": self.history,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> TournamentLedger:
        data = json.loads(path.read_text(encoding="utf-8"))
        led = cls(
            teams=data.get("teams", "meta"),
            anchor=data.get("anchor", "random"),
            anchor_elo=float(data.get("anchor_elo", 1000.0)),
            cts=data.get("cts"),
            greedy=data.get("greedy"),
        )
        for s in data.get("standings", []):
            led.participants[s["name"]] = {
                "name": s["name"],
                "kind": s.get("kind", "checkpoint"),
                "arch": s.get("arch", "unknown"),
                "update": s.get("update"),
            }
        for m in data.get("matches", []):
            led.record(m["a"], m["b"], m["wins"], m["losses"], m["draws"], m.get("panics", 0))
        led.history = list(data.get("history", []))
        led.updated_at = float(data.get("updated_at", 0.0))
        return led


def load_participant(
    spec: str,
    device: str,
    *,
    greedy: bool = False,
    amp: bool = True,
    loops: int | None = None,
    label: str | None = None,
    kind: str | None = None,
) -> Participant:
    """Load a built-in Rust baseline or a `.pt` checkpoint (optionally `label=path`)."""
    if "=" in spec and not Path(spec).is_file():
        label, spec = spec.split("=", 1)
    builtin = normalize_builtin_opponent(spec)
    if builtin is not None:
        return Participant(name=label or builtin, player=builtin, kind="builtin", arch="builtin")

    path = Path(spec)
    agent, info = load_agent(path, device)
    arch = getattr(agent.config, "arch", "mlp")
    use_loops = loops if (loops and arch == "transformer") else None
    player = PolicyPlayer(agent, device, greedy=greedy, amp=amp, loops=use_loops)
    if label is None:
        if path.name in ("latest.pt", "best.pt") and path.parent.name:
            label = path.parent.name
        else:
            label = f"{path.parent.name}/{path.stem}" if path.parent.name else path.stem
    if use_loops:
        label = f"{label}[L{use_loops}]"
    return Participant(
        name=label,
        player=player,
        kind=kind or "checkpoint",
        arch=arch,
        meta={"path": str(path), "update": info.get("update"), "loops": use_loops or getattr(agent.config, "loops", None)},
    )


def discover_run_checkpoints(run_dir: Path, max_milestones: int = 8, max_exploiters: int = 8) -> list[tuple[str, Path, str]]:
    """Collect evenly spaced `update_NNNN.pt` milestones + `exploiters/*.pt` from a training run."""
    found: list[tuple[str, Path, str]] = []
    milestones = sorted(run_dir.glob("update_*.pt"))
    if len(milestones) > max_milestones:
        idxs = np.linspace(0, len(milestones) - 1, max_milestones, dtype=int)
        milestones = [milestones[i] for i in sorted({int(x) for x in idxs})]
    for p in milestones:
        found.append((p.stem, p, "milestone"))
    exp_dir = run_dir / "exploiters"
    if exp_dir.is_dir():
        exps = sorted(exp_dir.glob("*.pt"))[-max_exploiters:]
        for p in exps:
            found.append((p.stem, p, "exploiter"))
    latest = run_dir / "latest.pt"
    if latest.is_file() and (not milestones or latest.stat().st_mtime > milestones[-1].stat().st_mtime + 1):
        found.append((f"{run_dir.name}:latest", latest, "live"))
    return found


def format_standings(data: dict[str, Any]) -> str:
    lines = [
        f"Tournament standings ({data['teams']} teams, anchor {data['anchor']}={data['anchor_elo']:.0f}):",
        f"  {'Rank':>4s}  {'Participant':24s}  {'Kind':10s}  {'Arch':11s}  {'Elo':>13s}  {'Win%':>6s}  {'Games':>5s}",
        "  " + "-" * 84,
    ]
    for rank, s in enumerate(data["standings"], 1):
        elo_str = f"{s['elo']:6.1f} +/- {s['ci95']:4.1f}"
        lines.append(
            f"  {rank:4d}  {s['name']:24s}  {s['kind']:10s}  {s['arch']:11s}  {elo_str:>13s}  "
            f"{s['win_rate']*100:5.1f}%  {s['games']:5d}"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("entries", nargs="*",
                    help="Checkpoints (or `label=path`) and/or built-in names (`random`, `maxbp`, `heuristic`)")
    ap.add_argument("--run-dir", type=Path, default=None,
                    help="Auto-discover milestones + exploiters from a training run directory")
    ap.add_argument("--baselines", action=argparse.BooleanOptionalAction, default=True,
                    help="Include built-in Rust random/max_base_power/simple_heuristics baselines")
    ap.add_argument("--teams", default="meta", help="'random', 'meta', 'mix', or JSON team pool path")
    ap.add_argument("--battles", type=int, default=200, help="Paired team-swapped battles per unordered pair")
    ap.add_argument("--paired", action=argparse.BooleanOptionalAction, default=True,
                    help="swap teams and seats across paired battles so both sides play each matchup")
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--loops", type=int, default=0, help="Override loops for transformer checkpoints (0=default)")
    ap.add_argument("--cts", action=argparse.BooleanOptionalAction, default=None,
                    help="Override Closed Team Sheet masking (default: auto-detect per checkpoint)")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--out", type=Path, default=None, help="Output tournament.json path (defaults to <run-dir>/tournament.json)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    check_engine()
    if torch.device(args.device).type == "cuda":
        torch.set_float32_matmul_precision("high")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    participants: list[Participant] = []
    seen_names: set[str] = set()

    def _add(p: Participant) -> None:
        if p.name not in seen_names:
            participants.append(p)
            seen_names.add(p.name)

    if args.baselines:
        for name in ALL_BASELINES:
            _add(Participant(name=name, player=name, kind="builtin", arch="builtin"))

    if args.run_dir is not None:
        for label, path, kind in discover_run_checkpoints(args.run_dir):
            _add(load_participant(str(path), args.device, greedy=args.greedy, amp=args.amp,
                                  loops=args.loops or None, label=label, kind=kind))

    for spec in args.entries:
        _add(load_participant(spec, args.device, greedy=args.greedy, amp=args.amp, loops=args.loops or None))

    if len(participants) < 2:
        ap.error("Need at least 2 participants (pass checkpoints, --run-dir, or --baselines)")

    out_path = args.out or (args.run_dir / "tournament.json" if args.run_dir else None)
    if out_path and out_path.is_file():
        ledger = TournamentLedger.load(out_path)
        mismatches: list[str] = []
        if ledger.teams != args.teams:
            mismatches.append(f"teams: cached={ledger.teams!r} vs requested={args.teams!r}")
        if ledger.cts is not None and args.cts is not None and ledger.cts != args.cts:
            mismatches.append(f"cts: cached={ledger.cts!r} vs requested={args.cts!r}")
        if ledger.greedy is not None and ledger.greedy != args.greedy:
            mismatches.append(f"greedy: cached={ledger.greedy!r} vs requested={args.greedy!r}")
        if mismatches:
            raise SystemExit(
                f"Refusing to mix incompatible tournament ledger {out_path} ({'; '.join(mismatches)}). "
                "Pass a different --out path or remove the existing ledger."
            )
        if ledger.cts is None:
            ledger.cts = args.cts
        if ledger.greedy is None:
            ledger.greedy = args.greedy
    else:
        ledger = TournamentLedger(teams=args.teams, cts=args.cts, greedy=args.greedy)
    team_pool, _ = build_team_pool(args.teams, rng)

    print(f"Running round-robin across {len(participants)} participants ({args.battles} battles/pair, teams={args.teams})...",
          flush=True)
    summary = ledger.run_missing(
        participants, args.battles, rng,
        envs=args.envs, team_pool=team_pool, threads=args.threads or None,
        paired=args.paired, cts=args.cts, verbose=True,
    )
    data = ledger.to_dict()
    print(f"\nPlayed {summary['pairs_played']} pairs ({summary['battles_played']} battles) in {summary['seconds']:.1f}s\n")
    print(format_standings(data))
    if out_path is not None:
        ledger.save(out_path)
        print(f"\nSaved tournament results to {out_path}")


if __name__ == "__main__":
    main()
