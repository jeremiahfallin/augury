"""Play a trained agent against built-in Rust baselines or another checkpoint.

    uv run ppk-eval runs/<run>/latest.pt                          # vs random
    uv run ppk-eval runs/<run>/latest.pt all                      # vs random, maxbp, heuristic
    uv run ppk-eval runs/<run>/latest.pt heuristic --teams meta   # on Reg M-C tournament teams
    uv run ppk-eval runs/<run>/latest.pt runs/<other>/latest.pt   # vs another checkpoint

Each side plays p1 in half the battles. Draws (ties, battles past the decision limit, engine
panics) count half.
"""

import argparse
import math
import random
import time

import ppk_py
import torch

from .agent import load_agent
from .arena import Arena, Player, PolicyPlayer, normalize_builtin_opponent
from .engine import engine_commit
from .features import check_engine
from .samples import SampleWriter
from .teams import build_team_pool

ALL_BASELINES = ("random", "max_base_power", "simple_heuristics")


def play_match(
    a: Player,
    b: Player | str,
    battles: int,
    rng: random.Random,
    envs: int = 128,
    max_decisions: int = 400,
    *,
    team_pool: ppk_py.TeamPool | None = None,
    threads: int | None = None,
    fast_rng: bool = True,
    samples: SampleWriter | None = None,
) -> dict:
    """`a` against `b` (a `Player` or a built-in Rust policy name: `random`, `max_base_power`,
    `simple_heuristics`) over `battles` battles; returns `a`'s results."""
    builtin = normalize_builtin_opponent(b) if isinstance(b, str) else None
    n = min(envs, battles)
    if builtin is not None:
        arena = Arena(
            n, None, rng, max_decisions, total=battles, samples=samples,
            team_pool=team_pool, builtin_opponent=builtin, learner=a,
            threads=threads, fast_rng=fast_rng,
        )
    else:
        assert not isinstance(b, str), f"unknown opponent {b!r}"
        arena = Arena(
            n, lambda k: (a, b) if k % 2 == 0 else (b, a), rng, max_decisions,
            total=battles, samples=samples, team_pool=team_pool,
            threads=threads, fast_rng=fast_rng,
        )
    wins = losses = draws = panics = 0
    while arena.running:
        for f in arena.round()[1]:
            if f.reason == "panic":
                panics += 1
            a_side = 0 if f.players[0] is a else 1
            if f.winner is None:
                draws += 1
            elif f.winner == a_side:
                wins += 1
            else:
                losses += 1
    return {
        "battles": battles,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "panics": panics,
        "win_rate": (wins + 0.5 * draws) / battles,
    }


def _format_result(label: str, r: dict, secs: float) -> str:
    p = r["win_rate"]
    ci = 1.96 * math.sqrt(p * (1 - p) / r["battles"])
    extra = f", {r['panics']} panics" if r["panics"] else ""
    return (f"{label}: {r['wins']}W-{r['losses']}L-{r['draws']}D in {r['battles']} battles: "
            f"{p:.1%} +/- {ci:.1%}{extra} ({secs:.1f}s)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoint")
    ap.add_argument("opponent", nargs="?", default="all",
                    help="'all', 'random', 'maxbp'/'max_base_power', 'heuristic'/'simple_heuristics', "
                         "or another checkpoint path")
    ap.add_argument("--battles", type=int, default=1000)
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--threads", type=int, default=0, help="Rust VecEnv threads (0 = auto)")
    ap.add_argument("--teams", default="random", help="'random', 'meta', 'mix', or a JSON team pool path")
    ap.add_argument("--greedy", action="store_true", help="take the most likely choice instead of sampling")
    ap.add_argument("--loops", type=int, default=0, help="override recurrent loops for LoopedEntityTransformer (0 = checkpoint default)")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True, help="BF16 mixed precision on CUDA")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    check_engine()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)  # the policy's sampling; torch's default seed differs every run

    agent, info = load_agent(args.checkpoint, args.device)
    print(f"Engine now {engine_commit()}; {args.checkpoint} was trained on {info.get('engine_commit')}")
    player = PolicyPlayer(agent, args.device, args.greedy, amp=args.amp, loops=args.loops or None)
    team_pool, _ = build_team_pool(args.teams, rng)

    if args.opponent == "all":
        targets = [(name, name) for name in ALL_BASELINES]
    elif (builtin := normalize_builtin_opponent(args.opponent)) is not None:
        targets = [(builtin, builtin)]
    else:
        opp = PolicyPlayer(load_agent(args.opponent, args.device)[0], args.device, args.greedy, amp=args.amp)
        targets = [(args.opponent, opp)]

    for label, opp in targets:
        t0 = time.perf_counter()
        match_rng = random.Random(f"{args.seed}-{label}")
        r = play_match(player, opp, args.battles, match_rng, envs=args.envs,
                       team_pool=team_pool, threads=args.threads)
        print(_format_result(f"{args.checkpoint} vs {label} ({args.teams})", r, time.perf_counter() - t0))


if __name__ == "__main__":
    main()
