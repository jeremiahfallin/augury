"""Play a trained agent against a random player or another checkpoint.

    uv run ppk-eval runs/<run>/latest.pt                          # vs a random player
    uv run ppk-eval runs/<run>/latest.pt runs/<other>/latest.pt   # vs another checkpoint
    uv run ppk-eval runs/<run>/latest.pt --battles 2000 --greedy

Each side plays p1 in half the battles. Draws (ties, battles past the decision limit, engine
panics) count half.
"""

import argparse
import math
import random

import torch

from .agent import load_agent
from .arena import Arena, Player, PolicyPlayer, RandomPlayer
from .engine import engine_commit


def play_match(a: Player, b: Player, battles: int, rng: random.Random, envs: int = 128,
               max_decisions: int = 400) -> dict:
    """`a` against `b` over `battles` battles; `a`'s results."""
    arena = Arena(min(envs, battles), lambda k: (a, b) if k % 2 == 0 else (b, a), rng, max_decisions,
                  total=battles)
    wins = losses = draws = 0
    while arena.running:
        for f in arena.round()[1]:
            a_side = 0 if f.players[0] is a else 1
            if f.winner is None:
                draws += 1
            elif f.winner == a_side:
                wins += 1
            else:
                losses += 1
    return {"battles": battles, "wins": wins, "losses": losses, "draws": draws,
            "win_rate": (wins + 0.5 * draws) / battles}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoint")
    ap.add_argument("opponent", nargs="?", default="random", help="another checkpoint, or 'random'")
    ap.add_argument("--battles", type=int, default=1000)
    ap.add_argument("--greedy", action="store_true", help="take the most likely choice instead of sampling")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)  # the policy's sampling; torch's default seed differs every run

    agent, info = load_agent(args.checkpoint, args.device)
    print(f"Engine now {engine_commit()}; {args.checkpoint} was trained on {info.get('engine_commit')}")
    player = PolicyPlayer(agent, args.device, args.greedy)
    if args.opponent == "random":
        opponent = RandomPlayer(rng)
    else:
        opponent = PolicyPlayer(load_agent(args.opponent, args.device)[0], args.device, args.greedy)
    r = play_match(player, opponent, args.battles, rng)
    p = r["win_rate"]
    ci = 1.96 * math.sqrt(p * (1 - p) / r["battles"])
    print(f"{args.checkpoint} vs {args.opponent}: {r['wins']} wins, {r['losses']} losses, {r['draws']} draws "
          f"in {r['battles']} battles: {p:.1%} +/- {ci:.1%}")


if __name__ == "__main__":
    main()
