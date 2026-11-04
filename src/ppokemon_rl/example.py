"""A short tour of the engine's Python API: random self-play.

    uv run ppk-example [--battles 200] [--seed 1]

Shows what an RL loop needs: teams, an `Env`, requests and legal choices, stepping,
observations, cloning for lookahead, the result, and saving samples for the fuzz
campaign. Replace `pick` with a policy.
"""

import argparse
import random
import time
from collections import Counter

import numpy as np
import ppk_py

from .engine import engine_commit, random_seed
from .samples import SampleWriter

SIDES = ("p1", "p2")


def pick(env: ppk_py.Env, side: str, rng: random.Random) -> str | None:
    """The policy: a random legal choice, or None when `side` has nothing to decide (a wait)."""
    choices = env.legal_choices(side)
    return rng.choice(choices) if choices else None


def new_battle(rng: random.Random) -> ppk_py.Env:
    """A battle between two random legal teams. Same seeds, same battle."""
    return ppk_py.Env(random_seed(rng), ppk_py.random_team(random_seed(rng)), ppk_py.random_team(random_seed(rng)))


def play(env: ppk_py.Env, rng: random.Random, max_decisions: int = 500) -> int:
    """Play `env` to the end (or `max_decisions`); returns the number of decisions."""
    decisions = 0
    while not env.done and decisions < max_decisions:
        # Both sides decide, then the engine resolves the turn. Switch-ins after a
        # faint come back as the next decision's "switch" requests.
        env.step(*(pick(env, side, rng) for side in SIDES))
        decisions += 1
    return decisions


def result(env: ppk_py.Env) -> str:
    return (env.winner or "tie") if env.done else "unfinished"


def tour(rng: random.Random) -> None:
    """One battle, step by step."""
    env = new_battle(rng)
    choices = env.legal_choices("p1")
    print(f"Request: {env.request_state('p1')}, {len(choices)} choices, e.g. {choices[:2]}")
    env.step(pick(env, "p1", rng), pick(env, "p2", rng))
    print(f"After team preview: {env.request_state('p1')}, e.g. {env.legal_choices('p1')[:3]}")

    # Observations: what p1 legitimately knows, as a dict or as a flat float32 vector.
    view = env.observation("p1")
    vector = np.frombuffer(env.observation_array("p1"), dtype=np.float32)
    print(f"Observation: dict with {sorted(view)[:6]}...; vector of {vector.size} floats")

    # Lookahead: a clone evolves independently, so try each choice on a copy.
    for choice in env.legal_choices("p1")[:3]:
        branch = env.clone()
        branch.step(choice, pick(branch, "p2", rng))
        play(branch, rng)
        print(f"  if p1 plays {choice!r}: {result(branch)} on turn {branch.turn}")

    play(env, rng)
    print(f"The original battle: {result(env)} on turn {env.turn} (seed {env.seed})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--battles", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    print(f"Engine {engine_commit()} (log this with every run)")
    tour(rng)

    # Many battles: results, speed, and samples for the fuzz campaign ($PPK_SAMPLES_DIR).
    samples = SampleWriter(run=f"example-{args.seed}")
    results = Counter()
    decisions = 0
    t0 = time.perf_counter()
    for _ in range(args.battles):
        env = new_battle(rng)
        decisions += play(env, rng)
        results[result(env)] += 1
        samples.maybe_save(env)
    secs = time.perf_counter() - t0
    print(f"{args.battles} random battles: {dict(results)}; {decisions:,} decisions in {secs:.1f} s "
          f"({decisions / secs:,.0f}/s from Python); {samples.saved} saved as samples")


if __name__ == "__main__":
    main()
