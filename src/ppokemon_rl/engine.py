"""The engine this project trains on: the sibling `ppokemon-engine` checkout."""

import os
import random
import secrets
import subprocess
from pathlib import Path

import ppk_py

PROJECT_DIR = Path(__file__).resolve().parents[2]
ENGINE_DIR = Path(os.environ.get("PPK_ENGINE_DIR", PROJECT_DIR.parent / "ppokemon-engine"))


def engine_commit() -> str:
    """The engine checkout's commit, with `+dirty` if its tracked files were changed.

    Log it with every training run: the engine changes often, and a run is only
    reproducible on the same engine.
    """

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(ENGINE_DIR), *args], capture_output=True, text=True,
                              check=True).stdout.strip()

    dirty = git("status", "--porcelain", "--untracked-files=no")
    return git("rev-parse", "HEAD") + ("+dirty" if dirty else "")


def random_seed(rng: random.Random | None = None) -> str:
    """A Showdown PRNG seed (`sodium,` and 32 hex digits), as `Env` and `random_team` take."""
    return "sodium," + (rng.randbytes(16).hex() if rng else secrets.token_hex(16))


def new_battle(rng: random.Random | None = None) -> ppk_py.Env:
    """A battle between two random legal teams. Same seeds, same battle."""
    return ppk_py.Env(random_seed(rng), ppk_py.random_team(random_seed(rng)), ppk_py.random_team(random_seed(rng)))
