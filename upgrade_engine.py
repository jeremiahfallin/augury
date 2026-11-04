"""Move the engine checkout to a newer engine and rebuild its Python bindings.

    uv run --no-project upgrade_engine.py            rl-stable (until it exists: the latest accepted engine)
    uv run --no-project upgrade_engine.py --latest   the latest accepted engine, even once rl-stable exists
    uv run --no-project upgrade_engine.py COMMIT     a specific engine commit (e.g. to rerun an old training run)
    uv run --no-project upgrade_engine.py --status   where the checkout is, and what's newer

Upgrade between training runs, not during one. On the server, run it in the training
container: `server/run.sh uv run --no-project upgrade_engine.py`.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
ENGINE = Path(os.environ.get("PPK_ENGINE_DIR", PROJECT.parent / "ppokemon-engine"))
STABLE = "origin/rl-stable"
LATEST = "origin/agent-accepted"


def git(*args: str, check: bool = True) -> str:
    r = subprocess.run(["git", "-C", str(ENGINE), *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def exists(ref: str) -> bool:
    return bool(git("rev-parse", "-q", "--verify", f"{ref}^{{commit}}", check=False))


def describe(commit: str) -> str:
    return git("log", "-1", "--format=%h %ad %s", "--date=format:%Y-%m-%d %H:%M", commit)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("commit", nargs="?", help="an engine commit (default: rl-stable)")
    ap.add_argument("--latest", action="store_true", help="the latest accepted engine instead of rl-stable")
    ap.add_argument("--status", action="store_true", help="show where things are; change nothing")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # in order with uv's output
    if not (ENGINE / ".git").exists():
        sys.exit(f"No engine checkout at {ENGINE} (set PPK_ENGINE_DIR, or clone it: see README.md).")

    git("fetch", "-q", "origin")
    current = git("rev-parse", "HEAD")
    if args.status:
        print(f"Engine checkout: {describe(current)}")
        for name, ref in (("rl-stable", STABLE), ("latest accepted", LATEST)):
            if exists(ref):
                ahead = git("rev-list", "--count", f"{current}..{ref}")
                print(f"{name}: {describe(ref)} ({ahead} commit(s) newer than the checkout)")
            else:
                print(f"{name}: not set yet")
        return

    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit(f"The engine checkout ({ENGINE}) has local changes; refusing to move it. "
                 "Engine changes belong in the engine repository, not here.")
    if args.commit:
        target = args.commit
    elif not args.latest and exists(STABLE):
        target = STABLE
    else:
        if not args.latest:
            print("rl-stable isn't set yet, so using the latest accepted engine.")
        target = LATEST
    new = git("rev-parse", f"{target}^{{commit}}")
    if new == current:
        print(f"Already on {describe(new)}; rebuilding the bindings anyway.")
    else:
        git("checkout", "-q", "--detach", new)
        print(f"Engine: {describe(current)}\n     -> {describe(new)}")
    # Rebuild: uv doesn't notice Rust source changes in a path dependency by itself.
    r = subprocess.run(["uv", "sync", "--reinstall-package", "ppk-py"], cwd=PROJECT)
    if r.returncode != 0:
        sys.exit("uv sync failed; the engine checkout has moved, the bindings may be stale. Fix and rerun.")
    print(f"Done. Training now uses engine {new}.")


if __name__ == "__main__":
    main()
