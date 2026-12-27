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
    r = subprocess.run(["git", "-C", str(ENGINE), *args], capture_output=True, text=True, check=False)
    if check and r.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def exists(ref: str) -> bool:
    return bool(git("rev-parse", "-q", "--verify", f"{ref}^{{commit}}", check=False))


def describe(commit: str) -> str:
    return git("log", "-1", "--format=%h %ad %s", "--date=format:%Y-%m-%d %H:%M", commit)


def read_showdown_pin() -> str:
    pin_path = ENGINE / "SHOWDOWN_PIN"
    if not pin_path.is_file():
        return ""
    try:
        return pin_path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def validate_bindings() -> tuple[bool, str]:
    check_script = (
        "from ppokemon_rl.features import check_engine; "
        "from ppokemon_rl.structured import check_structured_engine; "
        "check_engine(); check_structured_engine()"
    )
    r = subprocess.run(
        ["uv", "run", "python", "-c", check_script],
        cwd=PROJECT,
        capture_output=True,
        text=True,
        check=False,
    )
    if r.returncode != 0:
        msg = (r.stderr or r.stdout).strip()
        return False, msg
    return True, ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("commit", nargs="?", help="an engine commit (default: rl-stable)")
    ap.add_argument("--latest", action="store_true", help="the latest accepted engine instead of rl-stable")
    ap.add_argument("--status", action="store_true", help="show where things are; change nothing")
    ap.add_argument("--no-rollback", action="store_true", help="keep the new checkout even if rebuild/validation fails")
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
                behind = int(git("rev-list", "--count", f"{current}..{ref}"))
                ahead = int(git("rev-list", "--count", f"{ref}..{current}"))
                if behind == 0 and ahead == 0:
                    rel = "up to date"
                elif behind > 0 and ahead == 0:
                    rel = f"{behind} commit(s) newer than the checkout"
                elif ahead > 0 and behind == 0:
                    rel = f"checkout is {ahead} commit(s) ahead"
                else:
                    rel = f"{behind} newer, checkout {ahead} ahead (diverged)"
                print(f"{name}: {describe(ref)} ({rel})")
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
    old_pin = read_showdown_pin()
    moved = new != current
    if not moved:
        print(f"Already on {describe(new)}; rebuilding the bindings anyway.")
    else:
        git("checkout", "-q", "--detach", new)
        print(f"Engine: {describe(current)}\n     -> {describe(new)}")

    def _rollback(reason: str, *, rebuild: bool = False) -> None:
        if moved and not args.no_rollback:
            git("checkout", "-q", "--detach", current)
            if rebuild:
                restore = subprocess.run(
                    ["uv", "sync", "--inexact", "--reinstall-package", "ppk-py"],
                    cwd=PROJECT,
                    check=False,
                )
                if restore.returncode != 0:
                    sys.exit(
                        f"{reason} Rolled engine checkout back to {current[:10]}, "
                        "but restoring previous ppk-py bindings via `uv sync` failed — rerun `uv sync --inexact --reinstall-package ppk-py`."
                    )
            sys.exit(f"{reason} Rolled engine checkout back to {current[:10]} so engine_commit() stays accurate.")
        sys.exit(f"{reason} (engine checkout left at {new[:10]}; bindings may be stale).")

    # Rebuild: uv doesn't notice Rust source changes in a path dependency by itself.
    # `--inexact` preserves optional dependency groups (e.g. `--group showdown` / `poke-env`).
    r = subprocess.run(
        ["uv", "sync", "--inexact", "--reinstall-package", "ppk-py"],
        cwd=PROJECT,
        check=False,
    )
    if r.returncode != 0:
        _rollback("uv sync failed.")
    ok, err = validate_bindings()
    if not ok:
        _rollback(f"Engine compatibility check failed after rebuild:\n{err}\n", rebuild=True)
    new_pin = read_showdown_pin()
    if old_pin and new_pin and old_pin != new_pin:
        print(
            f"WARNING: SHOWDOWN_PIN changed ({old_pin[:10]} -> {new_pin[:10]}). "
            "Rebuild the local Showdown container (`server/showdown.sh rebuild`) before running ppk-showdown."
        )
    print(f"Done. Training now uses engine {new}.")


if __name__ == "__main__":
    main()
