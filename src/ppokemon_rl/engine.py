"""The engine this project trains on: the sibling `ppokemon-engine` checkout."""

import json
import os
import random
import secrets
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

import ppk_py

PROJECT_DIR = Path(__file__).resolve().parents[2]
ENGINE_DIR = Path(os.environ.get("PPK_ENGINE_DIR", PROJECT_DIR.parent / "ppokemon-engine"))

_DEFAULT_FORMAT_ID = "gen9championsvgc2026regmc"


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


def regulation_vocab(reg_dir: Path) -> dict[str, list[str]]:
    """Return 1-indexed canonical ID tables (`[""] + ids`) matching Rust `Dex::build()` for `reg_dir`.

    Index 0 is `""` (padding / unknown / none). Entries `1..N` mirror the exact order in which
    `crates/engine/src/dex.rs` interns `species`, `moves`, `abilities`, `items`, and `conditions`
    (including the `floettemega` sorted injection when omitted from `species.json`).
    """
    sp_ids = [str(x["id"]) for x in json.loads((reg_dir / "species.json").read_text(encoding="utf-8"))]
    if "floettemega" not in sp_ids:
        sp_ids.append("floettemega")
        sp_ids.sort()
    mv_ids = [str(x["id"]) for x in json.loads((reg_dir / "moves.json").read_text(encoding="utf-8"))]
    ab_ids = [str(x["id"]) for x in json.loads((reg_dir / "abilities.json").read_text(encoding="utf-8"))]
    it_ids = [str(x["id"]) for x in json.loads((reg_dir / "items.json").read_text(encoding="utf-8"))]
    cond_set = set(json.loads((reg_dir / "conditions.json").read_text(encoding="utf-8")).keys())
    handlers_path = reg_dir / "handlers.json"
    if handlers_path.is_file():
        for k in json.loads(handlers_path.read_text(encoding="utf-8")).keys():
            if k.startswith("condition:"):
                cond_set.add(k.removeprefix("condition:"))
    cond_ids = sorted(cond_set)
    return {
        "species": [""] + sp_ids,
        "moves": [""] + mv_ids,
        "abilities": [""] + ab_ids,
        "items": [""] + it_ids,
        "conditions": [""] + cond_ids,
    }


@lru_cache(maxsize=1)
def active_regulation_dir() -> Path | None:
    """Locate the `ENGINE_DIR/data/gen/<reg>/` directory that matches the compiled `ppk_py` binary.

    When multiple regulation directories coexist (e.g. `m-c/` and `m-d/`), probes `ppk_py.dex_lookup`
    and `*_VOCAB` sizes so every RL helper agrees with the actually compiled Rust engine.
    """
    gen_root = ENGINE_DIR / "data" / "gen"
    try:
        if not gen_root.is_dir():
            return None
        cands = [d for d in sorted(gen_root.iterdir()) if d.is_dir() and (d / "species.json").is_file()]
    except OSError:
        return None
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]

    sp_vocab = int(getattr(ppk_py, "SPECIES_VOCAB", 0))
    it_vocab = int(getattr(ppk_py, "ITEM_VOCAB", 0))
    best: Path | None = None
    best_score = -1
    for d in cands:
        try:
            vocab = regulation_vocab(d)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        sp_last = vocab["species"][-1]
        mv_last = vocab["moves"][-1]
        sp_n = len(vocab["species"]) - 1
        mv_n = len(vocab["moves"]) - 1
        it_n = len(vocab["items"]) - 1
        score = 0
        if ppk_py.dex_lookup("species", sp_last) == sp_n:
            score += 4
        if ppk_py.dex_lookup("move", mv_last) == mv_n:
            score += 4
        if sp_vocab > 0 and 0 <= (sp_vocab - (sp_n + 1)) <= 24:
            score += 2
        if it_vocab > 0 and 0 <= (it_vocab - (it_n + 1)) <= 24:
            score += 2
        if score >= best_score:
            best_score = score
            best = d
    return best or cands[-1]


@lru_cache(maxsize=1)
def active_format_id(default: str = _DEFAULT_FORMAT_ID) -> str:
    """Showdown format ID compiled into the active engine (e.g. `gen9championsvgc2026regmc`/`regmd`)."""
    reg_dir = active_regulation_dir()
    if reg_dir is not None:
        fmt_path = reg_dir / "format.json"
        if fmt_path.is_file():
            try:
                fid = str(json.loads(fmt_path.read_text(encoding="utf-8")).get("id") or "").strip()
                if fid:
                    return fid
            except (OSError, ValueError, AttributeError, TypeError):
                pass
    return default


@lru_cache(maxsize=1)
def active_dex_vocab() -> dict[str, list[str]]:
    """1-indexed canonical ID tables for the compiled `ppk_py` binary."""
    reg_dir = active_regulation_dir()
    if reg_dir is None:
        return {}
    return regulation_vocab(reg_dir)


def infer_checkpoint_vocab(state_dict: dict[str, Any]) -> dict[str, list[str]] | None:
    """Infer a legacy checkpoint's 1-indexed `dex_vocab` by matching its embedding row counts
    against available `ENGINE_DIR/data/gen/<reg>/` tables (for checkpoints saved without `dex_vocab`)."""
    gen_root = ENGINE_DIR / "data" / "gen"
    try:
        if not gen_root.is_dir():
            return None
        reg_dirs = sorted(gen_root.iterdir())
    except OSError:
        return None
    sp_t = state_dict.get("species_emb.weight")
    it_t = state_dict.get("item_emb.weight")
    ab_t = state_dict.get("ability_emb.weight")
    mv_t = state_dict.get("move_enc.id_emb.weight")
    if sp_t is None or it_t is None or ab_t is None or mv_t is None:
        return None
    sp_rows, it_rows, ab_rows, mv_rows = int(sp_t.shape[0]), int(it_t.shape[0]), int(ab_t.shape[0]), int(mv_t.shape[0])

    best_vocab: dict[str, list[str]] | None = None
    best_err = 10**9
    for d in reg_dirs:
        if not d.is_dir() or not (d / "species.json").is_file():
            continue
        try:
            vocab = regulation_vocab(d)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        # Rust `ppk_py` sizes `*_VOCAB` = table_len + 1 (pad) + 16 headroom (+1..2 pre-interned moves).
        d_sp = sp_rows - len(vocab["species"])
        d_it = it_rows - len(vocab["items"])
        d_ab = ab_rows - len(vocab["abilities"])
        d_mv = mv_rows - len(vocab["moves"])
        if d_sp < 0 or d_it < 0 or d_ab < 0 or d_mv < 0:
            continue
        err = abs(d_sp - 16) + abs(d_it - 16) + abs(d_ab - 16) + abs(d_mv - 17)
        if err < best_err:
            best_err = err
            best_vocab = vocab
    return best_vocab if best_err <= 8 else None


@lru_cache(maxsize=1)
def greninja_bond_legal() -> bool:
    """Whether `greninjabond` is legal in the active engine regulation (`False` in M-C, `True` in M-D)."""
    reg_dir = active_regulation_dir()
    if reg_dir is None:
        return False
    leg_path = reg_dir / "legal.json"
    if not leg_path.is_file():
        return False
    try:
        species = json.loads(leg_path.read_text(encoding="utf-8")).get("species") or ()
        return "greninjabond" in species
    except (OSError, ValueError, AttributeError, TypeError):
        return False


def random_seed(rng: random.Random | None = None) -> str:
    """A Showdown PRNG seed (`sodium,` and 32 hex digits), as `Env` and `random_team` take."""
    return "sodium," + (rng.randbytes(16).hex() if rng else secrets.token_hex(16))


def new_battle(rng: random.Random | None = None) -> ppk_py.Env:
    """A battle between two random legal teams. Same seeds, same battle."""
    return ppk_py.Env(random_seed(rng), ppk_py.random_team(random_seed(rng)), ppk_py.random_team(random_seed(rng)))
