"""Closed Team Sheet (CTS) reveal tracking, observation masking, and honest world sampling.

Under Closed Team Sheets (Showdown Bo1 / ladder / OM-style CTS):
- At Team Preview, each player sees all 6 opposing **species** (plus Pokédex types, base stats,
  level, and gender), while every opponent **item**, **ability**, and **move** is hidden (`0`).
- During battle, opponent items, abilities, and moves are revealed **strictly progressively** as
  public battle events occur (moves declared, Mega Evolution revealing Mega Stone + Mega ability,
  consumed/knocked-off items, switch-in banner abilities, announced ability swaps, and — on live
  Showdown — protocol lines such as `[from] item: Leftovers` or `|-ability|`).

`VecCTSTracker` (vectorized NumPy for `Arena`/`VecEnv`) and `SingleEnvCTSTracker` (for
`MatrixSearcher`, `evaluate.py`, and `showdown_bench.py`) enforce zero-leakage CTS masking on
R17 `StructuredObs` while returning the unmasked ground-truth `(item, ability, moves)` tensors
as free supervised training targets for the neural CTS set-inference auxiliary heads
(`foe_item`, `foe_ability`, `foe_moves`).
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import ppk_py

from .actions import REQUEST_STATE, TEAM_PREVIEW
from .engine import ENGINE_DIR, active_regulation_dir
from .features import FOE_BASE, FOE_STRIDE, R07_FOE_BASE, R07_FOE_STRIDE, TEAM_SIZE
from .structured import (
    MON_ACTIVE_A_COL,
    MON_ACTIVE_B_COL,
    MON_KNOWN_COL,
    StructuredObs,
    observe_env_structured,
)
from .teams import (
    LIMITLESS_REGMD_POOL_PATH,
    META_POOL_PATH,
    REGMD_META_POOL_PATH,
    active_meta_pool_path,
    load_teams_json,
)

# `mon_feats` column indices from Rust `structured.rs`
MON_MEGA_COL = 20
MON_ITEM_GONE_COL = 23

# Public event ring codes (`event_ring.rs`)
_EV_MOVE = 1
_EV_MEGA = 4
_EV_ITEM = 10
_EV_ABILITY = 11

# Strict upper bounds for valid +1 dex IDs (filters out flat R07 `NO_ID + 1 == 65536` sentinels!)
_MOVE_VOCAB = int(ppk_py.MOVE_VOCAB)
_ITEM_VOCAB = int(ppk_py.ITEM_VOCAB)
_ABILITY_VOCAB = int(ppk_py.ABILITY_VOCAB)

# Showdown/Champions abilities that publicly print an `|-ability|` banner upon entering the field.
SWITCH_IN_BANNER_ABILITIES: frozenset[str] = frozenset({
    "intimidate", "drought", "drizzle", "sandstream", "snowwarning",
    "electricsurge", "grassysurge", "psychicsurge", "mistysurge",
    "moldbreaker", "teravolt", "turboblaze", "unnerve", "neutralizinggas",
    "pressure", "airlock", "cloudnine", "download", "trace", "frisk",
    "anticipation", "forewarn", "protosynthesis", "quarkdrive",
    "orichalcumpulse", "hadronengine", "tabletsofruin", "swordofruin",
    "beadsofruin", "vesselofruin", "embodyaspectteal", "embodyaspecthearthflame",
    "embodyaspectwellspring", "embodyaspectcornerstone", "hospitality",
    "supersweetsyrup", "costar", "terashift", "zerotohero", "imposter",
    "curiousmedicine", "dauntlessshield", "intrepidsword", "pastelveil",
    "screencleaner", "slowstart", "teraformzero", "comatose", "asoneglastrier",
    "asonespectrier", "desolateland", "primordialsea", "deltastream",
    "aurabreak", "darkaura", "fairyaura", "supremeoverlord", "chillingneigh",
    "grimneigh", "specialorder",
})

_FALLBACK_COMPETITIVE_ITEMS = (
    "sitrusberry", "focussash", "lifeorb", "leftovers", "assaultvest",
    "choicescarf", "choiceband", "choicespecs", "covertcloak", "safetygoggles",
    "clearamulet", "rockyhelmet", "boosterenergy", "mentalherb", "lightclay",
    "weaknesspolicy", "mirrorherb", "flameorb", "toxicorb", "adrenalineorb",
)

_FOE_TEAM_IDX_COLS = np.array([FOE_BASE + FOE_STRIDE * j for j in range(TEAM_SIZE)], dtype=np.int64)
_FOE_LAST_MOVE_COLS = np.array([R07_FOE_BASE + R07_FOE_STRIDE * j + 1 for j in range(TEAM_SIZE)], dtype=np.int64)
_FOE_CURR_AB_COLS = np.array([R07_FOE_BASE + R07_FOE_STRIDE * j + 2 for j in range(TEAM_SIZE)], dtype=np.int64)


def _norm(name: Any) -> str:
    if not name:
        return ""
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


@dataclass(frozen=True)
class CTSDexMaps:
    """Bidirectional maps between Showdown canonical names and Rust R17 `mon_ids` (+1) indices."""

    item_to_id: dict[str, int]
    id_to_item: dict[int, str]
    ability_to_id: dict[str, int]
    id_to_ability: dict[int, str]
    move_to_id: dict[str, int]
    id_to_move: dict[int, str]
    species_to_id: dict[str, int]
    id_to_species: dict[int, str]
    banner_ability_ids: frozenset[int]
    mega_stone_ids: frozenset[int]
    # Competitive meta prior indexed by normalized species name
    meta_sets_by_species: dict[str, list[dict[str, Any]]]
    # Species -> observed moves & abilities & items from meta/custom prior pool
    species_moves: dict[str, list[str]]
    species_abilities: dict[str, list[str]]
    species_items: dict[str, list[str]]
    # Public Pokédex legal tables from active engine regulation (used even when prior="none"!)
    legal_abilities_by_species: dict[str, tuple[str, ...]]
    legal_moves_by_species: dict[str, frozenset[str]]
    mega_stones_by_species: dict[str, tuple[str, ...]]
    all_supported_moves: tuple[str, ...]
    all_supported_items: tuple[str, ...]
    all_supported_abilities: tuple[str, ...]


def _is_mega_stone_name(it: str) -> bool:
    n = _norm(it)
    if not n or n in ("eviolite", "lightclay", "whiteherb", "miracleseed"):
        return False
    return n.endswith(("ite", "itex", "itey", "itez"))


def _probe_item_ability_ids(
    items: list[str],
    abilities: list[str],
    item_to_id: dict[str, int],
    id_to_item: dict[int, str],
    ability_to_id: dict[str, int],
    id_to_ability: dict[int, str],
) -> None:
    """Probe exact Rust R17 `mon_ids` (+1) indices for `items` and `abilities` via dummy `ppk_py.Env`."""
    probe_items = sorted({_norm(x): x for x in items if _norm(x) and _norm(x) not in item_to_id}.values())
    probe_abilities = sorted({_norm(x): x for x in abilities if _norm(x) and _norm(x) not in ability_to_id}.values())
    n_probes = max(len(probe_items), len(probe_abilities))
    if n_probes == 0:
        return
    probe_species = "Dragonite"
    probe_move = "Protect"
    field_b = np.zeros(42, dtype=np.float32)
    ids_b = np.zeros((12, 10), dtype=np.int32)
    feats_b = np.zeros((12, 237), dtype=np.float32)
    hist_b = np.zeros((16, 5), dtype=np.int32)
    dummy_t2 = [{"species": probe_species, "level": 50, "moves": [probe_move]}] * 6

    for start in range(0, n_probes, 6):
        chunk_it = probe_items[start : start + 6]
        chunk_ab = probe_abilities[start : start + 6]
        team1 = []
        for j in range(6):
            it_str = chunk_it[j] if j < len(chunk_it) else ""
            ab_str = chunk_ab[j] if j < len(chunk_ab) else ""
            entry: dict[str, Any] = {
                "species": probe_species,
                "level": 50,
                "moves": [probe_move],
            }
            if it_str:
                entry["item"] = it_str
            if ab_str:
                entry["ability"] = ab_str
            team1.append(entry)
        try:
            env = ppk_py.Env("1,2,3,4", team1, dummy_t2)
            env.observe_structured_into(0, field_b, ids_b, feats_b, hist_b)
            for j in range(len(chunk_it)):
                iid = int(ids_b[j, 1])
                if iid > 0:
                    n = _norm(chunk_it[j])
                    item_to_id[n] = iid
                    id_to_item.setdefault(iid, n)
            for j in range(len(chunk_ab)):
                aid = int(ids_b[j, 2])
                if aid > 0:
                    n = _norm(chunk_ab[j])
                    ability_to_id[n] = aid
                    id_to_ability.setdefault(aid, n)
        except (ValueError, RuntimeError, KeyError, TypeError):
            for j in range(max(len(chunk_it), len(chunk_ab))):
                single_t1 = [team1[j]] + [{"species": probe_species, "level": 50, "moves": [probe_move]}] * 5
                try:
                    env = ppk_py.Env("1,2,3,4", single_t1, dummy_t2)
                    env.observe_structured_into(0, field_b, ids_b, feats_b, hist_b)
                except (ValueError, RuntimeError, KeyError, TypeError):
                    continue
                if j < len(chunk_it) and int(ids_b[0, 1]) > 0:
                    n = _norm(chunk_it[j])
                    item_to_id[n] = int(ids_b[0, 1])
                    id_to_item.setdefault(int(ids_b[0, 1]), n)
                if j < len(chunk_ab) and int(ids_b[0, 2]) > 0:
                    n = _norm(chunk_ab[j])
                    ability_to_id[n] = int(ids_b[0, 2])
                    id_to_ability.setdefault(int(ids_b[0, 2]), n)


@lru_cache(maxsize=1)
def _base_dex_id_maps() -> tuple[
    dict[str, int], dict[int, str],
    dict[str, int], dict[int, str],
    dict[str, int], dict[int, str],
    dict[str, int], dict[int, str],
]:
    """Build and cache canonical `name <-> mon_id (+1)` maps once from `supported.json` + `teams_meta.json`."""
    sup_path = ENGINE_DIR / "supported.json"
    sup = json.loads(sup_path.read_text(encoding="utf-8")) if sup_path.is_file() else {}
    sup_items: list[str] = list(sup.get("items") or ())
    sup_abilities: list[str] = list(sup.get("abilities") or ())
    sup_moves: list[str] = list(sup.get("moves") or ())
    sup_species: list[str] = list(sup.get("species") or ())

    extra_items: set[str] = set()
    extra_abilities: set[str] = set()
    extra_moves: set[str] = set()
    extra_species: set[str] = set()
    for mp in (META_POOL_PATH, REGMD_META_POOL_PATH, LIMITLESS_REGMD_POOL_PATH):
        if mp.is_file():
            meta_teams, _ = load_teams_json(mp)
            for team in meta_teams:
                for mon in team:
                    if mon.get("species"):
                        extra_species.add(mon["species"])
                    if mon.get("item"):
                        extra_items.add(mon["item"])
                    if mon.get("ability"):
                        extra_abilities.add(mon["ability"])
                    for mv in mon.get("moves") or ():
                        if mv:
                            extra_moves.add(mv)

    # 1. Direct dex_lookup for species (including otherFormes / Mega formes!) and moves
    species_to_id: dict[str, int] = {}
    id_to_species: dict[int, str] = {}
    all_sp_names: set[str] = set(sup_species) | extra_species
    for sp_name in list(all_sp_names):
        try:
            sd = ppk_py.species_data(sp_name)
        except (ValueError, KeyError, RuntimeError):
            continue
        all_sp_names.add(sd["name"])
        for of in sd.get("otherFormes") or ():
            all_sp_names.add(of)
    for sp_name in sorted(all_sp_names):
        idx = ppk_py.dex_lookup("species", _norm(sp_name))
        if idx is not None and idx > 0:
            n = _norm(sp_name)
            species_to_id[n] = int(idx)
            id_to_species.setdefault(int(idx), n)

    move_to_id: dict[str, int] = {}
    id_to_move: dict[int, str] = {}
    for mv_name in sorted(set(sup_moves) | extra_moves):
        n = _norm(mv_name)
        idx = ppk_py.dex_lookup("move", n)
        if idx is not None and idx > 0:
            move_to_id[n] = int(idx)
            id_to_move.setdefault(int(idx), n)

    # 2. Exact item & ability (+1) IDs probed via tiny dummy ppk_py.Env batches (~10ms once)
    item_to_id: dict[str, int] = {}
    id_to_item: dict[int, str] = {}
    ability_to_id: dict[str, int] = {}
    id_to_ability: dict[int, str] = {}
    _probe_item_ability_ids(
        list(sup_items) + list(extra_items),
        list(sup_abilities) + list(extra_abilities),
        item_to_id, id_to_item, ability_to_id, id_to_ability,
    )
    if not item_to_id or not ability_to_id:
        raise RuntimeError(
            f"cts_dex_maps() failed to probe item/ability IDs "
            f"(items={len(item_to_id)}, abilities={len(ability_to_id)})"
        )
    return (
        item_to_id, id_to_item,
        ability_to_id, id_to_ability,
        move_to_id, id_to_move,
        species_to_id, id_to_species,
    )


def _normalize_prior_key(prior: str | Path | None) -> str:
    if prior is None:
        return "meta"
    s = str(prior).strip()
    low = s.lower()
    if low in ("", "meta"):
        return "meta"
    if low in ("meta_mc", "meta_md"):
        return low
    if low in ("none", "off", "zero"):
        return "none"
    return str(Path(s).resolve())


@lru_cache(maxsize=1)
def _load_regulation_legal_dex() -> tuple[
    dict[str, tuple[str, ...]],
    dict[str, frozenset[str]],
    dict[str, tuple[str, ...]],
]:
    """Load 100% public Pokédex legal tables (species->abilities, species->movepool, species->megaStones)
    from the engine's active regulation data directory (`data/gen/<reg>/`, `data/movepools/<reg>.json`)."""
    reg_dir = active_regulation_dir()
    if reg_dir is None:
        return {}, {}, {}

    legal_abs: dict[str, tuple[str, ...]] = {}
    sp_path = reg_dir / "species.json"
    if sp_path.is_file():
        for entry in json.loads(sp_path.read_text(encoding="utf-8")):
            sp_n = _norm(entry.get("id") or entry.get("name"))
            if not sp_n:
                continue
            ab_map = entry.get("abilities") or {}
            abs_seen: list[str] = []
            for ab in ab_map.values():
                an = _norm(ab)
                if an and an not in abs_seen:
                    abs_seen.append(an)
            if abs_seen:
                legal_abs[sp_n] = tuple(abs_seen)

    mega_by_sp: dict[str, list[str]] = {}
    it_path = reg_dir / "items.json"
    if it_path.is_file():
        for entry in json.loads(it_path.read_text(encoding="utf-8")):
            ms = entry.get("megaStone")
            it_n = _norm(entry.get("id") or entry.get("name"))
            if isinstance(ms, dict) and it_n:
                for base_sp in ms.keys():
                    bn = _norm(base_sp)
                    if bn:
                        lst = mega_by_sp.setdefault(bn, [])
                        if it_n not in lst:
                            lst.append(it_n)

    legal_mvs: dict[str, frozenset[str]] = {}
    mp_path = ENGINE_DIR / "data" / "movepools" / f"{reg_dir.name}.json"
    if mp_path.is_file():
        for sp_k, mv_list in json.loads(mp_path.read_text(encoding="utf-8")).items():
            sp_n = _norm(sp_k)
            if sp_n and isinstance(mv_list, list):
                legal_mvs[sp_n] = frozenset(_norm(m) for m in mv_list if _norm(m))

    return legal_abs, legal_mvs, {k: tuple(v) for k, v in mega_by_sp.items()}


@lru_cache(maxsize=8)
def _cts_dex_maps_cached(prior_key: str) -> CTSDexMaps:
    (
        b_item_to_id, b_id_to_item,
        b_ability_to_id, b_id_to_ability,
        b_move_to_id, b_id_to_move,
        b_species_to_id, b_id_to_species,
    ) = _base_dex_id_maps()

    item_to_id = dict(b_item_to_id)
    id_to_item = dict(b_id_to_item)
    ability_to_id = dict(b_ability_to_id)
    id_to_ability = dict(b_id_to_ability)
    move_to_id = dict(b_move_to_id)
    id_to_move = dict(b_id_to_move)
    species_to_id = dict(b_species_to_id)
    id_to_species = dict(b_id_to_species)

    meta_sets_by_species: dict[str, list[dict[str, Any]]] = {}
    sp_moves: dict[str, set[str]] = {}
    sp_abilities: dict[str, set[str]] = {}
    sp_items: dict[str, set[str]] = {}

    pool_path: Path | None = None
    if prior_key == "meta":
        cand = active_meta_pool_path()
        if cand.is_file():
            pool_path = cand
    elif prior_key == "meta_mc":
        if META_POOL_PATH.is_file():
            pool_path = META_POOL_PATH
    elif prior_key == "meta_md":
        if REGMD_META_POOL_PATH.is_file():
            pool_path = REGMD_META_POOL_PATH
    elif prior_key != "none":
        pool_path = Path(prior_key)
        if not pool_path.is_file():
            raise FileNotFoundError(f"CTS prior team pool not found: {pool_path}")

    if pool_path is not None:
        pool_teams, _ = load_teams_json(pool_path)
        new_items: list[str] = []
        new_abilities: list[str] = []
        new_moves: set[str] = set()
        new_species: set[str] = set()
        for team in pool_teams:
            for mon in team:
                sp_raw = mon.get("species") or ""
                sp = _norm(sp_raw)
                if not sp:
                    continue
                if sp not in species_to_id:
                    new_species.add(sp_raw)
                meta_sets_by_species.setdefault(sp, []).append(mon)
                it = mon.get("item") or ""
                ab = mon.get("ability") or ""
                if it:
                    sp_items.setdefault(sp, set()).add(_norm(it))
                    if _norm(it) not in item_to_id:
                        new_items.append(it)
                if ab:
                    sp_abilities.setdefault(sp, set()).add(_norm(ab))
                    if _norm(ab) not in ability_to_id:
                        new_abilities.append(ab)
                for mv in mon.get("moves") or ():
                    if mv:
                        sp_moves.setdefault(sp, set()).add(_norm(mv))
                        if _norm(mv) not in move_to_id:
                            new_moves.add(mv)
        # Register any brand-new Reg M-D species/moves/items/abilities not yet in supported.json
        for sp_name in sorted(new_species):
            cands = [sp_name]
            try:
                sd = ppk_py.species_data(sp_name)
                cands.extend(sd.get("otherFormes") or ())
            except (ValueError, KeyError, RuntimeError):
                pass
            for cand in cands:
                idx = ppk_py.dex_lookup("species", _norm(cand))
                if idx is not None and idx > 0:
                    n = _norm(cand)
                    species_to_id[n] = int(idx)
                    id_to_species.setdefault(int(idx), n)
        for mv_name in sorted(new_moves):
            n = _norm(mv_name)
            idx = ppk_py.dex_lookup("move", n)
            if idx is not None and idx > 0:
                move_to_id[n] = int(idx)
                id_to_move.setdefault(int(idx), n)
        if new_items or new_abilities:
            _probe_item_ability_ids(new_items, new_abilities, item_to_id, id_to_item, ability_to_id, id_to_ability)

    banner_ids = frozenset(
        ability_to_id[n] for n in SWITCH_IN_BANNER_ABILITIES if n in ability_to_id
    )
    raw_legal_abs, raw_legal_mvs, raw_mega_sp = _load_regulation_legal_dex()
    legal_abilities_by_species = {
        sp: tuple(a for a in abs_t if a in ability_to_id)
        for sp, abs_t in raw_legal_abs.items()
    }
    legal_abilities_by_species = {sp: v for sp, v in legal_abilities_by_species.items() if v}
    legal_moves_by_species = {
        sp: frozenset(m for m in mvs if m in move_to_id)
        for sp, mvs in raw_legal_mvs.items()
    }
    legal_moves_by_species = {sp: v for sp, v in legal_moves_by_species.items() if v}
    mega_stones_by_species = {
        sp: tuple(it for it in its if it in item_to_id)
        for sp, its in raw_mega_sp.items()
    }
    mega_stones_by_species = {sp: v for sp, v in mega_stones_by_species.items() if v}
    all_reg_mega_names = {it for its in mega_stones_by_species.values() for it in its}
    mega_stone_ids = frozenset(
        iid for name, iid in item_to_id.items()
        if (name in all_reg_mega_names) or _is_mega_stone_name(name)
    )

    return CTSDexMaps(
        item_to_id=item_to_id,
        id_to_item=id_to_item,
        ability_to_id=ability_to_id,
        id_to_ability=id_to_ability,
        move_to_id=move_to_id,
        id_to_move=id_to_move,
        species_to_id=species_to_id,
        id_to_species=id_to_species,
        banner_ability_ids=banner_ids,
        mega_stone_ids=mega_stone_ids,
        meta_sets_by_species=meta_sets_by_species,
        species_moves={k: sorted(v) for k, v in sp_moves.items()},
        species_abilities={k: sorted(v) for k, v in sp_abilities.items()},
        species_items={k: sorted(v) for k, v in sp_items.items()},
        legal_abilities_by_species=legal_abilities_by_species,
        legal_moves_by_species=legal_moves_by_species,
        mega_stones_by_species=mega_stones_by_species,
        all_supported_moves=tuple(sorted(move_to_id)),
        all_supported_items=tuple(sorted(item_to_id)),
        all_supported_abilities=tuple(sorted(ability_to_id)),
    )


def cts_dex_maps(prior: str | Path | None = "meta") -> CTSDexMaps:
    """Build and cache exact `name <-> mon_id (+1)` maps and pluggable set priors.

    Args:
        prior: `"meta"` (Reg M-C pool, default), `"none"` (zero team-sheet prior — pure neural
            CTS heads + Pokédex/supported fallback for Day-1 unseen formats like Reg M-D), or a
            path to a JSON team pool file (e.g. a Reg M-D tournament pool).
    """
    return _cts_dex_maps_cached(_normalize_prior_key(prior))


@dataclass
class CTSTargets:
    """Unmasked ground-truth opponent sheet IDs (in `foe_entries` row order 0..5) for CTS aux training."""

    foe_item: np.ndarray       # [B, 6] int16 (+1, 0=none)
    foe_ability: np.ndarray    # [B, 6] int16 (+1, 0=none)
    foe_moves: np.ndarray      # [B, 6, 4] int16 (+1, 0=none)
    foe_known: np.ndarray      # [B, 6] bool (known foe rows)
    unrev_item: np.ndarray     # [B, 6] bool (known & item not yet revealed)
    unrev_ability: np.ndarray  # [B, 6] bool (known & ability not yet revealed)

    def __len__(self) -> int:
        return int(self.foe_item.shape[0])

    @staticmethod
    def concat(items: list[CTSTargets]) -> CTSTargets:
        if len(items) == 1:
            return items[0]
        return CTSTargets(
            foe_item=np.concatenate([x.foe_item for x in items], axis=0),
            foe_ability=np.concatenate([x.foe_ability for x in items], axis=0),
            foe_moves=np.concatenate([x.foe_moves for x in items], axis=0),
            foe_known=np.concatenate([x.foe_known for x in items], axis=0),
            unrev_item=np.concatenate([x.unrev_item for x in items], axis=0),
            unrev_ability=np.concatenate([x.unrev_ability for x in items], axis=0),
        )

    def slice_rows(self, idx: np.ndarray) -> CTSTargets:
        return CTSTargets(
            foe_item=self.foe_item[idx].copy(),
            foe_ability=self.foe_ability[idx].copy(),
            foe_moves=self.foe_moves[idx].copy(),
            foe_known=self.foe_known[idx].copy(),
            unrev_item=self.unrev_item[idx].copy(),
            unrev_ability=self.unrev_ability[idx].copy(),
        )

    def row(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            self.foe_item[i],
            self.foe_ability[i],
            self.foe_moves[i],
            self.foe_known[i],
            self.unrev_item[i],
            self.unrev_ability[i],
        )


class VecCTSTracker:
    """Vectorized, zero-leakage Closed Team Sheet reveal tracker across `n_envs` concurrent battles.

    Tracks revealed opponent `(item, ability, moves[4])` keyed by `(slot, foe_team_idx)` across the
    full lifetime of each battle (never losing reveals when the 16-event `history` ring wraps),
    and masks `StructuredObs.mon_ids[:, 6:12, 1:7]` strictly to publicly revealed fields.
    """

    def __init__(self, n_envs: int, *, side_mask: np.ndarray | None = None):
        self.n_envs = int(n_envs)
        self.n_slots = 2 * self.n_envs
        # Optional per-slot bool mask allowing mixed CTS-vs-OTS evaluation inside one Arena
        self.side_mask = (
            np.ones(self.n_slots, dtype=bool)
            if side_mask is None
            else np.asarray(side_mask, dtype=bool).reshape(self.n_slots).copy()
        )
        self.rev_item = np.zeros((self.n_slots, TEAM_SIZE), dtype=np.int16)
        self.rev_ability = np.zeros((self.n_slots, TEAM_SIZE), dtype=np.int16)
        self.rev_moves = np.zeros((self.n_slots, TEAM_SIZE, 4), dtype=np.int16)
        self.rev_move_cnt = np.zeros((self.n_slots, TEAM_SIZE), dtype=np.int8)
        self.last_turn = np.full(self.n_slots, -1, dtype=np.int32)
        self._banner_ab = cts_dex_maps().banner_ability_ids
        self._banner_ab_lut = np.zeros(_ABILITY_VOCAB, dtype=bool)
        for _ab in self._banner_ab:
            if 0 < int(_ab) < _ABILITY_VOCAB:
                self._banner_ab_lut[int(_ab)] = True

    def reset_envs(self, env_indices: np.ndarray | list[int]) -> None:
        """Reset CTS reveal state for both sides of each finished/reset battle index."""
        idx = np.asarray(env_indices, dtype=np.int64)
        if idx.size == 0:
            return
        slots = np.empty(2 * idx.size, dtype=np.int64)
        slots[0::2] = 2 * idx
        slots[1::2] = 2 * idx + 1
        self.rev_item[slots] = 0
        self.rev_ability[slots] = 0
        self.rev_moves[slots] = 0
        self.rev_move_cnt[slots] = 0
        self.last_turn[slots] = -1

    def reset_slot(self, slot: int) -> None:
        self.rev_item[slot] = 0
        self.rev_ability[slot] = 0
        self.rev_moves[slot] = 0
        self.rev_move_cnt[slot] = 0
        self.last_turn[slot] = -1

    def seed_from_single(
        self,
        me_tracker: SingleEnvCTSTracker,
        opp_tracker: SingleEnvCTSTracker | None,
        side: int,
        slot_indices: np.ndarray | None = None,
    ) -> None:
        """Broadcast root single-battle CTS reveal state across search leaf slots (`0..n_envs-1`)
        so 1-ply lookahead leaf evaluations stay strictly CTS-masked and in-distribution."""
        opp_side = 1 - int(side)
        envs = np.arange(self.n_envs, dtype=np.int64) if slot_indices is None else np.asarray(slot_indices, dtype=np.int64)
        me_slots = 2 * envs + int(side)
        self.rev_item[me_slots] = me_tracker._vec.rev_item[0]
        self.rev_ability[me_slots] = me_tracker._vec.rev_ability[0]
        self.rev_moves[me_slots] = me_tracker._vec.rev_moves[0]
        self.rev_move_cnt[me_slots] = me_tracker._vec.rev_move_cnt[0]
        self.last_turn[me_slots] = me_tracker._vec.last_turn[0]
        self.side_mask[me_slots] = True

        opp_slots = 2 * envs + opp_side
        if opp_tracker is not None:
            self.rev_item[opp_slots] = opp_tracker._vec.rev_item[0]
            self.rev_ability[opp_slots] = opp_tracker._vec.rev_ability[0]
            self.rev_moves[opp_slots] = opp_tracker._vec.rev_moves[0]
            self.rev_move_cnt[opp_slots] = opp_tracker._vec.rev_move_cnt[0]
            self.last_turn[opp_slots] = opp_tracker._vec.last_turn[0]
            self.side_mask[opp_slots] = True
        else:
            self.side_mask[opp_slots] = False

    def _add_revealed_move(self, slot: int, ti: int, mid: int) -> None:
        if mid <= 0 or mid >= _MOVE_VOCAB:
            return
        cnt = int(self.rev_move_cnt[slot, ti])
        row = self.rev_moves[slot, ti]
        for k in range(cnt):
            if int(row[k]) == mid:
                return
        if cnt < 4:
            row[cnt] = mid
            self.rev_move_cnt[slot, ti] = cnt + 1

    def update_and_mask(
        self,
        struct: StructuredObs,
        flat_obs: np.ndarray,
        slots: np.ndarray | None = None,
        *,
        pre_sliced: bool = False,
    ) -> tuple[StructuredObs, CTSTargets]:
        """Update reveal state for `slots` (default all `0..2n-1`) and return `(masked_struct, gt_targets)`.

        When `slots` is provided and `pre_sliced=False` (default), `struct` and `flat_obs` are
        indexed by `slots` even if `len(slots) == len(struct)` (e.g. permuted `(ours, theirs)`
        search batches). Pass `pre_sliced=True` only when `struct` / `flat_obs` are already
        sliced in `slots` order.

        Never mutates `struct` in place; `gt_targets` preserves unmasked ground-truth IDs aligned
        1-to-1 with `struct.mon_ids[slots, 6:12]` for CTS set-inference auxiliary training.
        """
        if slots is None:
            slots_arr = np.arange(self.n_slots, dtype=np.int64)
            mon_ids = struct.mon_ids
            mon_feats = struct.mon_feats
            history = struct.history
            f_obs = flat_obs
        else:
            slots_arr = np.asarray(slots, dtype=np.int64)
            if pre_sliced:
                if len(slots_arr) != len(struct) or len(slots_arr) != len(flat_obs):
                    raise ValueError(
                        f"pre_sliced=True requires len(slots)==len(struct)==len(flat_obs), "
                        f"got {len(slots_arr)}, {len(struct)}, {len(flat_obs)}"
                    )
                mon_ids = struct.mon_ids
                mon_feats = struct.mon_feats
                history = struct.history
                f_obs = flat_obs
            else:
                mon_ids = struct.mon_ids[slots_arr]
                mon_feats = struct.mon_feats[slots_arr]
                history = struct.history[slots_arr]
                f_obs = flat_obs[slots_arr]

        b = len(slots_arr)
        gt_item = mon_ids[:, 6:12, 1].astype(np.int16, copy=True)
        gt_ability = mon_ids[:, 6:12, 2].astype(np.int16, copy=True)
        gt_moves = mon_ids[:, 6:12, 3:7].astype(np.int16, copy=True)
        gt_known = mon_feats[:, 6:12, MON_KNOWN_COL] > 0.5

        masked_ids = mon_ids.copy()
        unrev_item = np.zeros((b, TEAM_SIZE), dtype=bool)
        unrev_ability = np.zeros((b, TEAM_SIZE), dtype=bool)

        turns = f_obs[:, 0].astype(np.int32)
        reqs = f_obs[:, REQUEST_STATE].astype(np.int32)
        foe_tis = np.clip(f_obs[:, _FOE_TEAM_IDX_COLS].astype(np.int32), 0, TEAM_SIZE - 1)
        last_mvs = f_obs[:, _FOE_LAST_MOVE_COLS].astype(np.int32)
        curr_abs = f_obs[:, _FOE_CURR_AB_COLS].astype(np.int32)
        is_mega = mon_feats[:, 6:12, MON_MEGA_COL] > 0.5
        is_active = (mon_feats[:, 6:12, MON_ACTIVE_A_COL] > 0.5) | (mon_feats[:, 6:12, MON_ACTIVE_B_COL] > 0.5)

        active_rows = self.side_mask[slots_arr]
        if active_rows.any():
            prev_turns = self.last_turn[slots_arr]
            reset_mask = active_rows & (
                (reqs == TEAM_PREVIEW)
                | ((turns == 0) & (prev_turns > 0))
                | (turns < prev_turns)
            )
            if reset_mask.any():
                rs = slots_arr[reset_mask]
                self.rev_item[rs] = 0
                self.rev_ability[rs] = 0
                self.rev_moves[rs] = 0
                self.rev_move_cnt[rs] = 0
            self.last_turn[slots_arr[active_rows]] = turns[active_rows]

            non_tp = active_rows & (reqs != TEAM_PREVIEW)

            # 1. Scan R17 public event ring for foe moves, items, abilities, and Mega Evolution
            #    Vectorized across batch rows B while preserving exact chronological event order h_i.
            if non_tp.any():
                h_kind = history[:, :, 0]
                h_valid = (
                    non_tp[:, None]
                    & (h_kind != 0)
                    & (history[:, :, 1] == 1)
                    & (history[:, :, 2] >= 6)
                    & (history[:, :, 2] < 12)
                )
                if h_valid.any():
                    for h_i in np.flatnonzero(h_valid.any(axis=0)):
                        r_ev = np.flatnonzero(h_valid[:, h_i])
                        j_ev = history[r_ev, h_i, 2].astype(np.int64) - 6
                        kn_ev = gt_known[r_ev, j_ev]
                        if not kn_ev.any():
                            continue
                        r_ev = r_ev[kn_ev]
                        j_ev = j_ev[kn_ev]
                        s_ev = slots_arr[r_ev]
                        ti_ev = foe_tis[r_ev, j_ev]
                        k_ev = h_kind[r_ev, h_i]
                        arg_ev = history[r_ev, h_i, 4]

                        m_mv = (k_ev == _EV_MOVE) & (arg_ev > 0) & (arg_ev < _MOVE_VOCAB)
                        if m_mv.any():
                            s_m, ti_m, mv_m = s_ev[m_mv], ti_ev[m_mv], arg_ev[m_mv]
                            cur_m = self.rev_moves[s_m, ti_m]
                            cnt_m = self.rev_move_cnt[s_m, ti_m]
                            add_m = (~(cur_m == mv_m[:, None]).any(axis=1)) & (cnt_m < 4)
                            if add_m.any():
                                sa, tia, ca, mva = s_m[add_m], ti_m[add_m], cnt_m[add_m], mv_m[add_m]
                                self.rev_moves[sa, tia, ca] = mva
                                self.rev_move_cnt[sa, tia] = ca + 1

                        m_it = (k_ev == _EV_ITEM) & (arg_ev > 0) & (arg_ev < _ITEM_VOCAB)
                        if m_it.any():
                            self.rev_item[s_ev[m_it], ti_ev[m_it]] = arg_ev[m_it]

                        m_ab = (k_ev == _EV_ABILITY) & (arg_ev > 0) & (arg_ev < _ABILITY_VOCAB)
                        if m_ab.any():
                            self.rev_ability[s_ev[m_ab], ti_ev[m_ab]] = arg_ev[m_ab]

                        m_mg = k_ev == _EV_MEGA
                        if m_mg.any():
                            rm, jm, sm, tim = r_ev[m_mg], j_ev[m_mg], s_ev[m_mg], ti_ev[m_mg]
                            gi = gt_item[rm, jm]
                            ga = gt_ability[rm, jm]
                            gi_ok = (gi > 0) & (gi < _ITEM_VOCAB)
                            if gi_ok.any():
                                self.rev_item[sm[gi_ok], tim[gi_ok]] = gi[gi_ok]
                            ga_ok = (ga > 0) & (ga < _ABILITY_VOCAB)
                            if ga_ok.any():
                                self.rev_ability[sm[ga_ok], tim[ga_ok]] = ga[ga_ok]

                # 2. Vectorized per-row public R07 / active / Mega / banner reveals
                act_known = non_tp[:, None] & gt_known
                for j in range(TEAM_SIZE):
                    lm_mask = act_known[:, j] & (last_mvs[:, j] > 0) & (last_mvs[:, j] < _MOVE_VOCAB)
                    if lm_mask.any():
                        r_m = np.flatnonzero(lm_mask)
                        s_m = slots_arr[r_m]
                        ti_m = foe_tis[r_m, j]
                        mv_m = last_mvs[r_m, j]
                        cur_m = self.rev_moves[s_m, ti_m]
                        cnt_m = self.rev_move_cnt[s_m, ti_m]
                        add_m = (~(cur_m == mv_m[:, None]).any(axis=1)) & (cnt_m < 4)
                        if add_m.any():
                            sa, tia, ca, mva = s_m[add_m], ti_m[add_m], cnt_m[add_m], mv_m[add_m]
                            self.rev_moves[sa, tia, ca] = mva
                            self.rev_move_cnt[sa, tia] = ca + 1

                ca_mask = act_known & (curr_abs > 0) & (curr_abs < _ABILITY_VOCAB)
                if ca_mask.any():
                    rc, jc = np.nonzero(ca_mask)
                    self.rev_ability[slots_arr[rc], foe_tis[rc, jc]] = curr_abs[rc, jc]

                mg_mask = act_known & is_mega
                if mg_mask.any():
                    rm, jm = np.nonzero(mg_mask)
                    sm, tim = slots_arr[rm], foe_tis[rm, jm]
                    gi = gt_item[rm, jm]
                    ga = gt_ability[rm, jm]
                    gi_ok = (gi > 0) & (gi < _ITEM_VOCAB)
                    if gi_ok.any():
                        self.rev_item[sm[gi_ok], tim[gi_ok]] = gi[gi_ok]
                    ga_ok = (ga > 0) & (ga < _ABILITY_VOCAB)
                    if ga_ok.any():
                        self.rev_ability[sm[ga_ok], tim[ga_ok]] = ga[ga_ok]

                ia_mask = act_known & is_active
                if ia_mask.any():
                    ra, ja = np.nonzero(ia_mask)
                    ga = gt_ability[ra, ja]
                    ok_b = (ga > 0) & (ga < _ABILITY_VOCAB)
                    if ok_b.any():
                        ra, ja, ga = ra[ok_b], ja[ok_b], ga[ok_b]
                        is_b = self._banner_ab_lut[ga]
                        if is_b.any():
                            self.rev_ability[slots_arr[ra[is_b]], foe_tis[ra[is_b], ja[is_b]]] = ga[is_b]

            # 3. Apply strict CTS mask across all active rows in one vectorized pass
            r_act = np.flatnonzero(active_rows)
            s_col = slots_arr[r_act][:, None]
            ti_act = foe_tis[r_act]
            kn_act = gt_known[r_act]
            ri = np.where(kn_act, self.rev_item[s_col, ti_act], 0)
            ra = np.where(kn_act, self.rev_ability[s_col, ti_act], 0)
            rm = np.where(kn_act[:, :, None], self.rev_moves[s_col, ti_act], 0)
            masked_ids[r_act, 6:12, 1] = ri
            masked_ids[r_act, 6:12, 2] = ra
            masked_ids[r_act, 6:12, 3:7] = rm
            unrev_item[r_act] = kn_act & (ri == 0)
            unrev_ability[r_act] = kn_act & (ra == 0)

        if slots is None or pre_sliced:
            masked_struct = StructuredObs(
                struct.field, masked_ids, struct.mon_feats, struct.history, struct.extra
            )
        else:
            masked_struct = StructuredObs(
                struct.field[slots_arr],
                masked_ids,
                struct.mon_feats[slots_arr],
                struct.history[slots_arr],
                struct.extra[slots_arr],
            )
        targets = CTSTargets(
            foe_item=gt_item,
            foe_ability=gt_ability,
            foe_moves=gt_moves,
            foe_known=gt_known,
            unrev_item=unrev_item,
            unrev_ability=unrev_ability,
        )
        return masked_struct, targets


class SingleEnvCTSTracker:
    """Single-battle CTS tracker for `MatrixSearcher`, `evaluate.py`, and live `showdown_bench.py`."""

    def __init__(self) -> None:
        self._vec = VecCTSTracker(1)
        # Species-name -> foe teamIndex map populated at Team Preview for live Showdown log parsing
        self._species_to_ti: dict[str, int] = {}
        self._nick_to_ti: dict[str, int] = {}
        self._active_slot_to_ti: dict[str, int] = {}

    def snapshot(self) -> SingleEnvCTSTracker:
        """Cheap independent copy (for 1-ply lookahead leaves so hypothetical reveals don't leak to root)."""
        dup = SingleEnvCTSTracker()
        dup._vec.rev_item = self._vec.rev_item.copy()
        dup._vec.rev_ability = self._vec.rev_ability.copy()
        dup._vec.rev_moves = self._vec.rev_moves.copy()
        dup._vec.rev_move_cnt = self._vec.rev_move_cnt.copy()
        dup._vec.last_turn = self._vec.last_turn.copy()
        dup._species_to_ti = dict(self._species_to_ti)
        dup._nick_to_ti = dict(self._nick_to_ti)
        dup._active_slot_to_ti = dict(self._active_slot_to_ti)
        return dup

    def observe(
        self,
        env: ppk_py.Env,
        side: int,
        flat_obs: np.ndarray | None = None,
    ) -> StructuredObs:
        """Observe `(env, side)` under strict CTS masking, updating reveal state permanently."""
        f_obs = (
            np.frombuffer(env.observation_array(side), dtype=np.float32).copy()
            if flat_obs is None
            else flat_obs
        )
        s_raw = observe_env_structured(env, side, f_obs)
        batched = StructuredObs(
            s_raw.field[None],
            s_raw.mon_ids[None],
            s_raw.mon_feats[None],
            s_raw.history[None],
            s_raw.extra[None],
        )
        masked_b, _ = self._vec.update_and_mask(
            batched, f_obs[None], np.array([0], dtype=np.int64), pre_sliced=True,
        )
        # Record species -> teamIndex mapping from public species IDs for Showdown log correlation
        dex = cts_dex_maps()
        for j in range(TEAM_SIZE):
            if s_raw.mon_feats[6 + j, MON_KNOWN_COL] > 0.5:
                ti = int(np.clip(f_obs[_FOE_TEAM_IDX_COLS[j]], 0, TEAM_SIZE - 1))
                sp_id = int(s_raw.mon_ids[6 + j, 0])
                sp_name = dex.id_to_species.get(sp_id)
                if sp_name:
                    self._species_to_ti.setdefault(sp_name, ti)
                if s_raw.mon_feats[6 + j, MON_ACTIVE_A_COL] > 0.5:
                    self._active_slot_to_ti["a"] = ti
                if s_raw.mon_feats[6 + j, MON_ACTIVE_B_COL] > 0.5:
                    self._active_slot_to_ti["b"] = ti
        return masked_b.row(0)

    def ingest_showdown_line(self, line: str, foe_prefix: str) -> None:
        """Ingest one public Showdown protocol line (e.g. `|-heal|p2a: ...|[from] item: Leftovers`)
        so live Showdown CTS battles also capture passive item/ability triggers."""
        parts = line.split("|")
        if len(parts) < 3:
            return
        dex = cts_dex_maps()
        tag = parts[1]

        def _resolve_ti(ident: str, details: str = "", *, prefer_details: bool = False) -> int | None:
            ident_s = ident.strip()
            if not ident_s.startswith(foe_prefix):
                return None
            if prefer_details and details:
                sp = _norm(details.split(",", 1)[0])
                if sp in self._species_to_ti:
                    return self._species_to_ti[sp]
            if not prefer_details and len(ident_s) >= len(foe_prefix) + 1:
                slot_ch = ident_s[len(foe_prefix)].lower()
                if slot_ch in ("a", "b") and slot_ch in self._active_slot_to_ti:
                    return self._active_slot_to_ti[slot_ch]
            if ":" in ident_s:
                nick = _norm(ident_s.split(":", 1)[1])
                if nick in self._nick_to_ti:
                    return self._nick_to_ti[nick]
                if nick in self._species_to_ti:
                    return self._species_to_ti[nick]
            if details:
                sp = _norm(details.split(",", 1)[0])
                if sp in self._species_to_ti:
                    return self._species_to_ti[sp]
            return None

        if tag in ("switch", "drag") and len(parts) >= 4:
            ti = _resolve_ti(parts[2], parts[3], prefer_details=True)
            if ti is not None:
                ident_s = parts[2].strip()
                if len(ident_s) >= len(foe_prefix) + 1:
                    slot_ch = ident_s[len(foe_prefix)].lower()
                    if slot_ch in ("a", "b"):
                        self._active_slot_to_ti[slot_ch] = ti
                if ":" in ident_s:
                    self._nick_to_ti[_norm(ident_s.split(":", 1)[1])] = ti
        elif tag == "move" and len(parts) >= 4:
            ti = _resolve_ti(parts[2])
            if ti is not None:
                mid = dex.move_to_id.get(_norm(parts[3]))
                if mid:
                    self._vec._add_revealed_move(0, ti, mid)
        elif tag in ("-item", "-enditem") and len(parts) >= 4:
            ti = _resolve_ti(parts[2])
            if ti is not None:
                iid = dex.item_to_id.get(_norm(parts[3]))
                if iid:
                    self._vec.rev_item[0, ti] = iid
        elif tag == "-ability" and len(parts) >= 4:
            ti = _resolve_ti(parts[2])
            if ti is not None:
                aid = dex.ability_to_id.get(_norm(parts[3]))
                if aid:
                    self._vec.rev_ability[0, ti] = aid

        # Also check trailing `[from] item: X` / `[from] ability: Y` tags on any battle event
        for tok in parts[3:]:
            tok_s = tok.strip()
            if tok_s.startswith("[from] item:"):
                iname = _norm(tok_s.split(":", 1)[1])
                iid = dex.item_to_id.get(iname)
                # Attribute to `[of] p2a: ...` if present, else `parts[2]`
                of_tok = next((x.strip()[5:] for x in parts[3:] if x.strip().startswith("[of] ")), parts[2])
                ti = _resolve_ti(of_tok)
                if ti is not None and iid:
                    self._vec.rev_item[0, ti] = iid
            elif tok_s.startswith("[from] ability:"):
                aname = _norm(tok_s.split(":", 1)[1])
                aid = dex.ability_to_id.get(aname)
                of_tok = next((x.strip()[5:] for x in parts[3:] if x.strip().startswith("[of] ")), parts[2])
                ti = _resolve_ti(of_tok)
                if ti is not None and aid:
                    self._vec.rev_ability[0, ti] = aid

    def revealed_for_team_index(self, ti: int) -> tuple[int, int, list[int]]:
        """Return `(rev_item_id, rev_ability_id, rev_move_ids)` for foe `teamIndex` `0..5`."""
        ti = max(0, min(TEAM_SIZE - 1, int(ti)))
        ri = int(self._vec.rev_item[0, ti])
        ra = int(self._vec.rev_ability[0, ti])
        cnt = int(self._vec.rev_move_cnt[0, ti])
        rm = [int(self._vec.rev_moves[0, ti, k]) for k in range(cnt) if int(self._vec.rev_moves[0, ti, k]) > 0]
        return ri, ra, rm


def _softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64) / max(float(temp), 1e-4)
    x = x - np.max(x)
    e = np.exp(np.clip(x, -40.0, 0.0))
    s = float(e.sum())
    return e / s if s > 1e-12 else np.full_like(e, 1.0 / max(len(e), 1))


def _sigmoid_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    x = np.clip(np.asarray(logits, dtype=np.float64) / max(float(temp), 1e-4), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def sample_cts_world_sets(
    public_mons: list[dict[str, Any]],
    tracker: SingleEnvCTSTracker,
    rng: random.Random,
    *,
    item_logits: np.ndarray | None = None,
    ability_logits: np.ndarray | None = None,
    move_logits: np.ndarray | None = None,
    row_by_ti: dict[int, int] | None = None,
    temp: float = 1.0,
    cts_prior: str | Path | None = "meta",
) -> list[dict[str, Any]]:
    """Sample a 100% honest hypothetical opponent team consistent with all public CTS reveals.

    Args:
        public_mons: list of dicts (length 4..6) containing ONLY public CTS fields per mon:
            `species`, `level`, `gender`, `teamIndex`, `itemGone`. Never reads hidden items/abilities/moves.
        tracker: `SingleEnvCTSTracker` holding permanently revealed `(item, ability, moves)`.
        item_logits / ability_logits / move_logits: optional neural CTS aux head outputs
            `[6, VOCAB]` aligned with `foe_entries` rows `0..5`.
        row_by_ti: mapping `foe_team_index -> foe_row (0..5)` in the current observation.
        cts_prior: `"meta"`, `"none"`, or a JSON team pool path for format-specific priors.

    Returns:
        List of complete set dicts `(species, item, ability, moves, level, gender)` ready to
        inject into a determinized search world (before `SpreadBeliefTracker` fills EV spreads).
    """
    dex = cts_dex_maps(cts_prior)
    out: list[dict[str, Any]] = []
    used_items: set[str] = set()  # respect VGC Item Clause across sampled world!
    used_mega: bool = False  # respect at most 1 Mega Stone per team!

    # Pre-register ALL already-revealed items (including consumed/knocked-off items!) so Item Clause
    # and the 1-Mega-per-team limit never duplicate them on unrevealed mons.
    for pm in public_mons:
        ti = int(pm.get("teamIndex", 0))
        ri, _, _ = tracker.revealed_for_team_index(ti)
        if ri > 0:
            iname = dex.id_to_item.get(ri, "")
            if iname:
                used_items.add(iname)
            if ri in dex.mega_stone_ids:
                used_mega = True

    for pm in public_mons:
        sp_raw = str(pm["species"])
        sp_norm = _norm(sp_raw)
        ti = int(pm.get("teamIndex", 0))
        row = row_by_ti.get(ti) if row_by_ti is not None else None
        ri, ra, rm_ids = tracker.revealed_for_team_index(ti)
        meta_cands = dex.meta_sets_by_species.get(sp_norm, [])

        # Exact Pokédex legal Mega Stones, abilities, and movepool for this species
        sp_mega_stones = set(dex.mega_stones_by_species.get(sp_norm, ()))
        sp_legal_abs = set(dex.legal_abilities_by_species.get(sp_norm, ()))
        sp_legal_mvs = dex.legal_moves_by_species.get(sp_norm, frozenset())
        has_mega_forme = bool(sp_mega_stones)
        if not has_mega_forme and not dex.mega_stones_by_species:
            try:
                sd = ppk_py.species_data(sp_raw)
                has_mega_forme = any("mega" in _norm(of) for of in (sd.get("otherFormes") or ()))
            except (ValueError, KeyError, RuntimeError):
                pass

        # 1. Sample or fix item (honoring itemGone, revealed item, species Mega Stone, and Item Clause)
        if pm.get("itemGone"):
            item_name = ""
        elif ri > 0:
            item_name = dex.id_to_item.get(ri, "")
        else:
            item_name = ""
            if item_logits is not None and row is not None and 0 <= row < item_logits.shape[0]:
                probs = _softmax_np(item_logits[row], temp=temp)
                # Filter top neural item candidates to valid IDs respecting Item Clause & exact Mega Stone match
                cand_ids: list[int] = []
                cand_w: list[float] = []
                for iid in np.argsort(-probs)[:24]:
                    iid_i = int(iid)
                    if iid_i == 0:
                        continue
                    iname = dex.id_to_item.get(iid_i)
                    if not iname or iname in used_items:
                        continue
                    if iid_i in dex.mega_stone_ids:
                        if used_mega:
                            continue
                        if dex.mega_stones_by_species:
                            if iname not in sp_mega_stones:
                                continue
                        elif not has_mega_forme:
                            continue
                    cand_ids.append(iid_i)
                    cand_w.append(float(probs[iid_i]))
                if cand_ids and sum(cand_w) > 1e-9:
                    pick = rng.choices(cand_ids, weights=cand_w, k=1)[0]
                    item_name = dex.id_to_item[pick]
            if not item_name:
                # Fallback to meta pool sets for this species, else species Mega Stones + competitive items
                pool_it = [
                    it for it in dex.species_items.get(sp_norm, ())
                    if it not in used_items and not (used_mega and dex.item_to_id.get(it, 0) in dex.mega_stone_ids)
                ]
                if not pool_it:
                    pool_it = [] if used_mega else [it for it in sp_mega_stones if it not in used_items]
                    pool_it.extend(
                        it for it in _FALLBACK_COMPETITIVE_ITEMS
                        if it in dex.item_to_id and it not in used_items and it not in pool_it
                    )
                if pool_it:
                    item_name = rng.choice(pool_it)
            if item_name:
                used_items.add(item_name)
                if dex.item_to_id.get(item_name, 0) in dex.mega_stone_ids:
                    used_mega = True

        # 2. Sample or fix ability (enforcing species legal abilities + honest non-banner deduction!)
        seen_on_field = bool(pm.get("seenOnField", False))
        if ra > 0:
            ab_name = dex.id_to_ability.get(ra, "")
        else:
            ab_name = ""
            if ability_logits is not None and row is not None and 0 <= row < ability_logits.shape[0]:
                probs = _softmax_np(ability_logits[row], temp=temp)
                meta_abs = set(dex.species_abilities.get(sp_norm, ()))
                cand_ids = []
                cand_w = []
                # Score exact legal abilities first when Pokédex legal table is available
                if sp_legal_abs:
                    for aname in sp_legal_abs:
                        aid_i = dex.ability_to_id.get(aname)
                        if not aid_i or aid_i >= len(probs):
                            continue
                        if seen_on_field and aid_i in dex.banner_ability_ids:
                            continue
                        w = float(probs[aid_i]) * (2.5 if (meta_abs and aname in meta_abs) else 1.0)
                        cand_ids.append(aid_i)
                        cand_w.append(max(w, 1e-6))
                else:
                    for aid in np.argsort(-probs)[:12]:
                        aid_i = int(aid)
                        if aid_i == 0:
                            continue
                        if seen_on_field and aid_i in dex.banner_ability_ids:
                            continue
                        aname = dex.id_to_ability.get(aid_i)
                        if not aname:
                            continue
                        w = float(probs[aid_i]) * (2.5 if (meta_abs and aname in meta_abs) else 1.0)
                        cand_ids.append(aid_i)
                        cand_w.append(w)
                if cand_ids and sum(cand_w) > 1e-9:
                    pick = rng.choices(cand_ids, weights=cand_w, k=1)[0]
                    ab_name = dex.id_to_ability[pick]
            if not ab_name:
                pool_ab = [
                    a for a in (dex.species_abilities.get(sp_norm, ()) or dex.legal_abilities_by_species.get(sp_norm, ()))
                    if not (seen_on_field and a in SWITCH_IN_BANNER_ABILITIES)
                ]
                if not pool_ab and sp_legal_abs:
                    pool_ab = sorted(sp_legal_abs)
                if pool_ab:
                    ab_name = rng.choice(pool_ab)
                elif dex.all_supported_abilities:
                    non_banner = [
                        a for a in dex.all_supported_abilities
                        if not (seen_on_field and a in SWITCH_IN_BANNER_ABILITIES)
                    ]
                    ab_name = rng.choice(non_banner or dex.all_supported_abilities)

        # 3. Sample or fix 4 distinct moves (always keeping every revealed move & respecting legal movepool!)
        moves: list[str] = []
        seen_mv: set[str] = set()
        for mid in rm_ids:
            mname = dex.id_to_move.get(mid)
            if mname and mname not in seen_mv:
                moves.append(mname)
                seen_mv.add(mname)

        need = max(0, 4 - len(moves))
        if need > 0:
            if move_logits is not None and row is not None and 0 <= row < move_logits.shape[0]:
                mprobs = _sigmoid_np(move_logits[row], temp=temp)
                meta_mvs = set(dex.species_moves.get(sp_norm, ()))
                c_names: list[str] = []
                c_weights: list[float] = []
                for mid in np.argsort(-mprobs)[:48]:
                    mid_i = int(mid)
                    if mid_i == 0:
                        continue
                    mname = dex.id_to_move.get(mid_i)
                    if not mname or mname in seen_mv:
                        continue
                    if sp_legal_mvs and mname not in sp_legal_mvs:
                        continue
                    w = float(mprobs[mid_i]) * (2.0 if (meta_mvs and mname in meta_mvs) else 1.0)
                    if w > 1e-6:
                        c_names.append(mname)
                        c_weights.append(w)
                    if len(c_names) >= 20:
                        break
                while need > 0 and c_names:
                    idx_pick = rng.choices(range(len(c_names)), weights=c_weights, k=1)[0]
                    m_pick = c_names.pop(idx_pick)
                    c_weights.pop(idx_pick)
                    if m_pick not in seen_mv:
                        moves.append(m_pick)
                        seen_mv.add(m_pick)
                        need -= 1
            if need > 0 and meta_cands:
                # Pull remaining slots from a coherent meta set for this species
                src = rng.choice(meta_cands)
                for m in src.get("moves") or ():
                    mn = _norm(m)
                    if mn in dex.move_to_id and mn not in seen_mv and need > 0:
                        moves.append(mn)
                        seen_mv.add(mn)
                        need -= 1
            if need > 0:
                pool_mv = [m for m in dex.species_moves.get(sp_norm, ()) if m not in seen_mv]
                if len(pool_mv) < need and sp_legal_mvs:
                    pool_mv = [m for m in sorted(sp_legal_mvs) if m not in seen_mv]
                if len(pool_mv) < need:
                    pool_mv = [m for m in dex.all_supported_moves if m not in seen_mv]
                if pool_mv:
                    for m in rng.sample(pool_mv, min(need, len(pool_mv))):
                        moves.append(m)
                        seen_mv.add(m)

        set_dict: dict[str, Any] = {
            "species": sp_raw,
            "item": item_name,
            "ability": ab_name,
            "moves": moves[:4],
            "level": int(pm.get("level") or 50),
        }
        gender = pm.get("gender")
        if gender in ("M", "F"):
            set_dict["gender"] = gender
        out.append(set_dict)

    return out
