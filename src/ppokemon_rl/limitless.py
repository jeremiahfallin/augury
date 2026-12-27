"""Scrape Pokémon Champions VGC Regulation M-D tournament teams from Limitless.

Uses the public Limitless Tournament Platform REST API (`https://play.limitlesstcg.com/api`,
no API key required for tournament listings and standings):
- `GET /tournaments?game=VGC&limit=50&page=N`
- `GET /tournaments/{id}/standings`

Limitless VGC standings contain **Open Team Sheets** (species/forme, held item, ability,
4 moves, and usually nature), without Champions Stat Points (EVs). This module:
1. Discovers Regulation M-D tournaments (both official `format="M-D"` events and
   `format="CUSTOM"` Reg M-D / Champions events, excluding gimmick cups).
2. Normalizes species, items, abilities, moves, and natures against the active regulation
   Pokédex (`active_regulation_dir()` + `supported.json` + `movepools/<reg>.json`, falling
   back to `ppk_py` dex validation when engine data files are unavailable).
3. Enforces full Champions VGC legality (6 Pokémon, Species Clause, Item Clause, 4 distinct
   legal moves per Pokémon, legal ability, supported items/species/moves/abilities).
4. Fills in plausible nature-aware Champions 66-SP spreads (0..32 per stat, total 66,
   all 31 IVs, Level 50) and tags the output JSON with `"ots_only": true` so training
   (`teams.py`) automatically resamples spreads on every pool refresh.
5. Deduplicates identical OTS teams across tournaments while accumulating tournament-weighted
   meta share.

Usage:
    uv run ppk-limitless --out pools/teams_limitless_regmd.json
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import ppk_py

from .engine import ENGINE_DIR, PROJECT_DIR, active_regulation_dir, greninja_bond_legal
from .teams import (
    MAX_STAT_POINTS,
    MAX_TOTAL_POINTS,
    REGMD_META_POOL_PATH,
    STATS,
    is_mega_stone_name,
    load_teams_json,
    resample_ots_spreads,
)

LIMITLESS_API_BASE = "https://play.limitlesstcg.com/api"
DEFAULT_OUT_PATH = PROJECT_DIR / "pools" / "teams_limitless_regmd.json"
DEFAULT_SINCE = "2026-12-01"
USER_AGENT = "ppokemon-rl-limitless-scraper/1.0 (+https://play.limitlesstcg.com/api)"

VALID_NATURES = frozenset({
    "Hardy", "Lonely", "Brave", "Adamant", "Naughty",
    "Bold", "Docile", "Relaxed", "Impish", "Lax",
    "Timid", "Hasty", "Serious", "Jolly", "Naive",
    "Modest", "Mild", "Quiet", "Bashful", "Rash",
    "Calm", "Gentle", "Sassy", "Careful", "Quirky",
})
_NATURE_BY_LOWER = {n.lower(): n for n in VALID_NATURES}

# Patterns for identifying Regulation M-D events tagged with format="CUSTOM"
_CUSTOM_MD_INCLUDE_RE = re.compile(
    r"(?i)(?:\breg(?:ulation)?\s*m[- ]?d\b|\bm[- ]?d\b|\bchampions\b)"
)
# Obvious non-standard / gimmick cups (excluded even under format="M-D")
_GIMMICK_CUP_PATTERN = (
    r"\bmono\s*(?:cup|type)\b|\blittle\s*cup\b|\bdraft\b|\boff[\s-]*meta\b|"
    r"\bnfe\b|\bmetronome\b|\brandbats?\b|\brandom\b|\b1v1\b|\bsingles\b|"
    r"\bmultibattle\b|\bmulti[\s-]*battle\b|\binverse\b|\bcamomons\b|"
    r"\bstabmons\b|\bhackmons\b|\bbaby\s*cup\b|\bnu\b|\bru\b|\bpu\b|\buu\b"
)
# Wrong-regulation / wrong-game markers (excluded for format="CUSTOM")
_OTHER_REG_PATTERN = (
    r"\breg(?:ulation)?\s*(?:m[- ]?[abc]|[a-i])\b|\bm[- ]?[abc]\b|"
    r"\bscarlet\b|\bviolet\b|\bsv\s*vgc\b|\bvgc\s*202[2345]\b"
)
_GIMMICK_CUP_RE = re.compile(rf"(?i)(?:{_GIMMICK_CUP_PATTERN})")
_OTHER_REG_EXCLUDE_RE = re.compile(rf"(?i)(?:{_OTHER_REG_PATTERN})")
_GIMMICK_EXCLUDE_RE = re.compile(rf"(?i)(?:{_GIMMICK_CUP_PATTERN}|{_OTHER_REG_PATTERN})")

# Limitless species ID/name aliases -> canonical normalized engine species ID
_SPECIES_ALIASES: dict[str, str] = {
    "eternalflowerfloette": "floetteeternal",
    "floetteeternalflower": "floetteeternal",
    "indeedeef": "indeedeef",
    "indeedeefemale": "indeedeef",
    "indeedeem": "indeedee",
    "indeedeemale": "indeedee",
    "meowsticf": "meowsticf",
    "meowsticfemale": "meowsticf",
    "meowsticm": "meowstic",
    "meowsticmale": "meowstic",
    "basculegionf": "basculegionf",
    "basculegionfemale": "basculegionf",
    "basculegionm": "basculegion",
    "basculegionmale": "basculegion",
    "oinkolognef": "oinkolognef",
    "oinkolognefemale": "oinkolognef",
    "oinkolognem": "oinkologne",
    "oinkolognemale": "oinkologne",
    "tatsugiricurly": "tatsugiri",
    "mausholdfamilyoffour": "mausholdfour",
    "mausholdfamilyofthree": "maushold",
    "dudunsparcetwosegment": "dudunsparce",
    "squawkabillygreenplumage": "squawkabilly",
    "squawkabillyblueplumage": "squawkabillyblue",
    "squawkabillyyellowplumage": "squawkabillyyellow",
    "squawkabillywhiteplumage": "squawkabillywhite",
    "palafinzero": "palafin",
    "mimikyudisguised": "mimikyu",
    "aegislashshield": "aegislash",
    "eiscueice": "eiscue",
    "morpekofullbelly": "morpeko",
    "toxtricityamped": "toxtricity",
    "lycanrocmidday": "lycanroc",
    "gourgeistaverage": "gourgeist",
    "pumpkabooaverage": "pumpkaboo",
    "oricoriobaile": "oricorio",
    "wishiwashisolo": "wishiwashi",
    "miniorred": "minior",
    "zygarde50": "zygarde",
    "urshifusinglestrike": "urshifu",
    "ursalunabloodmoon": "ursalunabloodmoon",
    "taurospaldeacombat": "taurospaldeacombat",
    "taurospaldeablaze": "taurospaldeablaze",
    "taurospaldeaaqua": "taurospaldeaaqua",
    "tauroscombat": "taurospaldeacombat",
    "taurosblaze": "taurospaldeablaze",
    "taurosaqua": "taurospaldeaaqua",
    "rotomnormal": "rotom",
    "shayminland": "shaymin",
    "giratinaaltered": "giratina",
    "landorusincarnate": "landorus",
    "thundurusincarnate": "thundurus",
    "tornadusincarnate": "tornadus",
    "enamorusincarnate": "enamorus",
    "keldeoordinary": "keldeo",
    "meloettaaria": "meloetta",
    "hoopaconfined": "hoopa",
    "darmanitanstandard": "darmanitan",
    "darmanitangalarstandard": "darmanitangalar",
    "sinistchaunremarkable": "sinistcha",
    "sinistchamasterpiece": "sinistcha",
    "polteageistphony": "polteageist",
    "polteageistantique": "polteageist",
    "alcremievanillacream": "alcremie",
    "florgesred": "florges",
    "vivillonmeadow": "vivillon",
    "gastrodonwest": "gastrodon",
    "gastrodoneast": "gastrodon",
    "sawsbuckspring": "sawsbuck",
    "sawsbucksummer": "sawsbuck",
    "sawsbuckautumn": "sawsbuck",
    "sawsbuckwinter": "sawsbuck",
    "flabebe": "flabebe",
    "flabébé": "flabebe",
}

_ITEM_ALIASES: dict[str, str] = {
    "heavydutyboots": "heavydutyboots",
    "kingrock": "kingsrock",
    "kingsrock": "kingsrock",
    "nevermeltice": "nevermeltice",
    "blackglasses": "blackglasses",
    "brightpowder": "brightpowder",
    "silverpowder": "silverpowder",
    "twistedspoon": "twistedspoon",
    "charcoal": "charcoal",
}


def _norm_id(s: Any) -> str:
    text = str(s or "")
    text = text.replace("♀", "f").replace("♂", "m").replace("é", "e").replace("É", "e")
    return re.sub(r"[^a-z0-9]+", "", text.lower())


@dataclass(frozen=True)
class RegulationValidator:
    """Strict Pokédex & Champions Reg M-D legality table."""

    species_by_id: dict[str, dict[str, Any]]
    base_species_by_id: dict[str, str]
    species_abilities_by_id: dict[str, set[str]]
    items_by_id: dict[str, str]
    abilities_by_id: dict[str, str]
    moves_by_id: dict[str, str]
    movepools: dict[str, set[str]] | None
    strict_dex: bool

    @classmethod
    def load(cls) -> RegulationValidator:
        """Load active regulation files (`legal.json`, `supported.json`, `movepools/`),
        falling back to `ppk_py` + `teams_regmd.json` vocab if engine files aren't readable."""
        reg_dir = active_regulation_dir()
        sup_path = ENGINE_DIR / "supported.json"
        if reg_dir is not None and sup_path.is_file():
            try:
                return cls._load_from_engine_files(reg_dir, sup_path)
            except OSError:
                pass
        return cls._load_fallback()

    @classmethod
    def _load_from_engine_files(cls, reg_dir: Path, sup_path: Path) -> RegulationValidator:
        sup = json.loads(sup_path.read_text(encoding="utf-8"))
        sup_sp = {_norm_id(x) for x in sup.get("species") or ()}
        sup_ab = {_norm_id(x) for x in sup.get("abilities") or ()}
        sup_mv = {_norm_id(x) for x in sup.get("moves") or ()}
        sup_it = {_norm_id(x) for x in sup.get("items") or ()}

        leg_path = reg_dir / "legal.json"
        if leg_path.is_file():
            leg = json.loads(leg_path.read_text(encoding="utf-8"))
            leg_sp = {_norm_id(x) for x in leg.get("species") or ()} & sup_sp
            leg_ab = {_norm_id(x) for x in leg.get("abilities") or ()} & sup_ab
            leg_mv = {_norm_id(x) for x in leg.get("moves") or ()} & sup_mv
            leg_it = {_norm_id(x) for x in leg.get("items") or ()} & sup_it
        else:
            leg_sp, leg_ab, leg_mv, leg_it = sup_sp, sup_ab, sup_mv, sup_it

        allow_greninja_bond = greninja_bond_legal()

        sp_rows = json.loads((reg_dir / "species.json").read_text(encoding="utf-8"))
        species_by_id: dict[str, dict[str, Any]] = {}
        base_species_by_id: dict[str, str] = {}
        species_abilities_by_id: dict[str, set[str]] = {}
        for r in sp_rows:
            sid = _norm_id(r.get("id") or r.get("name"))
            if sid not in leg_sp:
                continue
            abs_set = set()
            for ab_name in (r.get("abilities") or {}).values():
                aid = _norm_id(ab_name)
                if sid == "greninja" and aid == "battlebond" and not allow_greninja_bond:
                    continue
                if aid in leg_ab:
                    abs_set.add(aid)
            if not abs_set:
                continue
            species_by_id[sid] = r
            base_species_by_id[sid] = _norm_id(r.get("baseSpecies") or r["name"])
            species_abilities_by_id[sid] = abs_set

        items_by_id: dict[str, str] = {}
        for r in json.loads((reg_dir / "items.json").read_text(encoding="utf-8")):
            iid = _norm_id(r.get("id") or r.get("name"))
            if iid in leg_it:
                items_by_id[iid] = r["name"]

        abilities_by_id: dict[str, str] = {}
        for r in json.loads((reg_dir / "abilities.json").read_text(encoding="utf-8")):
            aid = _norm_id(r.get("id") or r.get("name"))
            if aid in leg_ab:
                abilities_by_id[aid] = r["name"]

        moves_by_id: dict[str, str] = {}
        for r in json.loads((reg_dir / "moves.json").read_text(encoding="utf-8")):
            mid = _norm_id(r.get("id") or r.get("name"))
            if mid in leg_mv:
                moves_by_id[mid] = r["name"]

        movepools: dict[str, set[str]] | None = None
        mp_path = ENGINE_DIR / "data" / "movepools" / f"{reg_dir.name}.json"
        if mp_path.is_file():
            raw_mp = json.loads(mp_path.read_text(encoding="utf-8"))
            movepools = {_norm_id(k): {_norm_id(m) for m in v} for k, v in raw_mp.items()}

        return cls(
            species_by_id=species_by_id,
            base_species_by_id=base_species_by_id,
            species_abilities_by_id=species_abilities_by_id,
            items_by_id=items_by_id,
            abilities_by_id=abilities_by_id,
            moves_by_id=moves_by_id,
            movepools=movepools,
            strict_dex=True,
        )

    @classmethod
    def _load_fallback(cls) -> RegulationValidator:
        """Fallback validator built from `pools/teams_regmd.json` + `ppk_py`."""
        items_by_id: dict[str, str] = {}
        abilities_by_id: dict[str, str] = {}
        moves_by_id: dict[str, str] = {}
        species_by_id: dict[str, dict[str, Any]] = {}
        base_species_by_id: dict[str, str] = {}
        species_abilities_by_id: dict[str, set[str]] = {}
        if REGMD_META_POOL_PATH.is_file():
            teams, _ = load_teams_json(REGMD_META_POOL_PATH)
            for t in teams:
                for m in t:
                    if m.get("item"):
                        items_by_id.setdefault(_norm_id(m["item"]), m["item"])
                    if m.get("ability"):
                        abilities_by_id.setdefault(_norm_id(m["ability"]), m["ability"])
                    for mv in m.get("moves") or ():
                        if mv:
                            moves_by_id.setdefault(_norm_id(mv), mv)
                    sp_name = m.get("species") or ""
                    if sp_name:
                        sid = _norm_id(sp_name)
                        if sid not in species_by_id:
                            try:
                                sd = ppk_py.species_data(sp_name)
                                species_by_id[sid] = sd
                                base_species_by_id[sid] = _norm_id(sd["name"].split("-")[0])
                            except ValueError:
                                pass
                        if m.get("ability"):
                            species_abilities_by_id.setdefault(sid, set()).add(_norm_id(m["ability"]))
        return cls(
            species_by_id=species_by_id,
            base_species_by_id=base_species_by_id,
            species_abilities_by_id=species_abilities_by_id,
            items_by_id=items_by_id,
            abilities_by_id=abilities_by_id,
            moves_by_id=moves_by_id,
            movepools=None,
            strict_dex=False,
        )

    def resolve_species(self, raw_id: str | None, raw_name: str | None) -> tuple[str, str, str] | None:
        """Return `(species_id, canonical_name, base_species_id)` or `None` if illegal."""
        candidates: list[str] = []
        for raw in (raw_id, raw_name):
            if not raw:
                continue
            nid = _norm_id(raw)
            if nid:
                candidates.append(nid)
                if nid in _SPECIES_ALIASES:
                    candidates.append(_SPECIES_ALIASES[nid])

        for cid in candidates:
            if cid in self.species_by_id:
                row = self.species_by_id[cid]
                return cid, str(row["name"]), self.base_species_by_id[cid]

        if not self.strict_dex:
            for raw in (raw_id, raw_name):
                if not raw:
                    continue
                for probe in (str(raw), _SPECIES_ALIASES.get(_norm_id(raw), "")):
                    if not probe:
                        continue
                    try:
                        sd = ppk_py.species_data(probe)
                        sid = _norm_id(sd["id"])
                        return sid, str(sd["name"]), _norm_id(sd["name"].split("-")[0])
                    except ValueError:
                        continue
        return None

    def resolve_item(self, raw_item: str | None) -> tuple[str, str] | None:
        if not raw_item:
            return None
        iid = _norm_id(raw_item)
        iid = _ITEM_ALIASES.get(iid, iid)
        if iid in self.items_by_id:
            return iid, self.items_by_id[iid]
        if not self.strict_dex and iid:
            return iid, str(raw_item).strip()
        return None

    def resolve_ability(self, species_id: str, raw_ability: str | None) -> tuple[str, str] | None:
        if not raw_ability:
            return None
        aid = _norm_id(raw_ability)
        if self.strict_dex:
            if aid not in self.abilities_by_id:
                return None
            allowed = self.species_abilities_by_id.get(species_id)
            if allowed is not None and aid not in allowed:
                return None
            return aid, self.abilities_by_id[aid]
        if aid in self.abilities_by_id:
            return aid, self.abilities_by_id[aid]
        return (aid, str(raw_ability).strip()) if aid else None

    def resolve_move(self, species_id: str, raw_move: str | None) -> tuple[str, str] | None:
        if not raw_move:
            return None
        mid = _norm_id(raw_move)
        if mid in self.moves_by_id:
            if self.movepools is not None:
                mp = self.movepools.get(species_id)
                if mp is None:
                    base_id = self.base_species_by_id.get(species_id)
                    if base_id:
                        mp = self.movepools.get(base_id)
                if mp is not None and mid not in mp:
                    return None
            return mid, self.moves_by_id[mid]
        if not self.strict_dex and mid and ppk_py.dex_lookup("move", mid):
            return mid, str(raw_move).strip()
        return None


def is_reg_md_tournament(
    tourn: dict[str, Any],
    *,
    min_players: int = 16,
    since: str | None = DEFAULT_SINCE,
    include_custom: bool = True,
) -> tuple[bool, str]:
    """Return `(accepted, reason)` for a Limitless tournament summary dict."""
    players = int(tourn.get("players") or 0)
    if players < min_players:
        return False, "too_few_players"

    date_str = str(tourn.get("date") or "")
    if since and date_str and date_str[:10] < since[:10]:
        return False, "before_since"

    fmt = str(tourn.get("format") or "").upper()
    name = str(tourn.get("name") or "")

    if _GIMMICK_CUP_RE.search(name):
        return False, "gimmick_cup" if fmt == "M-D" else "gimmick_or_other_reg"
    if fmt != "M-D" and _OTHER_REG_EXCLUDE_RE.search(name):
        return False, "gimmick_or_other_reg"

    if fmt == "M-D":
        return True, "format_md"
    if include_custom and fmt == "CUSTOM" and _CUSTOM_MD_INCLUDE_RE.search(name):
        return True, "custom_md"
    return False, f"format_{fmt.lower() or 'unknown'}"


def _build_reference_spread_index(path: Path = REGMD_META_POOL_PATH) -> dict[tuple[str, str], list[dict[str, int]]]:
    """Index real Champions spreads from `pools/teams_regmd.json` by `(species_id, nature)`
    and `(species_id, "")` for realistic default spreads on static snapshots."""
    idx: dict[tuple[str, str], list[dict[str, int]]] = {}
    if not path.is_file():
        return idx
    try:
        teams, _ = load_teams_json(path)
    except (OSError, ValueError, KeyError, TypeError):
        return idx
    for team in teams:
        for mon in team:
            sid = _norm_id(mon.get("species"))
            nat = str(mon.get("nature") or "")
            evs = mon.get("evs")
            if not sid or not isinstance(evs, dict):
                continue
            vals = {s: int(evs.get(s, 0)) for s in STATS}
            if all(0 <= v <= MAX_STAT_POINTS for v in vals.values()) and sum(vals.values()) <= MAX_TOTAL_POINTS:
                idx.setdefault((sid, nat), []).append(vals)
                idx.setdefault((sid, ""), []).append(vals)
    return idx


def convert_limitless_decklist(
    decklist: Any,
    validator: RegulationValidator,
    rng: random.Random,
    *,
    ref_spreads: dict[tuple[str, str], list[dict[str, int]]] | None = None,
) -> tuple[list[dict[str, Any]] | None, str]:
    """Convert one Limitless standings `decklist` into a Champions-legal 6-Pokémon team.

    Returns `(team, reason)` where `reason == "ok"` on success.
    """
    if not isinstance(decklist, list) or len(decklist) != 6:
        return None, "not_6_mons"

    used_base_species: set[str] = set()
    used_items: set[str] = set()
    team: list[dict[str, Any]] = []
    has_missing_nature = False

    for raw_mon in decklist:
        if not isinstance(raw_mon, dict):
            return None, "bad_mon_entry"

        sp_res = validator.resolve_species(raw_mon.get("id"), raw_mon.get("name"))
        if sp_res is None:
            return None, f"illegal_species:{raw_mon.get('id') or raw_mon.get('name')}"
        sp_id, sp_name, base_sp = sp_res
        if base_sp in used_base_species:
            return None, "species_clause"
        used_base_species.add(base_sp)

        it_res = validator.resolve_item(raw_mon.get("item"))
        if it_res is None:
            return None, f"illegal_item:{raw_mon.get('item')}"
        item_id, item_name = it_res
        if item_id in used_items:
            return None, "item_clause"
        used_items.add(item_id)

        ab_res = validator.resolve_ability(sp_id, raw_mon.get("ability"))
        if ab_res is None:
            return None, f"illegal_ability:{sp_id}:{raw_mon.get('ability')}"
        _, ab_name = ab_res

        raw_attacks = raw_mon.get("attacks") or raw_mon.get("moves") or []
        if not isinstance(raw_attacks, list) or len(raw_attacks) != 4:
            return None, "not_4_moves"
        moves: list[str] = []
        move_ids: set[str] = set()
        for raw_mv in raw_attacks:
            mv_res = validator.resolve_move(sp_id, raw_mv)
            if mv_res is None:
                return None, f"illegal_move:{sp_id}:{raw_mv}"
            mid, mv_name = mv_res
            if mid in move_ids:
                return None, "duplicate_move"
            move_ids.add(mid)
            moves.append(mv_name)

        raw_nat = str(raw_mon.get("nature") or "").strip().lower()
        nature = _NATURE_BY_LOWER.get(raw_nat, "")
        if not nature:
            has_missing_nature = True

        team.append({
            "name": sp_name,
            "species": sp_name,
            "item": item_name,
            "ability": ab_name,
            "moves": moves,
            "nature": nature,
            "evs": dict.fromkeys(STATS, 0),
            "ivs": dict.fromkeys(STATS, 31),
            "gender": "",
            "level": 50,
        })

    # Fill plausible Champions 66-SP spreads (and any missing natures) using our OTS spread sampler
    team = resample_ots_spreads(team, rng, preserve_nature=True)

    # Optionally substitute a real matching `(species, nature)` spread from `teams_regmd.json`
    # for the static file snapshot so even unmutated evals get tournament-realistic spreads
    if ref_spreads and not has_missing_nature:
        for mon in team:
            sid = _norm_id(mon["species"])
            cands = ref_spreads.get((sid, mon["nature"]))
            if cands:
                mon["evs"] = dict(rng.choice(cands))

    return team, "ok"


def team_ots_signature(team: list[dict[str, Any]]) -> tuple[tuple[str, str, str, tuple[str, ...]], ...]:
    """Canonical order-independent Open Team Sheet signature for deduplication."""
    entries = []
    for mon in team:
        entries.append((
            _norm_id(mon.get("species")),
            _norm_id(mon.get("item")),
            _norm_id(mon.get("ability")),
            tuple(sorted(_norm_id(m) for m in (mon.get("moves") or ()))),
        ))
    return tuple(sorted(entries))


def standing_weight(entry: dict[str, Any], players: int) -> float:
    """Compute a smooth tournament-performance weight for a single player's team entry."""
    rec = entry.get("record") or {}
    wins = int(rec.get("wins") or 0)
    losses = int(rec.get("losses") or 0)
    ties = int(rec.get("ties") or 0)
    games = wins + losses + ties
    win_rate = (wins + 0.5 * ties) / games if games > 0 else 0.5
    size_scale = math.log2(max(players, 4)) / math.log2(32)
    placing = entry.get("placing")
    place_mult = 1.0
    if isinstance(placing, int) and placing > 0:
        if placing == 1:
            place_mult = 1.8
        elif placing <= 4:
            place_mult = 1.5
        elif placing <= 8:
            place_mult = 1.25
        elif placing <= max(8, players // 4):
            place_mult = 1.1
    return round(max(0.15, (0.4 + win_rate) * size_scale * place_mult), 4)


def _archetype_label(team: list[dict[str, Any]], tourn_name: str, placing: Any, count: int) -> str:
    megas = [m["species"] for m in team if is_mega_stone_name(m.get("item"))]
    if megas:
        head = " / ".join(f"Mega {s}" for s in megas[:2])
        if len(megas) == 1:
            partner = next((m["species"] for m in team if m["species"] != megas[0]), "")
            if partner:
                head = f"Mega {megas[0]} + {partner}"
    else:
        head = " + ".join(m["species"] for m in team[:2])
    mvs = {_norm_id(mv) for m in team for mv in (m.get("moves") or ())}
    tags = []
    if "tailwind" in mvs and "trickroom" in mvs:
        tags.append("Tailroom")
    elif "tailwind" in mvs:
        tags.append("Tailwind")
    elif "trickroom" in mvs:
        tags.append("Trick Room")
    if "perishsong" in mvs:
        tags.append("Perish")
    suffix = f" - {' '.join(tags)}" if tags else ""
    extra = f" (x{count})" if count > 1 else ""
    place_str = f"#{placing} " if isinstance(placing, int) and placing > 0 else ""
    clean_tourn = re.sub(r"\s+", " ", tourn_name).strip()[:48]
    return f"Limitless {place_str}{head}{suffix} [{clean_tourn}]{extra}"


class LimitlessClient:
    """Thin stdlib HTTP client for `https://play.limitlesstcg.com/api`."""

    def __init__(
        self,
        *,
        base_url: str = LIMITLESS_API_BASE,
        api_key: str | None = None,
        delay: float = 0.25,
        timeout: float = 20.0,
        max_retries: int = 3,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("LIMITLESS_API_KEY") or None
        self.delay = max(0.0, float(delay))
        self.timeout = float(timeout)
        self.max_retries = max(1, int(max_retries))
        self._last_req = 0.0

    def get_json(self, path: str, params: dict[str, Any] | None = None) -> Any:
        url = f"{self.base_url}/{path.lstrip('/')}"
        if params:
            qs = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
            if qs:
                url = f"{url}?{qs}"
        headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
        if self.api_key:
            headers["X-Access-Key"] = self.api_key

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            if self.delay > 0:
                wait = self.delay - (time.monotonic() - self._last_req)
                if wait > 0:
                    time.sleep(wait)
            req = urllib.request.Request(url, headers=headers)
            try:
                self._last_req = time.monotonic()
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                last_err = e
                if e.code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                    retry_after = e.headers.get("Retry-After") if e.headers else None
                    sleep_s = float(retry_after) if (retry_after and retry_after.isdigit()) else (1.5 * (2 ** attempt))
                    time.sleep(min(sleep_s, 30.0))
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, http.client.HTTPException, ConnectionResetError) as e:
                last_err = e
                if attempt + 1 < self.max_retries:
                    time.sleep(1.5 * (2 ** attempt))
                    continue
                raise
        assert last_err is not None
        raise last_err

    def list_vgc_tournaments(
        self,
        *,
        since: str = DEFAULT_SINCE,
        max_pages: int = 20,
        page_size: int = 50,
        only_format_md: bool = False,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for page in range(1, max_pages + 1):
            params: dict[str, Any] = {"game": "VGC", "limit": page_size, "page": page}
            if only_format_md:
                params["format"] = "M-D"
            batch = self.get_json("/tournaments", params=params)
            if not isinstance(batch, list) or not batch:
                break
            oldest_date = ""
            for t in batch:
                tid = str(t.get("id") or "")
                if tid and tid not in seen_ids:
                    seen_ids.add(tid)
                    out.append(t)
                d = str(t.get("date") or "")
                if d and (not oldest_date or d < oldest_date):
                    oldest_date = d
            if len(batch) < page_size:
                break
            if since and oldest_date and oldest_date[:10] < since[:10]:
                break
        return out

    def get_standings(self, tournament_id: str) -> list[dict[str, Any]]:
        data = self.get_json(f"/tournaments/{tournament_id}/standings")
        return data if isinstance(data, list) else []


def scrape_limitless_regmd(
    *,
    since: str = DEFAULT_SINCE,
    min_players: int = 16,
    min_wins: int = 1,
    max_pages: int = 20,
    only_format_md: bool = False,
    include_custom: bool = True,
    delay: float = 0.25,
    seed: int = 42,
    client: LimitlessClient | None = None,
    validator: RegulationValidator | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Scrape Limitless VGC Reg M-D tournaments and return a team-pool JSON payload."""
    client = client or LimitlessClient(delay=delay)
    validator = validator or RegulationValidator.load()
    rng = random.Random(seed)
    ref_spreads = _build_reference_spread_index()

    raw_tourns = client.list_vgc_tournaments(
        since=since, max_pages=max_pages, only_format_md=only_format_md,
    )
    selected: list[dict[str, Any]] = []
    tourn_skip_reasons: Counter[str] = Counter()
    for t in raw_tourns:
        ok, reason = is_reg_md_tournament(
            t, min_players=min_players, since=since, include_custom=include_custom,
        )
        if ok:
            selected.append(t)
        else:
            tourn_skip_reasons[reason] += 1

    if verbose:
        print(
            f"[limitless] scanned {len(raw_tourns)} VGC tournaments since {since} -> "
            f"{len(selected)} Reg M-D candidates (skipped: {dict(tourn_skip_reasons)})",
            flush=True,
        )

    # Deduplicated teams keyed by canonical OTS signature
    dedup: dict[tuple, dict[str, Any]] = {}
    reject_reasons: Counter[str] = Counter()
    tournaments_used: list[dict[str, Any]] = []
    total_standings = 0
    total_valid_entries = 0

    for t in selected:
        tid = str(t["id"])
        tname = str(t.get("name") or tid)
        players = int(t.get("players") or 0)
        fmt = str(t.get("format") or "")
        try:
            standings = client.get_standings(tid)
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError, ValueError, KeyError, TypeError) as e:
            if verbose:
                print(f"[limitless] WARN {tid} ({tname}): {e}", flush=True)
            continue

        t_total = len(standings)
        t_with_list = 0
        t_valid = 0
        t_entries: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []
        t_rejects: Counter[str] = Counter()

        for entry in standings:
            total_standings += 1
            dl = entry.get("decklist")
            if not dl:
                continue
            t_with_list += 1
            rec = entry.get("record") or {}
            wins = int(rec.get("wins") or 0)
            if wins < min_wins:
                t_rejects["below_min_wins"] += 1
                continue
            team, reason = convert_limitless_decklist(dl, validator, rng, ref_spreads=ref_spreads)
            if team is None:
                t_rejects[reason.split(":")[0]] += 1
                continue
            t_valid += 1
            t_entries.append((team, entry))

        # Safety guard for CUSTOM tournaments: if <40% of public lists are Reg M-D legal,
        # the event was almost certainly a different regulation or custom ruleset.
        if fmt != "M-D" and t_with_list >= 4 and (t_valid / max(1, t_with_list - t_rejects["below_min_wins"])) < 0.40:
            if verbose:
                print(
                    f"[limitless] SKIP custom non-M-D {tname} ({players}p): "
                    f"{t_valid}/{t_with_list} valid ({dict(t_rejects)})",
                    flush=True,
                )
            reject_reasons["custom_non_md_tournament"] += t_with_list
            continue

        reject_reasons.update(t_rejects)
        if t_valid == 0:
            continue

        tournaments_used.append({
            "id": tid,
            "name": tname,
            "date": t.get("date"),
            "format": fmt,
            "players": players,
            "standings": t_total,
            "public_lists": t_with_list,
            "valid_teams": t_valid,
        })
        total_valid_entries += t_valid

        for team, entry in t_entries:
            sig = team_ots_signature(team)
            w = standing_weight(entry, players)
            placing = entry.get("placing")
            rec = entry.get("record") or {}
            if sig not in dedup:
                dedup[sig] = {
                    "team": team,
                    "weight": w,
                    "count": 1,
                    "best_placing": placing if isinstance(placing, int) else 9999,
                    "best_tourn": tname,
                    "best_wins": int(rec.get("wins") or 0),
                }
            else:
                slot = dedup[sig]
                slot["weight"] = round(slot["weight"] + w, 4)
                slot["count"] += 1
                if isinstance(placing, int) and placing < slot["best_placing"]:
                    slot["best_placing"] = placing
                    slot["best_tourn"] = tname
                    slot["team"] = team

        if verbose:
            print(
                f"[limitless] + {tname} ({fmt}, {players}p): {t_valid}/{t_with_list} valid lists",
                flush=True,
            )

    # Final validation through ppk_py.TeamPool + Env smoke check
    ordered = sorted(dedup.values(), key=lambda x: (-x["weight"], x["best_placing"]))
    teams_out: list[list[dict[str, Any]]] = []
    archetypes_out: list[dict[str, Any]] = []
    for item in ordered:
        team = item["team"]
        placing = item["best_placing"] if item["best_placing"] < 9999 else None
        teams_out.append(team)
        archetypes_out.append({
            "label": _archetype_label(team, item["best_tourn"], placing, item["count"]),
            "weight": round(float(item["weight"]), 4),
            "occurrences": int(item["count"]),
            "best_placing": placing,
        })

    if teams_out:
        tp = ppk_py.TeamPool(teams_out)
        assert len(tp) == len(teams_out)
        # Smoke-check a sample of pairs in the Rust engine
        for i in range(0, min(len(teams_out), 40), 2):
            j = (i + 1) % len(teams_out)
            env = ppk_py.Env(f"fast,{i + 1:02x}", teams_out[i], teams_out[j])
            assert env.request_state(0) == "teampreview"

    # Measure overlap against existing curated Reg M-D pool for reporting
    overlap_with_regmd = 0
    if REGMD_META_POOL_PATH.is_file():
        try:
            regmd_teams, _ = load_teams_json(REGMD_META_POOL_PATH)
            regmd_sigs = {team_ots_signature(t) for t in regmd_teams}
            overlap_with_regmd = sum(1 for t in teams_out if team_ots_signature(t) in regmd_sigs)
        except (OSError, ValueError, KeyError, TypeError):
            pass

    return {
        "regulation": "m-d",
        "formatid": "gen9championsvgc2026regmd",
        "ots_only": True,
        "source": {
            "platform": "Limitless Tournament Platform",
            "api": LIMITLESS_API_BASE,
            "scraped_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "since": since,
            "min_players": min_players,
            "min_wins": min_wins,
            "strict_dex": validator.strict_dex,
            "spreads": "synthesized_from_nature_and_role (resampled per refresh in training)",
            "tournaments_count": len(tournaments_used),
            "standings_scanned": total_standings,
            "valid_entries": total_valid_entries,
            "unique_teams": len(teams_out),
            "overlap_with_teams_regmd": overlap_with_regmd,
            "reject_reasons": dict(reject_reasons),
            "tournaments": tournaments_used,
        },
        "archetypes": archetypes_out,
        "teams": teams_out,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Scrape Limitless VGC Regulation M-D tournament teams into a Champions team pool JSON.",
    )
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH, help="Output team pool JSON path")
    ap.add_argument("--since", default=DEFAULT_SINCE, help="Earliest tournament date (YYYY-MM-DD)")
    ap.add_argument("--min-players", type=int, default=16, help="Minimum tournament player count")
    ap.add_argument("--min-wins", type=int, default=1, help="Minimum player wins to include a team")
    ap.add_argument("--max-pages", type=int, default=20, help="Max API pages (50 tournaments/page) to scan")
    ap.add_argument("--only-format-md", action="store_true", help="Only query Limitless format=M-D (skip CUSTOM M-D)")
    ap.add_argument("--no-custom", action="store_true", help="Exclude format=CUSTOM tournaments even if named M-D")
    ap.add_argument("--delay", type=float, default=0.25, help="Delay in seconds between API requests")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for default OTS spread initialization")
    ap.add_argument("--quiet", action="store_true", help="Suppress per-tournament progress output")
    args = ap.parse_args(argv)

    payload = scrape_limitless_regmd(
        since=args.since,
        min_players=args.min_players,
        min_wins=args.min_wins,
        max_pages=args.max_pages,
        only_format_md=args.only_format_md,
        include_custom=not args.no_custom,
        delay=args.delay,
        seed=args.seed,
        verbose=not args.quiet,
    )

    n_teams = len(payload["teams"])
    if n_teams == 0:
        print("[limitless] ERROR: 0 valid teams found; refusing to write empty pool.", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(args.out)

    src = payload["source"]
    print(
        f"[limitless] wrote {n_teams} unique teams ({src['valid_entries']} entries across "
        f"{src['tournaments_count']} tournaments, {src['overlap_with_teams_regmd']} overlapping "
        f"with teams_regmd.json) -> {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
