"""Team pools and Nessie-style mutations (Direction 2: real teams + species overrides).

Sources supported by `load_team_spec`:
- `"random"`: the engine's built-in random legal team generator (`VecEnv.from_random`).
- `"meta"`: Reg M-C official Regional Championships OTS pool (`../ppokemon-engine/pools/teams_meta.json`).
- `"mix"`: half tournament meta teams (weighted by tournament share) and half random teams.
- `<path.json>`: a JSON file containing either `{"teams": [...]}` (with optional `archetypes`
  weights) or a plain list of teams `[team1, team2, ...]`.

Nessie-style mutations (`mutate_frac > 0`):
- Set mutations: stat-point (EV) perturbation within Champions' 0..32 / 66-total budget, plus
  occasional swaps of held items, abilities, and moves drawn from the pool.
- Species overrides (engine task R05): battle-scoped `baseStats` multiplied by N(1, 0.05)
  (clamped 1..255) and occasional single-type swaps across the 18 types, applied to every
  species in the pool and its `otherFormes` (so Mega Evolutions are mutated too).
"""

import copy
import json
import random
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import ppk_py

from .engine import ENGINE_DIR, PROJECT_DIR, active_regulation_dir, greninja_bond_legal, random_seed

STATS = ("hp", "atk", "def", "spa", "spd", "spe")
TYPES = (
    "Normal", "Fire", "Water", "Electric", "Grass", "Ice", "Fighting", "Poison", "Ground",
    "Flying", "Psychic", "Bug", "Rock", "Ghost", "Dragon", "Dark", "Steel", "Fairy",
)
MAX_STAT_POINTS = 32  # Champions stat-point cap per stat
MAX_TOTAL_POINTS = 66  # Champions total stat-point budget
META_POOL_PATH = ENGINE_DIR / "pools" / "teams_meta.json"
REGMD_META_POOL_PATH = PROJECT_DIR / "pools" / "teams_regmd.json"


def active_meta_pool_path() -> Path:
    """Return the active regulation's real tournament/ladder meta pool JSON path."""
    if greninja_bond_legal() and REGMD_META_POOL_PATH.is_file():
        return REGMD_META_POOL_PATH
    return META_POOL_PATH

_PROTECT_MOVES = frozenset({
    "protect", "detect", "spikyshield", "kingsshield", "banefulbunker",
    "burningbulwark", "silktrap", "obstruct",
})
_VGC_UTILITY_MOVES = frozenset({
    "fakeout", "tailwind", "trickroom", "followme", "ragepowder", "icywind",
    "electroweb", "partingshot", "uturn", "voltswitch", "flipturn", "spore",
    "sleeppowder", "willowisp", "thunderwave", "taunt", "encore", "helpinghand",
    "wideguard", "quickguard", "haze", "clearsmog", "snarl", "strugglebug",
    "coaching", "reflect", "lightscreen", "auroraveil", "recover", "roost",
    "synthesis", "slackoff", "moonlight", "morningsun", "lifedew", "pollenpuff",
    "swordsdance", "nastyplot", "calmmind", "dragondance", "quiverdance",
    "bulkup", "shellsmash", "allyswitch", "perishsong", "yawn", "substitute",
    "trick", "switcheroo",
})
_BAD_ATTACK_MOVES = frozenset({
    "hyperbeam", "gigaimpact", "blastburn", "hydrocannon", "frenzyplant",
    "rockwrecker", "roaroftime", "eternabeam", "focuspunch", "lastresort",
    "dreameater", "belch", "spitup", "bide", "counter", "mirrorcoat",
    "metalburst", "snore", "uproar", "thrash", "petaldance", "outrage",
    "explosion", "selfdestruct", "mistyexplosion", "finalgambit", "endeavor",
    "solarbeam", "solarblade", "skyattack", "skullbash", "razorwind", "bounce",
    "fly", "dig", "dive", "phantomforce", "shadowforce",
    "meteorbeam", "electroshot", "steelbeam", "mindblown", "chloroblast",
    "round", "echoedvoice", "storedpower", "powertrip",
})
_TOP_VGC_ABILITIES = frozenset({
    "intimidate", "drought", "drizzle", "sandstream", "snowwarning", "prankster",
    "regenerator", "multiscale", "goodasgold", "defiant", "competitive",
    "speedboost", "swiftswim", "chlorophyll", "sandrush", "slushrush",
    "protosynthesis", "quarkdrive", "friendguard", "technician", "sheerforce",
    "hugepower", "purepower", "unseenfist", "magicbounce", "levitate", "sturdy",
    "flashfire", "stormdrain", "lightningrod", "waterabsorb", "voltabsorb",
    "disguise", "moldbreaker", "guts", "contrary", "adaptability", "toughclaws",
    "sharpness", "armortail", "dazzling", "queenlymajesty", "grassysurge",
    "electricsurge", "psychicsurge", "mistysurge", "unaware", "stamina",
    "galewings", "tintedlens", "skilllink", "parentalbond", "aerilate",
    "pixilate", "refrigerate", "galvanize", "shadowtag", "neutralizinggas",
    "innerfocus", "clearbody", "mirrorarmor", "thermalexchange", "wellbakedbody",
    "eartheater", "windrider", "purifyingsalt", "supremeoverlord", "swordofruin",
    "beadsofruin", "tabletsofruin", "vesselofruin", "hospitality", "costar",
    "thickfat", "magicguard", "serenegrace", "naturalcure", "compoundeyes",
    "filter", "solidrock", "furcoat", "fluffy", "iceface", "psychicsurge",
    "weakarmor", "unburden", "angerpoint", "guarddog", "moxie", "beastboost",
    "chillingneigh", "grimneigh", "download", "trace", "commander", "specialorder",
    "watercompaction", "transistor", "dragonsmaw", "toxicboost", "waterveil",
})
_WEATHER_SETTER_AB = {
    "rain": frozenset({"drizzle"}),
    "sun": frozenset({"drought"}),
    "sand": frozenset({"sandstream"}),
    "snow": frozenset({"snowwarning"}),
}
_WEATHER_ABUSER_AB = {
    "rain": frozenset({"swiftswim", "raindish", "dryskin"}),
    "sun": frozenset({"chlorophyll", "solarpower", "protosynthesis", "leafguard"}),
    "sand": frozenset({"sandrush", "sandforce", "sandveil"}),
    "snow": frozenset({"slushrush", "icebody", "snowcloak"}),
}
_WEATHER_TYPES = {
    "rain": ("Water", "Electric"),
    "sun": ("Fire", "Grass"),
    "sand": ("Rock", "Ground", "Steel"),
    "snow": ("Ice",),
}
_COMP_ITEMS_OFF_FAST = (
    "Focus Sash", "Life Orb", "Clear Amulet", "Choice Scarf", "Covert Cloak",
    "Choice Band", "Choice Specs", "Expert Belt", "Safety Goggles", "Sitrus Berry",
    "Mirror Herb", "Adrenaline Orb",
)
_COMP_ITEMS_OFF_BULK = (
    "Assault Vest", "Life Orb", "Sitrus Berry", "Clear Amulet", "Leftovers",
    "Choice Band", "Choice Specs", "Safety Goggles", "Covert Cloak",
    "Weakness Policy", "Expert Belt", "Rocky Helmet", "Mirror Herb",
)
_COMP_ITEMS_SUPPORT = (
    "Sitrus Berry", "Leftovers", "Rocky Helmet", "Mental Herb", "Covert Cloak",
    "Safety Goggles", "Focus Sash", "Light Clay", "Eject Button", "Eject Pack",
    "Mirror Herb", "Adrenaline Orb",
)
_REG_MD_FEATURED_SPECIES = frozenset({
    "heatran", "dondozo", "tatsugiri", "tatsugiridroopy", "tatsugiristretchy",
    "latias", "latios", "terrakion", "cobalion", "virizion",
    "regieleki", "regidrago", "registeel", "regirock", "regice", "regigigas",
    "porygonz", "flamigo", "grafaiai", "flygon", "greninjabond",
    "zangoose", "seviper", "grumpig", "kecleon", "cryogonal",
})
_FOUR_ATTACK_ITEMS = ("choiceband", "choicespecs", "assaultvest", "choicescarf")


def _norm_id(s: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s or "").lower())


@dataclass(frozen=True)
class _VGCSpeciesEntry:
    name: str
    sp_id: str
    base_species: str
    types: tuple[str, ...]
    base_stats: dict[str, int]
    bst: int
    abilities: tuple[str, ...]        # display names (legal & supported)
    ability_ids: tuple[str, ...]      # normalized IDs
    moves: tuple[str, ...]            # move IDs (legal & supported)
    mega_stones: tuple[tuple[str, str, dict[str, int], tuple[str, ...]], ...]  # (item_name, mega_name, mega_stats, mega_types)
    has_trick_room: bool
    has_tailwind: bool
    has_support: bool
    weight: float


@dataclass(frozen=True)
class _VGCDex:
    species: tuple[_VGCSpeciesEntry, ...]
    weights: tuple[float, ...]
    by_id: dict[str, _VGCSpeciesEntry]
    moves_meta: dict[str, dict[str, Any]]
    supported_items_by_id: dict[str, str]
    weather_setters: dict[str, tuple[_VGCSpeciesEntry, ...]]
    weather_abusers: dict[str, tuple[_VGCSpeciesEntry, ...]]
    tr_setters: tuple[_VGCSpeciesEntry, ...]
    tr_sweepers: tuple[_VGCSpeciesEntry, ...]
    tw_setters: tuple[_VGCSpeciesEntry, ...]
    support_mons: tuple[_VGCSpeciesEntry, ...]
    mega_mons: tuple[_VGCSpeciesEntry, ...]


@lru_cache(maxsize=1)
def _vgc_dex() -> _VGCDex | None:
    """Load active regulation Pokédex data once for competitive synthetic VGC team generation."""
    sup_path = ENGINE_DIR / "supported.json"
    reg_dir = active_regulation_dir()
    if reg_dir is None or not sup_path.is_file():
        return None
    mp_path = ENGINE_DIR / "data" / "movepools" / f"{reg_dir.name}.json"
    if not mp_path.is_file():
        return None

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

    sp_rows = json.loads((reg_dir / "species.json").read_text(encoding="utf-8"))
    sp_raw_by_id = {_norm_id(r.get("id") or r.get("name")): r for r in sp_rows}
    sp_raw_by_name = {r["name"]: r for r in sp_rows if "name" in r}

    it_rows = json.loads((reg_dir / "items.json").read_text(encoding="utf-8"))
    supported_items_by_id: dict[str, str] = {}
    mega_by_base: dict[str, list[tuple[str, str, dict[str, int], tuple[str, ...]]]] = {}
    for r in it_rows:
        iid = _norm_id(r.get("id") or r.get("name"))
        if iid not in leg_it:
            continue
        iname = r["name"]
        supported_items_by_id[iid] = iname
        ms = r.get("megaStone")
        if isinstance(ms, dict):
            for base_name, mega_name in ms.items():
                mega_raw = sp_raw_by_name.get(mega_name) or sp_raw_by_id.get(_norm_id(mega_name))
                if mega_raw is not None:
                    mega_by_base.setdefault(_norm_id(base_name), []).append((
                        iname,
                        mega_name,
                        dict(mega_raw["baseStats"]),
                        tuple(mega_raw["types"]),
                    ))

    mv_rows = json.loads((reg_dir / "moves.json").read_text(encoding="utf-8"))
    moves_meta: dict[str, dict[str, Any]] = {}
    for r in mv_rows:
        mid = _norm_id(r.get("id") or r.get("name"))
        if mid in leg_mv:
            moves_meta[mid] = r

    movepools = json.loads(mp_path.read_text(encoding="utf-8"))

    allow_greninja_bond = greninja_bond_legal()
    entries: list[_VGCSpeciesEntry] = []
    for sp_id in sorted(leg_sp):
        r = sp_raw_by_id.get(sp_id)
        if r is None:
            continue
        # Only pick legal abilities present in supported.json (skip Battle Bond Greninja on M-C where validator refuses)
        ab_names: list[str] = []
        ab_ids: list[str] = []
        for ab_n in (r.get("abilities") or {}).values():
            aid = _norm_id(ab_n)
            if sp_id == "greninja" and aid == "battlebond" and not allow_greninja_bond:
                continue
            if aid in leg_ab and aid not in ab_ids:
                ab_names.append(ab_n)
                ab_ids.append(aid)
        if not ab_names:
            continue
        mvs = tuple(m for m in (movepools.get(sp_id) or ()) if m in moves_meta)
        if len(mvs) < 4:
            continue
        # Require at least one damaging move so generated VGC sets never deadlock
        has_attack = any(
            moves_meta[m].get("category") in ("Physical", "Special")
            and int(moves_meta[m].get("basePower") or 0) >= 40
            for m in mvs
        )
        if not has_attack:
            continue

        megas = tuple(mega_by_base.get(sp_id, ()))
        bs = dict(r["baseStats"])
        bst = int(r.get("bst") or sum(bs.values()))
        eff_bst = max([bst] + [sum(ms[2].values()) for ms in megas])
        mv_set = set(mvs)
        ab_set = set(ab_ids)
        has_tr = "trickroom" in mv_set
        has_tw = "tailwind" in mv_set
        has_supp = bool(
            (mv_set & {"fakeout", "followme", "ragepowder", "spore", "partingshot", "helpinghand", "wideguard", "icywind"})
            or (ab_set & {"intimidate", "prankster", "friendguard", "regenerator", "drizzle", "drought", "sandstream", "snowwarning"})
        )
        # Weight all legal species smoothly toward competitive BST / VGC support roles
        # (boosting Reg M-D's newly unlocked roster slightly so new threats get rich training reps).
        score_bst = max(eff_bst, 510 if (has_supp or has_tr or has_tw) else eff_bst)
        w = max(0.20, ((score_bst - 330.0) / 210.0) ** 2)
        if allow_greninja_bond and sp_id in _REG_MD_FEATURED_SPECIES:
            w *= 1.8
        entries.append(_VGCSpeciesEntry(
            name=r["name"],
            sp_id=sp_id,
            base_species=_norm_id(r.get("baseSpecies") or r["name"]),
            types=tuple(r["types"]),
            base_stats=bs,
            bst=bst,
            abilities=tuple(ab_names),
            ability_ids=tuple(ab_ids),
            moves=mvs,
            mega_stones=megas,
            has_trick_room=has_tr,
            has_tailwind=has_tw,
            has_support=has_supp,
            weight=w,
        ))

    if len(entries) < 6:
        return None

    weather_setters: dict[str, tuple[_VGCSpeciesEntry, ...]] = {}
    weather_abusers: dict[str, tuple[_VGCSpeciesEntry, ...]] = {}
    for w_name, s_abs in _WEATHER_SETTER_AB.items():
        weather_setters[w_name] = tuple(e for e in entries if set(e.ability_ids) & s_abs)
        a_abs = _WEATHER_ABUSER_AB[w_name]
        w_types = set(_WEATHER_TYPES[w_name])
        weather_abusers[w_name] = tuple(
            e for e in entries
            if (set(e.ability_ids) & a_abs) or (set(e.types) & w_types and e.bst >= 460)
        )

    return _VGCDex(
        species=tuple(entries),
        weights=tuple(e.weight for e in entries),
        by_id={e.sp_id: e for e in entries},
        moves_meta=moves_meta,
        supported_items_by_id=supported_items_by_id,
        weather_setters=weather_setters,
        weather_abusers=weather_abusers,
        tr_setters=tuple(e for e in entries if e.has_trick_room),
        tr_sweepers=tuple(e for e in entries if e.base_stats["spe"] <= 65 and max(e.base_stats["atk"], e.base_stats["spa"]) >= 90),
        tw_setters=tuple(e for e in entries if e.has_tailwind or "icywind" in e.moves),
        support_mons=tuple(e for e in entries if e.has_support),
        mega_mons=tuple(e for e in entries if e.mega_stones),
    )


def _score_vgc_move(
    mid: str,
    meta: dict[str, Any],
    eff_types: tuple[str, ...],
    off_cat: str,
    other_cat_ok: bool,
) -> float:
    cat = meta.get("category")
    if cat not in ("Physical", "Special"):
        return 0.0
    bp = int(meta.get("basePower") or 0)
    if bp <= 0:
        return 0.0
    acc = meta.get("accuracy")
    acc_f = 1.0 if acc is True else max(0.5, float(acc or 100) / 100.0)
    score = float(bp) * acc_f
    if meta.get("type") in eff_types:
        score *= 1.5
    if cat == off_cat:
        score *= 1.40
    elif not other_cat_ok:
        score *= 0.15
    tgt = meta.get("target")
    if tgt in ("allAdjacentFoes", "allAdjacent"):
        score *= 1.15
    if int(meta.get("priority") or 0) > 0:
        score *= 1.25
    if mid in _BAD_ATTACK_MOVES:
        score *= 0.25
    return score


def _synthesize_vgc_mon(
    entry: _VGCSpeciesEntry,
    dex: _VGCDex,
    rng: random.Random,
    used_items: set[str],
    *,
    allow_mega: bool = True,
    trick_room: bool = False,
    force_move: str | None = None,
    prefer_ability_set: frozenset[str] | None = None,
) -> dict[str, Any]:
    # 1. Decide whether this mon holds its exact Mega Stone
    chosen_mega = None
    if allow_mega and entry.mega_stones and rng.random() < 0.70:
        avail_m = [ms for ms in entry.mega_stones if ms[0] not in used_items]
        if avail_m:
            chosen_mega = rng.choice(avail_m)

    eff_stats = chosen_mega[2] if chosen_mega is not None else entry.base_stats
    eff_types = chosen_mega[3] if chosen_mega is not None else entry.types

    # 2. Pick legal competitive ability
    ab_w = []
    for aid in entry.ability_ids:
        w = 1.0
        if prefer_ability_set and aid in prefer_ability_set:
            w = 12.0
        elif aid in _TOP_VGC_ABILITIES:
            w = 4.0
        ab_w.append(w)
    ability = rng.choices(entry.abilities, weights=ab_w, k=1)[0]
    ab_id = _norm_id(ability)

    atk, spa, spe = eff_stats["atk"], eff_stats["spa"], eff_stats["spe"]
    bulk = eff_stats["hp"] + eff_stats["def"] + eff_stats["spd"]
    off_cat = "Physical" if atk >= spa else "Special"
    mixed_ok = abs(atk - spa) <= 15
    is_support = entry.has_support and max(atk, spa) < 95 and rng.random() < 0.65

    # 3. Pick 4 distinct legal competitive moves
    scored_atk: list[tuple[float, str, str]] = []
    util_cands: list[str] = []
    prot_cands: list[str] = []
    for mid in entry.moves:
        meta = dex.moves_meta[mid]
        if mid in _PROTECT_MOVES:
            prot_cands.append(mid)
        if mid in _VGC_UTILITY_MOVES:
            util_cands.append(mid)
        sc = _score_vgc_move(mid, meta, eff_types, off_cat, mixed_ok)
        if sc > 0:
            scored_atk.append((sc, mid, str(meta.get("type") or "")))
    scored_atk.sort(reverse=True)

    picked_ids: list[str] = []
    picked_types: set[str] = set()

    def _add_mv(mid: str) -> None:
        if mid not in picked_ids and len(picked_ids) < 4:
            picked_ids.append(mid)
            mt = str(dex.moves_meta[mid].get("type") or "")
            if dex.moves_meta[mid].get("category") in ("Physical", "Special") and mt:
                picked_types.add(mt)

    if force_move and force_move in entry.moves:
        _add_mv(force_move)

    # Primary STAB (from top 3 STAB options for set variety)
    stab_cands = [x for x in scored_atk if x[2] in eff_types and x[1] not in picked_ids]
    if stab_cands:
        top_stab = stab_cands[: min(3, len(stab_cands))]
        _add_mv(rng.choices([x[1] for x in top_stab], weights=[x[0] for x in top_stab], k=1)[0])
        # Optional second STAB of the other type on dual-type mons
        if len(eff_types) > 1 and rng.random() < 0.80:
            other_stab = [x for x in stab_cands if x[2] not in picked_types and x[1] not in picked_ids]
            if other_stab:
                top_s2 = other_stab[: min(2, len(other_stab))]
                _add_mv(rng.choices([x[1] for x in top_s2], weights=[x[0] for x in top_s2], k=1)[0])

    # Pre-commit ~30% of non-Mega, non-support attackers to a 4-attack Choice / Assault Vest role
    # BEFORE selecting moves so Protect/utility moves don't accidentally crowd out Choice Band/Specs/AV!
    locked_4atk_item = ""
    if chosen_mega is None and not is_support and len(scored_atk) >= 4 and force_move is None:
        cand_4atk: list[str] = []
        for iid in _FOUR_ATTACK_ITEMS:
            if iid not in dex.supported_items_by_id:
                continue
            rname = dex.supported_items_by_id[iid]
            if rname in used_items:
                continue
            if iid == "choiceband" and off_cat != "Physical":
                continue
            if iid == "choicespecs" and off_cat != "Special":
                continue
            if iid == "assaultvest" and bulk < 235:
                continue
            if iid == "choicescarf" and spe < 65:
                continue
            cand_4atk.append(rname)
        if cand_4atk and rng.random() < 0.30:
            locked_4atk_item = rng.choice(cand_4atk)

    # Utility slot (1-2 for support mons, 0-1 for attackers, 0 for Choice/Assault Vest)
    n_util = 0 if locked_4atk_item else (2 if is_support else (1 if (util_cands and rng.random() < 0.65) else 0))
    avail_u = [m for m in util_cands if m not in picked_ids]
    if n_util > 0 and avail_u:
        for m in rng.sample(avail_u, min(n_util, len(avail_u))):
            _add_mv(m)

    # Protect slot (~72% on non-4-attackers; disabled on Choice/Assault Vest sets)
    want_protect = bool(not locked_4atk_item and prot_cands and not (rng.random() < 0.25 and not is_support))
    if want_protect and len(picked_ids) < 4:
        p_pick = "protect" if "protect" in prot_cands else prot_cands[0]
        if p_pick not in picked_ids:
            # Reserve 1 slot for Protect after filling coverage
            pass
    else:
        p_pick = ""

    # Coverage attacks of distinct types
    target_atk_end = 3 if (p_pick and p_pick not in picked_ids) else 4
    cov_pool = [x for x in scored_atk if x[1] not in picked_ids]
    while len(picked_ids) < target_atk_end and cov_pool:
        distinct = [x for x in cov_pool if x[2] not in picked_types]
        pool_use = distinct[:5] if distinct else cov_pool[:5]
        pick_m = rng.choices([x[1] for x in pool_use], weights=[x[0] for x in pool_use], k=1)[0]
        _add_mv(pick_m)
        cov_pool = [x for x in cov_pool if x[1] not in picked_ids]

    if p_pick and len(picked_ids) < 4:
        _add_mv(p_pick)
    # Top up any remaining slots from best remaining attacks or utility
    for _, mid, _ in scored_atk:
        if len(picked_ids) >= 4:
            break
        _add_mv(mid)
    for mid in entry.moves:
        if len(picked_ids) >= 4:
            break
        _add_mv(mid)

    has_status_mv = any(dex.moves_meta[m].get("category") == "Status" for m in picked_ids)
    has_screens = any(m in ("reflect", "lightscreen", "auroraveil") for m in picked_ids)

    # 4. Pick competitive VGC item (respecting Item Clause and move compatibility!)
    if chosen_mega is not None:
        item_name = chosen_mega[0]
    elif locked_4atk_item and not has_status_mv:
        item_name = locked_4atk_item
    elif ab_id in ("guts", "marvelscale", "quickfeet") and "flameorb" in dex.supported_items_by_id and dex.supported_items_by_id["flameorb"] not in used_items and rng.random() < 0.70:
        item_name = dex.supported_items_by_id["flameorb"]
    elif ab_id in ("poisonheal", "toxicboost") and "toxicorb" in dex.supported_items_by_id and dex.supported_items_by_id["toxicorb"] not in used_items and rng.random() < 0.75:
        item_name = dex.supported_items_by_id["toxicorb"]
    else:
        if is_support:
            cand_items = list(_COMP_ITEMS_SUPPORT)
            if has_screens and "Light Clay" in cand_items:
                cand_items = ["Light Clay", "Light Clay"] + cand_items
        elif spe >= 85 and bulk < 245:
            cand_items = list(_COMP_ITEMS_OFF_FAST)
        else:
            cand_items = list(_COMP_ITEMS_OFF_BULK)
        valid_items = []
        for it_n in cand_items:
            iid = _norm_id(it_n)
            if iid not in dex.supported_items_by_id:
                continue
            real_name = dex.supported_items_by_id[iid]
            if real_name in used_items:
                continue
            if iid in ("assaultvest", "choiceband", "choicespecs", "choicescarf") and has_status_mv:
                continue
            if iid == "choiceband" and off_cat != "Physical":
                continue
            if iid == "choicespecs" and off_cat != "Special":
                continue
            if iid == "lightclay" and not has_screens:
                continue
            valid_items.append(real_name)
        if valid_items:
            item_name = rng.choice(valid_items)
        else:
            fallback = [
                n for n in dex.supported_items_by_id.values()
                if n not in used_items and not n.endswith(("ite", "ite X", "ite Y", "ite Z"))
            ]
            item_name = rng.choice(fallback) if fallback else ""
    if item_name:
        used_items.add(item_name)

    # 5. Build synergistic Champions 66-SP spread & nature (Champions requires all IVs == 31)
    off_stat = "atk" if off_cat == "Physical" else "spa"
    ivs = {s: 31 for s in STATS}
    evs = {s: 0 for s in STATS}
    if trick_room and spe <= 68:
        evs["hp"] = 32
        evs[off_stat] = 32
        evs[rng.choice(("def", "spd"))] = 2
        nature = "Brave" if off_stat == "atk" else "Quiet"
    elif is_support:
        evs["hp"] = 32
        d_sp = rng.choice((16, 20, 12, 24))
        evs["def"] = d_sp
        evs["spd"] = 32 - d_sp
        evs["spe"] = 2
        nature = rng.choice(("Bold", "Calm", "Impish", "Careful"))
    elif spe >= 78 and rng.random() < 0.72:
        evs[off_stat] = 32
        evs["spe"] = 32
        evs["hp"] = 2
        if off_stat == "atk":
            nature = rng.choice(("Jolly", "Adamant"))
        else:
            nature = rng.choice(("Timid", "Modest"))
    else:
        # Bulky offensive VGC spread
        hp_sp = rng.choice((24, 28, 32, 20))
        evs["hp"] = hp_sp
        evs[off_stat] = 32
        rem = MAX_TOTAL_POINTS - hp_sp - 32
        if rem > 0:
            evs["spe" if spe >= 70 else rng.choice(("def", "spd"))] = rem
        nature = "Adamant" if off_stat == "atk" else "Modest"

    return {
        "name": entry.name,
        "species": entry.name,
        "item": item_name,
        "ability": ability,
        "moves": [dex.moves_meta[m]["name"] for m in picked_ids],
        "nature": nature,
        "evs": evs,
        "ivs": ivs,
        "gender": "",
        "level": 50,
    }


def generate_vgc_team(rng: random.Random) -> list[dict[str, Any]]:
    """Generate one competitive-grade, Pokédex-legal 6-Pokémon VGC Doubles team spanning all
    legal Champions species and Mega Stones (Species Clause, Item Clause, 4 moves, 66-SP spreads)."""
    dex = _vgc_dex()
    if dex is None:
        return ppk_py.random_team(random_seed(rng), fast=True)

    has_dozo = (
        "dondozo" in dex.by_id
        and any(t in dex.by_id for t in ("tatsugiri", "tatsugiridroopy", "tatsugiristretchy"))
    )
    if has_dozo:
        arch = rng.choices(
            ("balanced", "tailwind", "weather", "trickroom", "dozo"),
            weights=(0.24, 0.22, 0.20, 0.16, 0.18),
            k=1,
        )[0]
    else:
        arch = rng.choices(("balanced", "tailwind", "weather", "trickroom"), weights=(0.30, 0.25, 0.25, 0.20), k=1)[0]
    chosen: list[tuple[_VGCSpeciesEntry, dict[str, Any]]] = []  # (entry, set_kwargs)
    used_base: set[str] = set()

    def _try_pick(pool: tuple[_VGCSpeciesEntry, ...], kw: dict[str, Any]) -> bool:
        cands = [e for e in pool if e.base_species not in used_base]
        if not cands:
            return False
        pick = rng.choices(cands, weights=[e.weight for e in cands], k=1)[0]
        used_base.add(pick.base_species)
        chosen.append((pick, kw))
        return True

    if arch == "dozo":
        dozo_e = dex.by_id["dondozo"]
        used_base.add(dozo_e.base_species)
        chosen.append((dozo_e, {
            "allow_mega": False,
            "force_move": "orderup" if "orderup" in dozo_e.moves else None,
            "prefer_ability_set": frozenset({"unaware", "oblivious"}),
        }))
        tatsu_cands = [dex.by_id[t] for t in ("tatsugiri", "tatsugiridroopy", "tatsugiristretchy") if t in dex.by_id]
        if tatsu_cands:
            tatsu_e = rng.choice(tatsu_cands)
            used_base.add(tatsu_e.base_species)
            chosen.append((tatsu_e, {
                "allow_mega": rng.random() < 0.15,
                "prefer_ability_set": frozenset({"commander"}),
            }))
        if "flamigo" in dex.by_id and rng.random() < 0.45:
            flam_e = dex.by_id["flamigo"]
            used_base.add(flam_e.base_species)
            chosen.append((flam_e, {"prefer_ability_set": frozenset({"costar"})}))
        _try_pick(dex.mega_mons, {"allow_mega": True})
        _try_pick(dex.support_mons, {})
    elif arch == "weather":
        w_kind = rng.choice(("rain", "sun", "sand", "snow"))
        _try_pick(dex.weather_setters.get(w_kind, ()), {"prefer_ability_set": _WEATHER_SETTER_AB[w_kind]})
        for _ in range(rng.choice((1, 2))):
            _try_pick(dex.weather_abusers.get(w_kind, ()), {"prefer_ability_set": _WEATHER_ABUSER_AB[w_kind]})
    elif arch == "trickroom":
        _try_pick(dex.tr_setters, {"force_move": "trickroom", "trick_room": True})
        if rng.random() < 0.45:
            _try_pick(dex.tr_setters, {"force_move": "trickroom", "trick_room": True})
        for _ in range(2):
            _try_pick(dex.tr_sweepers, {"trick_room": True})
        _try_pick(dex.support_mons, {"trick_room": True})
    elif arch == "tailwind":
        _try_pick(dex.tw_setters, {"force_move": "tailwind"})
        _try_pick(dex.mega_mons, {"allow_mega": True})
        _try_pick(dex.support_mons, {})
    else:  # balanced goodstuffs
        _try_pick(dex.mega_mons, {"allow_mega": True})
        _try_pick(dex.support_mons, {})

    # Optional Beat Up + Justified (Whimsicott + Terrakion/Cobalion/Virizion) Reg M-D synergy
    if (
        len(chosen) < 6
        and "whimsicott" in dex.by_id
        and "whimsicott" not in used_base
        and any(e.sp_id in ("terrakion", "cobalion", "virizion") for e, _ in chosen)
        and rng.random() < 0.40
    ):
        whim = dex.by_id["whimsicott"]
        used_base.add(whim.base_species)
        chosen.append((whim, {
            "force_move": "beatup" if "beatup" in whim.moves else None,
            "prefer_ability_set": frozenset({"prankster"}),
        }))

    # Fill remaining slots up to 6 with weighted diverse species across the entire dex
    while len(chosen) < 6:
        pick = rng.choices(dex.species, weights=dex.weights, k=1)[0]
        if pick.base_species in used_base:
            continue
        used_base.add(pick.base_species)
        chosen.append((pick, {"trick_room": arch == "trickroom" and pick.base_stats["spe"] <= 65}))

    # Cap Mega Stones to 1-2 per team so teams mirror real Champions Reg M rosters
    mega_budget = rng.choices((1, 2), weights=(0.75, 0.25), k=1)[0]
    megas_used = 0
    used_items: set[str] = set()
    team: list[dict[str, Any]] = []
    for entry, kw in chosen:
        can_mega = bool(kw.get("allow_mega", True)) and megas_used < mega_budget
        mon = _synthesize_vgc_mon(
            entry, dex, rng, used_items,
            allow_mega=can_mega,
            trick_room=bool(kw.get("trick_room", False)),
            force_move=kw.get("force_move"),
            prefer_ability_set=kw.get("prefer_ability_set"),
        )
        if any(mon["item"] == ms[0] for ms in entry.mega_stones):
            megas_used += 1
        team.append(mon)
    rng.shuffle(team)
    return team


def load_teams_json(path: Path) -> tuple[list[list[dict]], list[float]]:
    """Load teams and optional archetype weights from a JSON file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        teams = data
        weights = [1.0] * len(teams)
    elif isinstance(data, dict) and "teams" in data:
        teams = data["teams"]
        archetypes = data.get("archetypes")
        if isinstance(archetypes, list) and len(archetypes) == len(teams):
            weights = [float(a.get("weight", 1.0)) for a in archetypes]
        else:
            weights = [1.0] * len(teams)
    else:
        raise ValueError(f"{path}: expected a JSON list of teams or a dict with 'teams'")
    if not teams:
        raise ValueError(f"{path}: team list is empty")
    return teams, weights


def expand_weighted(teams: list[list[dict]], weights: list[float], target_size: int,
                    rng: random.Random) -> list[list[dict]]:
    """Resample `teams` into a list of `target_size` entries proportional to `weights`,
    always including every base team at least once when `target_size >= len(teams)`."""
    if target_size <= len(teams):
        return list(teams)
    out = list(teams)
    extra = target_size - len(out)
    out.extend(rng.choices(teams, weights=weights, k=extra))
    return out


def _pool_vocab(teams: list[list[dict]]) -> tuple[list[str], list[str], list[str], set[str]]:
    items, abilities, moves, species = set(), set(), set(), set()
    for team in teams:
        for mon in team:
            if mon.get("item"):
                items.add(mon["item"])
            if mon.get("ability"):
                abilities.add(mon["ability"])
            for m in mon.get("moves") or ():
                if m:
                    moves.add(m)
            if mon.get("species"):
                species.add(mon["species"])
    return sorted(items), sorted(abilities), sorted(moves), species


def _mutate_evs(evs: dict | None, rng: random.Random) -> dict[str, int]:
    cur = {k: int((evs or {}).get(k, 0)) for k in STATS}
    for k in STATS:
        cur[k] = max(0, min(MAX_STAT_POINTS, cur[k] + int(round(rng.gauss(0, 4)))))
    total = sum(cur.values())
    if total > MAX_TOTAL_POINTS:
        scale = MAX_TOTAL_POINTS / total
        cur = {k: int(v * scale) for k, v in cur.items()}
    return cur


def mutate_team(team: list[dict], rng: random.Random, items: list[str], abilities: list[str],
                moves: list[str], swap_prob: float = 0.08) -> list[dict]:
    """Return a Nessie-style mutated copy of `team` (perturbed stat points + occasional
    ability, move and non-Mega-stone item swaps)."""
    out = copy.deepcopy(team)
    for mon in out:
        mon["evs"] = _mutate_evs(mon.get("evs"), rng)
        # Keep Mega Stones intact (their names end with 'ite' / 'ite X' / 'ite Y' / 'ite Z')
        # so Mega-capable tournament sets keep exercising Mega Evolution.
        item = mon.get("item") or ""
        is_mega_stone = "ite" in item.split()[0].lower() if item else False
        if items and not is_mega_stone and rng.random() < swap_prob:
            mon["item"] = rng.choice(items)
        if abilities and rng.random() < swap_prob:
            mon["ability"] = rng.choice(abilities)
        mon_moves = mon.get("moves") or []
        if moves and mon_moves and rng.random() < swap_prob:
            idx = rng.randrange(len(mon_moves))
            cand = rng.choice(moves)
            if cand not in mon_moves:
                mon_moves[idx] = cand
    return out


_SPECIES_CACHE: dict[str, dict | None] = {}


def _get_species(name: str) -> dict | None:
    if name not in _SPECIES_CACHE:
        try:
            _SPECIES_CACHE[name] = ppk_py.species_data(name)
        except ValueError:
            _SPECIES_CACHE[name] = None
    return _SPECIES_CACHE[name]


def sample_species_overrides(species_names: set[str], rng: random.Random, stat_sigma: float = 0.05,
                             type_prob: float = 0.05) -> dict[str, dict]:
    """Sample a battle-scoped `species_overrides` dict (R05) for every species in
    `species_names` and its `otherFormes`: base stats * N(1, stat_sigma) clamped to 1..255,
    plus occasional single-type mutations."""
    all_names: set[str] = set()
    for name in sorted(species_names):
        sp = _get_species(name)
        if sp is None:
            continue
        all_names.add(sp["name"])
        all_names.update(sp["otherFormes"])

    overrides: dict[str, dict] = {}
    for name in sorted(all_names):
        sp = _get_species(name)
        if sp is None:
            continue
        base = sp["baseStats"]
        new_stats = {
            s: max(1, min(255, int(round(base[s] * rng.gauss(1.0, stat_sigma)))))
            for s in STATS
        }
        entry: dict = {"baseStats": new_stats}
        if rng.random() < type_prob:
            types = list(sp["types"])
            slot = rng.randrange(len(types))
            choices = [t for t in TYPES if t not in types]
            if choices:
                types[slot] = rng.choice(choices)
                entry["types"] = types
        overrides[name] = entry
    return overrides


def build_team_pool(spec: str, rng: random.Random, *, mutate_frac: float = 0.0,
                    pool_size: int = 2048, meta_frac: float = 0.7,
                    swap_prob: float = 0.08) -> tuple[ppk_py.TeamPool | None, set[str]]:
    """Build a `TeamPool` (or `None` for pure engine `"random"`) and the set of species
    names in it (for R05 `species_overrides`).

    When `spec == "mix"`, combines `meta_frac` Reg M-C tournament teams (weighted by tournament
    share) with `1 - meta_frac` fresh `random_team` sets without duplicate resampling.
    When `spec == "vgc"`, generates competitive synthetic VGC teams across all legal Champions
    species & Mega Stones (`generate_vgc_team`).
    When `spec == "vgc_mix"`, combines `meta_frac` Reg M-C tournament teams with `1 - meta_frac`
    fresh competitive synthetic VGC teams (keeping synthetic sets Pokédex-legal under mutation).
    When `mutate_frac > 0`, that fraction of pool entries are Nessie-style set mutations.
    """
    unique_exact = False
    is_vgc_synth = False
    if spec == "random":
        if mutate_frac <= 0:
            return None, set()
        # Materialize a pool of random legal teams so we can mutate sets and collect species.
        base = [ppk_py.random_team(random_seed(rng), fast=True) for _ in range(pool_size)]
        weights = [1.0] * len(base)
        unique_exact = True
    elif spec == "vgc":
        base = [generate_vgc_team(rng) for _ in range(pool_size)]
        weights = [1.0] * len(base)
        unique_exact = True
        is_vgc_synth = True
    elif spec == "meta":
        base, weights = load_teams_json(active_meta_pool_path())
    elif spec == "meta_mc":
        base, weights = load_teams_json(META_POOL_PATH)
    elif spec == "meta_md":
        base, weights = load_teams_json(REGMD_META_POOL_PATH)
    elif spec == "mix":
        meta, meta_w = load_teams_json(active_meta_pool_path())
        n_meta = max(1, min(pool_size - 1, int(round(pool_size * meta_frac)))) if pool_size > 1 else 1
        meta_expanded = (expand_weighted(meta, meta_w, n_meta, rng) if n_meta >= len(meta)
                         else rng.choices(meta, weights=meta_w, k=n_meta))
        rand_teams = [ppk_py.random_team(random_seed(rng), fast=True) for _ in range(pool_size - len(meta_expanded))]
        base = meta_expanded + rand_teams
        weights = [1.0] * len(base)
        unique_exact = True
    elif spec == "vgc_mix":
        n_meta = max(1, min(pool_size - 1, int(round(pool_size * meta_frac)))) if pool_size > 1 else 1
        active_meta = active_meta_pool_path()
        if active_meta == REGMD_META_POOL_PATH and META_POOL_PATH.is_file():
            # Blend 75% real Reg M-D ladder meta (tempered weights w^0.6 so all 20 archetypes
            # get rich training reps) + 25% classic Reg M-C Regional OTS meta to prevent forgetting.
            md_t, md_w = load_teams_json(REGMD_META_POOL_PATH)
            mc_t, mc_w = load_teams_json(META_POOL_PATH)
            md_w_temp = [w ** 0.6 for w in md_w]
            n_md = max(1, int(round(n_meta * 0.75)))
            n_mc = max(0, n_meta - n_md)
            md_exp = (expand_weighted(md_t, md_w_temp, n_md, rng) if n_md >= len(md_t)
                      else rng.choices(md_t, weights=md_w_temp, k=n_md))
            mc_exp = (expand_weighted(mc_t, mc_w, n_mc, rng) if n_mc >= len(mc_t)
                      else (rng.choices(mc_t, weights=mc_w, k=n_mc) if n_mc > 0 else []))
            meta_expanded = md_exp + mc_exp
        else:
            meta, meta_w = load_teams_json(active_meta)
            meta_expanded = (expand_weighted(meta, meta_w, n_meta, rng) if n_meta >= len(meta)
                             else rng.choices(meta, weights=meta_w, k=n_meta))
        synth_teams = [generate_vgc_team(rng) for _ in range(pool_size - len(meta_expanded))]
        base = meta_expanded + synth_teams
        weights = [1.0] * len(base)
        unique_exact = True
        is_vgc_synth = True
    else:
        base, weights = load_teams_json(Path(spec))

    items, abilities, moves, species = _pool_vocab(base)
    n_mut = int(round(pool_size * mutate_frac)) if mutate_frac > 0 else 0
    n_clean = max(0, pool_size - n_mut)
    if unique_exact and len(base) == pool_size:
        # Preserve 100% of freshly generated teams without lossy with-replacement draws.
        order = list(base)
        rng.shuffle(order)
        teams = order[:n_clean]
        mut_sources = order[n_clean:]
    else:
        if n_clean == 0:
            teams = []
        elif n_clean >= len(base):
            teams = expand_weighted(base, weights, n_clean, rng)
        else:
            teams = rng.choices(base, weights=weights, k=n_clean)
        mut_sources = rng.choices(base, weights=weights, k=n_mut) if n_mut > 0 else []
    if mut_sources:
        # Enrich mutation vocab with random legal sets if the base pool is small.
        if len(items) < 20:
            extra_items, extra_ab, extra_mv, _ = _pool_vocab(
                [ppk_py.random_team(random_seed(rng), fast=True) for _ in range(32)]
            )
            items = sorted(set(items) | set(extra_items))
            abilities = sorted(set(abilities) | set(extra_ab))
            moves = sorted(set(moves) | set(extra_mv))
        # On competitive synthetic VGC pools, keep swaps off by default (EV perturbation + R05
        # species overrides provide huge Reg M-D novelty without injecting illegal moves/abilities).
        eff_swap = 0.0 if is_vgc_synth else swap_prob
        for src in mut_sources:
            teams.append(mutate_team(src, rng, items, abilities, moves, swap_prob=eff_swap))
    return ppk_py.TeamPool(teams), species


def build_species_overrides_list(n: int, species: set[str], mutate_frac: float,
                                 rng: random.Random, *, stat_sigma: float = 0.05,
                                 type_prob: float = 0.05) -> list[dict | None] | None:
    """Per-slot `species_overrides` list for `VecEnv(..., species_overrides=...)`: `mutate_frac`
    of slots get independent R05 base-stat/type mutations, the rest get `None`."""
    if mutate_frac <= 0 or not species:
        return None
    n_mut = int(round(n * mutate_frac))
    if n_mut <= 0:
        return None
    # Share a handful of distinct mutated dexes across mutated slots so VecEnv startup stays fast
    # while still exposing the policy to many different mutated Pokémon per update.
    n_variants = min(n_mut, 32)
    variants = [
        sample_species_overrides(species, rng, stat_sigma=stat_sigma, type_prob=type_prob)
        for _ in range(n_variants)
    ]
    out: list[dict | None] = [None] * n
    for i in range(n_mut):
        out[i] = variants[i % n_variants]
    rng.shuffle(out)
    return out
