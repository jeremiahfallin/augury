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
from collections.abc import Sequence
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
LIMITLESS_REGMD_POOL_PATH = PROJECT_DIR / "pools" / "teams_limitless_regmd.json"


_NATURE_MODS: dict[str, tuple[str | None, str | None]] = {
    "Hardy": (None, None), "Lonely": ("atk", "def"), "Brave": ("atk", "spe"),
    "Adamant": ("atk", "spa"), "Naughty": ("atk", "spd"),
    "Bold": ("def", "atk"), "Docile": (None, None), "Relaxed": ("def", "spe"),
    "Impish": ("def", "spa"), "Lax": ("def", "spd"),
    "Timid": ("spe", "atk"), "Hasty": ("spe", "def"), "Serious": (None, None),
    "Jolly": ("spe", "spa"), "Naive": ("spe", "spd"),
    "Modest": ("spa", "atk"), "Mild": ("spa", "def"), "Quiet": ("spa", "spe"),
    "Bashful": (None, None), "Rash": ("spa", "spd"),
    "Calm": ("spd", "atk"), "Gentle": ("spd", "def"), "Sassy": ("spd", "spe"),
    "Careful": ("spd", "spa"), "Quirky": (None, None),
}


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
VGC_ARCHETYPES = ("balanced", "tailwind", "weather", "trickroom", "dozo", "perishtrap")
_TR_SETTER_ABILITIES = frozenset({
    "armortail", "magicbounce", "psychicsurge", "oblivious", "innerfocus", "hospitality",
})
_PIVOT_MOVES = frozenset({"partingshot", "uturn", "voltswitch", "flipturn", "chillyreception", "batonpass"})
_REDIRECT_MOVES = frozenset({"followme", "ragepowder"})
_TR_MINUS_SPEED_NATURES = frozenset({"brave", "quiet", "relaxed", "sassy"})


def parse_vgc_archetype_spec(spec: str) -> str | None:
    """Parse `'vgc:<archetype>'` into a validated archetype name, or return `None`."""
    if not spec.startswith("vgc:"):
        return None
    arch = spec.split(":", 1)[1].strip().lower()
    if arch not in VGC_ARCHETYPES:
        raise ValueError(f"Unknown VGC archetype {arch!r}; expected one of {', '.join(VGC_ARCHETYPES)}")
    return arch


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
    # (item_name, mega_name, mega_stats, mega_types, mega_ability_ids)
    mega_stones: tuple[tuple[str, str, dict[str, int], tuple[str, ...], tuple[str, ...]], ...]
    has_trick_room: bool
    has_tailwind: bool
    has_support: bool
    has_perish_song: bool
    has_shadow_tag: bool
    has_redirect: bool
    has_fakeout: bool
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
    trappers: tuple[_VGCSpeciesEntry, ...]
    perish_users: tuple[_VGCSpeciesEntry, ...]
    redirectors: tuple[_VGCSpeciesEntry, ...]
    fakeout_pivots: tuple[_VGCSpeciesEntry, ...]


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
    mega_by_base: dict[str, list[tuple[str, str, dict[str, int], tuple[str, ...], tuple[str, ...]]]] = {}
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
                    mega_abs = tuple(
                        _norm_id(a) for a in (mega_raw.get("abilities") or {}).values() if a
                    )
                    mega_by_base.setdefault(_norm_id(base_name), []).append((
                        iname,
                        mega_name,
                        dict(mega_raw["baseStats"]),
                        tuple(mega_raw["types"]),
                        mega_abs,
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
        has_perish = "perishsong" in mv_set
        has_shadow_tag = ("shadowtag" in ab_set) or any("shadowtag" in ms[4] for ms in megas)
        has_redirect = bool(mv_set & _REDIRECT_MOVES)
        has_fakeout = "fakeout" in mv_set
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
            has_perish_song=has_perish,
            has_shadow_tag=has_shadow_tag,
            has_redirect=has_redirect,
            has_fakeout=has_fakeout,
            weight=w,
        ))

    if len(entries) < 6:
        return None

    # Normalize cosmetic-forme duplication (e.g., 20 Vivillon patterns, 9 Alcremie creams,
    # 3 Tatsugiri formes) so identical competitive signatures share one species' total weight
    # instead of multiplying sampling probability by cosmetic forme count.
    sig_counts: dict[tuple, int] = {}
    sigs: list[tuple] = []
    for e in entries:
        sig = (
            e.base_species,
            e.types,
            tuple(e.base_stats[s] for s in STATS),
            e.ability_ids,
            e.moves,
            tuple(ms[0] for ms in e.mega_stones),
        )
        sigs.append(sig)
        sig_counts[sig] = sig_counts.get(sig, 0) + 1
    if any(c > 1 for c in sig_counts.values()):
        entries = [
            _VGCSpeciesEntry(
                name=e.name,
                sp_id=e.sp_id,
                base_species=e.base_species,
                types=e.types,
                base_stats=e.base_stats,
                bst=e.bst,
                abilities=e.abilities,
                ability_ids=e.ability_ids,
                moves=e.moves,
                mega_stones=e.mega_stones,
                has_trick_room=e.has_trick_room,
                has_tailwind=e.has_tailwind,
                has_support=e.has_support,
                has_perish_song=e.has_perish_song,
                has_shadow_tag=e.has_shadow_tag,
                has_redirect=e.has_redirect,
                has_fakeout=e.has_fakeout,
                weight=e.weight / sig_counts[sig],
            )
            for e, sig in zip(entries, sigs)
        ]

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
        tr_sweepers=tuple(
            e for e in entries
            if (
                (e.base_stats["spe"] <= 65 and max(e.base_stats["atk"], e.base_stats["spa"]) >= 90)
                or any(ms[2]["spe"] <= 65 and max(ms[2]["atk"], ms[2]["spa"]) >= 100 for ms in e.mega_stones)
            )
        ),
        tw_setters=tuple(e for e in entries if e.has_tailwind or "icywind" in e.moves),
        support_mons=tuple(e for e in entries if e.has_support),
        mega_mons=tuple(e for e in entries if e.mega_stones),
        trappers=tuple(e for e in entries if e.has_shadow_tag),
        perish_users=tuple(e for e in entries if e.has_perish_song),
        redirectors=tuple(e for e in entries if e.has_redirect),
        fakeout_pivots=tuple(e for e in entries if e.has_fakeout),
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
    force_mega: bool = False,
    prefer_mega_ability: str | None = None,
    trick_room: bool = False,
    force_min_speed: bool = False,
    force_move: str | None = None,
    force_moves: tuple[str, ...] = (),
    prefer_ability_set: frozenset[str] | None = None,
    prefer_items: tuple[str, ...] = (),
    protect_prob: float | None = None,
) -> dict[str, Any]:
    # 1. Decide whether this mon holds its exact Mega Stone
    chosen_mega = None
    if allow_mega and entry.mega_stones and (force_mega or rng.random() < 0.70):
        avail_m = [ms for ms in entry.mega_stones if ms[0] not in used_items]
        if avail_m:
            if prefer_mega_ability:
                pref_m = [ms for ms in avail_m if prefer_mega_ability in ms[4]]
                chosen_mega = rng.choice(pref_m) if pref_m else rng.choice(avail_m)
            elif force_min_speed:
                slow_m = [ms for ms in avail_m if ms[2]["spe"] <= 68]
                chosen_mega = rng.choice(slow_m) if slow_m else rng.choice(avail_m)
            else:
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

    all_forced = ([force_move] if force_move else []) + list(force_moves)
    for fm in all_forced:
        if fm and fm in entry.moves:
            _add_mv(fm)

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
    high_protect = protect_prob is not None and protect_prob >= 0.85
    if (
        chosen_mega is None
        and not is_support
        and len(scored_atk) >= 4
        and not all_forced
        and not high_protect
    ):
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

    # Protect slot (~75% on non-4-attackers, or custom `protect_prob`; skip if already forced)
    has_forced_protect = any(m in _PROTECT_MOVES for m in picked_ids)
    if has_forced_protect or locked_4atk_item or not prot_cands:
        want_protect = False
    elif protect_prob is not None:
        want_protect = rng.random() < protect_prob
    else:
        want_protect = not (rng.random() < 0.25 and not is_support)
    if want_protect and len(picked_ids) < 4:
        p_pick = "protect" if "protect" in prot_cands else prot_cands[0]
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
        def _valid_items_from(cand_list: Sequence[str]) -> list[str]:
            out_items: list[str] = []
            for it_n in cand_list:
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
                out_items.append(real_name)
            return out_items

        pref_valid = _valid_items_from(prefer_items) if prefer_items else []
        if pref_valid and rng.random() < 0.72:
            item_name = rng.choice(pref_valid)
        else:
            if is_support:
                cand_items = list(_COMP_ITEMS_SUPPORT)
                if has_screens and "Light Clay" in cand_items:
                    cand_items = ["Light Clay", "Light Clay"] + cand_items
            elif spe >= 85 and bulk < 245:
                cand_items = list(_COMP_ITEMS_OFF_FAST)
            else:
                cand_items = list(_COMP_ITEMS_OFF_BULK)
            valid_items = _valid_items_from(cand_items)
            if valid_items:
                item_name = rng.choice(valid_items)
            else:
                fallback = [
                    n for n in dex.supported_items_by_id.values()
                    if n not in used_items and not is_mega_stone_name(n)
                ]
                item_name = rng.choice(fallback) if fallback else ""
    if item_name:
        used_items.add(item_name)

    # 5. Build synergistic Champions 66-SP spread & nature (Champions requires all IVs == 31)
    off_stat = "atk" if off_cat == "Physical" else "spa"
    ivs = {s: 31 for s in STATS}
    evs = {s: 0 for s in STATS}
    if force_min_speed or (trick_room and spe <= 68):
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


def generate_vgc_team_with_archetype(
    rng: random.Random, *, archetype: str | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Generate one competitive-grade, Pokédex-legal 6-Pokémon VGC Doubles team and return
    `(team, archetype)` (Species Clause, Item Clause, 4 moves, 66-SP spreads)."""
    if archetype is not None and archetype not in VGC_ARCHETYPES:
        raise ValueError(f"Unknown VGC archetype {archetype!r}; expected one of {', '.join(VGC_ARCHETYPES)}")
    try:
        dex = _vgc_dex()
    except OSError:
        dex = None
    if dex is None:
        return ppk_py.random_team(random_seed(rng), fast=True), (archetype or "balanced")

    has_dozo = (
        "dondozo" in dex.by_id
        and any(t in dex.by_id for t in ("tatsugiri", "tatsugiridroopy", "tatsugiristretchy"))
    )
    has_perish = bool(dex.trappers and dex.perish_users)
    if archetype is not None:
        arch = archetype
    elif has_dozo and has_perish:
        arch = rng.choices(
            ("balanced", "tailwind", "weather", "trickroom", "dozo", "perishtrap"),
            weights=(0.22, 0.20, 0.18, 0.16, 0.16, 0.08),
            k=1,
        )[0]
    elif has_dozo:
        arch = rng.choices(
            ("balanced", "tailwind", "weather", "trickroom", "dozo"),
            weights=(0.24, 0.22, 0.20, 0.16, 0.18),
            k=1,
        )[0]
    elif has_perish:
        arch = rng.choices(
            ("balanced", "tailwind", "weather", "trickroom", "perishtrap"),
            weights=(0.27, 0.23, 0.22, 0.20, 0.08),
            k=1,
        )[0]
    else:
        arch = rng.choices(("balanced", "tailwind", "weather", "trickroom"), weights=(0.30, 0.25, 0.25, 0.20), k=1)[0]

    chosen: list[tuple[_VGCSpeciesEntry, dict[str, Any]]] = []  # (entry, set_kwargs)
    used_base: set[str] = set()

    def _try_pick(
        pool: Sequence[_VGCSpeciesEntry],
        kw: dict[str, Any],
        *,
        weight_fn=None,
    ) -> _VGCSpeciesEntry | None:
        cands = [e for e in pool if e.base_species not in used_base]
        if not cands:
            return None
        ws = [float(weight_fn(e)) if weight_fn is not None else e.weight for e in cands]
        pick = rng.choices(cands, weights=ws, k=1)[0]
        used_base.add(pick.base_species)
        chosen.append((pick, kw))
        return pick

    if arch == "perishtrap":
        # 1. Shadow Tag trapper (Mega Gengar in Champions Reg M-D) with Perish Song + Protect
        trapper = _try_pick(
            dex.trappers or dex.perish_users,
            {
                "allow_mega": True,
                "force_mega": True,
                "prefer_mega_ability": "shadowtag",
                "force_moves": ("perishsong", "protect"),
                "prefer_ability_set": frozenset({"shadowtag"}),
                "protect_prob": 1.0,
            },
        )
        # 2. Secondary Perish Song setter (e.g. Politoed, Primarina, Azumarill)
        _try_pick(
            dex.perish_users,
            {
                "allow_mega": False,
                "force_moves": ("perishsong", "protect"),
                "protect_prob": 0.95,
                "prefer_items": ("Sitrus Berry", "Leftovers", "Safety Goggles", "Eject Button", "Rocky Helmet"),
            },
        )
        # 3. Fake Out + pivot stall enabler (e.g. Incineroar with Fake Out + Parting Shot + Protect)
        fo_cands = [e for e in dex.fakeout_pivots if e.base_species not in used_base]
        if fo_cands:
            fo_w = [
                e.weight * (3.0 if (set(e.moves) & _PIVOT_MOVES) or ("intimidate" in e.ability_ids) else 1.0)
                for e in fo_cands
            ]
            fo_pick = rng.choices(fo_cands, weights=fo_w, k=1)[0]
            used_base.add(fo_pick.base_species)
            pivots = [m for m in ("partingshot", "uturn", "voltswitch", "flipturn") if m in fo_pick.moves]
            fo_forced = ("fakeout", pivots[0], "protect") if (pivots and rng.random() < 0.75) else ("fakeout", "protect")
            chosen.append((fo_pick, {
                "allow_mega": False,
                "force_moves": fo_forced,
                "protect_prob": 0.95,
                "prefer_ability_set": frozenset({"intimidate", "prankster", "innerfocus"}),
                "prefer_items": ("Safety Goggles", "Sitrus Berry", "Eject Button", "Rocky Helmet", "Covert Cloak"),
            }))
        # 4. Redirection stall support (Follow Me / Rage Powder, e.g. Indeedee-F, Sinistcha, Clefable)
        red_cands = [e for e in dex.redirectors if e.base_species not in used_base]
        if red_cands:
            red_pick = rng.choices(red_cands, weights=[e.weight for e in red_cands], k=1)[0]
            used_base.add(red_pick.base_species)
            red_mv = "followme" if "followme" in red_pick.moves else "ragepowder"
            chosen.append((red_pick, {
                "allow_mega": False,
                "force_moves": (red_mv, "protect"),
                "protect_prob": 0.95,
                "prefer_ability_set": frozenset({"psychicsurge", "hospitality", "friendguard", "unaware", "magicguard"}),
                "prefer_items": ("Rocky Helmet", "Sitrus Berry", "Safety Goggles", "Mental Herb", "Focus Sash"),
            }))
        # 5. Extra bulky support/pivot with high Protect density
        _try_pick(
            dex.support_mons,
            {
                "allow_mega": False,
                "protect_prob": 0.92,
                "prefer_items": ("Sitrus Berry", "Safety Goggles", "Leftovers", "Eject Button", "Rocky Helmet", "Covert Cloak"),
            },
        )
        _ = trapper
    elif arch == "dozo" and has_dozo:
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
        def _tr_setter_w(e: _VGCSpeciesEntry) -> float:
            w = e.weight
            if set(e.ability_ids) & _TR_SETTER_ABILITIES:
                w *= 2.5
            if e.has_redirect:
                w *= 1.8
            if e.base_stats["spe"] <= 70:
                w *= 1.5
            return w

        def _tr_sweeper_w(e: _VGCSpeciesEntry) -> float:
            eff_spe = min([e.base_stats["spe"]] + [ms[2]["spe"] for ms in e.mega_stones])
            return e.weight * (2.0 if eff_spe <= 50 else 1.0)

        tr_setter_items = ("Mental Herb", "Covert Cloak", "Sitrus Berry", "Safety Goggles", "Rocky Helmet")
        # 1. Primary anti-disruption Trick Room setter
        primary = _try_pick(
            dex.tr_setters,
            {
                "force_moves": ("trickroom",),
                "trick_room": True,
                "prefer_ability_set": _TR_SETTER_ABILITIES,
                "prefer_items": tr_setter_items,
            },
            weight_fn=_tr_setter_w,
        )
        if primary is not None and primary.has_redirect and rng.random() < 0.65:
            red_mv = "followme" if "followme" in primary.moves else "ragepowder"
            chosen[-1][1]["force_moves"] = ("trickroom", red_mv)
        # 2. Guaranteed TR setup enabler: Redirector or Fake Out partner
        want_redir = (primary is None or not primary.has_redirect) and bool(dex.redirectors) and rng.random() < 0.60
        if want_redir:
            r_cands = [e for e in dex.redirectors if e.base_species not in used_base]
            if r_cands:
                r_pick = rng.choices(r_cands, weights=[e.weight for e in r_cands], k=1)[0]
                used_base.add(r_pick.base_species)
                red_mv = "followme" if "followme" in r_pick.moves else "ragepowder"
                r_forced = (red_mv, "trickroom") if (r_pick.has_trick_room and rng.random() < 0.5) else (red_mv,)
                chosen.append((r_pick, {
                    "force_moves": r_forced,
                    "trick_room": True,
                    "prefer_ability_set": _TR_SETTER_ABILITIES,
                    "prefer_items": tr_setter_items,
                }))
        else:
            _try_pick(
                dex.fakeout_pivots or dex.support_mons,
                {
                    "force_moves": ("fakeout",),
                    "trick_room": True,
                    "prefer_ability_set": frozenset({"intimidate", "psychicsurge", "innerfocus"}),
                    "prefer_items": ("Safety Goggles", "Sitrus Berry", "Covert Cloak", "Rocky Helmet", "Mental Herb"),
                },
            )
        # 3. Secondary Trick Room setter (60% of Hard TR teams carry two setters)
        if rng.random() < 0.60:
            _try_pick(
                dex.tr_setters,
                {
                    "force_moves": ("trickroom",),
                    "trick_room": True,
                    "prefer_ability_set": _TR_SETTER_ABILITIES,
                    "prefer_items": tr_setter_items,
                },
                weight_fn=_tr_setter_w,
            )
        # 4. Two min-Speed Trick Room sweepers (Brave/Quiet 0-Spe-SP)
        for _ in range(2):
            _try_pick(
                dex.tr_sweepers,
                {"trick_room": True, "force_min_speed": True},
                weight_fn=_tr_sweeper_w,
            )
    elif arch == "tailwind":
        _try_pick(dex.tw_setters, {"force_move": "tailwind"})
        _try_pick(dex.mega_mons, {"allow_mega": True})
        _try_pick(dex.support_mons, {})
    else:  # balanced goodstuffs
        _try_pick(dex.mega_mons, {"allow_mega": True})
        _try_pick(dex.support_mons, {})

    # Optional Beat Up + Justified (Whimsicott + Terrakion/Cobalion/Virizion) Reg M-D synergy
    if (
        arch not in ("perishtrap", "trickroom")
        and len(chosen) < 6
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
        if arch == "perishtrap":
            chosen.append((pick, {"allow_mega": False, "protect_prob": 0.88}))
        else:
            chosen.append((pick, {"trick_room": arch == "trickroom" and pick.base_stats["spe"] <= 70}))

    # Cap Mega Stones to 1-2 per team so teams mirror real Champions Reg M rosters
    # (Perish Trap reserves the sole Mega slot for Shadow Tag Mega Gengar).
    mega_budget = 1 if arch == "perishtrap" else rng.choices((1, 2), weights=(0.75, 0.25), k=1)[0]
    megas_used = 0
    used_items: set[str] = set()
    team: list[dict[str, Any]] = []
    for entry, kw in chosen:
        can_mega = bool(kw.get("allow_mega", True)) and megas_used < mega_budget
        mon = _synthesize_vgc_mon(
            entry, dex, rng, used_items,
            allow_mega=can_mega,
            force_mega=bool(kw.get("force_mega", False)),
            prefer_mega_ability=kw.get("prefer_mega_ability"),
            trick_room=bool(kw.get("trick_room", False)),
            force_min_speed=bool(kw.get("force_min_speed", False)),
            force_move=kw.get("force_move"),
            force_moves=tuple(kw.get("force_moves") or ()),
            prefer_ability_set=kw.get("prefer_ability_set"),
            prefer_items=tuple(kw.get("prefer_items") or ()),
            protect_prob=kw.get("protect_prob"),
        )
        if any(mon["item"] == ms[0] for ms in entry.mega_stones):
            megas_used += 1
        team.append(mon)
    rng.shuffle(team)
    return team, arch


def generate_vgc_team(rng: random.Random, *, archetype: str | None = None) -> list[dict[str, Any]]:
    """Generate one competitive-grade, Pokédex-legal 6-Pokémon VGC Doubles team spanning all
    legal Champions species and Mega Stones (Species Clause, Item Clause, 4 moves, 66-SP spreads)."""
    return generate_vgc_team_with_archetype(rng, archetype=archetype)[0]


def classify_team_archetype(team: list[dict[str, Any]]) -> str | None:
    """Heuristically classify a static/JSON team into a specialist archetype (`'perishtrap'`,
    `'trickroom'`, or `None`) so masked specialist KL also covers real tournament teams."""
    perish_cnt = 0
    has_trapper = False
    tr_cnt = 0
    minus_spe_cnt = 0
    for mon in team:
        mvs = {_norm_id(m) for m in (mon.get("moves") or ())}
        ab = _norm_id(mon.get("ability"))
        item = _norm_id(mon.get("item"))
        nat = _norm_id(mon.get("nature"))
        if "perishsong" in mvs:
            perish_cnt += 1
        if ab == "shadowtag" or item == "gengarite":
            has_trapper = True
        if "trickroom" in mvs:
            tr_cnt += 1
        if nat in _TR_MINUS_SPEED_NATURES:
            minus_spe_cnt += 1
    if perish_cnt >= 1 and (has_trapper or perish_cnt >= 2):
        return "perishtrap"
    if tr_cnt >= 1 and (tr_cnt >= 2 or minus_spe_cnt >= 2):
        return "trickroom"
    return None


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


def is_ots_only_pool(path: Path) -> bool:
    """Return True if a JSON team pool is flagged `ots_only: true` (synthetic spreads)."""
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return isinstance(data, dict) and bool(data.get("ots_only"))


def _normalize_sp_budget(evs: dict[str, int], rng: random.Random, *, zero_spe: bool = False) -> dict[str, int]:
    """Clamp each stat to 0..32 and adjust total SP to exactly 66."""
    cur = {s: max(0, min(MAX_STAT_POINTS, int(evs.get(s, 0)))) for s in STATS}
    if zero_spe:
        cur["spe"] = 0
    total = sum(cur.values())
    if total > MAX_TOTAL_POINTS:
        scale = MAX_TOTAL_POINTS / total
        cur = {s: int(v * scale) for s, v in cur.items()}
        if zero_spe:
            cur["spe"] = 0
        total = sum(cur.values())
    # Top up any leftover SP (up to 66) into bulk/active stats
    rem = MAX_TOTAL_POINTS - total
    if rem > 0:
        order = ["hp", "def", "spd", "atk", "spa"] if zero_spe else ["hp", "spe", "def", "spd", "atk", "spa"]
        # Prefer stats that already have investment first, then bulk
        active = [s for s in order if cur[s] > 0 and cur[s] < MAX_STAT_POINTS]
        fallback = [s for s in order if s not in active and cur[s] < MAX_STAT_POINTS]
        rng.shuffle(fallback)
        for s in active + fallback:
            if rem <= 0:
                break
            add = min(rem, MAX_STAT_POINTS - cur[s])
            cur[s] += add
            rem -= add
    return cur


def _jitter_ots_sp(evs: dict[str, int], rng: random.Random, *, zero_spe: bool = False, sigma: float = 3.0) -> dict[str, int]:
    """Apply small Champions SP jitter while preserving zero-Speed Trick Room spreads."""
    out = dict(evs)
    for s in STATS:
        if zero_spe and s == "spe":
            out[s] = 0
            continue
        if out[s] > 0 or (s in ("hp", "def", "spd") and rng.random() < 0.35):
            out[s] = max(0, min(MAX_STAT_POINTS, out[s] + int(round(rng.gauss(0.0, sigma)))))
    return _normalize_sp_budget(out, rng, zero_spe=zero_spe)


def resample_ots_spreads(
    team: list[dict[str, Any]],
    rng: random.Random,
    *,
    preserve_nature: bool = True,
) -> list[dict[str, Any]]:
    """Resample plausible Champions 66-SP spreads (and missing natures) for an Open Team Sheet
    while keeping species, items, abilities, moves, and known natures intact."""
    out = copy.deepcopy(team)
    team_has_tr = any(
        _norm_id(mv) == "trickroom" for mon in out for mv in (mon.get("moves") or ())
    )
    try:
        dex = _vgc_dex()
    except OSError:
        dex = None

    for mon in out:
        sp = _get_species(str(mon.get("species") or mon.get("name") or ""))
        base = (sp or {}).get("baseStats") or {"hp": 80, "atk": 85, "def": 80, "spa": 85, "spd": 80, "spe": 80}
        atk_b, spa_b, spe_b = int(base["atk"]), int(base["spa"]), int(base["spe"])
        item_id = _norm_id(mon.get("item"))
        mvs = [_norm_id(m) for m in (mon.get("moves") or ())]

        # Infer attacking profile from moves when dex metadata is available, else base stats
        phys_cnt = spec_cnt = stat_cnt = 0
        if dex is not None:
            for mid in mvs:
                meta = dex.moves_meta.get(mid)
                if meta is None:
                    continue
                cat = meta.get("category")
                if cat == "Physical":
                    phys_cnt += 1
                elif cat == "Special":
                    spec_cnt += 1
                else:
                    stat_cnt += 1
        if phys_cnt > spec_cnt:
            off_stat = "atk"
        elif spec_cnt > phys_cnt:
            off_stat = "spa"
        else:
            off_stat = "atk" if atk_b >= spa_b else "spa"

        nature = str(mon.get("nature") or "").strip()
        if not preserve_nature or nature not in _NATURE_MODS:
            # Infer a plausible nature from role + team context
            if team_has_tr and spe_b <= 65:
                if stat_cnt >= 3 and max(atk_b, spa_b) < 95:
                    nature = rng.choice(("Relaxed", "Sassy"))
                else:
                    nature = "Brave" if off_stat == "atk" else "Quiet"
            elif stat_cnt >= 3 and max(atk_b, spa_b) < 95:
                nature = rng.choice(("Bold", "Calm", "Impish", "Careful", "Timid"))
            elif spe_b >= 80 or item_id in ("choicescarf", "focussash"):
                nature = rng.choice(("Jolly", "Adamant")) if off_stat == "atk" else rng.choice(("Timid", "Modest"))
            else:
                nature = "Adamant" if off_stat == "atk" else "Modest"
            mon["nature"] = nature

        plus_stat, minus_stat = _NATURE_MODS.get(nature, (None, None))
        if plus_stat in ("atk", "spa"):
            off_stat = plus_stat
        is_tr_slow = (minus_stat == "spe") or (team_has_tr and spe_b <= 55 and plus_stat != "spe")
        is_pure_support = (plus_stat in ("def", "spd")) or (stat_cnt >= 3 and item_id not in ("choiceband", "choicespecs", "lifeorb"))
        is_fast_item = item_id in ("choicescarf", "focussash")
        is_bulk_item = item_id in ("assaultvest", "leftovers", "sitrusberry", "rockyhelmet", "safetygoggles", "covertcloak", "mentalherb", "ejectbutton", "lightclay")

        evs = {s: 0 for s in STATS}
        if is_tr_slow:
            if is_pure_support:
                evs["hp"] = 32
                d_sp = rng.choice((12, 16, 20, 24, 28))
                evs["def"] = d_sp
                evs["spd"] = 34 - d_sp
            else:
                evs["hp"] = rng.choice((28, 30, 32))
                evs[off_stat] = 32
                rem = MAX_TOTAL_POINTS - evs["hp"] - 32
                evs[rng.choice(("def", "spd"))] = rem
            evs = _jitter_ots_sp(evs, rng, zero_spe=True, sigma=2.5)
        elif plus_stat == "spe" or is_fast_item:
            if is_pure_support and rng.random() < 0.55:
                evs["hp"] = rng.choice((20, 24, 28, 32))
                evs["spe"] = rng.choice((24, 28, 32))
                rem = max(0, MAX_TOTAL_POINTS - evs["hp"] - evs["spe"])
                evs[rng.choice(("def", "spd"))] = rem
            elif rng.random() < 0.65:
                # Classic fast 32/32/2 offensive spread
                evs[off_stat] = 32
                evs["spe"] = 32
                evs[rng.choice(("hp", "def", "spd"))] = 2
            else:
                # Bulky fast offensive spread (speed creep + survivability)
                evs["spe"] = rng.choice((24, 28, 32))
                evs[off_stat] = rng.choice((20, 24, 28, 32))
                rem = max(0, MAX_TOTAL_POINTS - evs["spe"] - evs[off_stat])
                evs["hp"] = min(32, rem)
            evs = _jitter_ots_sp(evs, rng, zero_spe=False, sigma=2.5)
        elif is_pure_support:
            evs["hp"] = rng.choice((28, 32))
            spe_sp = rng.choice((0, 2, 4, 8, 12)) if spe_b >= 60 else rng.choice((0, 2))
            evs["spe"] = spe_sp
            rem = MAX_TOTAL_POINTS - evs["hp"] - spe_sp
            d_frac = rng.uniform(0.25, 0.75)
            evs["def"] = min(32, int(round(rem * d_frac)))
            evs["spd"] = max(0, min(32, rem - evs["def"]))
            evs = _jitter_ots_sp(evs, rng, zero_spe=False, sigma=3.0)
        else:
            # Offensive nature (Adamant/Modest/neutral) — mix of fast 32/32/2 and bulky VGC spreads
            roll = rng.random()
            if roll < (0.20 if is_bulk_item else 0.40) and spe_b >= 70:
                evs[off_stat] = 32
                evs["spe"] = 32
                evs["hp"] = 2
            elif roll < 0.78:
                hp_sp = rng.choice((16, 20, 24, 28, 32))
                off_sp = rng.choice((24, 28, 32))
                evs["hp"] = hp_sp
                evs[off_stat] = off_sp
                rem = max(0, MAX_TOTAL_POINTS - hp_sp - off_sp)
                if spe_b >= 60 and rem > 0:
                    spe_sp = rng.randint(0, min(rem, 24))
                    evs["spe"] = spe_sp
                    rem -= spe_sp
                if rem > 0:
                    evs[rng.choice(("def", "spd"))] = rem
            else:
                # Very bulky Assault Vest / setup attacker spread
                evs["hp"] = rng.choice((24, 28, 32))
                evs[off_stat] = rng.choice((16, 20, 24))
                rem = MAX_TOTAL_POINTS - evs["hp"] - evs[off_stat]
                evs["def"] = min(32, rem // 2)
                evs["spd"] = max(0, min(32, rem - evs["def"]))
            evs = _jitter_ots_sp(evs, rng, zero_spe=False, sigma=3.0)

        mon["evs"] = evs
        mon["ivs"] = {s: 31 for s in STATS}
        mon["level"] = 50
    return out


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


@lru_cache(maxsize=1)
def _mega_stone_ids() -> frozenset[str]:
    """Normalized item IDs of all Mega Stones in the active regulation's `items.json`."""
    reg_dir = active_regulation_dir()
    if reg_dir is not None and (reg_dir / "items.json").is_file():
        try:
            rows = json.loads((reg_dir / "items.json").read_text(encoding="utf-8"))
            return frozenset(
                _norm_id(r.get("id") or r.get("name"))
                for r in rows
                if isinstance(r, dict) and r.get("megaStone")
            )
        except Exception:
            pass
    return frozenset()


def is_mega_stone_name(item: str | None) -> bool:
    """Return True iff `item` is a Mega Stone (avoiding false positives like White Herb / Eviolite)."""
    n = _norm_id(item)
    if not n:
        return False
    known = _mega_stone_ids()
    if known:
        return n in known
    if n in ("eviolite", "whiteherb", "lightclay", "miracleseed"):
        return False
    return n.endswith("ite") or n.endswith("itex") or n.endswith("itey") or n.endswith("itez")


def _mutate_evs(evs: dict | None, rng: random.Random, *, zero_spe: bool = False) -> dict[str, int]:
    cur = {k: int((evs or {}).get(k, 0)) for k in STATS}
    for k in STATS:
        if zero_spe and k == "spe":
            cur[k] = 0
            continue
        cur[k] = max(0, min(MAX_STAT_POINTS, cur[k] + int(round(rng.gauss(0, 4)))))
    total = sum(cur.values())
    if total > MAX_TOTAL_POINTS:
        scale = MAX_TOTAL_POINTS / total
        cur = {k: int(v * scale) for k, v in cur.items()}
        if zero_spe:
            cur["spe"] = 0
    return cur


def mutate_team(team: list[dict], rng: random.Random, items: list[str], abilities: list[str],
                moves: list[str], swap_prob: float = 0.08) -> list[dict]:
    """Return a Nessie-style mutated copy of `team` (perturbed stat points + occasional
    ability, move and non-Mega-stone item swaps)."""
    out = copy.deepcopy(team)
    non_mega_items = [it for it in items if not is_mega_stone_name(it)]
    for mon in out:
        nat = str(mon.get("nature") or "")
        evs_in = mon.get("evs") or {}
        zero_spe = (_NATURE_MODS.get(nat, (None, None))[1] == "spe") and int(evs_in.get("spe", 0)) == 0
        mon["evs"] = _mutate_evs(evs_in, rng, zero_spe=zero_spe)
        # Keep Mega Stones intact so Mega-capable tournament sets keep exercising Mega Evolution,
        # and avoid assigning useless Mega Stones to non-Mega Pokémon.
        item = mon.get("item") or ""
        if non_mega_items and not is_mega_stone_name(item) and rng.random() < swap_prob:
            mon["item"] = rng.choice(non_mega_items)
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


def build_team_list(
    spec: str,
    rng: random.Random,
    *,
    mutate_frac: float = 0.0,
    pool_size: int = 2048,
    meta_frac: float = 0.7,
    swap_prob: float = 0.08,
    materialize_random: bool = False,
) -> tuple[list[list[dict]] | None, list[str | None], set[str]]:
    """Build a list of teams, their aligned archetype tags (`None` or archetype name), and
    the set of species names in them. Returns `(None, [], set())` only when `spec == 'random'`,
    `mutate_frac <= 0`, and `materialize_random=False`."""
    unique_exact = False
    is_vgc_synth = False
    vgc_arch = parse_vgc_archetype_spec(spec)
    base_archs: list[str | None] | None = None

    if spec == "random":
        if mutate_frac <= 0 and not materialize_random:
            return None, [], set()
        base = [ppk_py.random_team(random_seed(rng), fast=True) for _ in range(pool_size)]
        weights = [1.0] * len(base)
        base_archs = [None] * len(base)
        unique_exact = True
    elif vgc_arch is not None:
        base = [generate_vgc_team(rng, archetype=vgc_arch) for _ in range(pool_size)]
        weights = [1.0] * len(base)
        base_archs = [vgc_arch] * len(base)
        unique_exact = True
        is_vgc_synth = True
    elif spec == "vgc":
        pairs = [generate_vgc_team_with_archetype(rng) for _ in range(pool_size)]
        base = [t for t, _ in pairs]
        base_archs = [a for _, a in pairs]
        weights = [1.0] * len(base)
        unique_exact = True
        is_vgc_synth = True
    elif spec == "meta":
        base, weights = load_teams_json(active_meta_pool_path())
        base_archs = [classify_team_archetype(t) for t in base]
    elif spec == "meta_mc":
        base, weights = load_teams_json(META_POOL_PATH)
        base_archs = [classify_team_archetype(t) for t in base]
    elif spec == "meta_md":
        base, weights = load_teams_json(REGMD_META_POOL_PATH)
        base_archs = [classify_team_archetype(t) for t in base]
    elif spec == "limitless":
        lim_t, lim_w = load_teams_json(LIMITLESS_REGMD_POOL_PATH)
        lim_w_temp = [w ** 0.6 for w in lim_w]
        lim_exp = (expand_weighted(lim_t, lim_w_temp, pool_size, rng) if pool_size >= len(lim_t)
                   else rng.choices(lim_t, weights=lim_w_temp, k=pool_size))
        # Resample Champions 66-SP spreads on every drawn Limitless OTS team when mutating/training
        base = [resample_ots_spreads(t, rng) for t in lim_exp] if mutate_frac > 0 else lim_exp
        base_archs = [classify_team_archetype(t) for t in base]
        weights = [1.0] * len(base)
        unique_exact = True
        is_vgc_synth = True
    elif spec == "mix":
        meta, meta_w = load_teams_json(active_meta_pool_path())
        n_meta = max(1, min(pool_size - 1, int(round(pool_size * meta_frac)))) if pool_size > 1 else 1
        meta_expanded = (expand_weighted(meta, meta_w, n_meta, rng) if n_meta >= len(meta)
                         else rng.choices(meta, weights=meta_w, k=n_meta))
        rand_teams = [ppk_py.random_team(random_seed(rng), fast=True) for _ in range(pool_size - len(meta_expanded))]
        base = meta_expanded + rand_teams
        base_archs = [classify_team_archetype(t) for t in meta_expanded] + [None] * len(rand_teams)
        weights = [1.0] * len(base)
        unique_exact = True
    elif spec == "vgc_mix":
        n_meta = max(1, min(pool_size - 1, int(round(pool_size * meta_frac)))) if pool_size > 1 else 1
        active_meta = active_meta_pool_path()
        if active_meta == REGMD_META_POOL_PATH:
            # Blend real Reg M-D ladder meta (real spreads) + Limitless Reg M-D tournament OTS
            # (with spreads resampled on every pool refresh) + optional classic Reg M-C Regional OTS.
            md_t, md_w = load_teams_json(REGMD_META_POOL_PATH)
            md_w_temp = [w ** 0.6 for w in md_w]
            has_limitless = LIMITLESS_REGMD_POOL_PATH.is_file()
            mc_t: list[list[dict]] = []
            mc_w: list[float] = []
            if META_POOL_PATH.is_file():
                try:
                    mc_t, mc_w = load_teams_json(META_POOL_PATH)
                except OSError:
                    mc_t, mc_w = [], []
            has_mc = bool(mc_t)
            if has_limitless and has_mc:
                f_md, f_lim = 0.45, 0.35
            elif has_limitless:
                f_md, f_lim = 0.55, 0.45
            elif has_mc:
                f_md, f_lim = 0.75, 0.0
            else:
                f_md, f_lim = 1.0, 0.0
            n_md = max(1, int(round(n_meta * f_md)))
            n_lim = max(1, int(round(n_meta * f_lim))) if (f_lim > 0 and n_meta >= 3) else 0
            n_mc = max(0, n_meta - n_md - n_lim) if has_mc else 0
            if not has_mc and n_md + n_lim < n_meta:
                n_md += n_meta - (n_md + n_lim)
            md_exp = (expand_weighted(md_t, md_w_temp, n_md, rng) if n_md >= len(md_t)
                      else rng.choices(md_t, weights=md_w_temp, k=n_md))
            if has_limitless and n_lim > 0:
                lim_t, lim_w = load_teams_json(LIMITLESS_REGMD_POOL_PATH)
                lim_w_temp = [w ** 0.6 for w in lim_w]
                lim_raw = (expand_weighted(lim_t, lim_w_temp, n_lim, rng) if n_lim >= len(lim_t)
                           else rng.choices(lim_t, weights=lim_w_temp, k=n_lim))
                # Always resample spreads on Limitless OTS teams during training so the
                # policy covers spread uncertainty while preserving real tournament OTS sets.
                lim_exp = [resample_ots_spreads(t, rng) for t in lim_raw]
            else:
                lim_exp = []
            mc_exp = (expand_weighted(mc_t, mc_w, n_mc, rng) if (has_mc and n_mc >= len(mc_t))
                      else (rng.choices(mc_t, weights=mc_w, k=n_mc) if (has_mc and n_mc > 0) else []))
            meta_expanded = md_exp + lim_exp + mc_exp
        else:
            meta, meta_w = load_teams_json(active_meta)
            meta_expanded = (expand_weighted(meta, meta_w, n_meta, rng) if n_meta >= len(meta)
                             else rng.choices(meta, weights=meta_w, k=n_meta))
        synth_pairs = [generate_vgc_team_with_archetype(rng) for _ in range(pool_size - len(meta_expanded))]
        base = meta_expanded + [t for t, _ in synth_pairs]
        base_archs = [classify_team_archetype(t) for t in meta_expanded] + [a for _, a in synth_pairs]
        weights = [1.0] * len(base)
        unique_exact = True
        is_vgc_synth = True
    else:
        spec_path = Path(spec)
        base, weights = load_teams_json(spec_path)
        if mutate_frac > 0 and is_ots_only_pool(spec_path):
            w_temp = [w ** 0.6 for w in weights]
            drawn = (expand_weighted(base, w_temp, pool_size, rng) if pool_size >= len(base)
                     else rng.choices(base, weights=w_temp, k=pool_size))
            base = [resample_ots_spreads(t, rng) for t in drawn]
            weights = [1.0] * len(base)
            unique_exact = True
            is_vgc_synth = True
        base_archs = [classify_team_archetype(t) for t in base]

    assert base_archs is not None and len(base_archs) == len(base)
    items, abilities, moves, species = _pool_vocab(base)
    n_mut = int(round(pool_size * mutate_frac)) if mutate_frac > 0 else 0
    n_clean = max(0, pool_size - n_mut)
    tagged_base = list(zip(base, base_archs))
    if unique_exact and len(tagged_base) == pool_size:
        # Preserve 100% of freshly generated teams without lossy with-replacement draws.
        order = list(tagged_base)
        rng.shuffle(order)
        clean_pairs = order[:n_clean]
        mut_sources = order[n_clean:]
    else:
        if n_clean == 0:
            clean_pairs = []
        elif n_clean >= len(tagged_base):
            clean_pairs = list(tagged_base)
            extra = n_clean - len(clean_pairs)
            if extra > 0:
                clean_pairs.extend(rng.choices(tagged_base, weights=weights, k=extra))
        else:
            clean_pairs = rng.choices(tagged_base, weights=weights, k=n_clean)
        mut_sources = rng.choices(tagged_base, weights=weights, k=n_mut) if n_mut > 0 else []

    teams = [t for t, _ in clean_pairs]
    team_archs = [a for _, a in clean_pairs]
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
        for src, src_arch in mut_sources:
            teams.append(mutate_team(src, rng, items, abilities, moves, swap_prob=eff_swap))
            team_archs.append(src_arch)
    return teams, team_archs, species


def build_team_pool(spec: str, rng: random.Random, *, mutate_frac: float = 0.0,
                    pool_size: int = 2048, meta_frac: float = 0.7,
                    swap_prob: float = 0.08) -> tuple[ppk_py.TeamPool | None, set[str]]:
    """Build a `TeamPool` (or `None` for pure engine `"random"`) and the set of species
    names in it (for R05 `species_overrides`).

    Supported specs: `"random"`, `"meta"`, `"meta_mc"`, `"meta_md"`, `"limitless"`, `"mix"`,
    `"vgc"`, `"vgc:<archetype>"` (e.g. `"vgc:perishtrap"`, `"vgc:trickroom"`), `"vgc_mix"`,
    or a JSON team pool path.
    """
    teams, _, species = build_team_list(
        spec, rng, mutate_frac=mutate_frac, pool_size=pool_size,
        meta_frac=meta_frac, swap_prob=swap_prob,
    )
    if teams is None:
        return None, species
    return ppk_py.TeamPool(teams), species


def build_archetype_team_pool(
    base_spec: str,
    archetypes: Sequence[str],
    rng: random.Random,
    *,
    pool_size: int = 2048,
    archetype_pool_size: int = 1024,
    mutate_frac: float = 0.0,
    meta_frac: float = 0.7,
    swap_prob: float = 0.08,
) -> tuple[ppk_py.TeamPool, dict[str | None, tuple[int, int]], list[str | None], set[str]]:
    """Pack a base team pool plus one pure `vgc:<archetype>` slice per requested archetype
    into a single shared `ppk_py.TeamPool`.

    Returns `(team_pool, slices, team_archetypes, all_species)` where:
    - `slices[None] = (0, n_base)` is the general pool drawn by normal players,
    - `slices[arch] = (start, end)` is the pure archetype slice drawn by pinned specialists,
    - `team_archetypes[idx]` records the archetype label of team `idx` across the whole pool
      (including matching archetype teams naturally present inside `base_spec`).
    """
    base_teams, base_archs, all_species = build_team_list(
        base_spec, rng, mutate_frac=mutate_frac, pool_size=pool_size,
        meta_frac=meta_frac, swap_prob=swap_prob, materialize_random=True,
    )
    assert base_teams is not None and len(base_teams) > 0
    all_teams = list(base_teams)
    all_archs = list(base_archs)
    slices: dict[str | None, tuple[int, int]] = {None: (0, len(all_teams))}
    seen: set[str] = set()
    for arch in archetypes:
        if not arch or arch in seen:
            continue
        seen.add(arch)
        a_teams, a_archs, a_species = build_team_list(
            f"vgc:{arch}", rng, mutate_frac=mutate_frac, pool_size=archetype_pool_size,
            meta_frac=meta_frac, swap_prob=swap_prob,
        )
        assert a_teams is not None and len(a_teams) > 0
        start = len(all_teams)
        all_teams.extend(a_teams)
        all_archs.extend(a_archs)
        slices[arch] = (start, len(all_teams))
        all_species |= a_species
    return ppk_py.TeamPool(all_teams), slices, all_archs, all_species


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
