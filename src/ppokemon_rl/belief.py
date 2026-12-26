"""100% honest Open Team Sheet (OTS) Bayesian belief tracker for opponent SP spreads.

In Pokémon Champions (Regulation M-C), players know the opponent's 6 Pokémon species, items,
abilities, and moves (OTS), while their hidden Stat Points (SPs: 0..32 per stat, total <= 66)
and nature (+10% / -10%) are private.

`SpreadBeliefTracker` maintains a calibrated posterior distribution over a structured pool of
competitive Champions spreads for each of the 6 opposing Pokémon using ONLY public information:

1. **OTS Item / Move / Base-Stat Prior (Turn 0):**
   - Infers physical vs. special vs. mixed vs. support profile from the Pokémon's 4 public moves
     (e.g., recognizing special-attacking Garchompite Z despite higher base Attack).
   - Conditions prior weights on public items (`Choice Scarf`, `Focus Sash`, `Choice Band/Specs`,
     `Life Orb`, `Assault Vest`, `Leftovers`, `Sitrus Berry`, Mega stones, etc.), speed-doubling
     abilities, and whether the opposing 6-mon OTS contains `Trick Room`.
2. **Exact Move-Order Updates (Turn-by-Turn via R17 `history`):**
   - Extracts chronological move executions from the engine's public `history[16, 5]` event ring.
   - For every clean same-priority cross-side pair `(A acted before B)`, evaluates each candidate
     spread's exact Champions Level-50 effective Speed (`floor((base + 20 + sp) * nat)` with
     boosts, Scarf, Tailwind, Trick Room, paralysis, weather/terrain abilities, and Unburden)
     and downweights spreads inconsistent with observed turn order.
3. **Damage-Range Filtering (Turn-by-Turn via Public HP Deltas):**
   - On clean single-hit attributions (defender survived, no healing/recoil/residual ambiguity),
     scores candidate offensive spreads against our exact integer HP drop and candidate defensive
     spreads against the opponent's public Showdown HP% drop using the Champions Level-50 damage
     formula with soft crit tolerance and a safety floor.

Never calls `env.omniscient_state()` or inspects hidden opponent EVs/natures/stats.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
import ppk_py

from .structured import FIELD_DIM, HISTORY_COLS, HISTORY_LEN, MON_FEATS, MON_IDS, MON_ROWS

_STATS = ("hp", "atk", "def", "spa", "spd", "spe")
_STAT_IDX = {s: i for i, s in enumerate(_STATS)}

# Event kind codes in `ppk_py` R17 public event ring (`event_ring.rs`).
_EV_MOVE = 1
_EV_SWITCH_IN = 2
_EV_FAINT = 3
_EV_MEGA = 4
_EV_WEATHER = 5
_EV_TERRAIN = 6
_EV_PSEUDO_WEATHER = 7
_EV_SIDE_CONDITION = 8
_EV_STATUS = 9
_EV_ITEM = 10
_EV_ABILITY = 11

# `TargetKind` enum values (`dex.rs`) for spread moves.
_TGT_ALL_ADJACENT = 8
_TGT_ALL_ADJACENT_FOES = 9
_SPREAD_TARGETS = (_TGT_ALL_ADJACENT, _TGT_ALL_ADJACENT_FOES)

# Canonical single-type moves to recover `dex_tables()` type one-hot indices dynamically.
_TYPE_PROBE_MOVES = (
    ("Normal", "tackle"),
    ("Fire", "flamethrower"),
    ("Water", "surf"),
    ("Electric", "thunderbolt"),
    ("Grass", "energyball"),
    ("Ice", "icebeam"),
    ("Fighting", "closecombat"),
    ("Poison", "sludgebomb"),
    ("Ground", "earthquake"),
    ("Flying", "airslash"),
    ("Psychic", "psychic"),
    ("Bug", "bugbuzz"),
    ("Rock", "rockslide"),
    ("Ghost", "shadowball"),
    ("Dragon", "dragonclaw"),
    ("Dark", "darkpulse"),
    ("Steel", "ironhead"),
    ("Fairy", "moonblast"),
)

# Gen 9 / Champions 18-type effectiveness chart (attacking_type -> {defending_type: mult}).
_TYPE_CHART: dict[str, dict[str, float]] = {
    "Normal": {"Rock": 0.5, "Ghost": 0.0, "Steel": 0.5},
    "Fire": {"Fire": 0.5, "Water": 0.5, "Grass": 2.0, "Ice": 2.0, "Bug": 2.0, "Rock": 0.5, "Dragon": 0.5, "Steel": 2.0},
    "Water": {"Fire": 2.0, "Water": 0.5, "Grass": 0.5, "Ground": 2.0, "Rock": 2.0, "Dragon": 0.5},
    "Electric": {"Water": 2.0, "Electric": 0.5, "Grass": 0.5, "Ground": 0.0, "Flying": 2.0, "Dragon": 0.5},
    "Grass": {"Fire": 0.5, "Water": 2.0, "Grass": 0.5, "Poison": 0.5, "Ground": 2.0, "Flying": 0.5, "Bug": 0.5, "Rock": 2.0, "Dragon": 0.5, "Steel": 0.5},
    "Ice": {"Fire": 0.5, "Water": 0.5, "Grass": 2.0, "Ice": 0.5, "Ground": 2.0, "Flying": 2.0, "Dragon": 2.0, "Steel": 0.5},
    "Fighting": {"Normal": 2.0, "Ice": 2.0, "Poison": 0.5, "Flying": 0.5, "Psychic": 0.5, "Bug": 0.5, "Rock": 2.0, "Ghost": 0.0, "Dark": 2.0, "Steel": 2.0, "Fairy": 0.5},
    "Poison": {"Grass": 2.0, "Poison": 0.5, "Ground": 0.5, "Rock": 0.5, "Ghost": 0.5, "Steel": 0.0, "Fairy": 2.0},
    "Ground": {"Fire": 2.0, "Electric": 2.0, "Grass": 0.5, "Poison": 2.0, "Flying": 0.0, "Bug": 0.5, "Rock": 2.0, "Steel": 2.0},
    "Flying": {"Electric": 0.5, "Grass": 2.0, "Fighting": 2.0, "Bug": 2.0, "Rock": 0.5, "Steel": 0.5},
    "Psychic": {"Fighting": 2.0, "Poison": 2.0, "Psychic": 0.5, "Dark": 0.0, "Steel": 0.5},
    "Bug": {"Fire": 0.5, "Grass": 2.0, "Fighting": 0.5, "Poison": 0.5, "Flying": 0.5, "Psychic": 2.0, "Ghost": 0.5, "Dark": 2.0, "Steel": 0.5, "Fairy": 0.5},
    "Rock": {"Fire": 2.0, "Ice": 2.0, "Fighting": 0.5, "Ground": 0.5, "Flying": 2.0, "Bug": 2.0, "Steel": 0.5},
    "Ghost": {"Normal": 0.0, "Psychic": 2.0, "Ghost": 2.0, "Dark": 0.5},
    "Dragon": {"Dragon": 2.0, "Steel": 0.5, "Fairy": 0.0},
    "Dark": {"Fighting": 0.5, "Psychic": 2.0, "Ghost": 2.0, "Dark": 0.5, "Fairy": 0.5},
    "Steel": {"Fire": 0.5, "Water": 0.5, "Electric": 0.5, "Ice": 2.0, "Rock": 2.0, "Steel": 0.5, "Fairy": 2.0},
    "Fairy": {"Fire": 0.5, "Fighting": 2.0, "Poison": 0.5, "Dragon": 2.0, "Dark": 2.0, "Steel": 0.5},
}

# Public OTS item classes
_OFFENSIVE_CHOICE_ITEMS = {"choiceband", "choicespecs"}
_FAST_OFFENSE_ITEMS = {"choicescarf", "focussash"}
_DAMAGE_BOOST_ITEMS = {
    "lifeorb", "expertbelt", "muscleband", "wiseglasses", "metronome",
    "miracleseed", "charcoal", "mysticwater", "magnet", "nevermeltice",
    "blackbelt", "poisonbarb", "softsand", "sharpbeak", "twistedspoon",
    "silverpowder", "hardstone", "spelltag", "dragonfang", "blackglasses",
    "metalcoat", "silkscarf", "fairyfeather", "loadeddice", "clearamulet",
    "boosterenergy", "throatspray", "weaknesspolicy", "powerherb", "whiteherb",
}
_BULKY_ITEMS = {
    "leftovers", "sitrusberry", "assaultvest", "lightclay", "rockyhelmet",
    "eviolite", "covertcloak", "mentalherb", "safetygoggles", "aguavberry",
    "figyberry", "iapapaberry", "magoberry", "wikiberry", "blacksludge",
    "heavydutyboots", "airballoon", "redcard", "ejectbutton", "ejectpack",
    "widelens", "roomservice", "ironball",
}
_TYPE_BOOST_ITEM_MAP: dict[str, str] = {
    "silkscarf": "Normal", "charcoal": "Fire", "mysticwater": "Water",
    "magnet": "Electric", "miracleseed": "Grass", "nevermeltice": "Ice",
    "blackbelt": "Fighting", "poisonbarb": "Poison", "softsand": "Ground",
    "sharpbeak": "Flying", "twistedspoon": "Psychic", "silverpowder": "Bug",
    "hardstone": "Rock", "spelltag": "Ghost", "dragonfang": "Dragon",
    "blackglasses": "Dark", "metalcoat": "Steel", "fairyfeather": "Fairy",
}
_WEIRD_SPEED_ITEMS = {"quickclaw", "custapberry", "laggingtail", "fullincense"}
_WEIRD_SPEED_ABILITIES = {"stall", "myceliummight", "dancer", "protosynthesis", "quarkdrive"}
# Moves that alter OTHER mons' turn order mid-turn (subsequent move pairs in the same turn are dirty).
# Self-speed boosts (Quiver Dance, Dragon Dance, etc.) execute at the user's start-of-turn speed and
# only affect subsequent turns, so they do NOT invalidate the current turn's move-order comparison!
_TURN_ORDER_DISRUPT_MOVES = {
    "afteryou", "quash", "trickroom", "tailwind", "icywind", "electroweb",
    "rocktomb", "bulldoze", "stringshot", "scaryface", "cottonspore",
    "thunderwave", "glare", "stunspore", "nuzzle", "stickyweb", "pledge",
}
_SPEED_DISRUPT_MOVES = _TURN_ORDER_DISRUPT_MOVES | {
    "quiverdance", "dragondance", "agility", "rockpolish", "autotomize",
    "shellsmash", "shiftgear", "flamecharge", "scaleshot", "trailblaze",
    "rapidspin", "esperwing", "aurawheel", "victorydance", "tidyup",
}
_SUPPORT_MOVES = {
    "fakeout", "partingshot", "followme", "ragepowder", "reflect", "lightscreen",
    "auroraveil", "trickroom", "tailwind", "helpinghand", "healpulse", "encore",
    "taunt", "recover", "roost", "softboiled", "moonlight", "morningsun",
    "synthesis", "slackoff", "shoreup", "strengthsap", "wideguard", "quickguard",
    "protect", "detect", "spikyshield", "kingsshield", "banefulbunker",
    "willowisp", "thunderwave", "spore", "sleeppowder", "yawn", "snarl",
    "strugglebug", "icywind", "electroweb", "allyswitch", "trick", "switcheroo",
    "haze", "clearsmog", "perishsong", "stealthrock", "spikes", "toxicspikes",
    "stickyweb", "defog", "coaching", "decorate", "afteryou", "quash", "instruct",
}
_SETUP_MOVES = {
    "quiverdance", "dragondance", "swordsdance", "nastyplot", "calmmind",
    "bulkup", "shellsmash", "bellydrum", "curse", "irondefense", "amnesia",
    "tailglow", "shiftgear", "victorydance", "tidyup", "clangoroussoul",
    "filletaway", "geomancy", "growth", "workup", "howl", "coil",
}
_SPEED_DOUBLING_ABILITIES = {
    "chlorophyll", "swiftswim", "sandrush", "slushrush", "surgesurfer", "unburden",
}
# Moves whose BP or damage formula is dynamic/non-standard; skip damage update on these
# so we never corrupt beliefs with miscomputed damage ranges.
_VARIABLE_OR_SPECIAL_DMG_MOVES = {
    "lastrespects", "facade", "knockoff", "acrobatics", "expandingforce",
    "weatherball", "electroball", "gyroball", "heavyslam", "heatcrash",
    "grassknot", "lowkick", "eruption", "waterspout", "dragonenergy",
    "bodypress", "foulplay", "psyshock", "psystrike", "secretsword",
    "storedpower", "powertrip", "ragefist", "terablast", "photongeyser",
    "seismictoss", "nightshade", "superfang", "naturesmadness", "ruination",
    "finalgambit", "endeavor", "counter", "mirrorcoat", "metalburst",
    "comeuppance", "bide", "reversal", "flail", "crushgrip", "wringout",
    "hardpress", "venoshock", "hex", "brine", "avalanche", "revenge",
    "payback", "assurance", "retaliate", "stompingtantrum", "temperflare",
    "lashout", "burningjealousy", "alluringvoice", "poltergeist", "tripleaxel",
    "triplekick", "populationbomb", "beatup", "watershuriken", "surgingstrikes",
    "wickedblow", "flowertrick", "frostbreath", "stormthrow", "collisioncourse",
    "electrodrift", "risingvoltage", "mistyexplosion", "steelroller", "solarbeam",
    "solarblade", "hydrosteam", "psyblade", "bloodmoon", "makeitrain",
    "flipturn", "uturn", "voltswitch", "partingshot",  # pivot moves switch actor out
}
_COMPLEX_ATK_ABILITIES = {
    "protosynthesis", "quarkdrive", "sheerforce", "toughclaws", "strongjaw",
    "ironfist", "megalauncher", "reckless", "analytic", "stakeout", "sniper",
    "neuroforce", "punkrock", "sharpness", "supremeoverlord", "rivalry",
    "flareboost", "toxicboost", "guts", "hustle", "gorillatactics", "solarpower",
    "sandforce", "steelworker", "steelyspirit", "rockypayload", "transistor",
    "dragonsmaw", "waterbubble", "tintedlens", "pixilate", "aerilate",
    "refrigerate", "galvanize", "normalize", "liquidvoice", "technician",
    "skilllink", "parentalbond", "flashfire", "darkaura", "fairyaura",
    "aurabreak", "hadronengine", "orichalcumpulse", "defeatist", "slowstart",
    "battery", "powerspot", "plus", "minus", "flowergift", "unaware",
    "tabletsofruin", "swordofruin", "beadsofruin", "vesselofruin",
}
_COMPLEX_DEF_ABILITIES = {
    "fluffy", "icescales", "furcoat", "marvelscale", "multiscale",
    "shadowshield", "punkrock", "heatproof", "dryskin", "purifyingsalt",
    "tabletsofruin", "swordofruin", "beadsofruin", "vesselofruin",
    "friendguard", "flowergift", "unaware", "filter", "solidrock", "prismarmor",
    "protosynthesis", "quarkdrive", "waterbubble",
}
_PINCH_TYPE_ABILITIES = {
    "overgrow": "Grass", "blaze": "Fire", "torrent": "Water", "swarm": "Bug",
}


_CTS_DMG_ABILITIES = (
    _COMPLEX_ATK_ABILITIES
    | _COMPLEX_DEF_ABILITIES
    | frozenset({"hugepower", "purepower", "adaptability", "thickfat"})
    | frozenset(_PINCH_TYPE_ABILITIES.keys())
)
_CTS_PRIO_ABILITIES = frozenset({"prankster", "triage", "galewings"}) | _WEIRD_SPEED_ABILITIES
_CTS_SPEED_ABILITIES = _SPEED_DOUBLING_ABILITIES | frozenset({"quickfeet"}) | _WEIRD_SPEED_ABILITIES


def _legal_abilities_for_species(species: str) -> frozenset[str]:
    sp_n = _norm(species)
    if not sp_n:
        return frozenset()
    from .cts import cts_dex_maps

    return frozenset(cts_dex_maps().legal_abilities_by_species.get(sp_n, ()))


def _norm(s: Any) -> str:
    if not s:
        return ""
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def _is_mega_stone(item: str) -> bool:
    it = _norm(item)
    if not it or it in ("eviolite", "lightclay", "whiteherb", "miracleseed"):
        return False
    return it.endswith("ite") or it.endswith("itex") or it.endswith("itey") or it.endswith("itez")


def calc_hp(base: int, sp: int) -> int:
    """Exact Champions Level-50 HP stat (`31` fixed IV, SP `0..32`)."""
    if base <= 1:
        return 1
    return int(base) + 75 + int(sp)


def calc_stat(base: int, sp: int, nature_mult: float) -> int:
    """Exact Champions Level-50 non-HP stat (`floor((base + 20 + sp) * nat)`)."""
    return int(math.floor((int(base) + 20 + int(sp)) * float(nature_mult)))


def boost_mult(stage: int) -> float:
    s = max(-6, min(6, int(stage)))
    return (2.0 + s) / 2.0 if s >= 0 else 2.0 / (2.0 - s)


def _nature_mult(stat: str, plus: str, minus: str) -> float:
    if plus == minus:
        return 1.0
    if stat == plus:
        return 1.1
    if stat == minus:
        return 0.9
    return 1.0


def effective_speed(
    raw_spe: int,
    boost: int,
    *,
    item: str = "",
    item_gone: bool = False,
    ability: str = "",
    status: str = "",
    weather: str = "",
    terrain: str = "",
    tailwind: bool = False,
) -> int:
    """Compute effective Speed matching Gen 9 / Champions modifier order."""
    s = max(-6, min(6, int(boost)))
    val = (raw_spe * (2 + s)) // 2 if s >= 0 else (raw_spe * 2) // (2 - s)
    mod = 4096
    ab = _norm(ability)
    it = "" if item_gone else _norm(item)
    w = _norm(weather)
    t = _norm(terrain)
    st = _norm(status)

    if ab == "chlorophyll" and w in ("sunnyday", "desolateland"):
        mod = (mod * 8192 + 2048) // 4096
    elif ab == "swiftswim" and w in ("raindance", "primordialsea"):
        mod = (mod * 8192 + 2048) // 4096
    elif ab == "sandrush" and w == "sandstorm":
        mod = (mod * 8192 + 2048) // 4096
    elif ab == "slushrush" and w in ("snow", "snowscape", "hail"):
        mod = (mod * 8192 + 2048) // 4096
    elif ab == "surgesurfer" and t == "electricterrain":
        mod = (mod * 8192 + 2048) // 4096
    elif ab == "unburden" and item_gone:
        mod = (mod * 8192 + 2048) // 4096
    elif ab == "quickfeet" and st:
        mod = (mod * 6144 + 2048) // 4096

    if it == "choicescarf":
        mod = (mod * 6144 + 2048) // 4096
    elif it in ("ironball", "machobrace"):
        mod = (mod * 2048 + 2048) // 4096

    if tailwind:
        mod = (mod * 8192 + 2048) // 4096
    if st == "par" and ab != "quickfeet":
        mod = (mod * 2048 + 2048) // 4096

    # PokéRound (`(val * mod + 2047) // 4096` matches Showdown's chainModify)
    return max(1, (val * mod + 2047) // 4096)


def type_effectiveness(move_type: str, def_types: list[str] | tuple[str, ...]) -> float:
    chart = _TYPE_CHART.get(move_type)
    if not chart:
        return 1.0
    mult = 1.0
    for dt in def_types:
        if not dt:
            continue
        mult *= chart.get(dt, 1.0)
    return mult


@dataclass(frozen=True)
class _MoveInfo:
    move_id: int
    name: str
    bp: int
    prio: int
    target: int
    move_type: str
    cat: int  # 0=Phys, 1=Spec, 2=Status, -1=Other
    recoil: float
    drain: float
    heal: float
    multihit: bool
    ohko: bool
    is_spread: bool


@lru_cache(maxsize=1)
def _move_db() -> tuple[dict[int, _MoveInfo], dict[str, _MoveInfo], dict[int, str]]:
    """Build cached move metadata + type index maps directly from `ppk_py.dex_tables()`."""
    m_buf, _ = ppk_py.dex_tables()
    raw_m = np.frombuffer(m_buf, dtype=np.float32).reshape(ppk_py.MOVE_VOCAB, -1)

    # Dynamically discover type index (0..17) -> Type name
    idx_to_type: dict[int, str] = {}
    for tname, probe in _TYPE_PROBE_MOVES:
        mid = ppk_py.dex_lookup("move", probe)
        if mid is not None and 0 < mid < raw_m.shape[0]:
            oh = raw_m[mid, 4:22]
            if float(oh.max()) > 0.5:
                idx_to_type[int(np.argmax(oh))] = tname

    by_id: dict[int, _MoveInfo] = {}
    by_name: dict[str, _MoveInfo] = {}
    # Pre-populate IDs for all rows (name populated lazily via `lookup_move`)
    for mid in range(1, raw_m.shape[0]):
        row = raw_m[mid]
        bp = int(round(float(row[0])))
        prio = int(round(float(row[2])))
        tgt = int(round(float(row[3])))
        oh = row[4:22]
        mtype = idx_to_type.get(int(np.argmax(oh)), "") if float(oh.max()) > 0.5 else ""
        cat_oh = row[22:25]
        cat = int(np.argmax(cat_oh)) if float(cat_oh.max()) > 0.5 else -1
        by_id[mid] = _MoveInfo(
            move_id=mid,
            name="",
            bp=bp,
            prio=prio,
            target=tgt,
            move_type=mtype,
            cat=cat,
            recoil=float(row[45]),
            drain=float(row[46]),
            heal=float(row[47]),
            multihit=float(row[70]) > 0.5,
            ohko=float(row[71]) > 0.5,
            is_spread=(tgt in _SPREAD_TARGETS),
        )
    # Pre-register canonical special move names so `by_id[mid].name` is always populated
    # even before `_init_battle` sees them on a team sheet.
    special_names = (
        _SPEED_DISRUPT_MOVES
        | _VARIABLE_OR_SPECIAL_DMG_MOVES
        | _SUPPORT_MOVES
        | _SETUP_MOVES
        | {"grassyglide", "silktrap", "burningbulwark", "endure", "substitute"}
    )
    for nm in special_names:
        mid = ppk_py.dex_lookup("move", nm)
        if mid is not None and mid in by_id:
            b = by_id[mid]
            info = _MoveInfo(
                move_id=b.move_id, name=nm, bp=b.bp, prio=b.prio, target=b.target,
                move_type=b.move_type, cat=b.cat, recoil=b.recoil, drain=b.drain,
                heal=b.heal, multihit=b.multihit, ohko=b.ohko, is_spread=b.is_spread,
            )
            by_id[mid] = info
            by_name[nm] = info
    return by_id, by_name, idx_to_type


def _lookup_move_by_name(name: str) -> _MoveInfo | None:
    norm = _norm(name)
    if not norm:
        return None
    by_id, by_name, _ = _move_db()
    if norm in by_name:
        return by_name[norm]
    mid = ppk_py.dex_lookup("move", norm)
    if mid is None or mid not in by_id:
        return None
    base = by_id[mid]
    info = _MoveInfo(
        move_id=base.move_id,
        name=norm,
        bp=base.bp,
        prio=base.prio,
        target=base.target,
        move_type=base.move_type,
        cat=base.cat,
        recoil=base.recoil,
        drain=base.drain,
        heal=base.heal,
        multihit=base.multihit,
        ohko=base.ohko,
        is_spread=base.is_spread,
    )
    by_id[mid] = info
    by_name[norm] = info
    return info


def _lookup_move_by_id(mid: int) -> _MoveInfo | None:
    by_id, _, _ = _move_db()
    return by_id.get(int(mid))


@dataclass(frozen=True)
class CandidateSpread:
    """One legal Champions SP spread (`sum(evs) <= 66`, `0 <= ev <= 32`) + nature."""
    evs: tuple[int, int, int, int, int, int]  # hp, atk, def, spa, spd, spe
    plus: str
    minus: str
    archetype: str  # e.g. "fast_spe", "fast_off", "bulky_fast", "bulky_off", "pure_bulk", "tr_off", "tr_bulk"

    def to_dict(self) -> dict[str, Any]:
        return {"evs": list(self.evs), "plus": self.plus, "minus": self.minus}

    def raw_stat(self, base_stats: tuple[int, ...], stat_name: str) -> int:
        idx = _STAT_IDX[stat_name]
        if idx == 0:
            return calc_hp(base_stats[0], self.evs[0])
        return calc_stat(base_stats[idx], self.evs[idx], _nature_mult(stat_name, self.plus, self.minus))


def _make_spread(
    hp: int = 0,
    atk: int = 0,
    dfn: int = 0,
    spa: int = 0,
    spd: int = 0,
    spe: int = 0,
    *,
    plus: str,
    minus: str,
    archetype: str,
) -> CandidateSpread:
    evs = (int(hp), int(atk), int(dfn), int(spa), int(spd), int(spe))
    assert sum(evs) <= 66 and all(0 <= v <= 32 for v in evs), f"illegal Champions SP spread: {evs}"
    return CandidateSpread(evs=evs, plus=plus, minus=minus, archetype=archetype)


def _infer_offense_profile(base_stats: tuple[int, ...], moves: list[str]) -> tuple[str, str, str, int, int, bool, bool]:
    """Infer `(off_mode, off_stat, dump_stat, n_high_bp, n_support, has_tr, has_setup)` from OTS moves."""
    n_phys = 0
    n_spec = 0
    max_phys_bp = 0
    max_spec_bp = 0
    n_high_bp = 0
    n_support = 0
    has_tr = False
    has_setup = False

    for mv in moves:
        nm = _norm(mv)
        if nm == "trickroom":
            has_tr = True
        if nm in _SETUP_MOVES:
            has_setup = True
        if nm in _SUPPORT_MOVES:
            n_support += 1
        info = _lookup_move_by_name(nm)
        if info is None:
            continue
        if info.cat == 0 and info.bp > 0:
            n_phys += 1
            max_phys_bp = max(max_phys_bp, info.bp)
            if info.bp >= 65 or nm in ("grassyglide", "aquajet", "suckerpunch", "extremespeed", "bulletpunch", "machpunch"):
                n_high_bp += 1
        elif info.cat == 1 and info.bp > 0:
            n_spec += 1
            max_spec_bp = max(max_spec_bp, info.bp)
            if info.bp >= 65 or nm in ("weatherball", "expandingforce", "dracometeor", "electroweb"):
                n_high_bp += 1

    atk_bs, spa_bs = base_stats[1], base_stats[3]
    if not moves:
        # Closed Team Sheet (no moves revealed yet): do NOT classify as pure support!
        off_stat, dump_stat = ("atk", "spa") if atk_bs >= spa_bs else ("spa", "atk")
        off_mode = "unknown"
    elif n_phys > 0 and n_spec == 0:
        off_stat, dump_stat = "atk", "spa"
        off_mode = "support" if (n_high_bp == 0 and max_phys_bp <= 60) else "phys"
    elif n_spec > 0 and n_phys == 0:
        off_stat, dump_stat = "spa", "atk"
        off_mode = "support" if (n_high_bp == 0 and max_spec_bp <= 60) else "spec"
    elif n_phys > 0 and n_spec > 0:
        if max_spec_bp >= max_phys_bp + 20 or (max_spec_bp >= 70 and spa_bs > atk_bs):
            off_stat, dump_stat = "spa", "atk"
        elif max_phys_bp >= max_spec_bp + 20 or (max_phys_bp >= 70 and atk_bs >= spa_bs):
            off_stat, dump_stat = "atk", "spa"
        else:
            off_stat, dump_stat = ("atk", "spa") if atk_bs >= spa_bs else ("spa", "atk")
        off_mode = "mixed"
    else:
        off_stat, dump_stat = ("atk", "spa") if atk_bs >= spa_bs else ("spa", "atk")
        off_mode = "support"

    return off_mode, off_stat, dump_stat, n_high_bp, n_support, has_tr, has_setup


def build_candidate_pool_and_prior(
    base_stats: tuple[int, ...],
    item: str,
    ability: str,
    moves: list[str],
    *,
    team_has_tr: bool = False,
) -> tuple[list[CandidateSpread], np.ndarray]:
    """Generate a compact structured pool of competitive Champions spreads + honest OTS log-prior."""
    off_mode, off_stat, dump_stat, n_high_bp, n_support, has_tr, has_setup = _infer_offense_profile(
        base_stats, moves
    )
    spe_bs = int(base_stats[5])
    it = _norm(item)
    ab = _norm(ability)
    is_mega = _is_mega_stone(it)
    is_scarf = it == "choicescarf"
    is_sash = it == "focussash"
    is_choice_dmg = it in _OFFENSIVE_CHOICE_ITEMS
    is_dmg_item = it in _DAMAGE_BOOST_ITEMS or is_choice_dmg
    is_bulky_item = it in _BULKY_ITEMS
    is_speed_ab = ab in _SPEED_DOUBLING_ABILITIES

    def _kw(off_val: int, **rest: int) -> dict[str, int]:
        d = {"hp": 0, "atk": 0, "dfn": 0, "spa": 0, "spd": 0, "spe": 0}
        d["atk" if off_stat == "atk" else "spa"] = off_val
        d.update(rest)
        return d

    cands: list[CandidateSpread] = [
        # --- Max Speed Sweepers (spe = 32) ---
        _make_spread(**_kw(32, hp=2, spe=32), plus="spe", minus=dump_stat, archetype="fast_spe"),
        _make_spread(**_kw(32, hp=2, spe=32), plus=off_stat, minus=dump_stat, archetype="fast_off"),
        _make_spread(**_kw(18, hp=16, spe=32), plus="spe", minus=dump_stat, archetype="bulky_fast_spe"),
        _make_spread(**_kw(18, hp=16, spe=32), plus=off_stat, minus=dump_stat, archetype="bulky_fast_off"),
        _make_spread(**_kw(8, hp=16, dfn=10, spe=32), plus="spe", minus=dump_stat, archetype="bulky_fast_def"),
        _make_spread(**_kw(0, hp=24, dfn=10, spe=32), plus="spe", minus=dump_stat, archetype="fast_supp_def"),
        _make_spread(**_kw(0, hp=24, spd=10, spe=32), plus="spe", minus=dump_stat, archetype="fast_supp_spd"),
        # --- Mid-Speed / Speed-Creep (spe = 16..24) ---
        _make_spread(**_kw(20, hp=22, spe=24), plus="spe", minus=dump_stat, archetype="mid_fast_spe"),
        _make_spread(**_kw(24, hp=24, spe=18), plus=off_stat, minus=dump_stat, archetype="mid_bulky_off"),
        _make_spread(**_kw(10, hp=20, dfn=16, spe=20), plus="spe", minus=dump_stat, archetype="mid_setup"),
        _make_spread(**_kw(0, hp=26, dfn=12, spd=12, spe=16), plus="def", minus=dump_stat, archetype="mid_supp_def"),
        _make_spread(**_kw(0, hp=26, dfn=12, spd=12, spe=16), plus="spd", minus=dump_stat, archetype="mid_supp_spd"),
        # --- Slow Bulky Attackers (spe = 0..4) ---
        _make_spread(**_kw(32, hp=32, spe=2), plus=off_stat, minus=dump_stat, archetype="bulky_off"),
        _make_spread(**_kw(20, hp=32, dfn=14), plus=off_stat, minus=dump_stat, archetype="bulky_off_def"),
        _make_spread(**_kw(20, hp=32, spd=14), plus=off_stat, minus=dump_stat, archetype="bulky_off_spd"),
        _make_spread(**_kw(14, hp=32, dfn=18, spe=2), plus="def", minus=dump_stat, archetype="def_off"),
        _make_spread(**_kw(14, hp=32, spd=18, spe=2), plus="spd", minus=dump_stat, archetype="spd_off"),
        # --- Pure Bulky Support (spe = 0..4, off = 0) ---
        _make_spread(**_kw(0, hp=32, dfn=32, spd=2), plus="def", minus=dump_stat, archetype="pure_def"),
        _make_spread(**_kw(0, hp=32, spd=32, dfn=2), plus="spd", minus=dump_stat, archetype="pure_spd"),
        _make_spread(**_kw(0, hp=32, dfn=16, spd=16, spe=2), plus="def", minus=dump_stat, archetype="mixed_def"),
        _make_spread(**_kw(0, hp=32, dfn=16, spd=16, spe=2), plus="spd", minus=dump_stat, archetype="mixed_spd"),
        # --- Trick Room Min-Speed (spe = 0, -spe nature) ---
        _make_spread(**_kw(32, hp=32, dfn=2), plus=off_stat, minus="spe", archetype="tr_off"),
        _make_spread(**_kw(0, hp=32, dfn=18, spd=16), plus="def", minus="spe", archetype="tr_def"),
        _make_spread(**_kw(0, hp=32, dfn=16, spd=18), plus="spd", minus="spe", archetype="tr_spd"),
    ]

    # If genuinely mixed (both physical and special moves), add 2 alternate-stat sweeper variants
    if off_mode == "mixed":
        alt = dump_stat
        d_alt = off_stat
        kw_alt = lambda ov, **r: {
            "hp": r.get("hp", 0), "atk": ov if alt == "atk" else 0, "dfn": r.get("dfn", 0),
            "spa": ov if alt == "spa" else 0, "spd": r.get("spd", 0), "spe": r.get("spe", 0),
        }
        cands.append(_make_spread(**kw_alt(32, hp=2, spe=32), plus="spe", minus=d_alt, archetype="fast_spe"))
        cands.append(_make_spread(**kw_alt(32, hp=32, spe=2), plus=alt, minus=d_alt, archetype="bulky_off"))

    # Compute honest OTS log-prior per candidate spread
    log_w = np.zeros(len(cands), dtype=np.float64)
    for i, c in enumerate(cands):
        hp_sp, atk_sp, def_sp, spa_sp, spd_sp, spe_sp = c.evs
        off_sp = max(atk_sp, spa_sp)
        bulk_sp = hp_sp + def_sp + spd_sp
        s = 0.0

        # 1. Strong item priors (100% public OTS)
        if is_scarf:
            if spe_sp >= 28:
                s += 3.2
                if c.plus == "spe":
                    s += 0.4
            elif spe_sp >= 16:
                s += 0.5
            else:
                s -= 3.5
            if off_sp >= 18:
                s += 1.2
            elif off_sp == 0:
                s -= 1.8
            if c.minus == "spe":
                s -= 5.0
        elif is_sash:
            if spe_sp >= 28:
                s += 3.0
                if off_sp >= 24:
                    s += 1.2
            elif spe_sp >= 16:
                s += 0.2
            else:
                s -= 3.0
            if bulk_sp >= 40:
                s -= 2.5
            if c.minus == "spe":
                s -= 4.5
        elif is_choice_dmg:
            if off_sp >= 24:
                s += 2.2
            elif off_sp >= 16:
                s += 0.8
            else:
                s -= 3.0
            if spe_bs >= 75 and spe_sp >= 18:
                s += 1.2
            elif spe_bs <= 55 and hp_sp >= 24:
                s += 1.2
        elif is_dmg_item:
            if off_sp >= 16:
                s += 1.5
            elif off_sp == 0:
                s -= 2.0
            if spe_bs >= 80 and spe_sp >= 24:
                s += 1.2
            elif spe_bs >= 65 and spe_sp >= 16:
                s += 0.6
        elif is_mega:
            if spe_bs >= 85:
                if spe_sp >= 24:
                    s += 1.8
                elif spe_sp >= 16:
                    s += 0.6
                else:
                    s -= 1.2
            elif spe_bs >= 65:
                if spe_sp >= 16:
                    s += 0.9
            if n_high_bp >= 2 and off_sp >= 14:
                s += 0.9
            elif off_sp == 0 and n_high_bp >= 3:
                s -= 1.5
        elif is_bulky_item:
            if hp_sp >= 24:
                s += 1.3
            elif hp_sp >= 16:
                s += 0.6
            else:
                s -= 1.2
            if it == "assaultvest" and off_sp >= 14:
                s += 1.2
            elif it in ("leftovers", "sitrusberry", "lightclay", "rockyhelmet", "eviolite", "covertcloak"):
                if bulk_sp >= 48:
                    s += 0.8

        # 2. Base speed & Trick Room / speed-ability signals
        if is_speed_ab and not is_bulky_item:
            if spe_sp >= 20:
                s += 1.2
            if off_sp >= 18:
                s += 0.8

        if not (is_scarf or is_sash):
            if spe_bs >= 95:
                if spe_sp >= 28:
                    s += 1.5
                elif spe_sp >= 16:
                    s += 0.4
                else:
                    s -= 1.5
            elif spe_bs >= 75:
                if spe_sp >= 24:
                    s += 0.7
                elif spe_sp >= 16:
                    s += 0.4
            elif spe_bs <= 55:
                if spe_sp >= 28:
                    s -= 1.8
                elif hp_sp >= 24:
                    s += 0.9

        # Trick Room nature prior
        if c.minus == "spe":
            if has_tr and spe_bs <= 65:
                s += 1.5
            elif team_has_tr and spe_bs <= 55 and not (is_scarf or is_sash):
                s += 1.0
            elif spe_bs >= 70 or is_scarf or is_sash:
                s -= 3.5
            elif spe_bs <= 55:
                s += 0.2
            else:
                s -= 1.5

        # 3. Moveset role signals (support vs pure attacker vs setup vs CTS-unknown)
        if off_mode == "unknown":
            # No moves revealed yet (CTS Turn 0): use a neutral base-stat-driven prior instead of
            # penalizing offensive spreads.
            off_bs = max(int(base_stats[1]), int(base_stats[3]))
            if off_bs >= 100 and not is_bulky_item:
                if off_sp >= 18:
                    s += 0.9
                elif off_sp == 0:
                    s -= 0.9
            elif off_bs <= 75:
                if hp_sp >= 16:
                    s += 0.5
        elif off_mode == "support" or (n_support >= 2 and n_high_bp <= 1):
            if off_sp == 0:
                s += 1.4
            elif off_sp <= 14:
                s += 0.5
            else:
                s -= 1.5
        elif n_high_bp >= 3 and not is_bulky_item:
            if off_sp >= 18:
                s += 1.0
            elif off_sp == 0:
                s -= 1.8

        if has_setup:
            if hp_sp >= 16 and spe_sp >= 16:
                s += 0.7
            if off_sp >= 8:
                s += 0.4

        log_w[i] = s

    log_w -= float(np.max(log_w))
    probs = np.exp(log_w)
    probs /= float(probs.sum())
    return cands, np.log(np.maximum(probs, 1e-12))


@dataclass
class MonBelief:
    """Bayesian posterior over `candidates` for one opposing OTS/CTS Pokémon (`teamIndex 0..5`)."""
    team_index: int
    species: str
    candidates: list[CandidateSpread]
    log_weights: np.ndarray  # normalized log-probabilities [N]
    speed_updates: int = 0
    damage_updates: int = 0
    spe_lb: int = 0  # diagnostic lower bound on unboosted raw Speed (from speed-order observations)
    spe_ub: int = 9999  # diagnostic upper bound on unboosted raw Speed
    prior_log_weights: np.ndarray | None = None
    likelihood_log_weights: np.ndarray | None = None
    prior_sig: tuple[Any, ...] | None = None

    def __post_init__(self) -> None:
        if self.prior_log_weights is None:
            self.prior_log_weights = self.log_weights.copy()
        if self.likelihood_log_weights is None:
            self.likelihood_log_weights = np.zeros_like(self.log_weights, dtype=np.float64)

    @property
    def probs(self) -> np.ndarray:
        lw = self.log_weights - float(np.max(self.log_weights))
        p = np.exp(lw)
        return p / float(p.sum())

    def map_spread(self) -> CandidateSpread:
        return self.candidates[int(np.argmax(self.log_weights))]

    def entropy(self) -> float:
        p = self.probs
        return float(-np.sum(p * np.log(np.maximum(p, 1e-12))))

    def _recompute_posterior(self) -> None:
        assert self.prior_log_weights is not None and self.likelihood_log_weights is not None
        comb = self.prior_log_weights + self.likelihood_log_weights
        comb -= float(np.max(comb))
        p = np.exp(comb)
        p /= float(p.sum())
        self.log_weights = np.log(np.maximum(p, 1e-12))

    def update_log_likelihood(self, ll: np.ndarray, *, kind: str) -> None:
        assert self.likelihood_log_weights is not None
        self.likelihood_log_weights = self.likelihood_log_weights + ll
        self.likelihood_log_weights -= float(np.max(self.likelihood_log_weights))
        self._recompute_posterior()
        if kind == "speed":
            self.speed_updates += 1
        elif kind == "damage":
            self.damage_updates += 1

    def refresh_prior(
        self,
        new_cands: list[CandidateSpread],
        new_prior_lw: np.ndarray,
        new_sig: tuple[Any, ...],
    ) -> None:
        """Update the OTS/CTS prior as new items/abilities/moves are revealed, preserving
        accumulated speed & damage log-likelihoods."""
        assert self.likelihood_log_weights is not None
        if len(new_cands) == len(self.candidates) and all(
            (a.evs, a.plus, a.minus) == (b.evs, b.plus, b.minus)
            for a, b in zip(new_cands, self.candidates)
        ):
            mapped_ll = self.likelihood_log_weights
        else:
            old_ll_by_key = {
                (c.evs, c.plus, c.minus): float(self.likelihood_log_weights[i])
                for i, c in enumerate(self.candidates)
            }
            mapped_ll = np.array(
                [old_ll_by_key.get((c.evs, c.plus, c.minus), 0.0) for c in new_cands],
                dtype=np.float64,
            )
            self.candidates = new_cands
        self.prior_log_weights = new_prior_lw.copy()
        self.likelihood_log_weights = mapped_ll
        self.prior_sig = new_sig
        self._recompute_posterior()


def _parse_hp_pct(cond: str) -> int | None:
    if not cond:
        return None
    part = str(cond).split()[0]
    if part == "0" or part.startswith("0/"):
        return 0
    if "/" in part:
        try:
            num, den = part.split("/", 1)
            n, d = int(num), int(den)
            if d == 100:
                return n
            return int(round(100.0 * n / max(d, 1)))
        except ValueError:
            return None
    return None


@dataclass
class _TurnSnapshot:
    turn: int
    weather: str
    terrain: str
    trick_room: bool
    own_tailwind: bool
    foe_tailwind: bool
    own_reflect: bool
    own_lightscreen: bool
    own_auroraveil: bool
    foe_reflect: bool
    foe_lightscreen: bool
    foe_auroraveil: bool
    own_mons: dict[int, dict[str, Any]]  # teamIndex -> public/own state snapshot
    foe_mons: dict[int, dict[str, Any]]  # teamIndex -> public OTS state snapshot
    canon_history: list[tuple[int, int, int, int, int]]


def _canonicalize_history(
    hist: np.ndarray,
    foe_row_to_ti: dict[int, int],
) -> list[tuple[int, int, int, int, int]]:
    """Convert raw R17 `history[16, 5]` rows to team-index-stable tuples `(kind, side, actor_ti, target_ti, arg)`.

    Note: In `ppk-engine/crates/engine/src/structured.rs`, `e.target` is projected through the
    *actor's* side projection (`foe_rows` when `side_rel == 1`), so inverting `foe_row_to_ti`
    recovers the exact underlying `teamIndex` (`0..5`) regardless of dynamic `foe_entries` order!
    """
    out: list[tuple[int, int, int, int, int]] = []
    for row in hist:
        kind = int(row[0])
        if kind <= 0:
            continue
        side_rel = int(row[1])
        m_raw = int(row[2])
        t_raw = int(row[3])
        arg = int(row[4])
        if side_rel == 0:
            actor_ti = m_raw if 0 <= m_raw < 6 else -1
            target_ti = t_raw if 0 <= t_raw < 6 else -1
        elif side_rel == 1:
            actor_ti = foe_row_to_ti.get(m_raw, -1)
            # In OTS all 6 foes occupy rows 6..11, so `foe_row_to_ti` inverts `foe_rows[ti]`.
            target_ti = foe_row_to_ti.get(t_raw, -1) if t_raw >= 6 else (t_raw if 0 <= t_raw < 6 else -1)
        else:
            actor_ti = -1
            target_ti = -1
        out.append((kind, side_rel, actor_ti, target_ti, arg))
    return out


def _diff_new_events(
    prev: list[tuple[int, int, int, int, int]],
    curr: list[tuple[int, int, int, int, int]],
) -> list[tuple[int, int, int, int, int]]:
    """Return events appended to `curr` since `prev` via longest suffix-prefix overlap."""
    if not curr:
        return []
    if not prev:
        return list(curr)
    max_ov = min(len(prev), len(curr))
    for ov in range(max_ov, 0, -1):
        if prev[-ov:] == curr[:ov]:
            return list(curr[ov:])
    return list(curr)


def _estimate_damage_range(
    *,
    bp: int,
    move_type: str,
    cat: int,  # 0=Phys, 1=Spec
    is_spread: bool,
    n_targets: int,
    atk_stat: int,
    atk_boost: int,
    def_stat: int,
    def_boost: int,
    atk_types: list[str],
    def_types: list[str],
    atk_item: str,
    atk_item_gone: bool,
    def_item: str,
    def_item_gone: bool,
    atk_ability: str,
    def_ability: str,
    atk_status: str,
    weather: str,
    terrain: str,
    def_screen: bool,
) -> tuple[int, int] | None:
    """Compute Gen 9 / Champions Level-50 `[min_dmg, max_dmg]` range (85%..100% rolls)."""
    if bp <= 0 or cat not in (0, 1) or not move_type:
        return None
    ab_a = _norm(atk_ability)
    ab_d = _norm(def_ability)
    it_a = "" if atk_item_gone else _norm(atk_item)
    it_d = "" if def_item_gone else _norm(def_item)
    w = _norm(weather)
    t = _norm(terrain)

    # Skip complex abilities where an unmodeled multiplier could bias inference
    if ab_a in _COMPLEX_ATK_ABILITIES or ab_d in _COMPLEX_DEF_ABILITIES:
        return None
    if _PINCH_TYPE_ABILITIES.get(ab_a) == move_type:
        # Pinch boost (1.5x at <=1/3 HP) — skip when move matches attacker's pinch type
        return None

    # Immunity abilities
    if move_type == "Ground" and ab_d in ("levitate", "eartheater"):
        return (0, 0)
    if move_type == "Water" and ab_d in ("waterabsorb", "stormdrain", "dryskin"):
        return (0, 0)
    if move_type == "Electric" and ab_d in ("voltabsorb", "lightningrod", "motordrive"):
        return (0, 0)
    if move_type == "Grass" and ab_d == "sapsipper":
        return (0, 0)
    if move_type == "Fire" and ab_d in ("flashfire", "wellbakedbody"):
        return (0, 0)

    eff = type_effectiveness(move_type, def_types)
    if eff == 0.0:
        if ab_a in ("scrappy", "mindseye") and move_type in ("Normal", "Fighting") and "Ghost" in def_types:
            eff = type_effectiveness(move_type, [x for x in def_types if x != "Ghost"])
        else:
            return (0, 0)

    # Effective Atk / Def with stat stages
    a_val = int(math.floor(atk_stat * boost_mult(atk_boost)))
    d_val = int(math.floor(def_stat * boost_mult(def_boost)))

    if ab_a in ("hugepower", "purepower") and cat == 0:
        a_val *= 2
    if cat == 0 and it_a == "choiceband":
        a_val = int(math.floor(a_val * 1.5))
    elif cat == 1 and it_a == "choicespecs":
        a_val = int(math.floor(a_val * 1.5))

    if cat == 1 and it_d == "assaultvest":
        d_val = int(math.floor(d_val * 1.5))
    if it_d == "eviolite":
        d_val = int(math.floor(d_val * 1.5))
    if cat == 1 and w == "sandstorm" and "Rock" in def_types:
        d_val = int(math.floor(d_val * 1.5))
    if cat == 0 and w in ("snow", "snowscape") and "Ice" in def_types:
        d_val = int(math.floor(d_val * 1.5))

    # Effective Base Power (Terrain & type-boost items)
    eff_bp = float(bp)
    if _TYPE_BOOST_ITEM_MAP.get(it_a) == move_type:
        eff_bp *= 1.2
    elif it_a == "muscleband" and cat == 0:
        eff_bp *= 1.1
    elif it_a == "wiseglasses" and cat == 1:
        eff_bp *= 1.1

    # Grounded terrain check (approximate: non-Flying & non-Levitate)
    atk_grounded = ("Flying" not in atk_types) and ab_a != "levitate" and it_a != "airballoon"
    def_grounded = ("Flying" not in def_types) and ab_d != "levitate" and it_d != "airballoon"
    if atk_grounded:
        if t == "electricterrain" and move_type == "Electric":
            eff_bp *= 1.3
        elif t == "grassyterrain" and move_type == "Grass":
            eff_bp *= 1.3
        elif t == "psychicterrain" and move_type == "Psychic":
            eff_bp *= 1.3
    if def_grounded and t == "mistyterrain" and move_type == "Dragon":
        eff_bp *= 0.5
    if ab_d == "thickfat" and move_type in ("Fire", "Ice"):
        eff_bp *= 0.5

    # Core Gen 9 Level-50 damage formula
    base_dmg = int(math.floor(math.floor(22.0 * eff_bp * max(1, a_val) / max(1, d_val)) / 50.0)) + 2

    mult = 1.0
    if is_spread and n_targets >= 2:
        mult *= 0.75
    if w in ("sunnyday", "desolateland"):
        if move_type == "Fire":
            mult *= 1.5
        elif move_type == "Water":
            mult *= 0.5
    elif w in ("raindance", "primordialsea"):
        if move_type == "Water":
            mult *= 1.5
        elif move_type == "Fire":
            mult *= 0.5

    # STAB
    if move_type in atk_types:
        mult *= 2.0 if ab_a == "adaptability" else 1.5

    # Type effectiveness
    mult *= eff

    # Burn
    if cat == 0 and _norm(atk_status) == "brn":
        mult *= 0.5

    # Screens (Doubles = 2/3)
    if def_screen:
        mult *= (2.0 / 3.0)

    # Life Orb / Expert Belt
    if it_a == "lifeorb":
        mult *= 1.3
    elif it_a == "expertbelt" and eff > 1.0:
        mult *= 1.2

    max_dmg = max(1, int(round(base_dmg * mult)))
    min_dmg = max(1, int(math.floor(base_dmg * 0.85 * mult)))
    return (min_dmg, max_dmg)


class SpreadBeliefTracker:
    """Stateful per-battle honest OTS Bayesian tracker for opposing Pokémon SP spreads.

    Call `observe(env, side)` on every decision turn; it automatically detects battle resets
    and updates posterior spread weights from:
      - Turn 0 OTS prior (items, moves, abilities, Pokédex baseStats, team Trick Room)
      - Turn-by-turn move order (exact Champions speed constraints via R17 `history`)
      - Turn-by-turn clean single-hit damage ranges (exact own HP drop & foe HP% drop)
    """

    def __init__(self) -> None:
        self._battle_sig: tuple[Any, ...] | None = None
        self._beliefs: dict[int, MonBelief] = {}  # opp teamIndex (0..5) -> MonBelief
        self._prev: _TurnSnapshot | None = None
        self._cts_mode: bool = False
        # Scratch buffers for `observe_structured_into` (avoid per-turn allocations)
        self._f_buf = np.zeros(FIELD_DIM, dtype=np.float32)
        self._mi_buf = np.zeros((MON_ROWS, MON_IDS), dtype=np.int32)
        self._mf_buf = np.zeros((MON_ROWS, MON_FEATS), dtype=np.float32)
        self._h_buf = np.zeros((HISTORY_LEN, HISTORY_COLS), dtype=np.int32)

    def reset(self) -> None:
        self._battle_sig = None
        self._beliefs.clear()
        self._prev = None

    @property
    def beliefs(self) -> dict[int, MonBelief]:
        return self._beliefs

    def _signature(self, env: ppk_py.Env, side: int) -> tuple[Any, ...]:
        """Battle-stable public identifier (never changes on Team Preview, switch-ins, or item loss)."""
        return (str(env.seed), int(side))

    def _ensure_mon_belief(self, fm: dict[str, Any], *, team_has_tr: bool) -> None:
        """Lazily initialize (or refresh under CTS reveals) `MonBelief` for one `known=True` foe."""
        if not fm.get("known"):
            return
        ti = int(fm.get("teamIndex", -1))
        if ti < 0:
            return
        item = fm.get("item") or ""
        ability = fm.get("ability") or fm.get("currentAbility") or ""
        moves = list(fm.get("moves") or [])
        sig = (_norm(item), _norm(ability), tuple(sorted(_norm(m) for m in moves if _norm(m))), bool(team_has_tr))
        existing = self._beliefs.get(ti)
        if existing is not None:
            if not self._cts_mode or existing.prior_sig == sig:
                return
            bs_raw = fm.get("baseStats") or [80, 80, 80, 80, 80, 80]
            bs = tuple(int(x) for x in bs_raw[:6])
            for mv in moves:
                _lookup_move_by_name(mv)
            new_cands, new_log_w = build_candidate_pool_and_prior(
                bs, item, ability, moves, team_has_tr=team_has_tr,
            )
            existing.refresh_prior(new_cands, new_log_w, sig)
            return
        bs_raw = fm.get("baseStats") or [80, 80, 80, 80, 80, 80]
        bs = tuple(int(x) for x in bs_raw[:6])
        for mv in moves:
            _lookup_move_by_name(mv)
        cands, log_w = build_candidate_pool_and_prior(
            bs, item, ability, moves, team_has_tr=team_has_tr,
        )
        self._beliefs[ti] = MonBelief(
            team_index=ti,
            species=str(fm.get("species") or ""),
            candidates=cands,
            log_weights=log_w,
            prior_sig=sig,
        )

    def _init_battle(self, obs: dict[str, Any], sig: tuple[Any, ...]) -> None:
        self._battle_sig = sig
        self._beliefs.clear()
        self._prev = None
        foe_mons = obs["foe"]["pokemon"]
        self._team_has_tr = any(
            _norm(mv) == "trickroom"
            for fm in foe_mons
            if fm.get("known")
            for mv in (fm.get("moves") or [])
        )
        for fm in foe_mons:
            self._ensure_mon_belief(fm, team_has_tr=self._team_has_tr)
        # Also register own move names for clean history move lookup
        for om in obs["self"]["pokemon"]:
            for mv in (om.get("moves") or []):
                mname = mv["id"] if isinstance(mv, dict) else str(mv)
                _lookup_move_by_name(mname)

    def _snapshot(self, env: ppk_py.Env, obs: dict[str, Any], side: int) -> _TurnSnapshot:
        env.observe_structured_into(side, self._f_buf, self._mi_buf, self._mf_buf, self._h_buf)
        foe_row_to_ti: dict[int, int] = {}
        foe_mons: dict[int, dict[str, Any]] = {}
        for idx, fm in enumerate(obs["foe"]["pokemon"]):
            if not fm.get("known"):
                continue
            ti = int(fm.get("teamIndex", idx))
            foe_row_to_ti[6 + idx] = ti
            bs = tuple(int(x) for x in (fm.get("baseStats") or [80] * 6)[:6])
            types = list(fm.get("types") or [])
            if fm.get("addedType"):
                types.append(str(fm["addedType"]))
            foe_mons[ti] = {
                "teamIndex": ti,
                "active": bool(fm.get("active")),
                "fainted": bool(fm.get("fainted")),
                "hp_pct": _parse_hp_pct(fm.get("condition") or ""),
                "baseStats": bs,
                "boosts": dict(fm.get("boosts") or {}),
                "item": str(fm.get("item") or ""),
                "itemGone": bool(fm.get("itemGone")),
                "ability": str(fm.get("currentAbility") or fm.get("ability") or ""),
                "status": str(fm.get("status") or ""),
                "types": types,
                "volatiles": dict(fm.get("volatiles") or {}),
                "species": str(fm.get("currentSpecies") or fm.get("species") or ""),
            }

        own_mons: dict[int, dict[str, Any]] = {}
        for idx, om in enumerate(obs["self"]["pokemon"]):
            ti = int(om.get("teamIndex", idx))
            types = list(om.get("types") or [])
            if om.get("addedType"):
                types.append(str(om["addedType"]))
            own_mons[ti] = {
                "teamIndex": ti,
                "active": bool(om.get("active")),
                "fainted": bool(om.get("fainted")),
                "hp": int(om.get("hp", 0)),
                "maxhp": int(om.get("maxhp", 1)),
                "stats": dict(om.get("stats") or {}),
                "boosts": dict(om.get("boosts") or {}),
                "item": str(om.get("item") or ""),
                "itemGone": not bool(om.get("item")),
                "ability": str(om.get("ability") or ""),
                "status": str(om.get("status") or ""),
                "types": types,
                "volatiles": dict(om.get("volatiles") or {}),
            }

        field_d = obs.get("field") or {}
        pw = field_d.get("pseudoWeather") or {}
        own_sc = (obs["self"].get("sideConditions") or {})
        foe_sc = (obs["foe"].get("sideConditions") or {})
        canon_h = _canonicalize_history(self._h_buf, foe_row_to_ti)

        return _TurnSnapshot(
            turn=int(obs.get("turn", 0)),
            weather=str(field_d.get("weather") or ""),
            terrain=str(field_d.get("terrain") or ""),
            trick_room=("trickroom" in pw),
            own_tailwind=("tailwind" in own_sc),
            foe_tailwind=("tailwind" in foe_sc),
            own_reflect=("reflect" in own_sc),
            own_lightscreen=("lightscreen" in own_sc),
            own_auroraveil=("auroraveil" in own_sc),
            foe_reflect=("reflect" in foe_sc),
            foe_lightscreen=("lightscreen" in foe_sc),
            foe_auroraveil=("auroraveil" in foe_sc),
            own_mons=own_mons,
            foe_mons=foe_mons,
            canon_history=canon_h,
        )

    def observe(self, env: ppk_py.Env, side: int, *, cts_tracker=None) -> None:
        """Observe public state of `env` from `side`'s perspective and apply Bayesian updates.

        When `cts_tracker` is supplied (Closed Team Sheets), all unrevealed opponent items,
        abilities, and moves are strictly stripped from `obs` before prior or turn updates run,
        guaranteeing zero hidden-information leakage.
        """
        obs = env.observation(side)
        self._cts_mode = cts_tracker is not None
        if cts_tracker is not None:
            from .cts import cts_dex_maps

            dex = cts_dex_maps()
            sanitized_foes = []
            for idx, fm in enumerate(obs["foe"]["pokemon"]):
                fm_c = dict(fm)
                if fm_c.get("known"):
                    ti = int(fm_c.get("teamIndex", idx))
                    ri, ra, rm_ids = cts_tracker.revealed_for_team_index(ti)
                    fm_c["item"] = dex.id_to_item.get(ri, "") if ri > 0 else ""
                    ab_str = dex.id_to_ability.get(ra, "") if ra > 0 else ""
                    fm_c["ability"] = ab_str
                    fm_c["currentAbility"] = ab_str
                    fm_c["moves"] = [dex.id_to_move[m] for m in rm_ids if m in dex.id_to_move]
                sanitized_foes.append(fm_c)
            obs = dict(obs)
            foe_d = dict(obs["foe"])
            foe_d["pokemon"] = sanitized_foes
            obs["foe"] = foe_d
        sig = self._signature(env, side)
        turn = int(obs.get("turn", 0))
        req = str(obs.get("requestState") or "")

        # Auto-reset on new battle (different seed/side or turn went backwards)
        if self._battle_sig != sig or (self._prev is not None and turn < self._prev.turn):
            self._init_battle(obs, sig)
        else:
            if self._cts_mode and not getattr(self, "_team_has_tr", False):
                self._team_has_tr = any(
                    _norm(mv) == "trickroom"
                    for fm in obs["foe"]["pokemon"]
                    if fm.get("known")
                    for mv in (fm.get("moves") or [])
                )
            # Lazily initialize any newly revealed foe (and refresh CTS priors on new reveals)
            for fm in obs["foe"]["pokemon"]:
                self._ensure_mon_belief(fm, team_has_tr=getattr(self, "_team_has_tr", False))

        # Only snapshot / advance on full start-of-turn `move` requests (and turn 0 teampreview).
        # Skipping mid-turn `switch` requests avoids overwriting `self._prev` before replacements enter.
        if req not in ("move", "teampreview"):
            return

        curr = self._snapshot(env, obs, side)
        if self._prev is not None and curr.turn > self._prev.turn and self._prev.turn >= 1:
            if curr.turn == self._prev.turn + 1:
                self._process_turn(self._prev, curr)
            self._prev = curr
        elif self._prev is None or curr.turn > self._prev.turn:
            self._prev = curr

    def _effective_priority(
        self, info: _MoveInfo, mon: dict[str, Any], terrain: str, *, is_foe: bool = False
    ) -> int | None:
        """Compute move priority; returns `None` if an ambiguous ability could shift priority."""
        prio = info.prio
        ab = _norm(mon.get("ability"))
        if is_foe and self._cts_mode and not ab:
            legal_abs = _legal_abilities_for_species(str(mon.get("species") or ""))
            if (
                ("prankster" in legal_abs and info.cat == 2)
                or ("triage" in legal_abs and info.heal > 0)
                or ("galewings" in legal_abs and info.move_type == "Flying")
                or bool(legal_abs & _WEIRD_SPEED_ABILITIES)
            ):
                return None
        if ab == "prankster" and info.cat == 2:
            prio += 1
        elif ab == "triage" and info.heal > 0:
            prio += 3
        elif ab == "galewings" and info.move_type == "Flying":
            hp_full = (mon.get("hp") == mon.get("maxhp")) if "hp" in mon else (mon.get("hp_pct") == 100)
            if hp_full:
                prio += 1
        elif info.name == "grassyglide" and _norm(terrain) == "grassyterrain":
            prio += 1
        elif ab in _WEIRD_SPEED_ABILITIES or _norm(mon.get("item")) in _WEIRD_SPEED_ITEMS:
            return None
        return prio

    def _process_turn(self, prev: _TurnSnapshot, curr: _TurnSnapshot) -> None:
        new_events = _diff_new_events(prev.canon_history, curr.canon_history)
        if not new_events:
            return

        # 1. Extract move execution list (with mid-turn weather/terrain/speed-disruption tracking)
        # Note: Mega evolutions happen at the very start of the turn before moves execute;
        # `curr.foe_mons[ti]["baseStats"]` already reflects any Mega that happened this turn!
        megas_this_turn: set[tuple[int, int]] = set()
        for kind, side_rel, actor_ti, _, _ in new_events:
            if kind == _EV_MEGA and actor_ti >= 0:
                megas_this_turn.add((side_rel, actor_ti))

        weather_now = prev.weather
        terrain_now = prev.terrain
        tr_now = prev.trick_room
        own_tw_now = prev.own_tailwind
        foe_tw_now = prev.foe_tailwind
        speed_dirty = False  # set True once a mid-turn speed/weather/TR/Tailwind change occurs

        moves_exec: list[tuple[int, int, int, _MoveInfo, int, bool, tuple[str, str, bool, bool, bool]]] = []
        # (side_rel, actor_ti, target_ti, move_info, eff_prio, speed_clean_at_exec, field_snap)
        items_consumed: set[tuple[int, int]] = set()
        switched_in: set[tuple[int, int]] = set()
        fainted: set[tuple[int, int]] = set()

        for kind, side_rel, actor_ti, target_ti, arg in new_events:
            if kind == _EV_WEATHER:
                # If weather changed mid-turn after a move already ran, speed order may shift
                if moves_exec:
                    speed_dirty = True
                weather_now = curr.weather
            elif kind == _EV_TERRAIN:
                if moves_exec:
                    speed_dirty = True
                terrain_now = curr.terrain
            elif kind == _EV_PSEUDO_WEATHER:
                if moves_exec or (curr.trick_room != prev.trick_room):
                    speed_dirty = True
                tr_now = curr.trick_room
            elif kind == _EV_SIDE_CONDITION:
                if moves_exec or (curr.own_tailwind != prev.own_tailwind) or (curr.foe_tailwind != prev.foe_tailwind):
                    speed_dirty = True
                own_tw_now = curr.own_tailwind
                foe_tw_now = curr.foe_tailwind
            elif kind == _EV_STATUS:
                if moves_exec:
                    speed_dirty = True
            elif kind == _EV_ITEM and actor_ti >= 0:
                items_consumed.add((side_rel, actor_ti))
                # Unburden or consumed berry can affect speed mid-turn
                if moves_exec:
                    mon_d = (prev.own_mons if side_rel == 0 else prev.foe_mons).get(actor_ti, {})
                    if _norm(mon_d.get("ability")) == "unburden":
                        speed_dirty = True
            elif kind == _EV_SWITCH_IN and actor_ti >= 0:
                switched_in.add((side_rel, actor_ti))
            elif kind == _EV_FAINT and actor_ti >= 0:
                fainted.add((side_rel, actor_ti))
            elif kind == _EV_MOVE and actor_ti >= 0 and arg > 0:
                info = _lookup_move_by_id(arg)
                if info is None:
                    continue
                mon_d = (prev.own_mons if side_rel == 0 else prev.foe_mons).get(actor_ti)
                if mon_d is None or not mon_d.get("active"):
                    # Mon switched in mid-turn (e.g. after faint? shouldn't move) -> skip
                    continue
                prio = self._effective_priority(info, mon_d, terrain_now, is_foe=(side_rel == 1))
                # The move itself executes at start-of-turn speed (unless `afteryou`/`quash` already shifted order).
                clean = (not speed_dirty) and (prio is not None) and (info.name not in ("afteryou", "quash"))
                field_snap = (weather_now, terrain_now, tr_now, own_tw_now, foe_tw_now)
                moves_exec.append((side_rel, actor_ti, target_ti, info, prio if prio is not None else -99, clean, field_snap))
                # Only moves that alter OTHER active mons' speed/order mid-turn dirty subsequent pairs this turn.
                if info.name in _TURN_ORDER_DISRUPT_MOVES:
                    speed_dirty = True

        # 2. Exact Move-Order Speed Updates
        # Compare every cross-side pair (idx_a < idx_b) where both are clean, same priority, & same field snapshot.
        seen_pairs: set[tuple[int, int]] = set()
        for i in range(len(moves_exec)):
            s_a, ti_a, _, _, p_a, clean_a, snap_a = moves_exec[i]
            if not clean_a:
                continue
            for j in range(i + 1, len(moves_exec)):
                s_b, ti_b, _, _, p_b, clean_b, snap_b = moves_exec[j]
                if not clean_b or s_a == s_b or p_a != p_b or snap_a != snap_b:
                    continue
                # Ensure neither mon switched in mid-turn
                if (s_a, ti_a) in switched_in or (s_b, ti_b) in switched_in:
                    continue
                own_ti = ti_a if s_a == 0 else ti_b
                foe_ti = ti_b if s_a == 0 else ti_a
                if (own_ti, foe_ti) in seen_pairs:
                    continue
                seen_pairs.add((own_ti, foe_ti))

                w_snap, t_snap, tr_snap, own_tw_snap, foe_tw_snap = snap_a
                foe_moved_first = (s_a == 1)
                self._update_speed_pair(
                    prev=prev,
                    curr=curr,
                    own_ti=own_ti,
                    foe_ti=foe_ti,
                    foe_moved_first=foe_moved_first,
                    foe_megaed=((1, foe_ti) in megas_this_turn),
                    own_megaed=((0, own_ti) in megas_this_turn),
                    weather=w_snap,
                    terrain=t_snap,
                    trick_room=tr_snap,
                    own_tw=own_tw_snap,
                    foe_tw=foe_tw_snap,
                )

        # 3. Clean Single-Hit Damage-Range Updates
        self._update_damage_turn(prev, curr, moves_exec, items_consumed, switched_in, fainted, megas_this_turn)

    def _update_speed_pair(
        self,
        *,
        prev: _TurnSnapshot,
        curr: _TurnSnapshot,
        own_ti: int,
        foe_ti: int,
        foe_moved_first: bool,
        foe_megaed: bool,
        own_megaed: bool,
        weather: str,
        terrain: str,
        trick_room: bool,
        own_tw: bool,
        foe_tw: bool,
    ) -> None:
        belief = self._beliefs.get(foe_ti)
        own_prev = prev.own_mons.get(own_ti)
        foe_prev = prev.foe_mons.get(foe_ti)
        if belief is None or own_prev is None or foe_prev is None:
            return

        # If a mon Mega Evolved this turn, use its Mega Speed (Gen 7+ uses Mega Speed immediately!)
        own_src = curr.own_mons.get(own_ti, own_prev) if own_megaed else own_prev
        foe_bs = curr.foe_mons.get(foe_ti, foe_prev)["baseStats"] if foe_megaed else foe_prev["baseStats"]
        own_raw_spe = int(own_src["stats"].get("spe", 0))
        if own_raw_spe <= 0:
            return

        own_eff_spe = effective_speed(
            own_raw_spe,
            int(own_prev["boosts"].get("spe", 0)),
            item=own_prev["item"],
            item_gone=own_prev["itemGone"],
            ability=own_prev["ability"],
            status=own_prev["status"],
            weather=weather,
            terrain=terrain,
            tailwind=own_tw,
        )

        # Under CTS, guard against unrevealed speed-modifying abilities (e.g. Chlorophyll/Swift Swim)
        # and soften mismatch penalties while foe's item is hidden (Choice Scarf / Iron Ball).
        cts_hidden_item = False
        if self._cts_mode:
            if not foe_prev.get("ability"):
                legal_abs = _legal_abilities_for_species(str(foe_prev.get("species") or ""))
                w_n = _norm(weather)
                t_n = _norm(terrain)
                if (
                    ("chlorophyll" in legal_abs and w_n in ("sunnyday", "desolateland"))
                    or ("swiftswim" in legal_abs and w_n in ("raindance", "primordialsea"))
                    or ("sandrush" in legal_abs and w_n == "sandstorm")
                    or ("slushrush" in legal_abs and w_n in ("snow", "snowscape", "hail"))
                    or ("surgesurfer" in legal_abs and t_n == "electricterrain")
                    or ("unburden" in legal_abs and bool(foe_prev.get("itemGone")))
                    or ("quickfeet" in legal_abs and bool(_norm(foe_prev.get("status"))))
                    or bool(legal_abs & _WEIRD_SPEED_ABILITIES)
                ):
                    return
            cts_hidden_item = (not foe_prev.get("item")) and (not foe_prev.get("itemGone"))

        # Under Trick Room, moving first means LOWER effective Speed!
        foe_faster = (not foe_moved_first) if trick_room else foe_moved_first
        mismatch_ll = math.log(0.25) if cts_hidden_item else math.log(0.02)

        ll = np.zeros(len(belief.candidates), dtype=np.float64)
        foe_spe_boost = int(foe_prev["boosts"].get("spe", 0))
        min_consistent_raw = 9999
        max_consistent_raw = 0
        any_consistent = False

        for idx, c in enumerate(belief.candidates):
            raw_spe = c.raw_stat(foe_bs, "spe")
            foe_eff_spe = effective_speed(
                raw_spe,
                foe_spe_boost,
                item=foe_prev["item"],
                item_gone=foe_prev["itemGone"],
                ability=foe_prev["ability"],
                status=foe_prev["status"],
                weather=weather,
                terrain=terrain,
                tailwind=foe_tw,
            )
            if foe_eff_spe == own_eff_spe:
                ll[idx] = math.log(0.5)
                any_consistent = True
                min_consistent_raw = min(min_consistent_raw, raw_spe)
                max_consistent_raw = max(max_consistent_raw, raw_spe)
            elif (foe_eff_spe > own_eff_spe) == foe_faster:
                ll[idx] = 0.0
                any_consistent = True
                min_consistent_raw = min(min_consistent_raw, raw_spe)
                max_consistent_raw = max(max_consistent_raw, raw_spe)
            else:
                ll[idx] = mismatch_ll

        # Only apply if informative (at least one candidate consistent and not all equal)
        if any_consistent and float(ll.max() - ll.min()) > 1e-6:
            belief.update_log_likelihood(ll, kind="speed")
            if not cts_hidden_item:
                if foe_faster:
                    belief.spe_lb = max(belief.spe_lb, min_consistent_raw)
                else:
                    belief.spe_ub = min(belief.spe_ub, max_consistent_raw)

    def _update_damage_turn(
        self,
        prev: _TurnSnapshot,
        curr: _TurnSnapshot,
        moves_exec: list[tuple[int, int, int, _MoveInfo, int, bool, tuple[str, str, bool, bool, bool]]],
        items_consumed: set[tuple[int, int]],
        switched_in: set[tuple[int, int]],
        fainted: set[tuple[int, int]],
        megas_this_turn: set[tuple[int, int]],
    ) -> None:
        # Build per-target incoming damaging move list for active mons that stayed in & survived.
        own_active = [ti for ti, m in prev.own_mons.items() if m["active"] and not m["fainted"]]
        foe_active = [ti for ti, m in prev.foe_mons.items() if m["active"] and not m["fainted"]]

        # Track whether a mon used Protect/Detect/Wide Guard or a self-recoil/heal move this turn
        protected: set[tuple[int, int]] = set()
        self_hp_changed: set[tuple[int, int]] = set()
        incoming: dict[tuple[int, int], list[tuple[int, int, _MoveInfo, int, str, str]]] = {}
        # (def_side, def_ti) -> list of (atk_side, atk_ti, move_info, n_targets, weather_at_exec, terrain_at_exec)

        untargeted_foe_singles: list[tuple[int, _MoveInfo, str, str]] = []
        for side_rel, actor_ti, target_ti, info, _, _, field_snap in moves_exec:
            w_exec, t_exec = field_snap[0], field_snap[1]
            if info.name in ("protect", "detect", "spikyshield", "kingsshield", "banefulbunker", "silktrap", "burningbulwark", "endure", "substitute", "wideguard", "quickguard"):
                protected.add((side_rel, actor_ti))
            if info.recoil > 0 or info.drain > 0 or info.heal > 0:
                self_hp_changed.add((side_rel, actor_ti))
            # If the actor holds Life Orb and executed a damaging move, it took 10% Life Orb self-recoil
            if info.bp > 0 and info.cat in (0, 1):
                actor_m = (prev.own_mons if side_rel == 0 else prev.foe_mons).get(actor_ti, {})
                if not actor_m.get("itemGone") and _norm(actor_m.get("item")) == "lifeorb":
                    self_hp_changed.add((side_rel, actor_ti))
            if info.bp <= 0 or info.cat not in (0, 1):
                continue
            opp_side = 1 - side_rel
            opp_active_list = foe_active if opp_side == 1 else own_active
            if info.target == _TGT_ALL_ADJACENT_FOES:
                tgts = [(opp_side, ti) for ti in opp_active_list]
                n_t = len(tgts)
                for key in tgts:
                    incoming.setdefault(key, []).append((side_rel, actor_ti, info, n_t, w_exec, t_exec))
            elif info.target == _TGT_ALL_ADJACENT:
                own_allies = [(side_rel, ti) for ti in (own_active if side_rel == 0 else foe_active) if ti != actor_ti]
                tgts = [(opp_side, ti) for ti in opp_active_list] + own_allies
                n_t = len(tgts)
                for key in tgts:
                    incoming.setdefault(key, []).append((side_rel, actor_ti, info, n_t, w_exec, t_exec))
            elif 0 <= target_ti < 6:
                incoming.setdefault((opp_side, target_ti), []).append((side_rel, actor_ti, info, 1, w_exec, t_exec))
            elif side_rel == 1:
                # Early in a battle (when fewer than 6 foes have been seen), R17's foe-side target
                # projection may emit -1 for our own mon; record for unambiguous attribution below.
                untargeted_foe_singles.append((actor_ti, info, w_exec, t_exec))

        if len(untargeted_foe_singles) == 1:
            # Unambiguous single foe attack hitting our side: match to the unique damaged active mon
            damaged_own = [
                ti for ti in own_active
                if ti in curr.own_mons
                and curr.own_mons[ti]["active"]
                and not curr.own_mons[ti]["fainted"]
                and (0, ti) not in protected
                and int(prev.own_mons[ti]["hp"]) > int(curr.own_mons[ti]["hp"])
                and (0, ti) not in incoming
            ]
            if len(damaged_own) == 1:
                a_ti, a_info, w_ex, t_ex = untargeted_foe_singles[0]
                incoming.setdefault((0, damaged_own[0]), []).append((1, a_ti, a_info, 1, w_ex, t_ex))

        # Residual damage/healing hazards at end of turn -> skip if active on EITHER prev or curr
        # (e.g. Sandstorm / Grassy Terrain expiring at end-of-turn still ticked before expiring).
        weather_chip = (_norm(prev.weather) == "sandstorm") or (_norm(curr.weather) == "sandstorm")
        grassy_heal = (_norm(prev.terrain) == "grassyterrain") or (_norm(curr.terrain) == "grassyterrain")

        for (def_side, def_ti), hits in incoming.items():
            # Require EXACTLY ONE damaging hit on a mon that stayed in, survived, didn't protect/heal/consume berry
            if len(hits) != 1:
                continue
            atk_side, atk_ti, info, n_targets, w_exec, t_exec = hits[0]
            if atk_side == def_side:
                continue
            if info.multihit or info.ohko or info.name in _VARIABLE_OR_SPECIAL_DMG_MOVES:
                continue
            if (def_side, def_ti) in protected or (def_side, def_ti) in fainted or (def_side, def_ti) in switched_in:
                continue
            if (def_side, def_ti) in self_hp_changed or (def_side, def_ti) in items_consumed:
                continue

            def_prev = (prev.own_mons if def_side == 0 else prev.foe_mons).get(def_ti)
            def_curr = (curr.own_mons if def_side == 0 else curr.foe_mons).get(def_ti)
            atk_prev = (prev.own_mons if atk_side == 0 else prev.foe_mons).get(atk_ti)
            atk_curr = (curr.own_mons if atk_side == 0 else curr.foe_mons).get(atk_ti)
            if not (def_prev and def_curr and atk_prev and atk_curr):
                continue
            if not def_curr["active"] or def_curr["fainted"]:
                continue

            # Under CTS, skip damage-range filtering when the opposing mon's item is still hidden
            # OR when its ability is hidden and its legal abilities include any damage modifier.
            if self._cts_mode:
                foe_m = atk_prev if atk_side == 1 else def_prev
                if not foe_m.get("item") and not foe_m.get("itemGone"):
                    continue
                if not foe_m.get("ability"):
                    legal_abs = _legal_abilities_for_species(str(foe_m.get("species") or ""))
                    if legal_abs & _CTS_DMG_ABILITIES:
                        continue

            # Skip residual-HP items (Leftovers/Black Sludge heal every turn); Sitrus Berry & Focus Sash
            # only alter HP when consumed, which is already guarded by `items_consumed` and `itemGone`!
            def_item = "" if def_curr["itemGone"] else _norm(def_curr["item"])
            def_prev_item = "" if def_prev["itemGone"] else _norm(def_prev["item"])
            if def_item in ("leftovers", "blacksludge") or def_prev_item in ("leftovers", "blacksludge"):
                continue
            if def_curr["itemGone"] and not def_prev["itemGone"]:
                continue
            if _norm(def_curr["status"]) in ("brn", "psn", "tox") or _norm(def_prev["status"]) in ("brn", "psn", "tox"):
                continue
            if grassy_heal and ("Flying" not in def_curr["types"]) and _norm(def_curr["ability"]) != "levitate":
                continue
            if weather_chip and not any(t in ("Rock", "Ground", "Steel") for t in def_curr["types"]):
                continue
            if "substitute" in def_prev["volatiles"] or "substitute" in def_curr["volatiles"] or "saltcure" in def_curr["volatiles"]:
                continue
            # If attacker used Life Orb on our side that's fine for defender HP, unless defender also held Life Orb (checked above).

            # Case A: FOE attacked OUR mon -> exact integer HP drop filters foe's Atk/SpA!
            if atk_side == 1 and def_side == 0:
                obs_dmg = int(def_prev["hp"]) - int(def_curr["hp"])
                if obs_dmg <= 0 or def_curr["hp"] <= 1:
                    continue
                belief = self._beliefs.get(atk_ti)
                if belief is None:
                    continue
                foe_bs = atk_curr["baseStats"] if (1, atk_ti) in megas_this_turn else atk_prev["baseStats"]
                own_def_stat_name = "def" if info.cat == 0 else "spd"
                own_def_stat = int((def_curr if (0, def_ti) in megas_this_turn else def_prev)["stats"].get(own_def_stat_name, 0))
                if own_def_stat <= 0:
                    continue
                foe_atk_stat_name = "atk" if info.cat == 0 else "spa"
                screen = (prev.own_reflect if info.cat == 0 else prev.own_lightscreen) or prev.own_auroraveil

                ll = np.zeros(len(belief.candidates), dtype=np.float64)
                valid_any = False
                for idx, c in enumerate(belief.candidates):
                    foe_atk_stat = c.raw_stat(foe_bs, foe_atk_stat_name)
                    rng = _estimate_damage_range(
                        bp=info.bp,
                        move_type=info.move_type,
                        cat=info.cat,
                        is_spread=info.is_spread,
                        n_targets=n_targets,
                        atk_stat=foe_atk_stat,
                        atk_boost=int(atk_prev["boosts"].get(foe_atk_stat_name, 0)),
                        def_stat=own_def_stat,
                        def_boost=int(def_prev["boosts"].get(own_def_stat_name, 0)),
                        atk_types=atk_curr["types"] if (1, atk_ti) in megas_this_turn else atk_prev["types"],
                        def_types=def_curr["types"] if (0, def_ti) in megas_this_turn else def_prev["types"],
                        atk_item=atk_prev["item"],
                        atk_item_gone=atk_prev["itemGone"],
                        def_item=def_prev["item"],
                        def_item_gone=def_prev["itemGone"],
                        atk_ability=atk_curr["ability"] if (1, atk_ti) in megas_this_turn else atk_prev["ability"],
                        def_ability=def_curr["ability"] if (0, def_ti) in megas_this_turn else def_prev["ability"],
                        atk_status=atk_prev["status"],
                        weather=w_exec,
                        terrain=t_exec,
                        def_screen=screen,
                    )
                    if rng is None:
                        valid_any = False
                        break
                    lo, hi = rng
                    if lo - 2 <= obs_dmg <= hi + 2:
                        p_like = 1.0
                        valid_any = True
                    elif int(lo * 1.45) - 2 <= obs_dmg <= int(hi * 1.55) + 2:
                        # Possible 1/24 critical hit
                        p_like = 0.15
                        valid_any = True
                    else:
                        dist = min(abs(obs_dmg - lo), abs(obs_dmg - hi))
                        sigma = max(4.0, 0.12 * hi)
                        p_like = max(0.08, math.exp(-0.5 * (dist / sigma) ** 2))
                    ll[idx] = math.log(p_like)

                if valid_any and float(ll.max() - ll.min()) > 1e-3:
                    belief.update_log_likelihood(ll, kind="damage")

            # Case B: OUR mon attacked FOE -> foe public HP% drop filters foe's HP + Def/SpD!
            elif atk_side == 0 and def_side == 1:
                p0 = def_prev["hp_pct"]
                p1 = def_curr["hp_pct"]
                if p0 is None or p1 is None or p1 <= 1 or p0 <= p1:
                    continue
                obs_pct_drop = float(p0 - p1)
                belief = self._beliefs.get(def_ti)
                if belief is None:
                    continue
                foe_bs = def_curr["baseStats"] if (1, def_ti) in megas_this_turn else def_prev["baseStats"]
                own_atk_stat_name = "atk" if info.cat == 0 else "spa"
                own_atk_stat = int((atk_curr if (0, atk_ti) in megas_this_turn else atk_prev)["stats"].get(own_atk_stat_name, 0))
                if own_atk_stat <= 0:
                    continue
                foe_def_stat_name = "def" if info.cat == 0 else "spd"
                screen = (prev.foe_reflect if info.cat == 0 else prev.foe_lightscreen) or prev.foe_auroraveil

                ll = np.zeros(len(belief.candidates), dtype=np.float64)
                valid_any = False
                for idx, c in enumerate(belief.candidates):
                    foe_maxhp = c.raw_stat(foe_bs, "hp")
                    foe_def_stat = c.raw_stat(foe_bs, foe_def_stat_name)
                    rng = _estimate_damage_range(
                        bp=info.bp,
                        move_type=info.move_type,
                        cat=info.cat,
                        is_spread=info.is_spread,
                        n_targets=n_targets,
                        atk_stat=own_atk_stat,
                        atk_boost=int(atk_prev["boosts"].get(own_atk_stat_name, 0)),
                        def_stat=foe_def_stat,
                        def_boost=int(def_prev["boosts"].get(foe_def_stat_name, 0)),
                        atk_types=atk_curr["types"] if (0, atk_ti) in megas_this_turn else atk_prev["types"],
                        def_types=def_curr["types"] if (1, def_ti) in megas_this_turn else def_prev["types"],
                        atk_item=atk_prev["item"],
                        atk_item_gone=atk_prev["itemGone"],
                        def_item=def_prev["item"],
                        def_item_gone=def_prev["itemGone"],
                        atk_ability=atk_curr["ability"] if (0, atk_ti) in megas_this_turn else atk_prev["ability"],
                        def_ability=def_curr["ability"] if (1, def_ti) in megas_this_turn else def_prev["ability"],
                        atk_status=atk_prev["status"],
                        weather=w_exec,
                        terrain=t_exec,
                        def_screen=screen,
                    )
                    if rng is None:
                        valid_any = False
                        break
                    lo_pct = 100.0 * rng[0] / max(1, foe_maxhp)
                    hi_pct = 100.0 * rng[1] / max(1, foe_maxhp)
                    # Showdown integer % rounding introduces up to ±1.5% slack
                    if lo_pct - 2.0 <= obs_pct_drop <= hi_pct + 2.0:
                        p_like = 1.0
                        valid_any = True
                    elif lo_pct * 1.45 - 2.0 <= obs_pct_drop <= hi_pct * 1.55 + 2.0:
                        p_like = 0.15
                        valid_any = True
                    else:
                        dist = min(abs(obs_pct_drop - lo_pct), abs(obs_pct_drop - hi_pct))
                        sigma = max(3.0, 0.12 * hi_pct)
                        p_like = max(0.08, math.exp(-0.5 * (dist / sigma) ** 2))
                    ll[idx] = math.log(p_like)

                if valid_any and float(ll.max() - ll.min()) > 1e-3:
                    belief.update_log_likelihood(ll, kind="damage")

    def sample_spreads_for_worlds(
        self,
        n_worlds: int,
        rng: random.Random,
        n_mons: int = 6,
    ) -> list[list[dict[str, Any]]]:
        """Draw `n_worlds` opponent spread lists (each length `n_mons`, indexed by `teamIndex 0..5`).

        Uses stratified low-variance sampling:
          - World 0 receives each Pokémon's MAP (highest-posterior) spread.
          - Worlds `1..n_worlds-1` draw systematically across the remaining posterior distribution
            so small `W` (e.g. `W = 2`) pairs the MAP hypothesis with a distinct high-mass
            alternative instead of wasting worlds on duplicate or low-probability tail draws.
        """
        worlds: list[list[dict[str, Any]]] = [[] for _ in range(n_worlds)]
        for ti in range(n_mons):
            belief = self._beliefs.get(ti)
            if belief is None:
                fallback = {"evs": [2, 32, 0, 0, 0, 32], "plus": "spe", "minus": "spa"}
                for w in range(n_worlds):
                    worlds[w].append(fallback)
                continue

            probs = belief.probs
            map_idx = int(np.argmax(probs))
            worlds[0].append(belief.candidates[map_idx].to_dict())
            if n_worlds == 1:
                continue

            # Remaining worlds: World 0 already accounts for 1/n_worlds of uniform weight on `map_idx`.
            # Subtract that share from `probs[map_idx]` so the overall distribution across all
            # `n_worlds` remains unbiased for W > 2 while keeping W = 2 MAP + alternative exploration.
            rem = probs.copy()
            if n_worlds == 2:
                rem_mass = 1.0 - float(probs[map_idx])
                if rem_mass > 0.08:
                    rem[map_idx] = 0.0
                    rem /= float(rem.sum())
            else:
                rem[map_idx] = max(0.0, float(probs[map_idx]) - 1.0 / float(n_worlds))
                rem_sum = float(rem.sum())
                if rem_sum > 1e-12:
                    rem /= rem_sum
                else:
                    rem = probs

            cdf = np.cumsum(rem)
            cdf[-1] = 1.0
            u0 = rng.random()
            k_extra = n_worlds - 1
            for j in range(k_extra):
                u = (u0 + j) / k_extra
                pick = int(np.searchsorted(cdf, u, side="right"))
                pick = min(pick, len(belief.candidates) - 1)
                worlds[1 + j].append(belief.candidates[pick].to_dict())
        return worlds

    def sample_posterior(self, rng: random.Random, n_mons: int = 6) -> list[dict[str, Any]]:
        """Draw one independent spread list (length `n_mons`) directly from each mon's posterior."""
        out: list[dict[str, Any]] = []
        for ti in range(n_mons):
            belief = self._beliefs.get(ti)
            if belief is None:
                out.append({"evs": [2, 32, 0, 0, 0, 32], "plus": "spe", "minus": "spa"})
                continue
            cdf = np.cumsum(belief.probs)
            cdf[-1] = 1.0
            pick = min(int(np.searchsorted(cdf, rng.random(), side="right")), len(belief.candidates) - 1)
            out.append(belief.candidates[pick].to_dict())
        return out

    def summary(self) -> dict[int, dict[str, Any]]:
        """Diagnostic snapshot of current beliefs per opposing `teamIndex`."""
        out: dict[int, dict[str, Any]] = {}
        for ti, b in sorted(self._beliefs.items()):
            p = b.probs
            top_idx = np.argsort(-p)[:3]
            out[ti] = {
                "species": b.species,
                "speed_updates": b.speed_updates,
                "damage_updates": b.damage_updates,
                "spe_bounds": (b.spe_lb, b.spe_ub),
                "entropy": round(b.entropy(), 3),
                "top3": [
                    (round(float(p[k]), 3), b.candidates[int(k)].archetype, b.candidates[int(k)].evs,
                     f"+{b.candidates[int(k)].plus}/-{b.candidates[int(k)].minus}")
                    for k in top_idx
                ],
            }
        return out
