"""Move-style classification and tracking across Showdown, eval, replays, and training.

Classifies every active-slot action on normal `move` turns (excluding Team Preview and forced
KO switches) into 5 mutually exclusive primary styles using `ppk_py.dex_tables()` metadata:
- `attack`: Physical or Special damaging move
- `protect`: Protect / Detect / Spiky Shield / Wide Guard / Quick Guard / Endure / etc.
- `boost`: Stat-boosting setup move (Swords Dance, Nasty Plot, Calm Mind, Dragon Dance, Belly Drum, ...)
- `support`: Other Status moves (Tailwind, Trick Room, Follow Me, Spore, Will-O-Wisp, Taunt, Recover, ...)
- `switch`: Voluntary switch on a `move` turn

Also tracks opportunity-conditioned rates (e.g., Protect rate *when Protect was legal*, Boost rate
*when a boost move was legal*, Mega Evolution rate *when Mega was legal*) and doubles tactics
(spread-move share, focus-fire rate, double-Protect, double-Switch).
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import lru_cache
from typing import Any

import numpy as np
import ppk_py

from .actions import (
    COMPONENTS,
    MOVE_ACTIONS,
    MOVE_REQUEST,
    NULL,
    PASS,
    REQUEST_STATE,
    SLOT_ACTIONS,
    SWITCH,
    encode_env_actions,
    slot_action,
)
from .features import MOVE_REQUESTS, NO_ID

STYLE_NONE = 0
STYLE_ATTACK = 1
STYLE_PROTECT = 2
STYLE_BOOST = 3
STYLE_SUPPORT = 4

# Protect / Guard / Endure family (canonical Showdown move IDs).
_PROTECT_MOVE_NAMES = frozenset({
    "protect", "detect", "spikyshield", "kingsshield", "banefulbunker",
    "obstruct", "silktrap", "burningbulwark", "wideguard", "quickguard",
    "matblock", "craftyshield", "endure",
})

# Status moves whose primary purpose is stat boosting (catches handler-driven boosts not
# represented in the static target/self boost columns of `dex_tables()`, e.g. Belly Drum,
# Geomancy, Curse, Focus Energy, plus canonical self/ally setup moves).
_EXTRA_BOOST_MOVE_NAMES = frozenset({
    "acidarmor", "acupressure", "agility", "amnesia", "autotomize", "barrier",
    "bellydrum", "bulkup", "calmmind", "clangoroussoul", "coaching", "coil",
    "cosmicpower", "cottondefense", "curse", "decorate", "defendorder",
    "doubleteam", "dragondance", "filletaway", "focusenergy", "geomancy",
    "growth", "honeclaws", "howl", "irondefense", "meditate", "minimize",
    "nastyplot", "noretreat", "quiverdance", "rockpolish", "sharpen",
    "shellsmash", "shiftgear", "stockpile", "swordsdance", "tailglow",
    "tidyup", "victorydance", "workup",
})

# Moves that switch the user out after executing.
_PIVOT_MOVE_NAMES = frozenset({
    "batonpass", "chillyreception", "flipturn", "partingshot",
    "shedtail", "teleport", "uturn", "voltswitch",
})

# `dex_tables()[0]` target enum values:
#   2 = self, 3 = adjacentAllyOrSelf, 6 = allySide, 11 = adjacentAlly
#   8 = allAdjacent, 9 = allAdjacentFoes
_SELF_OR_ALLY_TARGETS = (2, 3, 6, 11)
_SPREAD_TARGETS = (8, 9)

# Flat metric keys logged to `metrics.jsonl` and plotted in `dashboard.py` / `dashboard.html`.
STYLE_SERIES_KEYS = (
    "style_attack",
    "style_protect",
    "style_boost",
    "style_support",
    "style_switch",
    "style_protect_avail",
    "style_boost_avail",
    "style_support_avail",
    "style_switch_avail",
    "style_mega_avail",
    "style_spread",
    "style_focus_fire",
    "style_double_protect",
    "style_double_switch",
    "style_fake_out_avail",
    "style_pivot_avail",
)


@dataclass(frozen=True)
class MoveStyleTables:
    """Precomputed O(1) lookup arrays indexed by 1-indexed engine move ID (`0..MOVE_VOCAB-1`)."""

    style: np.ndarray  # uint8[MOVE_VOCAB]: STYLE_NONE..STYLE_SUPPORT
    is_spread: np.ndarray  # bool[MOVE_VOCAB]: spread damaging move
    is_pivot: np.ndarray  # bool[MOVE_VOCAB]: self-switching pivot move
    is_fake_out: np.ndarray  # bool[MOVE_VOCAB]: Fake Out


def _lookup_move_ids(names: frozenset[str]) -> set[int]:
    ids: set[int] = set()
    for name in names:
        idx = ppk_py.dex_lookup("move", name)
        if idx is not None and int(idx) > 0:
            ids.add(int(idx))
    return ids


@lru_cache(maxsize=1)
def move_style_tables() -> MoveStyleTables:
    """Build and cache move-style lookup arrays from `ppk_py.dex_tables()`."""
    n_moves = int(ppk_py.MOVE_VOCAB)
    m_buf, _ = ppk_py.dex_tables()
    raw = np.frombuffer(m_buf, dtype=np.float32).reshape(n_moves, -1)

    style = np.zeros(n_moves, dtype=np.uint8)
    is_spread = np.zeros(n_moves, dtype=np.bool_)
    is_pivot = np.zeros(n_moves, dtype=np.bool_)
    is_fake_out = np.zeros(n_moves, dtype=np.bool_)

    protect_ids = _lookup_move_ids(_PROTECT_MOVE_NAMES)
    extra_boost_ids = _lookup_move_ids(_EXTRA_BOOST_MOVE_NAMES)
    pivot_ids = _lookup_move_ids(_PIVOT_MOVE_NAMES)
    fake_out_id = ppk_py.dex_lookup("move", "fakeout")

    for mid in range(1, n_moves):
        r = raw[mid]
        is_phys = r[22] > 0.5
        is_spec = r[23] > 0.5
        is_stat = r[24] > 0.5
        tgt = int(r[3])

        if mid in protect_ids:
            style[mid] = STYLE_PROTECT
        elif is_phys or is_spec:
            style[mid] = STYLE_ATTACK
            if tgt in _SPREAD_TARGETS:
                is_spread[mid] = True
        elif is_stat:
            has_pos_boost = bool(r[48:55].max() > 0.0 or r[55:62].max() > 0.0)
            if mid in extra_boost_ids or (tgt in _SELF_OR_ALLY_TARGETS and has_pos_boost):
                style[mid] = STYLE_BOOST
            else:
                style[mid] = STYLE_SUPPORT

        if mid in pivot_ids:
            is_pivot[mid] = True
        if fake_out_id is not None and mid == int(fake_out_id):
            is_fake_out[mid] = True

    return MoveStyleTables(
        style=style,
        is_spread=is_spread,
        is_pivot=is_pivot,
        is_fake_out=is_fake_out,
    )


def _safe_rate(num: int, den: int) -> float | None:
    if den <= 0:
        return None
    return round(num / den, 4)


@dataclass
class MoveStyleCounter:
    """Losslessly mergeable integer counts for move-style & tactical diagnostics."""

    # Turn-level counts (on `move` requests only)
    turns: int = 0
    mega: int = 0
    mega_avail: int = 0
    double_protect: int = 0
    double_protect_avail: int = 0
    double_switch: int = 0
    double_switch_avail: int = 0
    focus_fire: int = 0
    focus_fire_opp: int = 0

    # Active-slot counts (non-pass actions on `move` requests)
    slots: int = 0
    attack: int = 0
    protect: int = 0
    boost: int = 0
    support: int = 0
    switch: int = 0
    spread: int = 0
    pivot: int = 0
    fake_out: int = 0

    # Per-slot legal availability counts
    attack_avail: int = 0
    protect_avail: int = 0
    boost_avail: int = 0
    support_avail: int = 0
    switch_avail: int = 0
    pivot_avail: int = 0
    fake_out_avail: int = 0

    def merge(self, other: MoveStyleCounter) -> None:
        for f in fields(self):
            setattr(self, f.name, getattr(self, f.name) + getattr(other, f.name))

    @classmethod
    def from_counts(cls, counts: dict[str, Any] | None) -> MoveStyleCounter:
        if not counts:
            return cls()
        kw = {f.name: int(counts.get(f.name, 0) or 0) for f in fields(cls)}
        return cls(**kw)

    def counts_dict(self) -> dict[str, int]:
        return {f.name: int(getattr(self, f.name)) for f in fields(self)}

    def rates(self) -> dict[str, float | None]:
        return {
            "attack": _safe_rate(self.attack, self.slots),
            "protect": _safe_rate(self.protect, self.slots),
            "boost": _safe_rate(self.boost, self.slots),
            "support": _safe_rate(self.support, self.slots),
            "switch": _safe_rate(self.switch, self.slots),
            "attack_avail": _safe_rate(self.attack, self.attack_avail),
            "protect_avail": _safe_rate(self.protect, self.protect_avail),
            "boost_avail": _safe_rate(self.boost, self.boost_avail),
            "support_avail": _safe_rate(self.support, self.support_avail),
            "switch_avail": _safe_rate(self.switch, self.switch_avail),
            "mega_avail": _safe_rate(self.mega, self.mega_avail),
            "spread_of_attacks": _safe_rate(self.spread, self.attack),
            "focus_fire": _safe_rate(self.focus_fire, self.focus_fire_opp),
            "double_protect": _safe_rate(self.double_protect, self.double_protect_avail),
            "double_switch": _safe_rate(self.double_switch, self.double_switch_avail),
            "fake_out_avail": _safe_rate(self.fake_out, self.fake_out_avail),
            "pivot_avail": _safe_rate(self.pivot, self.pivot_avail),
        }

    def to_dict(self) -> dict[str, Any]:
        return {"counts": self.counts_dict(), "rates": self.rates()}

    def flat_metrics(self, prefix: str = "style_") -> dict[str, float]:
        """Compact flat float metrics (omitting `None` entries) for `metrics.jsonl`."""
        r = self.rates()
        mapping = {
            "attack": r["attack"],
            "protect": r["protect"],
            "boost": r["boost"],
            "support": r["support"],
            "switch": r["switch"],
            "protect_avail": r["protect_avail"],
            "boost_avail": r["boost_avail"],
            "support_avail": r["support_avail"],
            "switch_avail": r["switch_avail"],
            "mega_avail": r["mega_avail"],
            "spread": r["spread_of_attacks"],
            "focus_fire": r["focus_fire"],
            "double_protect": r["double_protect"],
            "double_switch": r["double_switch"],
            "fake_out_avail": r["fake_out_avail"],
            "pivot_avail": r["pivot_avail"],
        }
        return {f"{prefix}{k}": v for k, v in mapping.items() if v is not None}

    def _record_move_turn(
        self,
        req_ids_0: tuple[int, int, int, int],
        req_ids_1: tuple[int, int, int, int],
        legal_comps: np.ndarray,
        chosen_comp: np.ndarray,
        tables: MoveStyleTables,
    ) -> None:
        """Update counters for one `move` decision given request move IDs and encoded actions."""
        if len(legal_comps) == 0:
            return
        style_lut = tables.style
        spread_lut = tables.is_spread
        pivot_lut = tables.is_pivot
        fakeout_lut = tables.is_fake_out
        n_vocab = len(style_lut)

        req_pair = (req_ids_0, req_ids_1)
        slot_prot = [False, False]
        slot_sw = [False, False]
        foe_tgt: list[int | None] = [None, None]
        chose_mega = False
        acted_slots = 0

        # Per-slot legal availability flags derived directly from `legal_comps`.
        slot_prot_mask: list[np.ndarray | None] = [None, None]
        slot_sw_mask: list[np.ndarray | None] = [None, None]
        turn_mega_avail = False

        for s in (0, 1):
            c_chosen = int(chosen_comp[s])
            if c_chosen == NULL:
                continue
            a_chosen = c_chosen - s * SLOT_ACTIONS
            if a_chosen == PASS or a_chosen < 0:
                continue

            col = legal_comps[:, s]
            valid = col != NULL
            local = np.where(valid, col - s * SLOT_ACTIONS, -1)
            is_mv = (local >= 0) & (local < MOVE_ACTIONS)
            is_sw = (local >= SWITCH) & (local < PASS)
            slot_sw_mask[s] = is_sw

            # Collect unique legal move slots (0..3) and styles available in this slot.
            req_s = req_pair[s]
            avail_atk = avail_prot = avail_boost = avail_supp = avail_piv = avail_fo = False
            prot_j_mask = 0
            if is_mv.any():
                if (is_mv & ((local & 1) == 1)).any():
                    turn_mega_avail = True
                legal_j = np.unique(local[is_mv] // 10)
                for j_np in legal_j:
                    j = int(j_np)
                    if not (0 <= j < 4):
                        continue
                    mid = req_s[j]
                    if not (0 < mid < n_vocab):
                        continue
                    st = int(style_lut[mid])
                    if st == STYLE_ATTACK:
                        avail_atk = True
                    elif st == STYLE_PROTECT:
                        avail_prot = True
                        prot_j_mask |= 1 << j
                    elif st == STYLE_BOOST:
                        avail_boost = True
                    elif st == STYLE_SUPPORT:
                        avail_supp = True
                    if pivot_lut[mid]:
                        avail_piv = True
                    if fakeout_lut[mid]:
                        avail_fo = True
            if prot_j_mask:
                mv_j = np.where(is_mv, local // 10, -1)
                p_mask = np.zeros(len(local), dtype=np.bool_)
                for j in range(4):
                    if prot_j_mask & (1 << j):
                        p_mask |= (mv_j == j)
                slot_prot_mask[s] = p_mask
            avail_sw = bool(is_sw.any())

            acted_slots += 1
            self.slots += 1
            if avail_atk:
                self.attack_avail += 1
            if avail_prot:
                self.protect_avail += 1
            if avail_boost:
                self.boost_avail += 1
            if avail_supp:
                self.support_avail += 1
            if avail_sw:
                self.switch_avail += 1
            if avail_piv:
                self.pivot_avail += 1
            if avail_fo:
                self.fake_out_avail += 1

            # Record the chosen action for slot `s`.
            if SWITCH <= a_chosen < PASS:
                self.switch += 1
                slot_sw[s] = True
            elif 0 <= a_chosen < MOVE_ACTIONS:
                j = a_chosen // 10
                tgt_code = (a_chosen // 2) % 5
                if a_chosen & 1:
                    chose_mega = True
                mid = req_s[j] if 0 <= j < 4 else 0
                if 0 < mid < n_vocab:
                    st = int(style_lut[mid])
                    if st == STYLE_ATTACK:
                        self.attack += 1
                        if spread_lut[mid]:
                            self.spread += 1
                        elif tgt_code in (3, 4):  # single-target foe (+1 or +2)
                            foe_tgt[s] = tgt_code
                    elif st == STYLE_PROTECT:
                        self.protect += 1
                        slot_prot[s] = True
                    elif st == STYLE_BOOST:
                        self.boost += 1
                    elif st == STYLE_SUPPORT:
                        self.support += 1
                    else:
                        # Unknown / fallback damaging move (e.g. Struggle)
                        self.attack += 1
                    if pivot_lut[mid]:
                        self.pivot += 1
                    if fakeout_lut[mid]:
                        self.fake_out += 1
                else:
                    self.attack += 1

        if acted_slots == 0:
            return

        self.turns += 1
        if turn_mega_avail:
            self.mega_avail += 1
            if chose_mega:
                self.mega += 1
        if slot_prot_mask[0] is not None and slot_prot_mask[1] is not None:
            if bool((slot_prot_mask[0] & slot_prot_mask[1]).any()):
                self.double_protect_avail += 1
                if slot_prot[0] and slot_prot[1]:
                    self.double_protect += 1
        if slot_sw_mask[0] is not None and slot_sw_mask[1] is not None:
            if bool((slot_sw_mask[0] & slot_sw_mask[1]).any()):
                self.double_switch_avail += 1
                if slot_sw[0] and slot_sw[1]:
                    self.double_switch += 1
        if foe_tgt[0] is not None and foe_tgt[1] is not None:
            self.focus_fire_opp += 1
            if foe_tgt[0] == foe_tgt[1]:
                self.focus_fire += 1

    def record_round_decisions(self, rd: Any) -> None:
        """Vectorized recording of all `move`-turn decisions in an `Arena` `RoundDecisions` batch."""
        obs = rd.obs
        if len(obs) == 0:
            return
        move_rows = np.flatnonzero(obs[:, REQUEST_STATE] == MOVE_REQUEST)
        if len(move_rows) == 0:
            return

        comps_list = rd.comps
        actions = rd.actions
        valid_rows: list[int] = []
        valid_comps: list[np.ndarray] = []
        valid_acts: list[int] = []
        for idx_np in move_rows:
            i = int(idx_np)
            c_arr = comps_list[i]
            act = int(actions[i])
            if 0 <= act < len(c_arr):
                valid_rows.append(i)
                valid_comps.append(c_arr)
                valid_acts.append(act)
        m = len(valid_rows)
        if m == 0:
            return

        tables = move_style_tables()
        style_lut = tables.style
        spread_lut = tables.is_spread
        pivot_lut = tables.is_pivot
        fakeout_lut = tables.is_fake_out
        n_vocab = len(style_lut)

        row_idx = np.asarray(valid_rows, dtype=np.int64)
        obs_m = obs[row_idx]  # [M, OBS_LEN]
        j_range = np.arange(4, dtype=np.int64)

        # Extract 1-indexed request move IDs [M, 4] for each active slot.
        req_ids: list[np.ndarray] = []
        req_style: list[np.ndarray] = []
        req_spread: list[np.ndarray] = []
        req_pivot: list[np.ndarray] = []
        req_fakeout: list[np.ndarray] = []
        for s in (0, 1):
            at = MOVE_REQUESTS[s]
            cnt = obs_m[:, at].astype(np.int64)
            raw = obs_m[:, at + 1 + 3 * j_range]  # [M, 4]
            ok = (j_range[None, :] < cnt[:, None]) & (raw != NO_ID) & (raw >= 0.0)
            mid = np.where(ok, raw.astype(np.int64) + 1, 0)
            mid = np.where((mid > 0) & (mid < n_vocab), mid, 0)
            req_ids.append(mid)
            req_style.append(style_lut[mid])
            req_spread.append(spread_lut[mid])
            req_pivot.append(pivot_lut[mid])
            req_fakeout.append(fakeout_lut[mid])

        # Concatenate all legal action rows into one flat array [R, 2] with per-row owner [R].
        lens = np.fromiter((len(c) for c in valid_comps), dtype=np.int64, count=m)
        starts = np.empty(m, dtype=np.int64)
        starts[0] = 0
        if m > 1:
            np.cumsum(lens[:-1], out=starts[1:])
        all_comps = np.concatenate(valid_comps, axis=0)  # [R, 4]
        chosen_idx = starts + np.asarray(valid_acts, dtype=np.int64)
        chosen = all_comps[chosen_idx, :2]  # [M, 2]
        owner = np.repeat(np.arange(m, dtype=np.int64), lens)  # [R]

        slot_acted = [np.zeros(m, dtype=np.bool_), np.zeros(m, dtype=np.bool_)]
        slot_prot_chosen = [np.zeros(m, dtype=np.bool_), np.zeros(m, dtype=np.bool_)]
        slot_sw_chosen = [np.zeros(m, dtype=np.bool_), np.zeros(m, dtype=np.bool_)]
        foe_tgt = [np.zeros(m, dtype=np.int8), np.zeros(m, dtype=np.int8)]
        chose_mega = np.zeros(m, dtype=np.bool_)
        turn_mega_avail = np.zeros(m, dtype=np.bool_)
        slot_prot_legal: list[np.ndarray] = []
        slot_sw_legal: list[np.ndarray] = []
        m_idx = np.arange(m, dtype=np.int64)

        for s in (0, 1):
            c_ch = chosen[:, s]
            a_ch = np.where(c_ch != NULL, c_ch - s * SLOT_ACTIONS, -1)
            acted = (a_ch >= 0) & (a_ch != PASS)
            slot_acted[s] = acted

            col = all_comps[:, s]
            local = np.where(col != NULL, col - s * SLOT_ACTIONS, -1)
            is_mv = (local >= 0) & (local < MOVE_ACTIONS)
            is_sw = (local >= SWITCH) & (local < PASS)
            slot_sw_legal.append(is_sw)

            j_all = np.where(is_mv, local // 10, 0)
            j_all = np.clip(j_all, 0, 3)
            st_all = np.where(is_mv, req_style[s][owner, j_all], 0)
            piv_all = is_mv & req_pivot[s][owner, j_all]
            fo_all = is_mv & req_fakeout[s][owner, j_all]
            is_prot_all = st_all == STYLE_PROTECT
            slot_prot_legal.append(is_prot_all)

            # Pack per-legal-row availability flags into a single uint8 bitmask and reduce per decision!
            bits = (
                ((st_all == STYLE_ATTACK).astype(np.uint8) << 0)
                | (is_prot_all.astype(np.uint8) << 1)
                | ((st_all == STYLE_BOOST).astype(np.uint8) << 2)
                | ((st_all == STYLE_SUPPORT).astype(np.uint8) << 3)
                | (is_sw.astype(np.uint8) << 4)
                | (piv_all.astype(np.uint8) << 5)
                | (fo_all.astype(np.uint8) << 6)
                | ((is_mv & ((local & 1) == 1)).astype(np.uint8) << 7)
            )
            avail = np.bitwise_or.reduceat(bits, starts)  # [M]

            self.slots += int(acted.sum())
            self.attack_avail += int((acted & ((avail & 1) != 0)).sum())
            self.protect_avail += int((acted & ((avail & 2) != 0)).sum())
            self.boost_avail += int((acted & ((avail & 4) != 0)).sum())
            self.support_avail += int((acted & ((avail & 8) != 0)).sum())
            self.switch_avail += int((acted & ((avail & 16) != 0)).sum())
            self.pivot_avail += int((acted & ((avail & 32) != 0)).sum())
            self.fake_out_avail += int((acted & ((avail & 64) != 0)).sum())
            turn_mega_avail |= acted & ((avail & 128) != 0)

            ch_sw = acted & (a_ch >= SWITCH) & (a_ch < PASS)
            ch_mv = acted & (a_ch >= 0) & (a_ch < MOVE_ACTIONS)
            slot_sw_chosen[s] = ch_sw
            self.switch += int(ch_sw.sum())

            if ch_mv.any():
                j_ch = np.clip(np.where(ch_mv, a_ch // 10, 0), 0, 3)
                tgt_ch = (a_ch // 2) % 5
                chose_mega |= ch_mv & ((a_ch & 1) == 1)

                st_ch = req_style[s][m_idx, j_ch]
                sp_ch = req_spread[s][m_idx, j_ch]
                pv_ch = req_pivot[s][m_idx, j_ch]
                fo_ch = req_fakeout[s][m_idx, j_ch]

                is_atk_c = ch_mv & ((st_ch == STYLE_ATTACK) | (st_ch == STYLE_NONE))
                is_prot_c = ch_mv & (st_ch == STYLE_PROTECT)
                is_bst_c = ch_mv & (st_ch == STYLE_BOOST)
                is_sup_c = ch_mv & (st_ch == STYLE_SUPPORT)

                slot_prot_chosen[s] = is_prot_c
                self.attack += int(is_atk_c.sum())
                self.protect += int(is_prot_c.sum())
                self.boost += int(is_bst_c.sum())
                self.support += int(is_sup_c.sum())
                self.spread += int((ch_mv & (st_ch == STYLE_ATTACK) & sp_ch).sum())
                self.pivot += int((ch_mv & pv_ch).sum())
                self.fake_out += int((ch_mv & fo_ch).sum())

                st_single_foe = ch_mv & (st_ch == STYLE_ATTACK) & (~sp_ch) & ((tgt_ch == 3) | (tgt_ch == 4))
                foe_tgt[s] = np.where(st_single_foe, tgt_ch.astype(np.int8), 0)

        any_acted = slot_acted[0] | slot_acted[1]
        both_acted = slot_acted[0] & slot_acted[1]
        self.turns += int(any_acted.sum())

        mega_av = any_acted & turn_mega_avail
        self.mega_avail += int(mega_av.sum())
        self.mega += int((mega_av & chose_mega).sum())

        dbl_prot_av = both_acted & (np.bitwise_or.reduceat((slot_prot_legal[0] & slot_prot_legal[1]).astype(np.uint8), starts) != 0)
        self.double_protect_avail += int(dbl_prot_av.sum())
        self.double_protect += int((dbl_prot_av & slot_prot_chosen[0] & slot_prot_chosen[1]).sum())

        dbl_sw_av = both_acted & (np.bitwise_or.reduceat((slot_sw_legal[0] & slot_sw_legal[1]).astype(np.uint8), starts) != 0)
        self.double_switch_avail += int(dbl_sw_av.sum())
        self.double_switch += int((dbl_sw_av & slot_sw_chosen[0] & slot_sw_chosen[1]).sum())

        ff_opp = (foe_tgt[0] != 0) & (foe_tgt[1] != 0)
        self.focus_fire_opp += int(ff_opp.sum())
        self.focus_fire += int((ff_opp & (foe_tgt[0] == foe_tgt[1])).sum())

    def record_env_choice(
        self,
        env: ppk_py.Env,
        side: int,
        choice: str | None,
    ) -> None:
        """Record a single Showdown choice string against a pre-step `ppk_py.Env`.

        Safe to call on any request state (no-op on Team Preview, `forceSwitch`, or `None`).
        """
        if not choice or env.request_state(side) != "move":
            return
        obs_flat = np.frombuffer(env.observation_array(side), dtype=np.float32)
        if int(obs_flat[REQUEST_STATE]) != MOVE_REQUEST:
            return
        legal_comps = encode_env_actions(env, side, obs_flat)
        if len(legal_comps) == 0:
            return

        tables = move_style_tables()
        n_vocab = len(tables.style)
        r0 = _extract_req_ids(obs_flat, MOVE_REQUESTS[0], n_vocab)
        r1 = _extract_req_ids(obs_flat, MOVE_REQUESTS[1], n_vocab)

        req = env.observation(side).get("request") or {}
        active = req.get("active") or []
        slot_moves = [[m["id"] for m in a.get("moves", ())] for a in active]

        chosen = np.full(COMPONENTS, NULL, dtype=np.int16)
        parts = [p.strip() for p in choice.split(",")]
        for s, part in enumerate(parts[:2]):
            moves_s = slot_moves[s] if s < len(slot_moves) else []
            try:
                chosen[s] = s * SLOT_ACTIONS + slot_action(part, moves_s)
            except ValueError:
                # Fallback for rare canonical forms like `move struggle` or `move recharge`
                words = part.split()
                if words and words[0] == "move":
                    mega = 1 if len(words) >= 3 and words[-1] == "mega" else 0
                    chosen[s] = s * SLOT_ACTIONS + mega
                elif words and words[0] == "switch":
                    chosen[s] = s * SLOT_ACTIONS + SWITCH
                else:
                    chosen[s] = s * SLOT_ACTIONS + PASS

        self._record_move_turn(r0, r1, legal_comps, chosen, tables)


def _extract_req_ids(obs_row: np.ndarray, at: int, n_vocab: int) -> tuple[int, int, int, int]:
    cnt = int(obs_row[at])
    out = [0, 0, 0, 0]
    for j in range(min(cnt, 4)):
        raw = float(obs_row[at + 1 + 3 * j])
        if raw != NO_ID and raw >= 0.0:
            mid = int(raw) + 1
            if 0 < mid < n_vocab:
                out[j] = mid
    return (out[0], out[1], out[2], out[3])


def merge_move_style_dicts(dicts: list[dict[str, Any] | None]) -> dict[str, Any] | None:
    """Merge serialized `{"ours": ..., "opponent": ...}` or single-side style dicts losslessly."""
    valid = [d for d in dicts if isinstance(d, dict) and d]
    if not valid:
        return None
    if "ours" in valid[0] or "opponent" in valid[0]:
        out: dict[str, Any] = {}
        for side_key in ("ours", "opponent"):
            acc = MoveStyleCounter()
            any_side = False
            for d in valid:
                sub = d.get(side_key)
                if isinstance(sub, dict) and sub.get("counts"):
                    acc.merge(MoveStyleCounter.from_counts(sub["counts"]))
                    any_side = True
            if any_side and acc.turns > 0:
                out[side_key] = acc.to_dict()
        return out or None
    acc = MoveStyleCounter()
    for d in valid:
        if d.get("counts"):
            acc.merge(MoveStyleCounter.from_counts(d["counts"]))
    return acc.to_dict() if acc.turns > 0 else None


def _fmt_pct(v: float | None) -> str:
    return f"{v * 100:5.1f}%" if v is not None else "   n/a"


def _fmt_diff(a: float | None, b: float | None) -> str:
    if a is None or b is None:
        return "     —"
    return f"{(a - b) * 100:+6.1f}pp"


def format_style_table(
    ours: MoveStyleCounter | dict[str, Any],
    opp: MoveStyleCounter | dict[str, Any] | None = None,
    *,
    ours_label: str = "Ours",
    opp_label: str = "Opp",
    indent: str = "  ",
) -> str:
    """Format a compact single-bot or side-by-side move-style comparison table."""
    c_ours = ours if isinstance(ours, MoveStyleCounter) else MoveStyleCounter.from_counts(ours.get("counts"))
    r_ours = c_ours.rates()
    if c_ours.turns == 0:
        return ""

    c_opp = (
        None
        if opp is None
        else (opp if isinstance(opp, MoveStyleCounter) else MoveStyleCounter.from_counts(opp.get("counts")))
    )
    if c_opp is not None and c_opp.turns == 0:
        c_opp = None
    r_opp = c_opp.rates() if c_opp is not None else None

    primary_rows = [
        ("Attack", "attack", None),
        ("Protect", "protect", "protect_avail"),
        ("Boost / Setup", "boost", "boost_avail"),
        ("Support / Status", "support", "support_avail"),
        ("Switch (vol)", "switch", "switch_avail"),
    ]
    tactical_rows = [
        ("Mega (when avail)", "mega_avail"),
        ("Spread / Attacks", "spread_of_attacks"),
        ("Focus Fire", "focus_fire"),
        ("Fake Out (avail)", "fake_out_avail"),
        ("Pivot (avail)", "pivot_avail"),
        ("Double Protect", "double_protect"),
        ("Double Switch", "double_switch"),
    ]

    lines: list[str] = []
    if c_opp is None or r_opp is None:
        lines.append(f"{indent}Move Style [{ours_label}] ({c_ours.turns:,d} turns, {c_ours.slots:,d} slot actions):")
        for label, key, avail_key in primary_rows:
            avail_s = f"  (when avail: {_fmt_pct(r_ours[avail_key]).strip()})" if avail_key and r_ours[avail_key] is not None else ""
            lines.append(f"{indent}  {label:18s} {_fmt_pct(r_ours[key])}{avail_s}")
        for label, key in tactical_rows:
            if r_ours[key] is not None:
                lines.append(f"{indent}  {label:18s} {_fmt_pct(r_ours[key])}")
        return "\n".join(lines)

    o_lbl = ours_label[:12]
    p_lbl = opp_label[:12]
    lines.append(
        f"{indent}Move Style ({o_lbl}: {c_ours.turns:,d} turns/{c_ours.slots:,d} slots"
        f" vs {p_lbl}: {c_opp.turns:,d} turns/{c_opp.slots:,d} slots):"
    )
    lines.append(f"{indent}  {'Metric':18s} {o_lbl:>8s} {p_lbl:>8s} {'Diff':>8s}   {'When Legal (Ours vs Opp)':s}")
    for label, key, avail_key in primary_rows:
        avail_s = ""
        if avail_key and (r_ours[avail_key] is not None or r_opp[avail_key] is not None):
            avail_s = (
                f"   {_fmt_pct(r_ours[avail_key]).strip()} vs {_fmt_pct(r_opp[avail_key]).strip()}"
                f" ({_fmt_diff(r_ours[avail_key], r_opp[avail_key]).strip()})"
            )
        lines.append(
            f"{indent}  {label:18s} {_fmt_pct(r_ours[key]):>8s} {_fmt_pct(r_opp[key]):>8s}"
            f" {_fmt_diff(r_ours[key], r_opp[key]):>8s}{avail_s}"
        )
    for label, key in tactical_rows:
        if r_ours[key] is None and r_opp[key] is None:
            continue
        lines.append(
            f"{indent}  {label:18s} {_fmt_pct(r_ours[key]):>8s} {_fmt_pct(r_opp[key]):>8s}"
            f" {_fmt_diff(r_ours[key], r_opp[key]):>8s}"
        )
    return "\n".join(lines)
