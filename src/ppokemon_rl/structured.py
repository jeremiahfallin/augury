"""R17 structured observation buffers and static `dex_tables()` loader.

Bridges `ppk_py.VecEnv.observe_structured_into` / `Env.observe_structured_into` and
`ppk_py.dex_tables()` into compact, PyTorch-ready tensors for `LoopedEntityTransformer`:

- `field`: `float32[..., 42]` — field, weather, terrain, rooms, screens, Tailwind, hazards, series
- `mon_ids`: `int16[..., 12, 10]` — species, item, ability, 4 moves, 2 live types, added type (+1, 0=none)
- `mon_feats`: `float32[..., 12, 237]` — live headers, HP, status, boosts, mega, 68×3 volatiles, stats, PP
- `history`: `int16[..., 16, 5]` — 16-event egocentric battle transcript `(kind, side, mon_row, target_row, arg)`
- `extra`: `float32[..., 102]` — compact lossless bridge from flat `obs`:
    - `[0..6]` own live slot → `teamIndex` mapping (aligns `switch 1..6` and `auxiliary.py` with `mon_*` rows 0..5)
    - `[6..14]` active slot 0 & 1 request move IDs (+1, 0=none; matches `legal_actions` move index 0..3)
    - `[14..30]` request flags: `forceSwitch[2]`, slot 0 `(disabled[4], trapped, maybeTrapped, canMegaEvo)`,
      slot 1 `(disabled[4], trapped, maybeTrapped, canMegaEvo)`
    - `[30..102]` R05 battle-scoped base stats (`12 × 6`: own `0..5` in `teamIndex` order, foe `6..11` in `foe_entries` order)
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import ppk_py
import torch

from .features import (
    MOVE_REQUESTS,
    NO_ID,
    OVR_FOE_BASE,
    OVR_FOE_STRIDE,
    OVR_OWN_BASE,
    OVR_OWN_STRIDE,
    OWN_BASE,
    OWN_COUNT,
    OWN_STRIDE,
    TEAM_SIZE,
)

STRUCT_VERSION = 1
FIELD_DIM = 42
MON_ROWS = 12
MON_IDS = 10
MON_FEATS = 237
HISTORY_LEN = 16
HISTORY_COLS = 5
EXTRA_DIM = 6 + 8 + 16 + 12 * 6  # 102

# Key `mon_feats` column indices from Rust `structured.rs` (`ANNOUNCED_N = 68`):
MON_KNOWN_COL = 1
MON_ACTIVE_A_COL = 2
MON_ACTIVE_B_COL = 3
MON_FAINTED_COL = 4
MON_MEGA_COL = 20
MON_ITEM_GONE_COL = 23
MON_VOLATILE_START = 24
MON_ANNOUNCED_N = 68
MON_PERISH_VOL_IDX = 41
MON_PERISH_PRESENT_COL = MON_VOLATILE_START + MON_PERISH_VOL_IDX  # 65: 1.0 when perishsong active
MON_PERISH_DURATION_COL = MON_VOLATILE_START + MON_ANNOUNCED_N + MON_PERISH_VOL_IDX  # 133: 3 -> 2 -> 1
MON_STAT_START = MON_VOLATILE_START + 3 * MON_ANNOUNCED_N  # 228: [atk, def, spa, spd, spe] (own-only by default)
MON_STAT_END = MON_STAT_START + 5  # 233
MON_STAT_SLICE = slice(MON_STAT_START, MON_STAT_END)

_SLOTS = np.arange(TEAM_SIZE)
_OWN_TEAM_IDX = OWN_BASE + OWN_STRIDE * _SLOTS
_OWN_OVR_SLICE = OVR_OWN_BASE + OVR_OWN_STRIDE * _SLOTS[:, None] + np.arange(6)
_FOE_OVR_SLICE = OVR_FOE_BASE + OVR_FOE_STRIDE * _SLOTS[:, None] + np.arange(5, 11)
_REQ_MOVE_COLS = np.array(
    [at + 1 + 3 * j for at in MOVE_REQUESTS for j in range(4)], dtype=np.int64
)
_REQ_FLAG_COLS = np.array(
    [7, 8,
     MOVE_REQUESTS[0] + 3, MOVE_REQUESTS[0] + 6, MOVE_REQUESTS[0] + 9, MOVE_REQUESTS[0] + 12,
     MOVE_REQUESTS[0] + 13, MOVE_REQUESTS[0] + 14, MOVE_REQUESTS[0] + 15,
     MOVE_REQUESTS[1] + 3, MOVE_REQUESTS[1] + 6, MOVE_REQUESTS[1] + 9, MOVE_REQUESTS[1] + 12,
     MOVE_REQUESTS[1] + 13, MOVE_REQUESTS[1] + 14, MOVE_REQUESTS[1] + 15],
    dtype=np.int64,
)

# Columns of `dex_tables()[0]` (`MOVE_FEATURES = 73`):
#   0: base_power, 1: accuracy, 2: priority, 3: target (enum),
#   4..22: type one-hot (18), 22..25: category one-hot (3), 25..45: 20 gameplay flags,
#   45..48: recoil/drain/heal, 48..55: target boosts (7), 55..62: self boosts (7),
#   62..69: 7 condition ids (+1), 69: secondary_chance, 70: multihit, 71: ohko, 72: unused pad.
MOVE_NUM_COLS = np.array(
    [0, 1, 2] + list(range(4, 62)) + [69, 70, 71], dtype=np.int64
)  # 64 continuous/binary features (+ 7 cond-present flags = 71)
MOVE_TARGET_COL = 3
MOVE_COND_COLS = np.arange(62, 69, dtype=np.int64)
MOVE_NUM_DIM = len(MOVE_NUM_COLS) + len(MOVE_COND_COLS)  # 71
SPECIES_FEAT_DIM = 26


def check_structured_engine() -> None:
    if (
        getattr(ppk_py, "STRUCTURED_OBS_VERSION", None) != STRUCT_VERSION
        or ppk_py.FIELD_FEATURES != FIELD_DIM
        or ppk_py.MON_ROWS != MON_ROWS
        or ppk_py.MON_IDS != MON_IDS
        or ppk_py.MON_FEATURES != MON_FEATS
        or ppk_py.HISTORY_LEN != HISTORY_LEN
    ):
        raise RuntimeError(
            "Engine R17 structured observation constants do not match structured.py: "
            f"ver={getattr(ppk_py, 'STRUCTURED_OBS_VERSION', None)}, "
            f"field={ppk_py.FIELD_FEATURES}, mon=({ppk_py.MON_ROWS},{ppk_py.MON_IDS},{ppk_py.MON_FEATURES}), "
            f"hist={ppk_py.HISTORY_LEN}"
        )


@lru_cache(maxsize=1)
def dex_tables_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cached, normalized static dex tables from `ppk_py.dex_tables()`.

    Returns:
        move_num: `[MOVE_VOCAB, 71]` float32 (scaled continuous/binary move features + 7 cond-present flags)
        move_target: `[MOVE_VOCAB]` int64 (target enum 0..16)
        move_cond: `[MOVE_VOCAB, 7]` int64 (induced condition IDs +1, 0=none, clamped to 0..1023)
        species_feat: `[SPECIES_VOCAB, 26]` float32 (base stats/100, 18-type one-hot, is_mega, log_weight/7)
    """
    m_buf, s_buf = ppk_py.dex_tables()
    raw_m = np.frombuffer(m_buf, dtype=np.float32).reshape(ppk_py.MOVE_VOCAB, -1).copy()
    raw_s = np.frombuffer(s_buf, dtype=np.float32).reshape(ppk_py.SPECIES_VOCAB, SPECIES_FEAT_DIM).copy()

    # Scale move continuous features to ~O(1)
    m_num = raw_m[:, MOVE_NUM_COLS].copy()
    m_num[:, 0] /= 100.0  # base_power
    m_num[:, 2] /= 5.0  # priority
    # Boost columns within MOVE_NUM_COLS: indices 47..61 (14 cols: target boosts + self boosts)
    m_num[:, 47:61] /= 6.0
    m_num[:, 62] /= 5.0  # multihit

    cond_raw = raw_m[:, MOVE_COND_COLS]
    cond_present = (cond_raw > 0).astype(np.float32)
    move_num = np.concatenate([m_num, cond_present], axis=1).astype(np.float32)

    move_target = np.clip(raw_m[:, MOVE_TARGET_COL].astype(np.int64), 0, 16)
    move_cond = np.where(cond_raw > 0, (cond_raw.astype(np.int64) - 1) % 1023 + 1, 0)

    # Scale species features to ~O(1)
    raw_s[:, 0:6] /= 100.0
    raw_s[:, 25] /= 7.0
    return move_num, move_target, move_cond, raw_s.astype(np.float32)


@lru_cache(maxsize=1)
def legal_dex_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cached Pokédex legal lookup masks aligned with Rust R17 `+1` vocab IDs.

    Returns:
        legal_mv_mask: `[SPECIES_VOCAB, MOVE_VOCAB]` bool (learnset per species; Mega/alt formes
            inherit their `baseSpecies` learnset)
        legal_ab_mask: `[SPECIES_VOCAB, ABILITY_VOCAB]` bool (legal abilities per species)
        legal_mega_mask: `[SPECIES_VOCAB, ITEM_VOCAB]` bool (legal Mega stones per base species)
    """
    import json
    import re

    from .cts import cts_dex_maps
    from .engine import active_regulation_dir

    n_sp = int(ppk_py.SPECIES_VOCAB)
    n_mv = int(ppk_py.MOVE_VOCAB)
    n_ab = int(ppk_py.ABILITY_VOCAB)
    n_it = int(ppk_py.ITEM_VOCAB)

    mv_mask = np.zeros((n_sp, n_mv), dtype=bool)
    ab_mask = np.zeros((n_sp, n_ab), dtype=bool)
    mega_mask = np.zeros((n_sp, n_it), dtype=bool)

    maps = cts_dex_maps("none")
    def norm(s):
        return re.sub(r"[^a-z0-9]+", "", str(s or "").lower())

    # Resolve changesFrom & baseSpecies maps from active regulation species.json so Mega/alt
    # formes inherit learnsets (e.g. Floette-Mega -> changesFrom Floette-Eternal, since base
    # Floette is not legal in Reg M-C/M-D).
    base_by_sp: dict[str, str] = {}
    changes_from_by_sp: dict[str, str] = {}
    all_sp_names: set[str] = set(maps.species_to_id.keys())
    reg_dir = active_regulation_dir()
    if reg_dir is not None and (reg_dir / "species.json").is_file():
        for entry in json.loads((reg_dir / "species.json").read_text(encoding="utf-8")):
            sp_n = norm(entry.get("id") or entry.get("name"))
            if not sp_n:
                continue
            all_sp_names.add(sp_n)
            cf_n = norm(entry.get("changesFrom"))
            if cf_n:
                changes_from_by_sp[sp_n] = cf_n
            bs_n = norm(entry.get("baseSpecies") or sp_n)
            if bs_n:
                base_by_sp[sp_n] = bs_n

    for sp_n in sorted(all_sp_names):
        sp_id = maps.species_to_id.get(sp_n)
        if sp_id is None:
            looked = ppk_py.dex_lookup("species", sp_n)
            if looked is not None and 0 < int(looked) < n_sp:
                sp_id = int(looked)
        if sp_id is None or sp_id <= 0 or sp_id >= n_sp:
            continue

        cf_n = changes_from_by_sp.get(sp_n, "")
        base_n = base_by_sp.get(sp_n, sp_n)

        mvs = (
            maps.legal_moves_by_species.get(sp_n)
            or (maps.legal_moves_by_species.get(cf_n) if cf_n else None)
            or maps.legal_moves_by_species.get(base_n)
            or ()
        )
        for m in mvs:
            mid = maps.move_to_id.get(m)
            if mid is not None and 0 < mid < n_mv:
                mv_mask[sp_id, mid] = True

        abs_t = (
            maps.legal_abilities_by_species.get(sp_n)
            or (maps.legal_abilities_by_species.get(cf_n) if cf_n else None)
            or maps.legal_abilities_by_species.get(base_n)
            or ()
        )
        for a in abs_t:
            aid = maps.ability_to_id.get(a)
            if aid is not None and 0 < aid < n_ab:
                ab_mask[sp_id, aid] = True

        megas = maps.mega_stones_by_species.get(sp_n) or ()
        for it in megas:
            iid = maps.item_to_id.get(it)
            if iid is not None and 0 < iid < n_it:
                mega_mask[sp_id, iid] = True

    return mv_mask, ab_mask, mega_mask


def extract_extra(
    flat_obs: np.ndarray,
    *,
    out: np.ndarray | None = None,
    own_ovr_buf: np.ndarray | None = None,
) -> np.ndarray:
    """Extract the compact `[B, 102]` bridge (live-slot mapping, request moves/flags, R05 base stats)
    from flat v2 observations `[B, OBS_LEN]`."""
    b = flat_obs.shape[0]
    if out is None:
        out = np.zeros((b, EXTRA_DIM), dtype=np.float32)
    else:
        out.fill(0.0)
    # 1. Live slot -> teamIndex mapping [B, 6]
    own_cnt = flat_obs[:, OWN_COUNT].astype(np.int64)
    team_idx = flat_obs[:, _OWN_TEAM_IDX].astype(np.int64)
    slot_valid = _SLOTS[None, :] < own_cnt[:, None]
    # Fallback to identity index for empty/padding slots so gather is always in-bounds 0..5.
    safe_idx = np.where(slot_valid, np.clip(team_idx, 0, TEAM_SIZE - 1), _SLOTS[None, :])
    out[:, 0:6] = safe_idx.astype(np.float32)

    # 2. Active request move IDs (+1 so 0=none, clamped to MOVE_VOCAB-1) [B, 8]
    req_counts_0 = flat_obs[:, MOVE_REQUESTS[0]].astype(np.int64)
    req_counts_1 = flat_obs[:, MOVE_REQUESTS[1]].astype(np.int64)
    mv_raw = flat_obs[:, _REQ_MOVE_COLS]
    mv_valid = np.concatenate([
        np.arange(4)[None, :] < req_counts_0[:, None],
        np.arange(4)[None, :] < req_counts_1[:, None],
    ], axis=1) & (mv_raw != NO_ID) & (mv_raw >= 0)
    mv_id = np.where(mv_valid, np.clip(mv_raw.astype(np.int64) + 1, 0, ppk_py.MOVE_VOCAB - 1), 0)
    out[:, 6:14] = mv_id.astype(np.float32)

    # 3. Request flags [B, 16]
    out[:, 14:30] = flat_obs[:, _REQ_FLAG_COLS]

    # 4. R05 battle-scoped base stats [B, 12, 6] / 100.0
    # Own base stats in flat_obs are in live slot order -> scatter into teamIndex order (rows 0..5)
    # so they align 1-to-1 with `mon_ids[:, 0:6]` / `mon_feats[:, 0:6]`. Invalid live slots (e.g.
    # slots 4..5 after Bring-6-Pick-4 team preview) scatter into discard row 6 so they never
    # overwrite a brought Pokémon whose original teamIndex is 4 or 5.
    own_ovr_live = flat_obs[:, _OWN_OVR_SLICE]  # [B, 6, 6]
    scatter_idx = np.where(slot_valid, np.clip(team_idx, 0, TEAM_SIZE - 1), TEAM_SIZE)
    if own_ovr_buf is None:
        own_ovr_buf = np.zeros((b, TEAM_SIZE + 1, 6), dtype=np.float32)
    else:
        own_ovr_buf.fill(0.0)
    rows = np.arange(b)[:, None]
    own_ovr_buf[rows, scatter_idx] = own_ovr_live
    own_ovr_team = own_ovr_buf[:, :TEAM_SIZE, :]
    foe_ovr = flat_obs[:, _FOE_OVR_SLICE]  # [B, 6, 6] (already in foe_entries order!)
    np.multiply(own_ovr_team.reshape(b, 36), 0.01, out=out[:, 30:66])
    np.multiply(foe_ovr.reshape(b, 36), 0.01, out=out[:, 66:102])
    return out


@dataclass
class StructuredObs:
    """A batch (or single frame) of R17 structured observations + compact flat bridge."""

    field: np.ndarray | torch.Tensor      # [..., 42] float32
    mon_ids: np.ndarray | torch.Tensor    # [..., 12, 10] int16 / int64
    mon_feats: np.ndarray | torch.Tensor  # [..., 12, 237] float32
    history: np.ndarray | torch.Tensor    # [..., 16, 5] int16 / int64
    extra: np.ndarray | torch.Tensor      # [..., 102] float32

    def __len__(self) -> int:
        return int(self.field.shape[0])

    def slice_rows(self, idx: np.ndarray) -> "StructuredObs":
        return StructuredObs(
            self.field[idx].copy(),
            self.mon_ids[idx].copy(),
            self.mon_feats[idx].copy(),
            self.history[idx].copy(),
            self.extra[idx].copy(),
        )

    def row(self, i: int) -> "StructuredObs":
        return StructuredObs(
            self.field[i],
            self.mon_ids[i],
            self.mon_feats[i],
            self.history[i],
            self.extra[i],
        )

    def to(self, device: str | torch.device) -> "StructuredObs":
        def _t(arr, dtype=None):
            t = arr if isinstance(arr, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(arr))
            return t.to(device=device, dtype=dtype) if dtype is not None else t.to(device=device)

        return StructuredObs(
            _t(self.field, torch.float32),
            _t(self.mon_ids, torch.long),
            _t(self.mon_feats, torch.float32),
            _t(self.history, torch.long),
            _t(self.extra, torch.float32),
        )

    def index(self, idx: torch.Tensor) -> "StructuredObs":
        return StructuredObs(
            self.field[idx],
            self.mon_ids[idx],
            self.mon_feats[idx],
            self.history[idx],
            self.extra[idx],
        )

    def as_tuple(self) -> tuple:
        return (self.field, self.mon_ids, self.mon_feats, self.history, self.extra)

    @staticmethod
    def stack(items: list["StructuredObs"]) -> "StructuredObs":
        return StructuredObs(
            np.stack([x.field for x in items]),
            np.stack([x.mon_ids for x in items]),
            np.stack([x.mon_feats for x in items]),
            np.stack([x.history for x in items]),
            np.stack([x.extra for x in items]),
        )

    @staticmethod
    def concat(items: list["StructuredObs"]) -> "StructuredObs":
        if len(items) == 1:
            return items[0]
        return StructuredObs(
            np.concatenate([x.field for x in items], axis=0),
            np.concatenate([x.mon_ids for x in items], axis=0),
            np.concatenate([x.mon_feats for x in items], axis=0),
            np.concatenate([x.history for x in items], axis=0),
            np.concatenate([x.extra for x in items], axis=0),
        )

    @staticmethod
    def zeros(batch_shape: tuple[int, ...], device: str | torch.device | None = None) -> "StructuredObs":
        if device is None:
            return StructuredObs(
                np.zeros((*batch_shape, FIELD_DIM), dtype=np.float32),
                np.zeros((*batch_shape, MON_ROWS, MON_IDS), dtype=np.int16),
                np.zeros((*batch_shape, MON_ROWS, MON_FEATS), dtype=np.float32),
                np.zeros((*batch_shape, HISTORY_LEN, HISTORY_COLS), dtype=np.int16),
                np.zeros((*batch_shape, EXTRA_DIM), dtype=np.float32),
            )
        return StructuredObs(
            torch.zeros((*batch_shape, FIELD_DIM), dtype=torch.float32, device=device),
            torch.zeros((*batch_shape, MON_ROWS, MON_IDS), dtype=torch.long, device=device),
            torch.zeros((*batch_shape, MON_ROWS, MON_FEATS), dtype=torch.float32, device=device),
            torch.zeros((*batch_shape, HISTORY_LEN, HISTORY_COLS), dtype=torch.long, device=device),
            torch.zeros((*batch_shape, EXTRA_DIM), dtype=torch.float32, device=device),
        )


class StructuredBuffers:
    """Reusable C-contiguous buffers for `VecEnv.observe_structured_into` (zero per-round alloc)."""

    def __init__(self, n_envs: int):
        check_structured_engine()
        rows = 2 * n_envs
        self.field = np.zeros((rows, FIELD_DIM), dtype=np.float32)
        self.mon_ids_i32 = np.zeros((rows, MON_ROWS, MON_IDS), dtype=np.int32)
        self.mon_ids_i16 = np.zeros((rows, MON_ROWS, MON_IDS), dtype=np.int16)
        self.mon_feats = np.zeros((rows, MON_ROWS, MON_FEATS), dtype=np.float32)
        self.history_i32 = np.zeros((rows, HISTORY_LEN, HISTORY_COLS), dtype=np.int32)
        self.history_i16 = np.zeros((rows, HISTORY_LEN, HISTORY_COLS), dtype=np.int16)
        self.extra = np.zeros((rows, EXTRA_DIM), dtype=np.float32)
        self._own_ovr_buf = np.zeros((rows, TEAM_SIZE + 1, 6), dtype=np.float32)

    def observe(self, venv: ppk_py.VecEnv, flat_obs: np.ndarray) -> StructuredObs:
        venv.observe_structured_into(self.field, self.mon_ids_i32, self.mon_feats, self.history_i32)
        np.copyto(self.mon_ids_i16, self.mon_ids_i32, casting="unsafe")
        np.copyto(self.history_i16, self.history_i32, casting="unsafe")
        extract_extra(flat_obs, out=self.extra, own_ovr_buf=self._own_ovr_buf)
        return StructuredObs(
            self.field,
            self.mon_ids_i16,
            self.mon_feats,
            self.history_i16,
            self.extra,
        )


def observe_env_structured(
    env: ppk_py.Env,
    side: int,
    flat_obs: np.ndarray,
    *,
    series: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 1.0),
) -> StructuredObs:
    """Single-env structured observation (used by `showdown_bench.py` and single-env tools).

    Defaults `series=(1.0, 0.0, 0.0, 1.0)` (`series_over=1.0`) to match Bo1 `VecEnv` training
    observations (`field[35]`), avoiding train/deploy distribution shift.
    """
    field = np.zeros(FIELD_DIM, dtype=np.float32)
    mon_ids = np.zeros((MON_ROWS, MON_IDS), dtype=np.int32)
    mon_feats = np.zeros((MON_ROWS, MON_FEATS), dtype=np.float32)
    history = np.zeros((HISTORY_LEN, HISTORY_COLS), dtype=np.int32)
    env.observe_structured_into(side, field, mon_ids, mon_feats, history, series=series)
    extra = extract_extra(flat_obs[None])[0]
    return StructuredObs(
        field,
        mon_ids.astype(np.int16),
        mon_feats,
        history.astype(np.int16),
        extra,
    )


def inject_world_stats(
    obs_me: StructuredObs,
    obs_opp: StructuredObs,
    *,
    jitter_std: float = 0.0,
    generator: torch.Generator | np.random.Generator | None = None,
) -> StructuredObs:
    """Inject opponent Level-50 `stored_stats` `(atk, def, spa, spd, spe)` from `obs_opp`'s own
    rows `0..5` into `obs_me`'s `known == 1` foe rows `6..11` (columns `228..233`), returning a
    non-mutating copy of `obs_me`.

    Works on both batched (`[B, ...]`) and single-frame (`[...]`) NumPy or PyTorch `StructuredObs`.
    Used ONLY for belief-conditioned world-state value critics (`V_world`) inside determinized
    search worlds (where `obs_opp` contains spreads sampled honestly by `SpreadBeliefTracker`) and
    offline `ppk-value-ft --world-stats` training. Never touches `known == 0` rows or policy inputs.
    """
    is_torch = isinstance(obs_me.mon_feats, torch.Tensor)
    unbatched = obs_me.mon_ids.ndim == 2

    if is_torch:
        assert isinstance(obs_opp.mon_feats, torch.Tensor)
        me_ids = obs_me.mon_ids.unsqueeze(0) if unbatched else obs_me.mon_ids
        opp_ids = obs_opp.mon_ids.unsqueeze(0) if unbatched else obs_opp.mon_ids
        me_feats = obs_me.mon_feats.unsqueeze(0) if unbatched else obs_me.mon_feats
        opp_feats = obs_opp.mon_feats.unsqueeze(0) if unbatched else obs_opp.mon_feats

        foe_id = me_ids[:, 6:12, 0:7]  # [B, 6, 7]: species, item, ability, move0..3
        own_id = opp_ids[:, 0:6, 0:7]  # [B, 6, 7]
        nz_eq = (foe_id[:, :, None, :] == own_id[:, None, :, :]) & (foe_id[:, :, None, :] > 0)
        # Species match (+20) strictly dominates active/item/ability/moves/fainted (max 17) so an
        # active Illusion disguise under CTS matches the displayed species rather than leaking the
        # disguised user's true stats.
        score = nz_eq[..., 0].to(torch.int32) * 20 + nz_eq[..., 1:7].to(torch.int32).sum(dim=-1) * 2

        foe_aa = me_feats[:, 6:12, MON_ACTIVE_A_COL] > 0.5
        own_aa = opp_feats[:, 0:6, MON_ACTIVE_A_COL] > 0.5
        foe_ab = me_feats[:, 6:12, MON_ACTIVE_B_COL] > 0.5
        own_ab = opp_feats[:, 0:6, MON_ACTIVE_B_COL] > 0.5
        foe_fn = me_feats[:, 6:12, MON_FAINTED_COL] > 0.5
        own_fn = opp_feats[:, 0:6, MON_FAINTED_COL] > 0.5
        score = (
            score
            + (foe_aa[:, :, None] & own_aa[:, None, :]).to(torch.int32) * 4
            + (foe_ab[:, :, None] & own_ab[:, None, :]).to(torch.int32) * 4
            + (foe_fn[:, :, None] == own_fn[:, None, :]).to(torch.int32)
        )

        opp_known = opp_feats[:, 0:6, MON_KNOWN_COL] > 0.5
        score = score.masked_fill(~opp_known[:, None, :], -1)
        best_score, best_k = score.max(dim=-1)  # [B, 6]
        foe_known = me_feats[:, 6:12, MON_KNOWN_COL] > 0.5
        valid = foe_known & (best_score >= 3)

        opp_stats = opp_feats[:, 0:6, MON_STAT_SLICE]  # [B, 6, 5]
        gather_idx = best_k.unsqueeze(-1).expand(-1, -1, 5)
        matched = torch.gather(opp_stats, 1, gather_idx)
        if jitter_std > 0.0:
            noise = torch.randn(
                matched.shape, device=matched.device, dtype=matched.dtype,
                generator=generator if isinstance(generator, torch.Generator) else None,
            ) * float(jitter_std)
            matched = (matched + noise).clamp(min=1.0)

        out_feats = me_feats.clone()
        out_feats[:, 6:12, MON_STAT_SLICE] = torch.where(
            valid.unsqueeze(-1), matched, out_feats[:, 6:12, MON_STAT_SLICE]
        )
        if unbatched:
            out_feats = out_feats[0]
        return StructuredObs(obs_me.field, obs_me.mon_ids, out_feats, obs_me.history, obs_me.extra)

    # NumPy path
    me_ids_np = obs_me.mon_ids[None] if unbatched else obs_me.mon_ids
    opp_ids_np = obs_opp.mon_ids[None] if unbatched else obs_opp.mon_ids
    me_feats_np = obs_me.mon_feats[None] if unbatched else obs_me.mon_feats
    opp_feats_np = obs_opp.mon_feats[None] if unbatched else obs_opp.mon_feats

    foe_id = me_ids_np[:, 6:12, 0:7]
    own_id = opp_ids_np[:, 0:6, 0:7]
    nz_eq = (foe_id[:, :, None, :] == own_id[:, None, :, :]) & (foe_id[:, :, None, :] > 0)
    # Species match (+20) strictly dominates active/item/ability/moves/fainted (max 17) so an
    # active Illusion disguise under CTS matches the displayed species rather than leaking the
    # disguised user's true stats.
    score = nz_eq[..., 0].astype(np.int32) * 20 + nz_eq[..., 1:7].sum(axis=-1, dtype=np.int32) * 2

    foe_aa = me_feats_np[:, 6:12, MON_ACTIVE_A_COL] > 0.5
    own_aa = opp_feats_np[:, 0:6, MON_ACTIVE_A_COL] > 0.5
    foe_ab = me_feats_np[:, 6:12, MON_ACTIVE_B_COL] > 0.5
    own_ab = opp_feats_np[:, 0:6, MON_ACTIVE_B_COL] > 0.5
    foe_fn = me_feats_np[:, 6:12, MON_FAINTED_COL] > 0.5
    own_fn = opp_feats_np[:, 0:6, MON_FAINTED_COL] > 0.5
    score = (
        score
        + (foe_aa[:, :, None] & own_aa[:, None, :]).astype(np.int32) * 4
        + (foe_ab[:, :, None] & own_ab[:, None, :]).astype(np.int32) * 4
        + (foe_fn[:, :, None] == own_fn[:, None, :]).astype(np.int32)
    )

    opp_known = opp_feats_np[:, 0:6, MON_KNOWN_COL] > 0.5
    score = np.where(opp_known[:, None, :], score, -1)
    best_k = np.argmax(score, axis=-1)  # [B, 6]
    b_idx = np.arange(score.shape[0])[:, None]
    j_idx = np.arange(6)[None, :]
    best_score = score[b_idx, j_idx, best_k]
    foe_known = me_feats_np[:, 6:12, MON_KNOWN_COL] > 0.5
    valid = foe_known & (best_score >= 3)

    opp_stats = opp_feats_np[:, 0:6, MON_STAT_SLICE]  # [B, 6, 5]
    matched = opp_stats[b_idx, best_k]  # [B, 6, 5]
    if jitter_std > 0.0:
        rng_np = generator if isinstance(generator, np.random.Generator) else np.random.default_rng()
        matched = np.maximum(1.0, matched + rng_np.normal(0.0, float(jitter_std), size=matched.shape).astype(np.float32))

    out_feats_np = me_feats_np.copy()
    out_feats_np[:, 6:12, MON_STAT_SLICE] = np.where(
        valid[..., None], matched, out_feats_np[:, 6:12, MON_STAT_SLICE]
    )
    if unbatched:
        out_feats_np = out_feats_np[0]
    return StructuredObs(obs_me.field, obs_me.mon_ids, out_feats_np, obs_me.history, obs_me.extra)
