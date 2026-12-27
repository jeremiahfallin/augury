"""A league of frozen past versions of the learner, for it to train against.

Self-play against only the current policy can chase its own tail: it learns to beat what it
plays now and forgets how to beat what it played before. With `ppk-train --opponent league`,
about `--league-frac` of training battles are against snapshots of the learner, taken every
`--league-every` updates. The rest are self-play. A snapshot is picked by prioritized
fictitious self-play (PFSP): with weight (1 - p)², where p is the learner's recent win rate
against it, so mostly the ones it still struggles against. mikumiku37 trains this way (see
docs/DIRECTIONS.md).

All snapshots in a decision round play in one batched forward: `torch.vmap` over their
stacked weights. A forward's time is mostly kernel launches, not arithmetic, so one vmapped
forward for twenty snapshots costs about the same as one forward for one snapshot.
"""

import copy
import random
from dataclasses import dataclass

import numpy as np
import torch
from torch.func import functional_call, stack_module_state

from .actions import is_preview_mask
from .agent import choice_logits, pad_flat_choices
from .batched_transformer import BatchedTransformerRunner, bucket_k
from .features import OBS_LEN
from .structured import StructuredObs
from .transformer import LoopedEntityTransformer

DECAY = 0.98  # per later result, so a win rate reflects about the last 50 battles against that snapshot


def _arch_key(agent: torch.nn.Module) -> tuple:
    """Signature grouping snapshots that can share one `torch.vmap` weight stack."""
    shapes = tuple(sorted((k, tuple(v.shape)) for k, v in agent.state_dict().items()))
    cfg = getattr(agent, "config", None)
    loops = int(getattr(cfg, "loops", 0)) if cfg is not None else 0
    inj_mode = str(getattr(cfg, "inj_mode", "legacy")) if cfg is not None else "legacy"
    loop_rank = int(getattr(cfg, "loop_rank", 0)) if cfg is not None else 0
    value_mode = str(getattr(cfg, "value_mode", "scalar")) if cfg is not None else "scalar"
    species_mode = str(getattr(cfg, "species_mode", "legacy")) if cfg is not None else "legacy"
    hide_species = bool(getattr(cfg, "hide_species", False)) if cfg is not None else False
    event_age_emb = bool(getattr(cfg, "event_age_emb", False)) if cfg is not None else False
    return (
        type(agent).__name__,
        loops,
        inj_mode,
        loop_rank,
        value_mode,
        species_mode,
        hide_species,
        event_age_emb,
        shapes,
    )


@dataclass
class _VmapGroup:
    params: dict[str, torch.Tensor]
    buffers: dict[str, torch.Tensor]
    base: torch.nn.Module
    size: int = 0
    vmap_struct: object = None
    vmap_flat: object = None
    tables: tuple[torch.Tensor, ...] | None = None
    runner: BatchedTransformerRunner | None = None
    runner_params: tuple[torch.Tensor, ...] | None = None


class Snapshot:
    """One past version of the learner, as a player in the arena. Its `pool` (the league)
    decides for every snapshot at once; see `Arena.round`."""

    needs_obs = True

    def __init__(
        self,
        pool: "League",
        agent: torch.nn.Module,
        name: str,
        role: str = "main",
        archetype: str | None = None,
    ):
        self.pool, self.agent, self.name, self.role = pool, agent, name, role
        self.archetype = archetype
        self.needs_structured = bool(getattr(agent, "needs_structured", False))
        self.wins = self.games = 0.0  # the learner's results against it, decayed (a draw is half a win)
        self.in_play = 0  # battles running against it
        self.active = True  # whether stacked in GPU VRAM (`_groups`) vs archived in CPU RAM only
        self.group: tuple = ()  # architecture bucket key in `pool._groups`
        self.row = -1  # its row within its architecture bucket's stacked weights

    @property
    def win_rate(self) -> float:
        """The learner's recent win rate against it, with a prior of one draw."""
        return (self.wins + 0.5) / (self.games + 1)

    def __repr__(self) -> str:
        tag = f"{self.role}:{self.archetype}" if self.archetype else self.role
        return f"Snapshot({self.name}[{tag}], learner wins {self.win_rate:.0%} of {self.games:.0f})"


class League:
    """RAM-backed archive of past snapshots with an active GPU working set for `torch.vmap`.

    Holds up to `size` main snapshots, `exploiter_size` exploiter snapshots, and `specialist_size`
    archetype-pinned specialist snapshots in CPU RAM (FP32). When `gpu_size > 0` or
    `exploiter_gpu_size > 0`, only a PFSP-sampled active working set (plus all specialists and the
    newest frontier snapshots) is stacked onto GPU VRAM at a time, rotated cleanly by
    `refresh_working_set(rng)` whenever battles reset. Under CUDA BF16 (`amp=True`), stacked GPU
    weights are stored in `bfloat16` (halving League VRAM) while CPU RAM copies stay FP32.
    """

    def __init__(
        self,
        device: str | torch.device,
        size: int = 50,
        power: float = 2.0,
        amp: bool = False,
        exploiter_size: int = 20,
        specialist_size: int = 16,
        gpu_size: int = 0,
        exploiter_gpu_size: int = 0,
        preview_temp: float = 1.0,
        compile: bool = True,
    ):
        if preview_temp <= 0.0:
            raise ValueError(f"preview_temp must be > 0, got {preview_temp}")
        if size < 1:
            raise ValueError(f"size must be >= 1, got {size}")
        if exploiter_size < 1:
            raise ValueError(f"exploiter_size must be >= 1, got {exploiter_size}")
        if specialist_size < 1:
            raise ValueError(f"specialist_size must be >= 1, got {specialist_size}")
        self.device, self.size, self.power = torch.device(device), size, power
        self.exploiter_size = exploiter_size
        self.specialist_size = specialist_size
        self.gpu_size = max(0, int(gpu_size))
        self.exploiter_gpu_size = max(0, int(exploiter_gpu_size))
        self.preview_temp = float(preview_temp)
        self.compile = bool(compile)
        self.amp = amp and self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.needs_structured = False
        self.members: list[Snapshot] = []
        self._groups: dict[tuple, _VmapGroup] = {}
        self._runners: dict[tuple, BatchedTransformerRunner] = {}
        self._default_group: tuple | None = None
        self._params = None
        self._buffers = None
        self._base = None

    def members_by_role(self, role: str) -> list[Snapshot]:
        return [m for m in self.members if m.role == role]

    def active_members(self, role: str | None = None) -> list[Snapshot]:
        if role is None:
            return [m for m in self.members if m.active]
        return [m for m in self.members if m.active and m.role == role]

    def specialist_archetypes(self) -> list[str]:
        """Sorted unique archetype names among active `'specialist'` snapshots."""
        return sorted({m.archetype for m in self.members if m.role == "specialist" and m.archetype})

    def _cap_for(self, role: str) -> int:
        if role == "exploiter":
            return self.exploiter_size
        if role == "specialist":
            return self.specialist_size
        return self.size

    def _gpu_cap_for(self, role: str) -> int:
        if role == "exploiter":
            return self.exploiter_gpu_size
        if role == "specialist":
            return 0  # specialists are always pinned in GPU working set
        return self.gpu_size

    def _sample_without_replacement(
        self,
        rng: random.Random,
        pool: list[Snapshot],
        k: int,
    ) -> list[Snapshot]:
        if k <= 0 or not pool:
            return []
        if k >= len(pool):
            return list(pool)
        remaining = list(pool)
        chosen: list[Snapshot] = []
        for _ in range(k):
            w = self.weights(remaining)
            idx = rng.choices(range(len(remaining)), weights=w, k=1)[0]
            chosen.append(remaining.pop(idx))
        return chosen

    def refresh_working_set(self, rng: random.Random, *, recent_main: int = 4, recent_exp: int = 2) -> None:
        """Select which RAM-archived snapshots are stacked into GPU VRAM for the next horizon.

        Call only when no battles are in play (e.g. right after `reset_in_play()`). Specialists are
        always pinned active; for `main` and `exploiter`, the newest frontier snapshots are pinned
        and remaining GPU slots are sampled without replacement by PFSP weight `(1 - p)^power`.
        """
        for role, n_recent in (("main", recent_main), ("exploiter", recent_exp), ("specialist", 0)):
            same = self.members_by_role(role)
            if not same:
                continue
            g_cap = self._gpu_cap_for(role)
            if g_cap <= 0 or len(same) <= g_cap:
                for m in same:
                    m.active = True
                continue
            keep_recent = min(n_recent, g_cap)
            pinned = same[-keep_recent:] if keep_recent > 0 else []
            older = same[:-keep_recent] if keep_recent > 0 else same
            picked = self._sample_without_replacement(rng, older, g_cap - len(pinned))
            active_set = set(pinned) | set(picked)
            for m in same:
                m.active = m in active_set
        self._restack()

    def add(
        self,
        agent: torch.nn.Module,
        name: str,
        role: str = "main",
        archetype: str | None = None,
        *,
        restack: bool = True,
    ) -> Snapshot:
        model = copy.deepcopy(agent).cpu().eval().requires_grad_(False)
        snap = Snapshot(self, model, name, role=role, archetype=archetype)
        if not self.members:
            self.needs_structured = snap.needs_structured
        elif snap.needs_structured != self.needs_structured:
            raise ValueError("All League snapshots must use the same observation mode (flat vs structured)")
        self.members.append(snap)
        cap = self._cap_for(role)
        while len(same := self.members_by_role(role)) > cap and len(same) > 1:
            idle = [m for m in same[:-1] if m.in_play == 0]
            if not idle:
                break
            self.members.remove(max(idle, key=lambda m: m.win_rate))
        g_cap = self._gpu_cap_for(role)
        if g_cap > 0:
            while len(same_act := self.active_members(role)) > g_cap and len(same_act) > 1:
                idle_act = [m for m in same_act[:-1] if m.in_play == 0]
                if not idle_act:
                    break
                max(idle_act, key=lambda m: m.win_rate).active = False
        if restack:
            self._restack()
        return snap

    def _restack(self) -> None:
        # Release old stacked GPU tensors before allocating new ones to avoid 2x transient VRAM peaks.
        self._groups = {}
        self._default_group = None
        self._params = self._buffers = self._base = None

        buckets: dict[tuple, list[Snapshot]] = {}
        for m in self.members:
            if not m.active:
                m.group = ()
                m.row = -1
                continue
            key = _arch_key(m.agent)
            m.group = key
            buckets.setdefault(key, []).append(m)

        param_dtype = torch.bfloat16 if self.amp else None
        for key, snaps in buckets.items():
            models = [m.agent for m in snaps]
            params, _ = stack_module_state(models)
            g_params = {
                k: (
                    v.to(device=self.device, dtype=param_dtype)
                    if (param_dtype is not None and v.is_floating_point())
                    else v.to(self.device)
                )
                for k, v in params.items()
            }
            # Buffers are the encoder's index tables, identical within an architecture bucket.
            g_buffers = {k: v.to(self.device) for k, v in models[0].named_buffers()}
            g_base = copy.deepcopy(models[0]).to("meta")

            g_tables: tuple[torch.Tensor, ...] | None = None
            if hasattr(models[0], "compute_static_tables"):
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                    def _one_tables(p: dict, base=g_base, bufs=g_buffers):
                        out = functional_call(base, (p, bufs), (None,), kwargs={"tables_only": True})
                        return tuple(t for t in out if t is not None)

                    g_tables = torch.vmap(_one_tables)(g_params)

            g_runner: BatchedTransformerRunner | None = None
            g_runner_params: tuple[torch.Tensor, ...] | None = None
            if isinstance(models[0], LoopedEntityTransformer) and g_tables is not None:
                g_runner = self._runners.get(key)
                if g_runner is None:
                    g_runner = BatchedTransformerRunner(
                        models[0],
                        g_buffers,
                        has_movepool_tables=(len(g_tables) == 4),
                        device=self.device,
                        amp=self.amp,
                        compile_enabled=self.compile,
                    )
                    self._runners[key] = g_runner
                # Keep only inference-active weights + pair_emb on GPU (drops aux.* & precomputed table weights).
                keep_keys = set(g_runner.param_keys)
                if "pair_emb.weight" in g_params:
                    keep_keys.add("pair_emb.weight")
                g_params = {k: v for k, v in g_params.items() if k in keep_keys}
                g_runner_params = tuple(g_params[k] for k in g_runner.param_keys)

            g_has_tbl = g_tables is not None
            g_has_mp = g_has_tbl and len(g_tables) == 4

            def _make_vmap_struct(base=g_base, bufs=g_buffers, has_mp=g_has_mp, has_tbl=g_has_tbl):
                if has_tbl and has_mp:
                    def one_struct(p: dict, f, mi, mf, hi, ex, t0, t1, t2, t3):
                        return functional_call(
                            base, (p, bufs), ((f, mi, mf, hi, ex),),
                            kwargs={"static_tables": (t0, t1, t2, t3)},
                        )
                    return torch.vmap(one_struct)
                if has_tbl:
                    def one_struct(p: dict, f, mi, mf, hi, ex, t0):
                        return functional_call(
                            base, (p, bufs), ((f, mi, mf, hi, ex),),
                            kwargs={"static_tables": (t0, None, None, None)},
                        )
                    return torch.vmap(one_struct)

                def one_struct(p: dict, f, mi, mf, hi, ex):
                    return functional_call(base, (p, bufs), ((f, mi, mf, hi, ex),))
                return torch.vmap(one_struct)

            def _make_vmap_flat(base=g_base, bufs=g_buffers):
                def one(p: dict, x: torch.Tensor):
                    return functional_call(base, (p, bufs), (x,))
                return torch.vmap(one)

            self._groups[key] = _VmapGroup(
                g_params, g_buffers, g_base,
                size=len(snaps),
                vmap_struct=None if g_runner is not None else _make_vmap_struct(),
                vmap_flat=_make_vmap_flat(),
                tables=g_tables,
                runner=g_runner,
                runner_params=g_runner_params,
            )
            for row, m in enumerate(snaps):
                m.row = row

        self._default_group = next(iter(self._groups), None)
        if self._default_group is not None:
            g0 = self._groups[self._default_group]
            self._params, self._buffers, self._base = g0.params, g0.buffers, g0.base

    def weights(self, pool: list[Snapshot] | None = None) -> np.ndarray:
        ms = self.members if pool is None else pool
        w = np.array([(1 - m.win_rate) ** self.power for m in ms])
        return w / w.sum()

    def sample(self, rng: random.Random, role: str | None = None) -> Snapshot:
        """An active GPU snapshot for a new battle, by PFSP weight (optionally restricted to `role`,
        falling back to all active snapshots if `role` has no active snapshots yet)."""
        pool = self.active_members(role) if role is not None else self.active_members()
        if not pool:
            pool = self.active_members()
        snap = rng.choices(pool, weights=self.weights(pool))[0]
        snap.in_play += 1
        return snap

    def finish(self, snap: Snapshot, learner_score: float | None) -> None:
        """A battle against `snap` ended with the learner scoring 1, 0.5 or 0 (None: don't
        count it, e.g. an engine panic or an exploiter curriculum battle)."""
        snap.in_play = max(0, snap.in_play - 1)
        if learner_score is not None:
            snap.wins = DECAY * snap.wins + learner_score
            snap.games = DECAY * snap.games + 1

    def reset_in_play(self) -> None:
        """Clear `in_play` counters before replacing an Arena (e.g. on periodic mutation refresh),
        and trim any overflow snapshots per role back down to their RAM and GPU caps."""
        for m in self.members:
            m.in_play = 0
        trimmed = False
        for role in ("main", "exploiter", "specialist"):
            cap = self._cap_for(role)
            while len(same := self.members_by_role(role)) > cap and len(same) > 1:
                self.members.remove(max(same[:-1], key=lambda m: m.win_rate))
                trimmed = True
            g_cap = self._gpu_cap_for(role)
            if g_cap > 0:
                while len(same_act := self.active_members(role)) > g_cap and len(same_act) > 1:
                    max(same_act[:-1], key=lambda m: m.win_rate).active = False
                    trimmed = True
        if trimmed:
            self._restack()

    @torch.no_grad()
    def forward(
        self,
        rows: list[int],
        obs: torch.Tensor | StructuredObs,
        group: tuple | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Member `rows[i]`'s network (within architecture bucket `group`) on `obs[i]`
        (`[S, B, OBS_LEN]` or `StructuredObs(S, B)`) → (logits [S, B, N], value [S, B], pair_gate [S, B, D])."""
        gkey = self._default_group if group is None else group
        assert gkey is not None and gkey in self._groups, "League has no stacked snapshots for group"
        grp = self._groups[gkey]
        if isinstance(obs, StructuredObs) and grp.runner is not None and grp.runner_params is not None and grp.tables is not None:
            k = len(rows)
            b = int(obs.field.shape[1])
            k_target = bucket_k(k) if (grp.runner.is_compiled and k >= 2 and b >= 2) else k
            full_order = k == grp.size and k_target == k and all(r == i for i, r in enumerate(rows))
            if full_order:
                p_t = grp.runner_params
                tbl_t = grp.tables
                obs_t = obs.as_tuple()
            else:
                rows_pad = rows if k_target == k else (rows + [rows[0]] * (k_target - k))
                index = torch.tensor(rows_pad, device=self.device)
                p_t = tuple(v.index_select(0, index) for v in grp.runner_params)
                tbl_t = tuple(t.index_select(0, index) for t in grp.tables)
                if k_target == k:
                    obs_t = obs.as_tuple()
                else:
                    pad_n = k_target - k
                    obs_t = tuple(
                        torch.cat([x, x[:1].expand((pad_n,) + x.shape[1:])], dim=0)
                        for x in obs.as_tuple()
                    )
            logits, value, pair = grp.runner(obs_t, tbl_t, p_t)
            if k_target > k:
                logits, value, pair = logits[:k], value[:k], pair[:k]
            return logits.float(), value.float(), pair.float()

        full_order = len(rows) == grp.size and all(r == i for i, r in enumerate(rows))
        if full_order:
            params = grp.params
            tbl_args = grp.tables or ()
        else:
            index = torch.tensor(rows, device=self.device)
            params = {k: v.index_select(0, index) for k, v in grp.params.items()}
            tbl_args = tuple(t.index_select(0, index) for t in grp.tables) if grp.tables is not None else ()

        if isinstance(obs, StructuredObs):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                logits, value, pair = grp.vmap_struct(params, *obs.as_tuple(), *tbl_args)
            return logits.float(), value.float(), pair.float()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            logits, value, pair = grp.vmap_flat(params, obs)
        return logits.float(), value.float(), pair.float()

    @staticmethod
    def _split_tiers(snaps: list[Snapshot], slot_lists: list[np.ndarray]) -> list[tuple[list[Snapshot], list[np.ndarray]]]:
        """Split a heavily skewed snapshot group into at most 2 vmap tiers to curb padding waste.

        Sorts descending by row count and splits only when `k >= 4`, single-group padding >= 12%,
        saved padded rows >= 100, and relative savings >= 8% (sorting each tier by `row` for stability).
        """
        k = len(snaps)
        if k < 4:
            return [(snaps, slot_lists)]
        order = sorted(range(k), key=lambda i: (-len(slot_lists[i]), snaps[i].row))
        counts = [len(slot_lists[i]) for i in order]
        padded_1 = k * counts[0]
        total_rows = sum(counts)
        if padded_1 <= 0 or (padded_1 - total_rows) / padded_1 < 0.12:
            return [(snaps, slot_lists)]
        best_split = 0
        best_saved = 0
        for split in range(1, k):
            saved = padded_1 - (split * counts[0] + (k - split) * counts[split])
            if saved > best_saved:
                best_saved = saved
                best_split = split
        if best_saved < 100 or best_saved / padded_1 < 0.08:
            return [(snaps, slot_lists)]
        t0 = sorted(order[:best_split], key=lambda i: snaps[i].row)
        t1 = sorted(order[best_split:], key=lambda i: snaps[i].row)
        return [
            ([snaps[i] for i in t0], [slot_lists[i] for i in t0]),
            ([snaps[i] for i in t1], [slot_lists[i] for i in t1]),
        ]

    @torch.no_grad()
    def act_vec(self, obs_all: np.ndarray | StructuredObs, flat_comps: np.ndarray, offsets: np.ndarray,
                asked: dict[Snapshot, np.ndarray]) -> dict[Snapshot, np.ndarray]:
        """Each snapshot's sampled choice index per slot in `asked[snap]`, with exact forced-move
        skip (`n_legal == 1`) and 2-tier row-count splitting per architecture bucket."""
        out: dict[Snapshot, np.ndarray] = {}
        by_group: dict[tuple, list[tuple[Snapshot, np.ndarray, np.ndarray, np.ndarray]]] = {}
        for s, sl in asked.items():
            choice_cnts = offsets[sl + 1] - offsets[sl]
            multi_pos = np.flatnonzero(choice_cnts > 1)
            res = np.zeros(len(sl), dtype=np.int64)
            if len(multi_pos) == 0:
                out[s] = res
                continue
            by_group.setdefault(s.group, []).append((s, sl[multi_pos], multi_pos, res))

        for gkey, entries in by_group.items():
            grp = self._groups[gkey]
            snaps_all = [e[0] for e in entries]
            slots_all = [e[1] for e in entries]
            entry_by_snap = {e[0]: (e[2], e[3]) for e in entries}
            for snaps, slot_lists in self._split_tiers(snaps_all, slots_all):
                counts = [len(sl) for sl in slot_lists]
                max_c = max(counts)
                rows = [s.row for s in snaps]
                if isinstance(obs_all, StructuredObs):
                    obs_s = StructuredObs.zeros((len(snaps), max_c))
                    for i, sl in enumerate(slot_lists):
                        c = counts[i]
                        obs_s.field[i, :c] = obs_all.field[sl]
                        obs_s.mon_ids[i, :c] = obs_all.mon_ids[sl]
                        obs_s.mon_feats[i, :c] = obs_all.mon_feats[sl]
                        obs_s.history[i, :c] = obs_all.history[sl]
                        obs_s.extra[i, :c] = obs_all.extra[sl]
                    logits, _, pair = self.forward(rows, obs_s.to(self.device), group=gkey)
                else:
                    obs = np.zeros((len(snaps), max_c, OBS_LEN), dtype=np.float32)
                    for i, sl in enumerate(slot_lists):
                        obs[i, :counts[i]] = obs_all[sl]
                    logits, _, pair = self.forward(rows, torch.from_numpy(obs).to(self.device), group=gkey)
                counts_t = torch.tensor(counts, device=self.device)
                valid = torch.arange(max_c, device=self.device) < counts_t[:, None]
                all_slots = np.concatenate(slot_lists)
                comps, n = pad_flat_choices(flat_comps, offsets, all_slots)
                pair_embs = None
                snap_idx = None
                if pair.shape[-1] > 0 and "pair_emb.weight" in grp.params:
                    pair_embs = grp.params["pair_emb.weight"].index_select(
                        0, torch.tensor(rows, device=self.device)
                    ).float()
                    snap_idx = torch.repeat_interleave(
                        torch.arange(len(snaps), device=self.device),
                        counts_t,
                    )
                comps_t = torch.from_numpy(comps).to(self.device)
                n_t = torch.from_numpy(n).to(self.device)
                scores = choice_logits(
                    logits[valid],
                    comps_t,
                    n_t,
                    pair[valid],
                    pair_embs,
                    snap_idx,
                )
                if self.preview_temp != 1.0:
                    non_spec = torch.repeat_interleave(
                        torch.tensor([s.role != "specialist" for s in snaps], device=self.device, dtype=torch.bool),
                        counts_t,
                    )
                    tp_mask = is_preview_mask(comps_t, n_t) & non_spec
                    if tp_mask.any():
                        scores = torch.where(tp_mask.unsqueeze(1), scores / self.preview_temp, scores)
                idx = torch.multinomial(torch.softmax(scores, 1), 1).squeeze(1).cpu().numpy()
                bounds = np.cumsum([0] + counts)
                for i, s in enumerate(snaps):
                    multi_pos, res = entry_by_snap[s]
                    res[multi_pos] = idx[bounds[i]:bounds[i + 1]]
                    out[s] = res
        return out
