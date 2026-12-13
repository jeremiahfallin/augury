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
from dataclasses import dataclass
import random

import numpy as np
import torch
from torch.func import functional_call, stack_module_state

from .agent import Agent, choice_logits, pad_flat_choices
from .features import OBS_LEN
from .structured import StructuredObs

DECAY = 0.98  # per later result, so a win rate reflects about the last 50 battles against that snapshot


def _arch_key(agent: torch.nn.Module) -> tuple:
    """Signature grouping snapshots that can share one `torch.vmap` weight stack."""
    shapes = tuple(sorted((k, tuple(v.shape)) for k, v in agent.state_dict().items()))
    cfg = getattr(agent, "config", None)
    loops = int(getattr(cfg, "loops", 0)) if cfg is not None else 0
    inj_mode = str(getattr(cfg, "inj_mode", "legacy")) if cfg is not None else "legacy"
    loop_rank = int(getattr(cfg, "loop_rank", 0)) if cfg is not None else 0
    return (type(agent).__name__, loops, inj_mode, loop_rank, shapes)


@dataclass
class _VmapGroup:
    params: dict[str, torch.Tensor]
    buffers: dict[str, torch.Tensor]
    base: torch.nn.Module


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
    """Up to `size` main snapshots, `exploiter_size` exploiter snapshots, and `specialist_size`
    archetype-pinned specialist snapshots. Past a role's cap, adding one drops the snapshot of
    that role the learner beats most, among those with no battle running (never the newest of
    that role)."""

    def __init__(self, device: str | torch.device, size: int = 50, power: float = 2.0,
                 amp: bool = False, exploiter_size: int = 20, specialist_size: int = 16):
        self.device, self.size, self.power = torch.device(device), size, power
        self.exploiter_size = exploiter_size
        self.specialist_size = specialist_size
        self.amp = amp and self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.needs_structured = False
        self.members: list[Snapshot] = []
        self._groups: dict[tuple, _VmapGroup] = {}
        self._default_group: tuple | None = None

    def members_by_role(self, role: str) -> list[Snapshot]:
        return [m for m in self.members if m.role == role]

    def specialist_archetypes(self) -> list[str]:
        """Sorted unique archetype names among active `'specialist'` snapshots."""
        return sorted({m.archetype for m in self.members if m.role == "specialist" and m.archetype})

    def _cap_for(self, role: str) -> int:
        if role == "exploiter":
            return self.exploiter_size
        if role == "specialist":
            return self.specialist_size
        return self.size

    def add(
        self,
        agent: torch.nn.Module,
        name: str,
        role: str = "main",
        archetype: str | None = None,
    ) -> Snapshot:
        model = copy.deepcopy(agent).cpu().eval().requires_grad_(False)
        snap = Snapshot(self, model, name, role=role, archetype=archetype)
        if not self.members:
            self.needs_structured = snap.needs_structured
        elif snap.needs_structured != self.needs_structured:
            raise ValueError("All League snapshots must use the same observation mode (flat vs structured)")
        self.members.append(snap)
        cap = self._cap_for(role)
        while len(same := self.members_by_role(role)) > cap:
            idle = [m for m in same[:-1] if m.in_play == 0]
            if not idle:
                break
            self.members.remove(max(idle, key=lambda m: m.win_rate))
        self._restack()
        return snap

    def _restack(self) -> None:
        buckets: dict[tuple, list[Snapshot]] = {}
        for m in self.members:
            key = _arch_key(m.agent)
            m.group = key
            buckets.setdefault(key, []).append(m)

        self._groups = {}
        for key, snaps in buckets.items():
            models = [m.agent for m in snaps]
            params, _ = stack_module_state(models)
            g_params = {k: v.to(self.device) for k, v in params.items()}
            # Buffers are the encoder's index tables, identical within an architecture bucket.
            g_buffers = {k: v.to(self.device) for k, v in models[0].named_buffers()}
            g_base = copy.deepcopy(models[0]).to("meta")
            self._groups[key] = _VmapGroup(g_params, g_buffers, g_base)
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
        """A snapshot for a new battle, by PFSP weight (optionally restricted to `role`, falling
        back to all members if `role` has no snapshots yet)."""
        pool = self.members_by_role(role) if role is not None else self.members
        if not pool:
            pool = self.members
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
        and trim any overflow snapshots per role back down to their caps."""
        for m in self.members:
            m.in_play = 0
        trimmed = False
        for role in ("main", "exploiter", "specialist"):
            cap = self._cap_for(role)
            while len(same := self.members_by_role(role)) > cap:
                self.members.remove(max(same[:-1], key=lambda m: m.win_rate))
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
        index = torch.tensor(rows, device=self.device)
        params = {k: v.index_select(0, index) for k, v in grp.params.items()}

        if isinstance(obs, StructuredObs):
            def one_struct(p: dict, f, mi, mf, hi, ex):
                return functional_call(grp.base, (p, grp.buffers), ((f, mi, mf, hi, ex),))

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                logits, value, pair = torch.vmap(one_struct)(params, *obs.as_tuple())
            return logits.float(), value.float(), pair.float()

        def one(p: dict, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return functional_call(grp.base, (p, grp.buffers), (x,))

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            logits, value, pair = torch.vmap(one)(params, obs)
        return logits.float(), value.float(), pair.float()

    @torch.no_grad()
    def act_vec(self, obs_all: np.ndarray | StructuredObs, flat_comps: np.ndarray, offsets: np.ndarray,
                asked: dict[Snapshot, np.ndarray]) -> dict[Snapshot, np.ndarray]:
        """Each snapshot's sampled choice index per slot in `asked[snap]`, one vmap per arch bucket."""
        by_group: dict[tuple, list[Snapshot]] = {}
        for s in asked:
            by_group.setdefault(s.group, []).append(s)

        out: dict[Snapshot, np.ndarray] = {}
        for gkey, snaps in by_group.items():
            grp = self._groups[gkey]
            slot_lists = [asked[s] for s in snaps]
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
            valid = torch.arange(max_c, device=self.device) < torch.tensor(counts, device=self.device)[:, None]
            all_slots = np.concatenate(slot_lists)
            comps, n = pad_flat_choices(flat_comps, offsets, all_slots)
            pair_embs = None
            snap_idx = None
            if pair.shape[-1] > 0 and "pair_emb.weight" in grp.params:
                pair_embs = grp.params["pair_emb.weight"].index_select(0, torch.tensor(rows, device=self.device))
                snap_idx = torch.repeat_interleave(
                    torch.arange(len(snaps), device=self.device),
                    torch.tensor(counts, device=self.device),
                )
            scores = choice_logits(
                logits[valid],
                torch.from_numpy(comps).to(self.device),
                torch.from_numpy(n).to(self.device),
                pair[valid],
                pair_embs,
                snap_idx,
            )
            idx = torch.multinomial(torch.softmax(scores, 1), 1).squeeze(1).cpu().numpy()
            bounds = np.cumsum([0] + counts)
            for i, s in enumerate(snaps):
                out[s] = idx[bounds[i]:bounds[i + 1]]
        return out
