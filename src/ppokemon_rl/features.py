"""The engine's observation vector (v2), as network inputs.

`env.observation_array(side)` (or `VecEnv.observe_into`) writes `OBS_LEN` (1735) float32 values
laid out as in `docs/OBSERVATION.md` in the engine repository: counts, flags, enum codes and
numbers, plus interned dex ids (species, moves, abilities, items, conditions, types) stored as
floats.

Layout (OBSERVATION_VERSION = 2):
- 0..1487: P09 core layout (request, field, own side + 6 own Pokémon, foe side + 6 foe Pokémon
  in R07 visibility order; foe status uses 0 for absent).
- 1487..1589 (R05): battle-scoped species data — own base stats (6 x 6) and foe OTS live types
  + base stats (6 x 11).
- 1589..1711 (R07): announced foe state — per foe entry (6 x 4: known, lastMove+1,
  currentAbility+1, currentSpecies+1) and per active foe slot (2 x 49: announced volatiles).
- 1711..1735: trailing zero padding.

`ObsEncoder` turns a batch of those vectors into:
- one row for the global part (request, field, side conditions, active foe announced volatiles),
- 6 own-Pokémon rows (main 182 floats + 6 R05 base stats),
- 6 foe-Pokémon rows (main 28 floats + 11 R05 types/base stats + 4 R07 announced identity).

Unseen foe Pokémon have `known == 0` and all-zero entries, so they encode to all zeros.
"""

from collections import defaultdict
from dataclasses import dataclass, field

import torch
from torch import nn

OBS_LEN = 1735
OBS_VERSION = 2
NO_ID = 65535.0  # absent dex id
NO_TYPE = 255.0  # absent type id
NONE_I32 = -2147483648.0  # an Option<i32> state value that is None

# Offsets the rest of the package reads directly.
REQUEST_STATE = 1  # 0 none, 1 team preview, 2 switch, 3 move
MOVE_REQUESTS = (10, 26)  # one block per active slot: move count at +0, move j's id at +1+3j
TEAM_SIZE = 6
OWN_COUNT, OWN_BASE, OWN_STRIDE = 158, 159, 182
FOE_COUNT, FOE_BASE, FOE_STRIDE = 1318, 1319, 28
OVR_OWN_BASE, OVR_OWN_STRIDE = 1487, 6  # R05: own species baseStats (hp..spe)
OVR_FOE_BASE, OVR_FOE_STRIDE = 1523, 11  # R05: foe OTS types + addedType + baseStats
R07_FOE_BASE, R07_FOE_STRIDE = 1589, 4  # R07: known, lastMove+1, currentAbility+1, currentSpecies+1
R07_VOL_BASE, R07_VOL_STRIDE, R07_VOL_SLOTS = 1613, 49, 16  # R07: 2 active foe announced volatiles

# Embedding table size per namespace. Ids are taken modulo (size - 1), so ids past the table
# share rows instead of failing. Regulation M-C has ~424 species, ~533 moves, ~334 abilities,
# ~183 items, ~20 types, ~180 conditions; "target" is the move request's target code.
VOCAB = {"species": 1024, "move": 1024, "ability": 1024, "item": 1024, "cond": 1024, "types": 64,
         "target": 17}
SENTINEL = {"types": NO_TYPE, "target": None}  # others: NO_ID
ALWAYS = -1  # gate offset: always present (subject to the Pokémon being present)
_DEFAULT_SENTINEL = object()


def check_engine() -> None:
    import ppk_py

    ver = getattr(ppk_py, "OBSERVATION_VERSION", None)
    if ppk_py.OBSERVATION_LEN != OBS_LEN or ver != OBS_VERSION:
        raise RuntimeError(
            f"the engine's observation is v{ver} ({ppk_py.OBSERVATION_LEN} values), this encoder "
            f"knows v{OBS_VERSION} ({OBS_LEN} values): update features._layout() from the "
            f"engine's docs/OBSERVATION.md"
        )


@dataclass
class Block:
    """The slots of one part of the vector. Offsets are into whatever tensor the block is
    applied to: the whole vector for the global block, one Pokémon's combined row for the others."""

    slots: list[int]
    # ns -> list of (offset, gate, k, sentinel, shift)
    ids: dict[str, list[tuple[int, int, int, float | None, int]]] = field(default_factory=lambda: defaultdict(list))
    optional: list[int] = field(default_factory=list)

    def id(self, namespace: str, offset: int, gate: int = ALWAYS, k: int = 0,
           sentinel: float | None | object = _DEFAULT_SENTINEL, shift: int = 0) -> None:
        """A dex id at `offset`, present only when the value at `gate` is more than `k`
        (a list's count, so entry k of a list is gated on count > k).

        `shift` is added to the integer id before table lookup (e.g. `-1` for R07's `id + 1`
        encoding where 0 means absent).
        """
        if sentinel is _DEFAULT_SENTINEL:
            sentinel = SENTINEL.get(namespace, NO_ID)
        self.ids[namespace].append((offset, gate, k, sentinel, shift))

    def opt(self, *offsets: int) -> None:
        self.optional.extend(offsets)

    def effect(self, at: int, count: int, k: int) -> None:
        """Entry k of an effect map: a condition id and 7 optional state values."""
        self.id("cond", at, count, k)
        self.opt(*range(at + 1, at + 8))

    @property
    def numeric(self) -> list[int]:
        taken = {entry[0] for entries in self.ids.values() for entry in entries}
        return [s for s in self.slots if s not in taken]


def _layout() -> tuple[Block, Block, Block]:
    """The global, own-Pokémon and foe-Pokémon blocks (docs/OBSERVATION.md, v2)."""
    g = Block(list(range(0, OWN_BASE)) + list(range(1251, FOE_BASE))
              + list(range(R07_VOL_BASE, R07_VOL_BASE + 2 * R07_VOL_STRIDE)))
    g.opt(5)  # team preview maxChosenTeamSize
    for at in MOVE_REQUESTS:
        for j in range(4):
            g.id("move", at + 1 + 3 * j, at, j)
            g.id("target", at + 2 + 3 * j, at, j)
    g.id("cond", 42)  # weather
    g.opt(*range(43, 50))
    g.id("cond", 50)  # terrain
    g.opt(*range(51, 58))
    for k in range(4):
        g.effect(59 + 8 * k, 58, k)  # pseudo weather
    for k in range(8):
        g.effect(94 + 8 * k, 93, k)  # own side conditions
        g.effect(1254 + 8 * k, 1253, k)  # foe side conditions
    # R07: announced volatiles for each active foe slot (active-rank order 0, 1).
    for rank in range(2):
        base = R07_VOL_BASE + rank * R07_VOL_STRIDE
        for k in range(R07_VOL_SLOTS):
            g.id("cond", base + 1 + 3 * k, base, k)
            g.opt(base + 2 + 3 * k, base + 3 + 3 * k)

    # Own Pokémon: main stride (0..182) + R05 baseStats (182..188).
    own = Block(list(range(OWN_STRIDE + OVR_OWN_STRIDE)))
    own.id("species", 1)
    own.id("species", 2)  # baseSpecies
    own.id("cond", 8)  # status
    own.opt(*range(9, 16))
    for t in range(3):
        own.id("types", 29 + t, 28, t)
    own.id("types", 32)  # addedType
    own.id("ability", 33)
    own.id("item", 34)
    for j in range(4):
        own.id("move", 36 + 4 * j, 35, j)
    for k in range(16):
        own.effect(53 + 8 * k, 52, k)  # volatiles
    own.id("move", 181)  # lastMove

    # Foe Pokémon: main stride (0..28) + R05 OTS block (28..39) + R07 announced block (39..43).
    foe = Block(list(range(FOE_STRIDE + OVR_FOE_STRIDE + R07_FOE_STRIDE)))
    foe.id("cond", 8, sentinel=0.0)  # v2: 0 = no status (statuses never have id 0)
    for off, ns in ((18, "species"), (21, "ability"), (22, "item")):
        foe.id(ns, off, 17)  # open team sheet values, gated on the sheet flag
    for j in range(4):
        foe.id("move", 24 + j, 23, j)
    # R05 foe OTS block (offsets 28..39): types count, 3 types, addedType, 6 baseStats.
    for t in range(3):
        foe.id("types", 29 + t, 28, t)
    foe.id("types", 32, 17)  # addedType: gated on OTS (0.0 is Bug if ungated on unseen/non-OTS)
    # R07 foe block (offsets 39..43): known, lastMove+1, currentAbility+1, currentSpecies+1.
    foe.id("move", 40, sentinel=0.0, shift=-1)
    foe.id("ability", 41, sentinel=0.0, shift=-1)
    foe.id("species", 42, sentinel=0.0, shift=-1)
    return g, own, foe


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


class _BlockEncoder(nn.Module):
    def __init__(self, block: Block, embeddings: nn.ModuleDict):
        super().__init__()
        self.embeddings = embeddings  # shared between blocks, not owned
        self.register_buffer("numeric", torch.tensor(block.numeric, dtype=torch.long), persistent=False)
        self.register_buffer("optional", torch.tensor(sorted(set(block.optional)), dtype=torch.long),
                             persistent=False)
        self.namespaces = sorted(block.ids)
        for ns in self.namespaces:
            offs, gates, ks, sents, shifts = zip(*block.ids[ns])
            self.register_buffer(f"{ns}_offsets", torch.tensor(offs, dtype=torch.long), persistent=False)
            self.register_buffer(f"{ns}_gates", torch.tensor(gates, dtype=torch.long), persistent=False)
            self.register_buffer(f"{ns}_k", torch.tensor(ks, dtype=torch.float32), persistent=False)
            has_sent = [s is not None for s in sents]
            sent_vals = [0.0 if s is None else float(s) for s in sents]
            self.register_buffer(f"{ns}_has_sent", torch.tensor(has_sent, dtype=torch.bool), persistent=False)
            self.register_buffer(f"{ns}_sent", torch.tensor(sent_vals, dtype=torch.float32), persistent=False)
            self.register_buffer(f"{ns}_shift", torch.tensor(shifts, dtype=torch.long), persistent=False)

    def forward(self, x: torch.Tensor, present: torch.Tensor | None = None) -> torch.Tensor:
        """`x` [..., width] → features [..., dim]; `present` [...] masks out absent Pokémon's ids."""
        num = x[..., self.numeric]
        parts = [symlog(torch.where(num == NONE_I32, 0.0, num)), (x[..., self.optional] == NONE_I32).float()]
        # Gate offset ALWAYS (-1) reads this appended column, which passes every gate.
        x_gate = torch.cat([x, torch.full_like(x[..., :1], float("inf"))], -1)
        for ns in self.namespaces:
            v = x[..., getattr(self, f"{ns}_offsets")]
            ok = x_gate[..., getattr(self, f"{ns}_gates")] > getattr(self, f"{ns}_k")
            has_sent = getattr(self, f"{ns}_has_sent")
            sent = getattr(self, f"{ns}_sent")
            ok = ok & ~(has_sent & (v == sent))
            if present is not None:
                ok = ok & present.unsqueeze(-1)
            shifted = (v.long() + getattr(self, f"{ns}_shift")).clamp(min=0)
            idx = torch.where(ok, shifted % (VOCAB[ns] - 1) + 1, 0)
            parts.append(self.embeddings[ns](idx).flatten(-2))
        return torch.cat(parts, -1)


class ObsEncoder(nn.Module):
    """Batches of observation vectors [B, OBS_LEN] → (global [B, G], own [B, 6, P], foe [B, 6, F])."""

    def __init__(self, emb_dim: int = 16):
        super().__init__()
        g, own, foe = _layout()
        self.embeddings = nn.ModuleDict({ns: nn.Embedding(n, emb_dim, padding_idx=0) for ns, n in VOCAB.items()})
        self.glob = _BlockEncoder(g, self.embeddings)
        self.own = _BlockEncoder(own, self.embeddings)
        self.foe = _BlockEncoder(foe, self.embeddings)
        slots = torch.arange(TEAM_SIZE)
        own_main = OWN_BASE + OWN_STRIDE * slots[:, None] + torch.arange(OWN_STRIDE)
        own_ovr = OVR_OWN_BASE + OVR_OWN_STRIDE * slots[:, None] + torch.arange(OVR_OWN_STRIDE)
        self.register_buffer("own_index", torch.cat([own_main, own_ovr], 1), persistent=False)

        foe_main = FOE_BASE + FOE_STRIDE * slots[:, None] + torch.arange(FOE_STRIDE)
        foe_ovr = OVR_FOE_BASE + OVR_FOE_STRIDE * slots[:, None] + torch.arange(OVR_FOE_STRIDE)
        foe_r07 = R07_FOE_BASE + R07_FOE_STRIDE * slots[:, None] + torch.arange(R07_FOE_STRIDE)
        self.register_buffer("foe_index", torch.cat([foe_main, foe_ovr, foe_r07], 1), persistent=False)
        self.register_buffer("slots", slots.float(), persistent=False)
        with torch.no_grad():
            g_out, o_out, f_out = self(torch.zeros(1, OBS_LEN))
        self.dims = (g_out.shape[-1], o_out.shape[-1], f_out.shape[-1])

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        own_x, foe_x = obs[:, self.own_index], obs[:, self.foe_index]
        own_present = self.slots < obs[:, OWN_COUNT, None]
        # R07: unseen foe slots are all-zero with known == 0 (at offset FOE_STRIDE + OVR_FOE_STRIDE = 39).
        foe_present = foe_x[..., FOE_STRIDE + OVR_FOE_STRIDE] > 0
        hp, maxhp = own_x[..., 3], own_x[..., 4]
        own = torch.cat([self.own(own_x, own_present), own_present.unsqueeze(-1).float(),
                         (hp / maxhp.clamp(min=1)).unsqueeze(-1)], -1)
        foe = torch.cat([self.foe(foe_x, foe_present), foe_present.unsqueeze(-1).float(),
                         (foe_x[..., 5] / 100).unsqueeze(-1)], -1)
        return self.glob(obs), own, foe
