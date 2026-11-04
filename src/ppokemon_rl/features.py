"""The engine's observation vector, as network inputs.

`env.observation_array(side)` is `OBS_LEN` float32 values laid out as in
`docs/OBSERVATION.md` in the engine repository: counts, flags, enum codes and numbers, plus
interned dex ids (species, moves, abilities, items, conditions, types) stored as floats.
`ObsEncoder` turns a batch of those vectors into:

- one row for the global part (request, field, both sides' conditions and counts),
- one row per own Pokémon and one per foe Pokémon (6 each, in the vector's order, which is
  Showdown's position order: "switch N" brings in own Pokémon N-1),

so the network can share weights across team slots. In each row, a dex id becomes a learned
embedding (one table per namespace; a slot that is unused, because its list is shorter or its
Pokémon absent, gets the padding embedding 0), and every other value becomes symlog(value),
with the "None" sentinel replaced by 0 plus a flag.

The layout is pinned to `OBS_LEN`: when the engine changes it, `check_engine()` fails, and
`_layout()` needs updating from the new OBSERVATION.md.
"""

from collections import defaultdict
from dataclasses import dataclass, field

import torch
from torch import nn

OBS_LEN = 1487
NO_ID = 65535.0  # absent dex id
NO_TYPE = 255.0  # absent type id
NONE_I32 = -2147483648.0  # an Option<i32> state value that is None

# Offsets the rest of the package reads directly.
REQUEST_STATE = 1  # 0 none, 1 team preview, 2 switch, 3 move
MOVE_REQUESTS = (10, 26)  # one block per active slot: move count at +0, move j's id at +1+3j
TEAM_SIZE = 6
OWN_COUNT, OWN_BASE, OWN_STRIDE = 158, 159, 182
FOE_COUNT, FOE_BASE, FOE_STRIDE = 1318, 1319, 28

# Embedding table size per namespace. Ids are taken modulo (size - 1), so ids past the table
# share rows instead of failing. The Regulation M-C dex has 406 species, 515 moves, 316
# abilities, 166 items and about 180 conditions; "target" is the move request's target code.
VOCAB = {"species": 1024, "move": 1024, "ability": 1024, "item": 1024, "cond": 1024, "types": 64,
         "target": 17}
SENTINEL = {"types": NO_TYPE, "target": None}  # others: NO_ID
ALWAYS = -1  # gate offset: always present (subject to the Pokémon being present)


def check_engine() -> None:
    import ppk_py

    if ppk_py.OBSERVATION_LEN != OBS_LEN:
        raise RuntimeError(f"the engine's observation is {ppk_py.OBSERVATION_LEN} values, this encoder "
                           f"knows the {OBS_LEN}-value layout: update features._layout() from the "
                           f"engine's docs/OBSERVATION.md")


@dataclass
class Block:
    """The slots of one part of the vector. Offsets are into whatever tensor the block is
    applied to: the whole vector for the global block, one Pokémon's stride for the others."""

    slots: list[int]
    ids: dict[str, list[tuple[int, int, int]]] = field(default_factory=lambda: defaultdict(list))
    optional: list[int] = field(default_factory=list)

    def id(self, namespace: str, offset: int, gate: int = ALWAYS, k: int = 0) -> None:
        """A dex id at `offset`, present only when the value at `gate` is more than `k`
        (a list's count, so entry k of a list is gated on count > k)."""
        self.ids[namespace].append((offset, gate, k))

    def opt(self, *offsets: int) -> None:
        self.optional.extend(offsets)

    def effect(self, at: int, count: int, k: int) -> None:
        """Entry k of an effect map: a condition id and 7 optional state values."""
        self.id("cond", at, count, k)
        self.opt(*range(at + 1, at + 8))

    @property
    def numeric(self) -> list[int]:
        taken = {off for entries in self.ids.values() for off, _, _ in entries}
        return [s for s in self.slots if s not in taken]


def _layout() -> tuple[Block, Block, Block]:
    """The global, own-Pokémon and foe-Pokémon blocks (docs/OBSERVATION.md)."""
    g = Block(list(range(0, OWN_BASE)) + list(range(1251, FOE_BASE)))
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

    own = Block(list(range(OWN_STRIDE)))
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

    foe = Block(list(range(FOE_STRIDE)))
    foe.id("cond", 8)  # status
    for off, ns in ((18, "species"), (21, "ability"), (22, "item")):
        foe.id(ns, off, 17)  # open team sheet values, gated on the sheet flag
    for j in range(4):
        foe.id("move", 24 + j, 23, j)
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
            offs, gates, ks = zip(*block.ids[ns])
            self.register_buffer(f"{ns}_offsets", torch.tensor(offs), persistent=False)
            self.register_buffer(f"{ns}_gates", torch.tensor(gates), persistent=False)
            self.register_buffer(f"{ns}_k", torch.tensor(ks, dtype=torch.float32), persistent=False)

    def forward(self, x: torch.Tensor, present: torch.Tensor | None = None) -> torch.Tensor:
        """`x` [..., width] → features [..., dim]; `present` [...] masks out absent Pokémon's ids."""
        num = x[..., self.numeric]
        parts = [symlog(torch.where(num == NONE_I32, 0.0, num)), (x[..., self.optional] == NONE_I32).float()]
        # Gate offset ALWAYS (-1) reads this appended column, which passes every gate.
        x_gate = torch.cat([x, torch.full_like(x[..., :1], float("inf"))], -1)
        for ns in self.namespaces:
            v = x[..., getattr(self, f"{ns}_offsets")]
            ok = x_gate[..., getattr(self, f"{ns}_gates")] > getattr(self, f"{ns}_k")
            sentinel = SENTINEL.get(ns, NO_ID)
            if sentinel is not None:
                ok &= v != sentinel
            if present is not None:
                ok &= present.unsqueeze(-1)
            idx = torch.where(ok, v.long() % (VOCAB[ns] - 1) + 1, 0)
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
        self.register_buffer("own_index", OWN_BASE + OWN_STRIDE * slots[:, None] + torch.arange(OWN_STRIDE),
                             persistent=False)
        self.register_buffer("foe_index", FOE_BASE + FOE_STRIDE * slots[:, None] + torch.arange(FOE_STRIDE),
                             persistent=False)
        self.register_buffer("slots", slots.float(), persistent=False)
        with torch.no_grad():
            g, o, f = self(torch.zeros(1, OBS_LEN))
        self.dims = (g.shape[-1], o.shape[-1], f.shape[-1])

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        own_x, foe_x = obs[:, self.own_index], obs[:, self.foe_index]
        own_present = self.slots < obs[:, OWN_COUNT, None]
        foe_present = self.slots < obs[:, FOE_COUNT, None]
        hp, maxhp = own_x[..., 3], own_x[..., 4]
        own = torch.cat([self.own(own_x, own_present), own_present.unsqueeze(-1).float(),
                         (hp / maxhp.clamp(min=1)).unsqueeze(-1)], -1)
        foe = torch.cat([self.foe(foe_x, foe_present), foe_present.unsqueeze(-1).float(),
                         (foe_x[..., 5] / 100).unsqueeze(-1)], -1)
        return self.glob(obs), own, foe
