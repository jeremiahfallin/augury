"""The policy and value network.

    observation [B, OBS_LEN]
      → ObsEncoder: global row, 6 own-Pokémon rows, 6 foe-Pokémon rows
      → an MLP per row kind (shared across the 6 team slots), concatenated in slot order
      → trunk MLP → policy logits [B, N_LOGITS], value [B], pairwise gate [B, pair_dim]
                  (→ auxiliary heads, if the config names any: auxiliary.py)

With `pair_dim > 0` (Direction 4), a choice's logit is the sum of its components' logits plus
a state-conditioned bilinear interaction between every pair of its components:

    logit(c_1, ..., c_m) = sum_i l(c_i) + sum_{i < j} <E[c_i] ⊙ (W·h), E[c_j]>

which lets active slot 2 coordinate with active slot 1 (e.g. Protect + attack, focus fire) and
team-preview picks coordinate with each other. The value is the expected result (+1 win, -1
loss) for the side the observation is from.
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .actions import COMPONENTS, N_LOGITS, NULL
from .features import TEAM_SIZE, ObsEncoder


@dataclass
class AgentConfig:
    emb_dim: int = 16
    pokemon_dim: int = 128
    hidden: int = 512
    pair_dim: int = 32  # state-conditioned pairwise action interaction width (0 disables)
    aux: dict[str, int] = field(default_factory=dict)  # auxiliary heads: name → output width
    arch: str = "mlp"  # "mlp" (flat v2 obs) or "transformer" (LoopedEntityTransformer on R17 obs)
    d_model: int = 256
    n_heads: int = 8
    prelude_layers: int = 1
    core_layers: int = 2
    loops: int = 3  # recurrent-depth iterations over `core_layers` (1 = non-looped)
    max_loops: int = 8  # step embedding capacity for test-time loop scaling
    ffn_mult: float = 2.667
    world_stats: bool = False  # zero-init foe world-stat residual adapter for V_world critics
    cts: bool = False  # Closed Team Sheet (CTS) mode: opponent items/abilities/moves masked until revealed


def _mlp(*dims: int) -> nn.Sequential:
    layers = []
    for a, b in zip(dims, dims[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers)


class Agent(nn.Module):
    needs_structured = False

    def __init__(self, config: AgentConfig | None = None):
        super().__init__()
        self.config = config or AgentConfig()
        c = self.config
        self.encoder = ObsEncoder(c.emb_dim)
        g, own, foe = self.encoder.dims
        self.glob = _mlp(g, c.hidden)
        self.own = _mlp(own, c.pokemon_dim, c.pokemon_dim)
        self.foe = _mlp(foe, c.pokemon_dim, c.pokemon_dim)
        self.trunk = _mlp(c.hidden + 2 * TEAM_SIZE * c.pokemon_dim, c.hidden, c.hidden)
        self.policy = nn.Linear(c.hidden, N_LOGITS - 1)  # NULL's logit is fixed at 0
        self.value = nn.Linear(c.hidden, 1)
        self.pair_gate = nn.Linear(c.hidden, c.pair_dim) if c.pair_dim > 0 else None
        self.pair_emb = nn.Embedding(N_LOGITS, c.pair_dim, padding_idx=NULL) if c.pair_dim > 0 else None
        self.aux = nn.ModuleDict({name: nn.Linear(c.hidden, width) for name, width in c.aux.items()})
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, np.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.policy.weight, 0.01)  # start near uniform over legal choices
        nn.init.orthogonal_(self.value.weight, 1.0)
        if self.pair_gate is not None:
            nn.init.orthogonal_(self.pair_gate.weight, 0.01)
            nn.init.normal_(self.pair_emb.weight, std=0.1)
            with torch.no_grad():
                self.pair_emb.weight[NULL].zero_()
        for head in self.aux.values():
            nn.init.orthogonal_(head.weight, 1.0)

    def forward(self, obs: torch.Tensor, aux: bool = False):
        """obs [B, OBS_LEN] → (logits [B, N_LOGITS], value [B], pair_gate [B, pair_dim]),
        plus each auxiliary head's output {name: [B, width]} with `aux`."""
        g, own, foe = self.encoder(obs)
        h = torch.cat([self.glob(g), self.own(own).flatten(1), self.foe(foe).flatten(1)], 1)
        h = self.trunk(h)
        logits = nn.functional.pad(self.policy(h), (0, 1))
        value = self.value(h).squeeze(-1)
        pair = self.pair_gate(h) if self.pair_gate is not None else h.new_empty(h.shape[0], 0)
        if not aux:
            return logits, value, pair
        return logits, value, pair, {name: head(h) for name, head in self.aux.items()}


def choice_logits(
    logits: torch.Tensor,
    comps: torch.Tensor,
    n_legal: torch.Tensor,
    pair_gate: torch.Tensor | None = None,
    pair_emb: nn.Embedding | torch.Tensor | None = None,
    snap_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Each legal choice's logit, [B, L]: the sum of its components' logits plus the optional
    state-conditioned pairwise interaction (computed only over legal entries, not padding).

    `comps` [B, L, COMPONENTS] (padded with NULL past each row's `n_legal` choices);
    padding gets -inf, so it has probability 0.
    """
    b, length, _ = comps.shape
    legal = torch.arange(length, device=comps.device) < n_legal.unsqueeze(1)
    scores = logits.gather(1, comps.reshape(b, -1).long()).reshape(b, length, COMPONENTS).sum(-1)
    if pair_gate is not None and pair_emb is not None and pair_gate.shape[-1] > 0:
        b_idx, l_idx = legal.nonzero(as_tuple=True)
        if b_idx.numel() > 0:
            c = comps[b_idx, l_idx].long()  # [R, 4]
            if isinstance(pair_emb, nn.Embedding):
                e = pair_emb(c)  # [R, 4, D]
            elif snap_idx is not None:
                e = pair_emb[snap_idx[b_idx].unsqueeze(1), c]  # [R, 4, D]
            else:
                e = pair_emb[c]
            e = e.masked_fill((c == NULL).unsqueeze(-1), 0.0)
            # Factorization-machine identity: sum_{i<j} <e_i * g, e_j> = 0.5 * <(sum e)^2 - sum(e^2), g>.
            s1 = e.sum(1)
            s2 = e.pow(2).sum(1)
            pair = 0.5 * ((s1.pow(2) - s2) * pair_gate[b_idx]).sum(-1)
            scores = scores.index_put((b_idx, l_idx), pair, accumulate=True)
    return scores.masked_fill(~legal, float("-inf"))


def pad_choices(comps: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Stack per-decision component arrays into [B, max L, COMPONENTS] plus each one's length."""
    n = np.array([len(c) for c in comps], dtype=np.int64)
    out = np.full((len(comps), int(n.max()), COMPONENTS), NULL, dtype=np.int16)
    for row, c in enumerate(comps):
        out[row, :len(c)] = c
    return out, n


def pad_flat_choices(flat_comps: np.ndarray, offsets: np.ndarray,
                     slots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack selected slots from a `VecEnv` round's flat `[R, 4]` component array into
    `[len(slots), max L, 4]` plus each slot's choice count."""
    lo = offsets[slots]
    hi = offsets[slots + 1]
    n = (hi - lo).astype(np.int64)
    out = np.full((len(slots), int(n.max()), COMPONENTS), NULL, dtype=np.int16)
    for row, (a, b) in enumerate(zip(lo, hi)):
        out[row, :b - a] = flat_comps[a:b]
    return out, n


def masked_entropy(logp: torch.Tensor) -> torch.Tensor:
    """Entropy of each row of log-probabilities that may hold -inf (illegal choices).

    The -inf entries are replaced before the product: `where` would pass 0 * inf = nan back
    through the branch it didn't pick.
    """
    legal = torch.isfinite(logp)
    safe = torch.where(legal, logp, 0.0)
    return -(safe.exp() * safe * legal).sum(-1)


def make_agent(config: AgentConfig | None = None) -> nn.Module:
    """Instantiate either the flat-obs MLP `Agent` or `LoopedEntityTransformer` from `config.arch`."""
    cfg = config or AgentConfig()
    if cfg.arch == "mlp":
        agent: nn.Module = Agent(cfg)
    elif cfg.arch == "transformer":
        from .transformer import LoopedEntityTransformer

        agent = LoopedEntityTransformer(cfg)
    else:
        raise ValueError(f"unknown arch {cfg.arch!r}; expected 'mlp' or 'transformer'")
    agent.cts = bool(cfg.cts)
    return agent


def save_agent(path: Path, agent: nn.Module, **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"agent_config": asdict(agent.config), "model": agent.state_dict(), **extra}, tmp)
    tmp.replace(path)


def load_agent(path: str | Path, device: str | torch.device = "cpu") -> tuple[nn.Module, dict]:
    """A saved agent (MLP or LoopedEntityTransformer), in eval mode, and the checkpoint's other entries."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = dict(ckpt.pop("agent_config"))
    cfg.setdefault("pair_dim", 0)  # pre-Direction-4 checkpoints had no pairwise head
    cfg.setdefault("arch", "mlp")  # pre-R17 checkpoints were flat-obs MLPs
    cfg.setdefault("world_stats", False)  # pre-V_world checkpoints have no foe stat adapter
    cfg.setdefault("cts", False)  # pre-CTS checkpoints were trained under Open Team Sheets
    agent = make_agent(AgentConfig(**cfg)).to(device)
    agent.load_state_dict(ckpt.pop("model"))
    agent.world_stats = bool(cfg["world_stats"] or ckpt.get("world_stats", False))
    agent.cts = bool(cfg["cts"])
    agent.eval()
    return agent, ckpt
