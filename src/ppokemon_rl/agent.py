"""The policy and value network.

    observation [B, OBS_LEN]
      → ObsEncoder: global row, 6 own-Pokémon rows, 6 foe-Pokémon rows
      → an MLP per row kind (shared across the 6 team slots), concatenated in slot order
      → trunk MLP → policy logits [B, N_LOGITS] (see actions.py) and value [B]
                  (→ auxiliary heads, if the config names any: auxiliary.py)

The value is the expected result (+1 win, -1 loss) for the side the observation is from.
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
    aux: dict[str, int] = field(default_factory=dict)  # auxiliary heads: name → output width


def _mlp(*dims: int) -> nn.Sequential:
    layers = []
    for a, b in zip(dims, dims[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers)


class Agent(nn.Module):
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
        self.aux = nn.ModuleDict({name: nn.Linear(c.hidden, width) for name, width in c.aux.items()})
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, np.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.policy.weight, 0.01)  # start near uniform over legal choices
        nn.init.orthogonal_(self.value.weight, 1.0)
        for head in self.aux.values():
            nn.init.orthogonal_(head.weight, 1.0)

    def forward(self, obs: torch.Tensor, aux: bool = False):
        """obs [B, OBS_LEN] → (logits [B, N_LOGITS], value [B]), plus each auxiliary head's
        output {name: [B, width]} with `aux`."""
        g, own, foe = self.encoder(obs)
        h = torch.cat([self.glob(g), self.own(own).flatten(1), self.foe(foe).flatten(1)], 1)
        h = self.trunk(h)
        logits = nn.functional.pad(self.policy(h), (0, 1))
        value = self.value(h).squeeze(-1)
        if not aux:
            return logits, value
        return logits, value, {name: head(h) for name, head in self.aux.items()}


def choice_logits(logits: torch.Tensor, comps: torch.Tensor, n_legal: torch.Tensor) -> torch.Tensor:
    """Each legal choice's logit, [B, L]: the sum of its components' logits.

    `comps` [B, L, COMPONENTS] (padded with NULL past each row's `n_legal` choices);
    padding gets -inf, so it has probability 0.
    """
    b, length, _ = comps.shape
    scores = logits.gather(1, comps.reshape(b, -1).long()).reshape(b, length, COMPONENTS).sum(-1)
    legal = torch.arange(length, device=comps.device) < n_legal.unsqueeze(1)
    return scores.masked_fill(~legal, float("-inf"))


def pad_choices(comps: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Stack per-decision component arrays into [B, max L, COMPONENTS] plus each one's length."""
    n = np.array([len(c) for c in comps], dtype=np.int64)
    out = np.full((len(comps), n.max(), COMPONENTS), NULL, dtype=np.int16)
    for row, c in enumerate(comps):
        out[row, :len(c)] = c
    return out, n


def masked_entropy(logp: torch.Tensor) -> torch.Tensor:
    """Entropy of each row of log-probabilities that may hold -inf (illegal choices).

    The -inf entries are replaced before the product: `where` would pass 0 * inf = nan back
    through the branch it didn't pick.
    """
    legal = torch.isfinite(logp)
    safe = torch.where(legal, logp, 0.0)
    return -(safe.exp() * safe * legal).sum(-1)


def save_agent(path: Path, agent: Agent, **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"agent_config": asdict(agent.config), "model": agent.state_dict(), **extra}, tmp)
    tmp.replace(path)


def load_agent(path: str | Path, device: str | torch.device = "cpu") -> tuple[Agent, dict]:
    """A saved agent, in eval mode, and the checkpoint's other entries."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    agent = Agent(AgentConfig(**ckpt.pop("agent_config"))).to(device)
    agent.load_state_dict(ckpt.pop("model"))
    agent.eval()
    return agent, ckpt
