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

import itertools
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import ppk_py
import torch
from torch import nn

from .actions import COMPONENTS, N_LOGITS, NULL
from .engine import active_dex_vocab, infer_checkpoint_vocab
from .features import TEAM_SIZE, ObsEncoder
from .value_loss import VALID_VALUE_MODES, expected_value_from_logits, hl_gauss_bin_centers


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
    postlude_layers: int = 0  # unlooped suffix blocks after the looped core (Middle-Stack)
    loops: int = 3  # recurrent-depth iterations over `core_layers` (1 = non-looped)
    max_loops: int = 8  # step embedding capacity for test-time loop scaling
    ffn_mult: float = 2.667
    inj_mode: str = "legacy"  # "legacy" (post-sum RMSNorm) or "norm_gate" (pre-norm + rank-r linear gate)
    inj_gate_rank: int = 8  # bottleneck rank for `inj_mode="norm_gate"`
    loop_rank: int = 0  # Ekbote et al. Loop Matrix adapter rank inside core blocks (0 disables)
    world_stats: bool = False  # zero-init foe world-stat residual adapter for V_world critics
    cts: bool = False  # Closed Team Sheet (CTS) mode: opponent items/abilities/moves masked until revealed
    species_mode: str = "legacy"  # "legacy" (species_emb+species_feat), "none" (weight only), or "movepool" (CTS legal movepool/ability/mega bag, zero species ID)
    hide_species: bool = False  # legacy shorthand: when True & species_mode="legacy", zeroes species_emb & static species_feat
    species_dropout: float = 0.0  # training-time dropout prob on species_emb & static species_feat (legacy mode)
    value_mode: str = "scalar"  # "scalar" (MSE/Huber), "bce" (sigmoid logit), or "hl_gauss" (K-bin dist)
    value_bins: int = 51  # number of bins when value_mode="hl_gauss"
    hl_gauss_sigma: float = 0.75  # Gaussian std in bin widths for value_mode="hl_gauss"
    event_age_emb: bool = False  # index event_recency_emb by event age (0=most recent) instead of fixed ring slot


def _mlp(*dims: int) -> nn.Sequential:
    layers = []
    for a, b in itertools.pairwise(dims):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers)


class Agent(nn.Module):
    needs_structured = False

    def __init__(self, config: AgentConfig | None = None):
        super().__init__()
        self.config = config or AgentConfig()
        c = self.config
        self.world_stats = bool(c.world_stats)
        self.cts = bool(c.cts)
        self.encoder = ObsEncoder(c.emb_dim)
        g, own, foe = self.encoder.dims
        self.glob = _mlp(g, c.hidden)
        self.own = _mlp(own, c.pokemon_dim, c.pokemon_dim)
        self.foe = _mlp(foe, c.pokemon_dim, c.pokemon_dim)
        self.trunk = _mlp(c.hidden + 2 * TEAM_SIZE * c.pokemon_dim, c.hidden, c.hidden)
        if c.value_mode not in VALID_VALUE_MODES:
            raise ValueError(f"Unknown value_mode {c.value_mode!r}; expected one of {VALID_VALUE_MODES}")
        val_out_dim = int(c.value_bins) if c.value_mode == "hl_gauss" else 1
        self.policy = nn.Linear(c.hidden, N_LOGITS - 1)  # NULL's logit is fixed at 0
        self.value = nn.Linear(c.hidden, val_out_dim)
        if c.value_mode == "hl_gauss":
            self.register_buffer("value_bin_centers", hl_gauss_bin_centers(c.value_bins), persistent=False)
        else:
            self.value_bin_centers = None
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

    def forward(self, obs: torch.Tensor, aux: bool = False, *, return_v_logits: bool = False):
        """obs [B, OBS_LEN] → (logits [B, N_LOGITS], value [B], pair_gate [B, pair_dim]),
        plus each auxiliary head's output {name: [B, width]} with `aux`."""
        g, own, foe = self.encoder(obs)
        h = torch.cat([self.glob(g), self.own(own).flatten(1), self.foe(foe).flatten(1)], 1)
        h = self.trunk(h)
        logits = nn.functional.pad(self.policy(h), (0, 1))
        v_raw = self.value(h)
        value = expected_value_from_logits(v_raw, self.config.value_mode, self.value_bin_centers)
        pair = self.pair_gate(h) if self.pair_gate is not None else h.new_empty(h.shape[0], 0)
        if not aux:
            if return_v_logits:
                return logits, value, pair, v_raw
            return logits, value, pair
        aux_out = {name: head(h) for name, head in self.aux.items()}
        if return_v_logits:
            return logits, value, pair, aux_out, v_raw
        return logits, value, pair, aux_out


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
    scores = logits.gather(1, comps.reshape(b, length * COMPONENTS).long()).reshape(b, length, COMPONENTS).sum(-1)
    if pair_gate is not None and pair_emb is not None and pair_gate.shape[-1] > 0:
        if b * length <= 65536:
            if b > 0 and length > 0:
                c = comps.long()  # [B, L, 4]
                if isinstance(pair_emb, nn.Embedding):
                    e = pair_emb(c)  # [B, L, 4, D]
                elif snap_idx is not None:
                    e = pair_emb[snap_idx.view(b, 1, 1), c]  # [B, L, 4, D]
                else:
                    e = pair_emb[c]
                e = e.masked_fill((c == NULL).unsqueeze(-1), 0.0)
                # Factorization-machine identity: sum_{i<j} <e_i * g, e_j> = 0.5 * <(sum e)^2 - sum(e^2), g>.
                s1 = e.sum(2)
                s2 = e.pow(2).sum(2)
                pair = 0.5 * ((s1.pow(2) - s2) * pair_gate.unsqueeze(1)).sum(-1)
                scores = torch.where(legal, scores + pair.to(scores.dtype), scores)
        else:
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
                scores = scores.index_put((b_idx, l_idx), pair.to(scores.dtype), accumulate=True)
    return scores.masked_fill(~legal, float("-inf"))


def pad_choices(comps: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Stack per-decision component arrays into [B, max L, COMPONENTS] plus each one's length."""
    n = np.array([len(c) for c in comps], dtype=np.int64)
    if len(n) == 0:
        return np.empty((0, 0, COMPONENTS), dtype=np.int16), n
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
    if len(n) == 0:
        return np.empty((0, 0, COMPONENTS), dtype=np.int16), n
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


def uniform_kl(logp: torch.Tensor) -> torch.Tensor:
    """KL(uniform over the legal choices ‖ policy) of each row of log-probabilities that may hold
    -inf (illegal choices): 0 when every legal choice is equally likely.

    Its pull on a legal choice's logit is probability - 1 / (legal choices), so unlike the entropy
    bonus's it doesn't fade as the choice's probability nears 0.
    """
    legal = torch.isfinite(logp)
    n = legal.sum(-1).clamp(min=1).to(logp.dtype)
    return -torch.where(legal, logp, 0.0).sum(-1) / n - n.log()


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
    agent.world_stats = bool(cfg.world_stats)
    agent.cts = bool(cfg.cts)
    return agent


_VOCAB_PARAM_NS: tuple[tuple[str, str], ...] = (
    ("species_emb.weight", "species"),
    ("item_emb.weight", "items"),
    ("ability_emb.weight", "abilities"),
    ("move_enc.id_emb.weight", "moves"),
    ("cond_emb.weight", "conditions"),
    ("aux.foe_item.weight", "items"),
    ("aux.foe_item.bias", "items"),
    ("aux.foe_ability.weight", "abilities"),
    ("aux.foe_ability.bias", "abilities"),
    ("aux.foe_moves.weight", "moves"),
    ("aux.foe_moves.bias", "moves"),
    ("encoder.embeddings.species.weight", "species"),
    ("encoder.embeddings.item.weight", "items"),
    ("encoder.embeddings.ability.weight", "abilities"),
    ("encoder.embeddings.move.weight", "moves"),
    ("encoder.embeddings.cond.weight", "conditions"),
)

_CTS_AUX_VOCAB_ATTR: dict[str, str] = {
    "foe_item": "ITEM_VOCAB",
    "foe_ability": "ABILITY_VOCAB",
    "foe_moves": "MOVE_VOCAB",
}


def remap_state_dict_vocab(
    state_dict: dict[str, torch.Tensor],
    target_agent: nn.Module,
    *,
    src_vocab: dict[str, list[str]] | None = None,
    dst_vocab: dict[str, list[str]] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Remap vocab-indexed embeddings and CTS heads by canonical Showdown ID across regulations.

    When upgrading between regulations (e.g. Reg M-C -> Reg M-D), Rust `Dex::build()` adds new
    species/items/abilities/moves/conditions in sorted order, both growing `*_VOCAB` and shifting
    existing interned IDs. This copies every previously known entity's weights to its new index
    while preserving `target_agent`'s fresh initialization for newly added entities.
    """
    target_sd = target_agent.state_dict()
    vocab_keys = [(k, ns) for k, ns in _VOCAB_PARAM_NS if k in state_dict and k in target_sd]
    if not vocab_keys:
        return state_dict, {"remapped": False}

    shape_mismatch = any(state_dict[k].shape != target_sd[k].shape for k, _ in vocab_keys)
    dst = dst_vocab if dst_vocab is not None else active_dex_vocab()
    src = src_vocab
    if src is None and shape_mismatch:
        src = infer_checkpoint_vocab(state_dict)

    # Fast path: identical shapes and identical (or unrecorded) vocab tables -> no-op.
    if not shape_mismatch:
        if not src or not dst:
            return state_dict, {"remapped": False}
        relevant_ns = {ns for _, ns in vocab_keys}
        if all(src.get(ns) == dst.get(ns) for ns in relevant_ns):
            return state_dict, {"remapped": False}

    if not src or not dst:
        mismatched = [
            f"{k}: ckpt={tuple(state_dict[k].shape)} vs engine={tuple(target_sd[k].shape)}"
            for k, _ in vocab_keys
            if state_dict[k].shape != target_sd[k].shape
        ]
        raise RuntimeError(
            "Checkpoint vocab sizes differ from the active engine, and canonical vocab tables "
            f"could not be resolved for remapping ({', '.join(mismatched)})."
        )

    out = dict(state_dict)
    matched_counts: dict[str, int] = {}
    added_counts: dict[str, int] = {}
    remapped_keys: list[str] = []

    for key, ns in vocab_keys:
        src_t = state_dict[key]
        dst_t = target_sd[key]
        src_names = src.get(ns) or []
        dst_names = dst.get(ns) or []
        if src_t.shape == dst_t.shape and src_names == dst_names:
            continue
        if src_t.shape[1:] != dst_t.shape[1:]:
            raise RuntimeError(
                f"Cannot remap {key}: trailing dimensions differ "
                f"({tuple(src_t.shape)} vs {tuple(dst_t.shape)})"
            )
        new_t = dst_t.detach().clone().to(device=src_t.device, dtype=src_t.dtype)
        # Preserve row 0 (padding / unknown / none class weights & bias).
        if src_t.shape[0] > 0 and new_t.shape[0] > 0:
            new_t[0] = src_t[0]
        old_idx_by_name = {name: i for i, name in enumerate(src_names) if i > 0 and name}
        n_matched = 0
        n_added = 0
        for new_idx, name in enumerate(dst_names):
            if new_idx == 0 or new_idx >= new_t.shape[0] or not name:
                continue
            old_idx = old_idx_by_name.get(name)
            if old_idx is not None and old_idx < src_t.shape[0]:
                new_t[new_idx] = src_t[old_idx]
                n_matched += 1
            else:
                n_added += 1
        out[key] = new_t
        remapped_keys.append(key)
        matched_counts[ns] = max(matched_counts.get(ns, 0), n_matched)
        added_counts[ns] = max(added_counts.get(ns, 0), n_added)

    return out, {
        "remapped": bool(remapped_keys),
        "keys": remapped_keys,
        "matched": matched_counts,
        "added": added_counts,
    }


def sync_cts_aux_widths(aux: dict[str, int] | None) -> dict[str, int]:
    """Update CTS vocab-sized aux head widths (`foe_item`/`foe_ability`/`foe_moves`) to the active engine."""
    out = dict(aux or {})
    for name, attr in _CTS_AUX_VOCAB_ATTR.items():
        if name in out:
            out[name] = int(getattr(ppk_py, attr))
    return out


def save_agent(path: Path, agent: nn.Module, **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    payload = {"agent_config": asdict(agent.config), "model": agent.state_dict()}
    if "dex_vocab" not in extra:
        vocab = active_dex_vocab()
        if vocab:
            payload["dex_vocab"] = vocab
    payload.update(extra)
    torch.save(payload, tmp)
    tmp.replace(path)


def load_agent(path: str | Path, device: str | torch.device = "cpu") -> tuple[nn.Module, dict]:
    """A saved agent (MLP or LoopedEntityTransformer), in eval mode, and the checkpoint's other entries."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = dict(ckpt.pop("agent_config"))
    cfg.setdefault("pair_dim", 0)  # pre-Direction-4 checkpoints had no pairwise head
    cfg.setdefault("arch", "mlp")  # pre-R17 checkpoints were flat-obs MLPs
    cfg.setdefault("postlude_layers", 0)  # pre-Gen-5 checkpoints had no unlooped postlude blocks
    cfg.setdefault("inj_mode", "legacy")  # pre-Gen-5 checkpoints used post-sum inj_norm
    cfg.setdefault("inj_gate_rank", 8)
    cfg.setdefault("loop_rank", 0)  # pre-Gen-5 checkpoints used strict weight sharing across loops
    cfg.setdefault("world_stats", False)  # pre-V_world checkpoints have no foe stat adapter
    cfg.setdefault("cts", False)  # pre-CTS checkpoints were trained under Open Team Sheets
    cfg.setdefault("species_mode", "legacy")
    cfg.setdefault("hide_species", False)
    cfg.setdefault("species_dropout", 0.0)
    cfg.setdefault("value_mode", "scalar")
    cfg.setdefault("value_bins", 51)
    cfg.setdefault("hl_gauss_sigma", 0.75)
    cfg.setdefault("event_age_emb", False)
    if cfg.get("aux"):
        cfg["aux"] = sync_cts_aux_widths(cfg["aux"])
    agent = make_agent(AgentConfig(**cfg)).to(device)
    raw_model = ckpt.pop("model")
    remapped, remap_info = remap_state_dict_vocab(
        raw_model, agent, src_vocab=ckpt.get("dex_vocab"),
    )
    agent.load_state_dict(remapped)
    if remap_info.get("remapped"):
        ckpt["_vocab_remapped"] = remap_info
    agent.world_stats = bool(cfg["world_stats"] or ckpt.get("world_stats", False))
    agent.cts = bool(cfg["cts"])
    agent.eval()
    return agent, ckpt
