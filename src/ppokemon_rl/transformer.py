"""Looped Entity Transformer policy & value network on R17 structured observations.

Architecture (29 tokens: 1 field + 12 Pokémon + 16 recent public battle events):
- Static dex grounding: embeds every move with its precomputed `dex_tables()` physics
  (base power, accuracy, priority, type, physical/special/status, 20 flags, recoil/drain/heal,
  stat boosts, induced conditions, secondary chance, multihit, OHKO) and every species with
  its static features + live R05 battle-scoped base stats and live types.
- Recurrent-depth Transformer backbone (Geiping et al. / Looped Actor style):
    1 prelude block → 2 weight-tied Pre-RMSNorm + QK-Norm + SwiGLU core blocks looped `K`
    times (default `K=3` → 7 effective layers, ~3.3M parameters) with input injection (`x0`)
    and learned step embeddings (`e_step[k]`) at every pass.
  Supports overriding `loops` at evaluation/inference time (`loops > config.loops`) for
  test-time latent reasoning scaling, and `loops=1` for non-looped ablations.
- Entity-conditioned, permutation-equivariant heads:
    - Switches (`switch 1..6`) and team preview (`team a,b,c,d`) read directly off each
      own-Pokémon token (gathered in live Showdown slot order).
    - Move/target/mega actions fuse `(active_mon, request_move_encoding, target_mon)` across
      the 5 doubles targets (`none`, `-2`, `-1`, `+1`, `+2`), sharing weights across move slots.
    - Direction 4 state-conditioned pairwise coordination across active slots / preview picks.
    - Auxiliary `hp` and `faint` heads read directly off each of the 12 Pokémon tokens.

Attention uses explicit `matmul` + masking (sequence length T=29) so `torch.vmap` in `league.py`
and CUDA BF16 autocast work reliably without SDPA vmap limitations.
"""

import math
from contextlib import contextmanager

import numpy as np
import ppk_py
import torch
from torch import nn
from torch.nn import functional as F

from .actions import N_LOGITS, NULL
from .agent import AgentConfig
from .features import TEAM_SIZE, symlog
from .structured import (
    FIELD_DIM,
    HISTORY_LEN,
    MON_FEATS,
    MON_ITEM_GONE_COL,
    MON_MEGA_COL,
    MON_ROWS,
    MON_STAT_SLICE,
    MOVE_NUM_DIM,
    SPECIES_FEAT_DIM,
    StructuredObs,
    dex_tables_arrays,
    legal_dex_tables,
)
from .value_loss import VALID_VALUE_MODES, expected_value_from_logits, hl_gauss_bin_centers

COND_VOCAB = 1024
EVENT_KINDS = 16
VALID_SPECIES_MODES = ("legacy", "none", "movepool")
_MOVEPOOL_HEADS = 4
_ABILITY_POOL_HEADS = 2


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.dim,), self.weight.to(x.dtype), self.eps)


class LoopMatrixLinear(nn.Linear):
    """Linear projection with Ekbote et al. (2026) Loop Matrix per-loop low-rank specialization:

        W^(k) = W + (1 / sqrt(q)) * sum_{j=0}^{L-1} M_{kj} B_j A_j

    Fuses the low-rank weight delta directly into `W` before a single GEMM (batch-independent
    compute, zero `[B, T, L, q]` activation overhead, `torch.vmap`- and BF16-safe). Zero-init
    on `lora_b` starts identically to strict weight sharing (`W^(k) = W`).
    """

    def __init__(self, in_features: int, out_features: int, n_loops: int, rank: int):
        super().__init__(in_features, out_features, bias=False)
        self.n_loops = int(n_loops)
        self.rank = int(rank)
        self.lora_scale = 1.0 / math.sqrt(self.rank)
        self.lora_a = nn.Parameter(torch.empty(self.n_loops, self.rank, in_features))
        nn.init.trunc_normal_(self.lora_a, std=0.02)
        self.lora_b = nn.Parameter(torch.zeros(self.n_loops, out_features, self.rank))
        self.loop_mix = nn.Parameter(torch.eye(self.n_loops))

    def forward(self, x: torch.Tensor, loop_idx: int | None = None) -> torch.Tensor:
        if loop_idx is None:
            return F.linear(x, self.weight, self.bias)
        k = min(int(loop_idx), self.n_loops - 1)
        m = self.loop_mix[k]
        delta = torch.einsum("l,lor,lri->oi", m, self.lora_b, self.lora_a) * self.lora_scale
        w = self.weight + delta.to(self.weight.dtype)
        return F.linear(x, w, self.bias)


def _make_proj(in_features: int, out_features: int, loop_rank: int = 0, n_loops: int = 1) -> nn.Linear:
    if loop_rank > 0:
        return LoopMatrixLinear(in_features, out_features, n_loops=n_loops, rank=loop_rank)
    return nn.Linear(in_features, out_features, bias=False)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden: int, loop_rank: int = 0, n_loops: int = 1):
        super().__init__()
        self.loop_rank = int(loop_rank)
        self.w12 = _make_proj(d_model, 2 * hidden, loop_rank, n_loops)
        self.w3 = _make_proj(hidden, d_model, loop_rank, n_loops)

    def forward(self, x: torch.Tensor, loop_idx: int | None = None) -> torch.Tensor:
        h = self.w12(x, loop_idx) if self.loop_rank > 0 else self.w12(x)
        a, b = h.chunk(2, dim=-1)
        y = F.silu(a) * b
        return self.w3(y, loop_idx) if self.loop_rank > 0 else self.w3(y)


class TransformerBlock(nn.Module):
    """Pre-RMSNorm + QK-Norm Multi-Head Self-Attention + SwiGLU FFN (`torch.vmap`-safe)."""

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, loop_rank: int = 0, n_loops: int = 1):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.loop_rank = int(loop_rank)

        self.norm1 = RMSNorm(d_model)
        self.qkv = _make_proj(d_model, 3 * d_model, loop_rank, n_loops)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = _make_proj(d_model, d_model, loop_rank, n_loops)

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_dim, loop_rank=loop_rank, n_loops=n_loops)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        loop_idx: int | None = None,
        q_len: int | None = None,
    ) -> torch.Tensor:
        """`x`: `[B, T, D]`, `valid_mask`: `[B, T]` bool (True for non-padding tokens).

        When `q_len` is given (`0 < q_len < T`), computes K/V over all `T` tokens so full
        context attention is preserved while pruning Q, attention output, `out_proj`, residual
        add, and SwiGLU FFN strictly to `x[:, :q_len]` (exact final-block pruning).
        """
        b, t, d = x.shape
        h = self.norm1(x)
        qkv_raw = self.qkv(h, loop_idx) if self.loop_rank > 0 else self.qkv(h)
        qkv = qkv_raw.reshape(b, t, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each [B, T, H, Dh]
        pruned = q_len is not None and q_len < t
        tq = q_len if pruned else t
        if pruned:
            q = q[:, :tq]
            x = x[:, :tq]
        q = self.q_norm(q).transpose(1, 2)  # [B, H, Tq, Dh]
        k = self.k_norm(k).transpose(1, 2)  # [B, H, T, Dh]
        v = v.transpose(1, 2)

        # Mask invalid keys (field token index 0 is always valid, so every row has >=1 valid key).
        if torch._C._functorch.is_batchedtensor(q) and not q.is_cuda:
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            scores = scores.float().masked_fill(~valid_mask[:, None, None, :], -1e9)
            out = torch.matmul(torch.softmax(scores, dim=-1).to(v.dtype), v)
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=valid_mask[:, None, None, :], scale=self.scale
            )
        out = out.transpose(1, 2).reshape(b, tq, d)
        attn_out = self.out_proj(out, loop_idx) if self.loop_rank > 0 else self.out_proj(out)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x), loop_idx)
        return x


class MoveEncoder(nn.Module):
    """Encodes a move id (+1, 0=none) using learned id embedding + static `dex_tables()` physics."""

    def __init__(self, out_dim: int, target_emb: nn.Embedding, cond_emb: nn.Embedding):
        super().__init__()
        move_num, move_target, move_cond, _ = dex_tables_arrays()
        self.register_buffer("move_num", torch.from_numpy(move_num), persistent=False)
        self.register_buffer("move_target", torch.from_numpy(move_target), persistent=False)
        self.register_buffer("move_cond", torch.from_numpy(move_cond), persistent=False)
        nonzero = torch.ones((move_num.shape[0], 1), dtype=torch.float32)
        nonzero[0] = 0.0
        self.register_buffer("nonzero_mask", nonzero, persistent=False)
        self.id_emb = nn.Embedding(ppk_py.MOVE_VOCAB, out_dim, padding_idx=0)
        self.target_emb = target_emb
        self.cond_emb = cond_emb
        t_dim = target_emb.embedding_dim
        c_dim = cond_emb.embedding_dim
        self.num_proj = nn.Linear(MOVE_NUM_DIM + t_dim + c_dim, out_dim)

    def table(self) -> torch.Tensor:
        """Compute the full `[MOVE_VOCAB, out_dim]` move embedding table once per forward pass
        (200x less compute & activation memory than projecting per batch element)."""
        tgt = self.target_emb(self.move_target)
        cnd = self.cond_emb(self.move_cond).sum(dim=-2)  # sum over 7 condition slots (0->pad)
        feat = self.id_emb.weight + self.num_proj(torch.cat([self.move_num, tgt, cnd], dim=-1))
        return feat * self.nonzero_mask.to(feat.dtype)

    def forward(self, move_ids: torch.Tensor, table: torch.Tensor | None = None) -> torch.Tensor:
        """`move_ids`: `[...]` int64 in `0..MOVE_VOCAB-1` → `[..., out_dim]` (0 where id == 0)."""
        tbl = self.table() if table is None else table
        safe = move_ids.clamp(0, tbl.shape[0] - 1)
        return F.embedding(safe, tbl)


class LoopedEntityTransformer(nn.Module):
    """Looped Entity Transformer operating on `StructuredObs` (29 tokens: 1 field + 12 mons + 16 history)."""

    needs_structured = True

    def __init__(self, config: AgentConfig | None = None):
        super().__init__()
        self.config = config or AgentConfig(arch="transformer")
        c = self.config
        self.world_stats = bool(c.world_stats)
        self.cts = bool(c.cts)
        d = c.d_model
        ffn_dim = max(64, int(round(d * c.ffn_mult / 64.0)) * 64)
        e_dim = c.emb_dim
        mv_dim = 48

        _, _, _, species_feat = dex_tables_arrays()
        self.register_buffer("species_feat", torch.from_numpy(species_feat).clone(), persistent=False)
        # Field continuous columns: all 42 except raw weather (col 1) and terrain (col 3) ids.
        field_num_cols = [i for i in range(FIELD_DIM) if i not in (1, 3)]
        self.register_buffer("field_num_cols", torch.tensor(field_num_cols, dtype=torch.long), persistent=False)

        # Shared dex embeddings
        self.species_emb = nn.Embedding(ppk_py.SPECIES_VOCAB, 32, padding_idx=0)
        self.item_emb = nn.Embedding(ppk_py.ITEM_VOCAB, e_dim, padding_idx=0)
        self.ability_emb = nn.Embedding(ppk_py.ABILITY_VOCAB, e_dim, padding_idx=0)
        self.type_emb = nn.Embedding(ppk_py.TYPE_VOCAB, e_dim, padding_idx=0)
        self.target_emb = nn.Embedding(17, e_dim, padding_idx=0)
        self.cond_emb = nn.Embedding(COND_VOCAB, e_dim, padding_idx=0)
        self.move_enc = MoveEncoder(mv_dim, self.target_emb, self.cond_emb)

        # 1. Field tokenizer: 40 field floats + weather + terrain + 16 request flags
        field_in = len(field_num_cols) + 2 * e_dim + 16
        self.field_proj = nn.Sequential(
            nn.Linear(field_in, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        # 2. Pokémon tokenizer: species(32) + item(e) + ability(e) + types(e) + 4 moves(4*mv_dim)
        #    + static species_feat(26) + live R05 base stats(6) + mon_feats(237)
        mon_in = 32 + 3 * e_dim + 4 * mv_dim + SPECIES_FEAT_DIM + 6 + MON_FEATS
        self.mon_proj = nn.Sequential(
            nn.Linear(mon_in, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        # Optional zero-initialized residual adapter for V_world belief-conditioned opponent stats:
        # keeps `self.mon_proj` 100% blind to foe cols 228..233 (preserving warm-start with zero shock)
        # while injecting opponent stats & normalized Champions SP investment directly into foe tokens.
        self.world_stat_proj: nn.Sequential | None = (
            nn.Sequential(
                nn.Linear(15, d // 2),
                RMSNorm(d // 2),
                nn.SiLU(),
                nn.Linear(d // 2, d),
            )
            if c.world_stats
            else None
        )

        # Species representation mode:
        #   - "legacy": learned species_emb + static species_feat (original behavior)
        #   - "none": zero species_emb & static base stats/types (keep physical weight col 25 only)
        #   - "movepool": zero species_emb & static base stats/types (keep weight col 25), and add a
        #     shared attention-pooled legal movepool + legal ability + legal Mega bag on UNREVEALED foe slots!
        sp_mode = str(getattr(c, "species_mode", "legacy"))
        if sp_mode not in VALID_SPECIES_MODES:
            raise ValueError(f"Unknown species_mode {sp_mode!r}; expected one of {VALID_SPECIES_MODES}")
        w_mask = torch.zeros(SPECIES_FEAT_DIM, dtype=torch.float32)
        w_mask[SPECIES_FEAT_DIM - 1] = 1.0  # col 25 = log(weight) / 7.0
        self.register_buffer("weight_only_mask", w_mask, persistent=False)

        if sp_mode == "movepool":
            mv_mask_np, ab_mask_np, mega_mask_np = legal_dex_tables()
            self.register_buffer("legal_mv_mask", torch.from_numpy(mv_mask_np), persistent=False)
            self.register_buffer(
                "has_legal_mv", torch.from_numpy(mv_mask_np.any(axis=1).astype(np.float32)), persistent=False
            )
            self.register_buffer("legal_ab_mask", torch.from_numpy(ab_mask_np), persistent=False)
            self.register_buffer(
                "has_legal_ab", torch.from_numpy(ab_mask_np.any(axis=1).astype(np.float32)), persistent=False
            )
            mega_f = mega_mask_np.astype(np.float32)
            mega_cnt = mega_f.sum(axis=1, keepdims=True)
            mega_norm = np.where(mega_cnt > 0.0, mega_f / np.maximum(mega_cnt, 1.0), 0.0).astype(np.float32)
            self.register_buffer("legal_mega_norm", torch.from_numpy(mega_norm), persistent=False)
            self.register_buffer(
                "has_legal_mega", torch.from_numpy((mega_cnt > 0.0).astype(np.float32).copy()), persistent=False
            )
            # Shared across ALL species (zero per-species memorizable parameters!)
            self.movepool_gate: nn.Linear | None = nn.Linear(mv_dim, _MOVEPOOL_HEADS, bias=False)
            self.ability_gate: nn.Linear | None = nn.Linear(e_dim, _ABILITY_POOL_HEADS, bias=False)
            mp_in = _MOVEPOOL_HEADS * mv_dim + _ABILITY_POOL_HEADS * e_dim + e_dim + 3
            self.movepool_proj: nn.Sequential | None = nn.Sequential(
                nn.Linear(mp_in, d),
                RMSNorm(d),
                nn.SiLU(),
                nn.Linear(d, d),
            )
        else:
            self.movepool_gate = None
            self.ability_gate = None
            self.movepool_proj = None

        # 3. History event tokenizer (16 recent public battle events)
        self.event_kind_emb = nn.Embedding(EVENT_KINDS, e_dim, padding_idx=0)
        self.event_side_emb = nn.Embedding(3, 8)
        self.event_recency_emb = nn.Embedding(HISTORY_LEN, e_dim)
        self.event_mon_proj = nn.Linear(d, 32, bias=False)
        self.event_tgt_proj = nn.Linear(d, 32, bias=False)
        # Event arg can be a move (kind 1), mega species (kind 4), condition (kinds 5..9),
        # item (kind 10), or ability (kind 11).
        hist_in = e_dim + 8 + e_dim + 32 + 32 + mv_dim + 32 + e_dim
        self.hist_proj = nn.Sequential(
            nn.Linear(hist_in, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.token_type_emb = nn.Embedding(3, d)  # 0=field, 1=mon, 2=history
        self.register_buffer("recency_idx", torch.arange(HISTORY_LEN, dtype=torch.long), persistent=False)

        # Recurrent-depth Transformer backbone (Middle-Stack: prelude -> core x L -> postlude)
        if c.inj_mode not in ("legacy", "norm_gate"):
            raise ValueError(f"Unknown inj_mode {c.inj_mode!r} (expected 'legacy' or 'norm_gate')")
        self.prelude = nn.ModuleList(
            [TransformerBlock(d, c.n_heads, ffn_dim) for _ in range(c.prelude_layers)]
        )
        self.core = nn.ModuleList(
            [
                TransformerBlock(d, c.n_heads, ffn_dim, loop_rank=c.loop_rank, n_loops=c.loops)
                for _ in range(c.core_layers)
            ]
        )
        self.postlude = nn.ModuleList(
            [TransformerBlock(d, c.n_heads, ffn_dim) for _ in range(c.postlude_layers)]
        )
        if c.inj_mode == "norm_gate":
            gate_rank = max(1, int(c.inj_gate_rank))
            self.inj_proj = None
            self.inj_norm = None
            self.inj_norm_x: RMSNorm | None = RMSNorm(d)
            self.inj_norm_h: RMSNorm | None = RMSNorm(d)
            self.inj_gate_down: nn.Linear | None = nn.Linear(2 * d, gate_rank, bias=False)
            self.inj_gate_up: nn.Linear | None = nn.Linear(gate_rank, d, bias=True)
        else:
            self.inj_proj = nn.Linear(d, d, bias=False)
            self.inj_norm = RMSNorm(d)
            self.inj_norm_x = None
            self.inj_norm_h = None
            self.inj_gate_down = None
            self.inj_gate_up = None
        self.step_emb = nn.Embedding(c.max_loops, d)
        self.final_norm = RMSNorm(d)

        # Entity-conditioned policy heads (shared weights across move slots, targets, bench & preview)
        self.move_query = nn.Sequential(
            nn.Linear(2 * d + mv_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.move_base = nn.Linear(d, 2)       # (non-mega, mega) base preference per (slot, move)
        self.target_key = nn.Linear(d, d, bias=False)
        self.target_bias = nn.Parameter(torch.zeros(5))
        self.target_scale = 1.0 / math.sqrt(d)

        self.switch_head = nn.Sequential(
            nn.Linear(3 * d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 1),
        )
        self.pass_head = nn.Linear(2 * d, 1)
        self.preview_head = nn.Sequential(
            nn.Linear(2 * d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 4),
        )

        # Direction 4 pairwise coordination head (compatible with agent.choice_logits)
        self.pair_gate = nn.Linear(3 * d, c.pair_dim) if c.pair_dim > 0 else None
        self.pair_emb = nn.Embedding(N_LOGITS, c.pair_dim, padding_idx=NULL) if c.pair_dim > 0 else None

        # Value head (conditioned on field + pooled own + pooled foe)
        if c.value_mode not in VALID_VALUE_MODES:
            raise ValueError(f"Unknown value_mode {c.value_mode!r}; expected one of {VALID_VALUE_MODES}")
        val_out_dim = int(c.value_bins) if c.value_mode == "hl_gauss" else 1
        self.value_head = nn.Sequential(
            nn.Linear(3 * d, d),
            nn.SiLU(),
            nn.Linear(d, val_out_dim),
        )
        if c.value_mode == "hl_gauss":
            self.register_buffer("value_bin_centers", hl_gauss_bin_centers(c.value_bins), persistent=False)
        else:
            self.value_bin_centers = None

        # Auxiliary heads (hp, faint, alive_end, hp_end read off all 12 Pokémon tokens; CTS foe_* off 6 foe tokens!)
        self.aux = nn.ModuleDict()
        for name, width in c.aux.items():
            if name in ("hp", "faint", "alive_end", "hp_end"):
                self.aux[name] = nn.Linear(d, 1)
            elif name in ("foe_item", "foe_ability", "foe_moves"):
                self.aux[name] = nn.Linear(d, width)
            else:
                self.aux[name] = nn.Linear(3 * d, width)

        self._cached_tables: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] | None = None
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
                if m.padding_idx is not None:
                    with torch.no_grad():
                        m.weight[m.padding_idx].zero_()
        # Start policy near uniform over legal choices
        for head in (self.move_base, self.pass_head, self.switch_head[-1], self.preview_head[-1]):
            nn.init.orthogonal_(head.weight, 0.01)
            if head.bias is not None:
                nn.init.zeros_(head.bias)
        nn.init.orthogonal_(self.value_head[-1].weight, 1.0)
        if self.pair_gate is not None:
            nn.init.orthogonal_(self.pair_gate.weight, 0.01)
            nn.init.normal_(self.pair_emb.weight, std=0.1)
            with torch.no_grad():
                self.pair_emb.weight[NULL].zero_()
        # Gentle input injection residual at init (legacy mode)
        if self.inj_proj is not None:
            nn.init.normal_(self.inj_proj.weight, std=0.02)
        # Loop Matrix adapters start at exact zero delta (W^(k) = W) with identity basis mixing
        for m in self.modules():
            if isinstance(m, LoopMatrixLinear):
                nn.init.trunc_normal_(m.lora_a, std=0.02)
                nn.init.zeros_(m.lora_b)
                with torch.no_grad():
                    m.loop_mix.copy_(torch.eye(m.n_loops))
        # Exact zero init on world-stat residual adapter -> bit-identical warm start at Epoch 0
        if self.world_stat_proj is not None:
            nn.init.zeros_(self.world_stat_proj[-1].weight)
            nn.init.zeros_(self.world_stat_proj[-1].bias)
        # Small init on movepool residual adapter -> smooth warm start while keeping gate gradients live at step 0
        if self.movepool_proj is not None:
            nn.init.trunc_normal_(self.movepool_proj[-1].weight, std=0.01)
            nn.init.zeros_(self.movepool_proj[-1].bias)
        # Base-rate bias init for multi-label CTS move head (~4/533 ≈ sigmoid(-4.5)) avoids Epoch-0 spike
        if "foe_moves" in self.aux and self.aux["foe_moves"].bias is not None:
            nn.init.constant_(self.aux["foe_moves"].bias, -4.5)
        # Base-rate bias init for 1-turn volatility head (~0.12 win-prob swing ≈ sigmoid(-2.0))
        if "volatility" in self.aux and self.aux["volatility"].bias is not None:
            nn.init.constant_(self.aux["volatility"].bias, -2.0)

    def compute_static_tables(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Compute weight-only `MoveEncoder` and `movepool` species bag tables once per frozen
        inference phase (depends solely on model parameters, never on `obs`)."""
        mv_table = self.move_enc.table()
        hide_sp = bool(getattr(self.config, "hide_species", False))
        if self.movepool_proj is None or hide_sp:
            return mv_table, None, None, None
        assert self.movepool_gate is not None and self.ability_gate is not None
        n_sp_tbl = self.legal_mv_mask.shape[0]
        mv_scores = self.movepool_gate(mv_table).float()  # [MOVE_VOCAB, H_mv]
        mv_logits = mv_scores.transpose(0, 1).unsqueeze(0).expand(n_sp_tbl, -1, -1)
        mv_logits = mv_logits.masked_fill(~self.legal_mv_mask.unsqueeze(1), -1e4)
        mv_w = F.softmax(mv_logits, dim=-1) * self.has_legal_mv[:, None, None]
        sp_mv_bag = torch.einsum("shm,md->shd", mv_w.to(mv_table.dtype), mv_table).reshape(n_sp_tbl, -1)

        ab_tbl = self.ability_emb.weight
        ab_scores = self.ability_gate(ab_tbl).float()  # [ABILITY_VOCAB, H_ab]
        ab_logits = ab_scores.transpose(0, 1).unsqueeze(0).expand(n_sp_tbl, -1, -1)
        ab_logits = ab_logits.masked_fill(~self.legal_ab_mask.unsqueeze(1), -1e4)
        ab_w = F.softmax(ab_logits, dim=-1) * self.has_legal_ab[:, None, None]
        sp_ab_bag = torch.einsum("sha,ad->shd", ab_w.to(ab_tbl.dtype), ab_tbl).reshape(n_sp_tbl, -1)

        it_tbl = self.item_emb.weight
        sp_mega_bag = torch.matmul(self.legal_mega_norm.to(it_tbl.dtype), it_tbl)  # [S, e_dim]
        return mv_table, sp_mv_bag, sp_ab_bag, sp_mega_bag

    def _tokenize(
        self,
        obs: StructuredObs | tuple,
        static_tables: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if isinstance(obs, tuple):
            field, mon_ids, mon_feats, history, extra = obs
        else:
            field, mon_ids, mon_feats, history, extra = obs.field, obs.mon_ids, obs.mon_feats, obs.history, obs.extra
        b = field.shape[0]
        dev = field.device
        d = self.config.d_model

        # 1. Field token [B, 1, D]
        w_id = field[:, 1].long().clamp(0, COND_VOCAB - 1)
        t_id = field[:, 3].long().clamp(0, COND_VOCAB - 1)
        f_num = symlog(field[:, self.field_num_cols])
        req_flags = extra[:, 14:30]
        f_tok = self.field_proj(
            torch.cat([f_num, self.cond_emb(w_id), self.cond_emb(t_id), req_flags], dim=-1)
        ).unsqueeze(1)
        f_tok = f_tok + self.token_type_emb.weight[0]

        # Precompute (or reuse frozen) weight-only move + movepool tables once per forward/phase.
        if static_tables is not None:
            mv_table, sp_mv_bag, sp_ab_bag, sp_mega_bag = static_tables
        elif not torch.is_grad_enabled() and self._cached_tables is not None:
            mv_table, sp_mv_bag, sp_ab_bag, sp_mega_bag = self._cached_tables
        else:
            mv_table, sp_mv_bag, sp_ab_bag, sp_mega_bag = self.compute_static_tables()

        # 2. Pokémon tokens [B, 12, D]
        sp_id = mon_ids[..., 0].clamp(0, self.species_feat.shape[0] - 1)
        it_id = mon_ids[..., 1].clamp(0, self.item_emb.num_embeddings - 1)
        ab_id = mon_ids[..., 2].clamp(0, self.ability_emb.num_embeddings - 1)
        mv_ids = mon_ids[..., 3:7]  # [B, 12, 4]
        ty_ids = mon_ids[..., 7:10].clamp(0, self.type_emb.num_embeddings - 1)  # [B, 12, 3]

        mv_vecs = self.move_enc(mv_ids, mv_table).flatten(-2)  # [B, 12, 4*mv_dim]
        ty_vec = self.type_emb(ty_ids).sum(dim=-2)  # [B, 12, e_dim]
        r05_bs = extra[:, 30:102].reshape(b, MON_ROWS, 6)
        if self.world_stat_proj is not None:
            foe_world = mon_feats[:, 6:12, MON_STAT_SLICE]  # [B, 6, 5]
            has_world = (foe_world.abs().sum(dim=-1, keepdim=True) > 0.5).to(mon_feats.dtype)
            mf_clean = mon_feats.clone()
            mf_clean[:, 6:12, MON_STAT_SLICE] = 0.0
            mf_scaled = symlog(mf_clean)
        else:
            foe_world = has_world = None
            mf_scaled = symlog(mon_feats)

        sp_mode = str(getattr(self.config, "species_mode", "legacy"))
        hide_sp = bool(getattr(self.config, "hide_species", False))
        sp_drop = float(getattr(self.config, "species_dropout", 0.0))
        sp_keep_mask: torch.Tensor | None = None
        if hide_sp:
            sp_vec = torch.zeros((b, MON_ROWS, 32), device=dev, dtype=ty_vec.dtype)
            sp_feat = torch.zeros((b, MON_ROWS, SPECIES_FEAT_DIM), device=dev, dtype=ty_vec.dtype)
        elif sp_mode in ("none", "movepool"):
            sp_vec = torch.zeros((b, MON_ROWS, 32), device=dev, dtype=ty_vec.dtype)
            # Keep physical weight col 25 only; zero redundant static Pokédex base stats (0..5),
            # static type one-hot (6..23), and static is_mega (24) so the net reads live r05_bs & ty_vec.
            sp_feat = self.species_feat[sp_id] * self.weight_only_mask
        else:
            sp_vec = self.species_emb(sp_id)
            sp_feat = self.species_feat[sp_id]
            if self.training and sp_drop > 0.0:
                sp_keep_mask = (torch.rand((b, 1, 1), device=dev) >= sp_drop).to(sp_vec.dtype)
                sp_vec = sp_vec * sp_keep_mask
                sp_feat = sp_feat * sp_keep_mask.to(sp_feat.dtype)

        mon_raw = torch.cat([
            sp_vec,
            self.item_emb(it_id),
            self.ability_emb(ab_id),
            ty_vec,
            mv_vecs,
            sp_feat,
            r05_bs,
            mf_scaled,
        ], dim=-1)
        m_tok = self.mon_proj(mon_raw)
        if self.movepool_proj is not None and not hide_sp:
            assert sp_mv_bag is not None and sp_ab_bag is not None and sp_mega_bag is not None
            # Gather strictly for FOE tokens 6..12 and gate by what is STILL UNREVEALED
            foe_sp = sp_id[:, 6:12]  # [B, 6]
            unrev_mv_frac = (mv_ids[:, 6:12] == 0).to(m_tok.dtype).mean(dim=-1, keepdim=True)  # [B, 6, 1]
            unrev_ab = (ab_id[:, 6:12] == 0).to(m_tok.dtype).unsqueeze(-1)  # [B, 6, 1]
            unrev_it = (
                (it_id[:, 6:12] == 0)
                & (mon_feats[:, 6:12, MON_MEGA_COL] < 0.5)
                & (mon_feats[:, 6:12, MON_ITEM_GONE_COL] < 0.5)
            ).to(m_tok.dtype).unsqueeze(-1)  # [B, 6, 1]

            foe_mv_bag = sp_mv_bag[foe_sp].to(m_tok.dtype) * unrev_mv_frac
            foe_ab_bag = sp_ab_bag[foe_sp].to(m_tok.dtype) * unrev_ab
            foe_mega_bag = sp_mega_bag[foe_sp].to(m_tok.dtype) * unrev_it
            foe_can_mega = self.has_legal_mega[foe_sp].to(m_tok.dtype) * unrev_it
            has_any_unrev = ((unrev_mv_frac + unrev_ab + unrev_it) > 0.0).to(m_tok.dtype)

            mp_in_t = torch.cat([
                foe_mv_bag,
                foe_ab_bag,
                foe_mega_bag,
                foe_can_mega,
                unrev_mv_frac,
                unrev_ab,
            ], dim=-1)
            mp_delta = self.movepool_proj(mp_in_t) * has_any_unrev
            m_tok = torch.cat([m_tok[:, :6], m_tok[:, 6:12] + mp_delta], dim=1)
        if self.world_stat_proj is not None:
            assert foe_world is not None and has_world is not None
            foe_bs = torch.where(
                r05_bs[:, 6:12, 1:6] > 0.05,
                r05_bs[:, 6:12, 1:6],
                self.species_feat[sp_id[:, 6:12], 1:6],
            )
            foe_base_l50 = foe_bs * 100.0 + 20.0
            w_feat = torch.cat([
                symlog(foe_world),
                foe_world / 100.0,
                (foe_world - foe_base_l50) / 50.0,
            ], dim=-1)
            w_delta = self.world_stat_proj(w_feat)
            w_delta = w_delta * has_world.to(w_delta.dtype)
            m_tok = torch.cat([m_tok[:, :6], m_tok[:, 6:12] + w_delta], dim=1)
        mon_valid = mon_feats[..., 1] > 0.5  # [B, 12] known flag (always 1 for own, 0 for unseen foe)
        m_tok = (m_tok + self.token_type_emb.weight[1]) * mon_valid.unsqueeze(-1).to(m_tok.dtype)

        # 3. History tokens [B, 16, D]
        h_kind = history[..., 0].clamp(0, EVENT_KINDS - 1)
        h_valid = h_kind > 0
        h_side = history[..., 1].clamp(0, 2)
        h_actor = history[..., 2]
        h_target = history[..., 3]
        h_arg = history[..., 4]

        # Gather actor & target initial Pokémon embeddings safely via torch.gather (vmap-safe)
        actor_ok = (h_actor >= 0) & (h_actor < MON_ROWS)
        target_ok = (h_target >= 0) & (h_target < MON_ROWS)
        actor_idx = h_actor.clamp(0, MON_ROWS - 1).unsqueeze(-1).expand(-1, -1, d)
        target_idx = h_target.clamp(0, MON_ROWS - 1).unsqueeze(-1).expand(-1, -1, d)
        actor_emb = self.event_mon_proj(torch.gather(m_tok, 1, actor_idx)) * actor_ok.unsqueeze(-1).to(m_tok.dtype)
        target_emb = self.event_tgt_proj(torch.gather(m_tok, 1, target_idx)) * target_ok.unsqueeze(-1).to(m_tok.dtype)

        # Kind-specific arg encoding: move (1), mega species (4), condition (5..9), item (10), ability (11)
        arg_mv_id = torch.where(h_kind == 1, h_arg.clamp(0, ppk_py.MOVE_VOCAB - 1), 0)
        arg_mv = self.move_enc(arg_mv_id, mv_table)  # [B, 16, mv_dim]
        if hide_sp or sp_mode in ("none", "movepool"):
            arg_sp = torch.zeros((b, HISTORY_LEN, 32), device=dev, dtype=ty_vec.dtype)
        else:
            arg_sp = self.species_emb(torch.where(h_kind == 4, h_arg.clamp(0, self.species_emb.num_embeddings - 1), 0))
            if sp_keep_mask is not None:
                arg_sp = arg_sp * sp_keep_mask
        arg_it = self.item_emb(torch.where(h_kind == 10, h_arg.clamp(0, self.item_emb.num_embeddings - 1), 0))
        arg_ab = self.ability_emb(torch.where(h_kind == 11, h_arg.clamp(0, self.ability_emb.num_embeddings - 1), 0))
        is_cond = (h_kind >= 5) & (h_kind <= 9)
        arg_cd = self.cond_emb(torch.where(is_cond, h_arg.clamp(0, COND_VOCAB - 1), 0))
        arg_other = arg_it + arg_ab + arg_cd  # [B, 16, e_dim]

        if getattr(self.config, "event_age_emb", False):
            # Ring buffer writes events oldest-first into 0..n_valid with zero tail n_valid..HISTORY_LEN.
            # Index event_recency_emb by age so index 0 always means "most recent event".
            n_valid = h_valid.sum(dim=-1, keepdim=True)  # [B, 1]
            age_idx = (n_valid - 1 - self.recency_idx.unsqueeze(0)).clamp(0, HISTORY_LEN - 1)  # [B, 16]
            rec = self.event_recency_emb(age_idx)  # [B, 16, e_dim]
        else:
            rec = self.event_recency_emb(self.recency_idx).unsqueeze(0).expand(b, -1, -1)
        h_raw = torch.cat([
            self.event_kind_emb(h_kind),
            self.event_side_emb(h_side),
            rec,
            actor_emb,
            target_emb,
            arg_mv,
            arg_sp,
            arg_other,
        ], dim=-1)
        h_tok = (self.hist_proj(h_raw) + self.token_type_emb.weight[2]) * h_valid.unsqueeze(-1).to(m_tok.dtype)

        tokens = torch.cat([f_tok, m_tok, h_tok], dim=1)  # [B, 29, D]
        valid = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=dev), mon_valid, h_valid], dim=1)
        foe_active = mon_feats[:, 6:12, 2:4] > 0.5  # [B, 6, 2]: (active_a / +1, active_b / +2)
        return tokens, valid, mon_valid, foe_active, extra, mv_table

    def forward(
        self,
        obs: StructuredObs | None,
        aux: bool = False,
        loops: int | None = None,
        *,
        return_v_logits: bool = False,
        return_latents: bool = False,
        static_tables: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] | None = None,
        tables_only: bool = False,
    ):
        """`obs` (`StructuredObs`) → `(logits [B, N_LOGITS], value [B], pair_gate [B, pair_dim])`
        plus `{name: [B, width]}` when `aux=True`."""
        if tables_only:
            return self.compute_static_tables()
        assert obs is not None
        tokens, valid, mon_valid, foe_active, extra, mv_table = self._tokenize(obs, static_tables=static_tables)
        b = tokens.shape[0]

        # Downstream heads read only tokens 0..12 (1 field + 12 Pokémon); the 16 history tokens
        # (13..28) are only needed as K/V context, so the very last transformer block prunes its
        # Q/output/FFN strictly to the first 13 positions (mathematically exact).
        entity_q = 1 + MON_ROWS
        n_loops = self.config.loops if loops is None else loops
        has_post = len(self.postlude) > 0
        has_core = len(self.core) > 0 and n_loops > 0
        n_pre = len(self.prelude)
        n_core = len(self.core)
        n_post = len(self.postlude)

        x0 = tokens
        for bi, block in enumerate(self.prelude):
            q_len = entity_q if (not has_core and not has_post and bi == n_pre - 1) else None
            x0 = block(x0, valid, q_len=q_len)

        if self.config.inj_mode == "norm_gate":
            assert self.inj_norm_x is not None and self.inj_norm_h is not None
            assert self.inj_gate_down is not None and self.inj_gate_up is not None
            x0_n = self.inj_norm_x(x0)
            h = x0
            for k in range(n_loops):
                step = self.step_emb.weight[min(k, self.config.max_loops - 1)]
                if k == 0:
                    h = x0_n + step
                else:
                    h_n = self.inj_norm_h(h)
                    gate = torch.sigmoid(
                        self.inj_gate_up(self.inj_gate_down(torch.cat([x0_n, h_n], dim=-1)))
                    )
                    h = gate * x0_n + (1.0 - gate) * h_n + step
                for bi, block in enumerate(self.core):
                    q_len = entity_q if (not has_post and k == n_loops - 1 and bi == n_core - 1) else None
                    h = block(h, valid, loop_idx=k, q_len=q_len)
        else:
            assert self.inj_proj is not None and self.inj_norm is not None
            h = x0
            inj = self.inj_proj(x0)
            for k in range(n_loops):
                step = self.step_emb.weight[min(k, self.config.max_loops - 1)]
                h = self.inj_norm(h + inj + step)
                for bi, block in enumerate(self.core):
                    q_len = entity_q if (not has_post and k == n_loops - 1 and bi == n_core - 1) else None
                    h = block(h, valid, loop_idx=k, q_len=q_len)
        for bi, block in enumerate(self.postlude):
            q_len = entity_q if bi == n_post - 1 else None
            h = block(h, valid, q_len=q_len)
        h = self.final_norm(h)

        h_field = h[:, 0]       # [B, D]
        h_own_team = h[:, 1:7]  # [B, 6, D] in teamIndex order
        h_foe = h[:, 7:13]      # [B, 6, D] in foe_entries order

        # Reorder own tokens into live Showdown slot order (aligns with switch 1..6 & auxiliary.py)
        own_slot_idx = extra[:, 0:6].long().clamp(0, TEAM_SIZE - 1).unsqueeze(-1).expand(-1, -1, h.shape[-1])
        h_own_live = torch.gather(h_own_team, 1, own_slot_idx)  # [B, 6, D]

        # Active slot tokens: own slots 0 & 1 (live Showdown order) and foe slots A (+1) & B (+2)
        # selected explicitly by `active_a` / `active_b` flags so an empty foe slot A never aliases B.
        h_act0, h_act1 = h_own_live[:, 0], h_own_live[:, 1]
        h_foe0 = (h_foe * foe_active[:, :, 0:1].to(h.dtype)).sum(dim=1)
        h_foe1 = (h_foe * foe_active[:, :, 1:2].to(h.dtype)).sum(dim=1)
        # Doubles targets: 0=none, 1=-2 (ally B), 2=-1 (ally A), 3=+1 (foe A), 4=+2 (foe B)
        h_targets = torch.stack([h_field, h_act1, h_act0, h_foe0, h_foe1], dim=1)  # [B, 5, D]
        k_targets = self.target_key(h_targets)  # [B, 5, D]

        req_moves = extra[:, 6:14].long().reshape(b, 2, 4)
        req_mv_emb = self.move_enc(req_moves, mv_table)  # [B, 2, 4, mv_dim]

        slot_logits_list = []
        for s, h_act in enumerate((h_act0, h_act1)):
            # 1. Moves: [B, 4, 5, 2] -> [B, 40] matching (move * 5 + target) * 2 + mega
            h_act_exp = h_act.unsqueeze(1).expand(-1, 4, -1)
            h_fld_exp = h_field.unsqueeze(1).expand(-1, 4, -1)
            q_mv = self.move_query(torch.cat([h_act_exp, h_fld_exp, req_mv_emb[:, s]], dim=-1))  # [B, 4, D]
            base_mg = self.move_base(q_mv)  # [B, 4, 2]
            tgt_scores = torch.matmul(q_mv, k_targets.transpose(-2, -1)) * self.target_scale + self.target_bias  # [B, 4, 5]
            mv_logits = (tgt_scores.unsqueeze(-1) + base_mg.unsqueeze(2)).reshape(b, 40)

            # 2. Switches: [B, 6] (shared across bench slots -> permutation-equivariant)
            sw_in = torch.cat([
                h_act.unsqueeze(1).expand(-1, TEAM_SIZE, -1),
                h_own_live,
                h_field.unsqueeze(1).expand(-1, TEAM_SIZE, -1),
            ], dim=-1)
            sw_logits = self.switch_head(sw_in).squeeze(-1)  # [B, 6]

            # 3. Pass: [B, 1]
            ps_logit = self.pass_head(torch.cat([h_act, h_field], dim=-1))  # [B, 1]
            slot_logits_list.append(torch.cat([mv_logits, sw_logits, ps_logit], dim=-1))  # [B, 47]

        # 4. Team preview: [B, 6, 4] -> [B, 24] (matches PREVIEW + (p - 1) * 4 + q)
        pv_in = torch.cat([h_own_live, h_field.unsqueeze(1).expand(-1, TEAM_SIZE, -1)], dim=-1)
        pv_logits = self.preview_head(pv_in).reshape(b, TEAM_SIZE * 4)

        logits = torch.cat([slot_logits_list[0], slot_logits_list[1], pv_logits], dim=-1)  # [B, 118]
        logits = F.pad(logits, (0, 1))  # NULL slot 118 = 0

        # Pooled global state (masked mean over valid own & known foe tokens — avoids duplicating
        # slots when own_cnt < 6 after Bring-6-Pick-4 team preview)
        own_mask = mon_valid[:, 0:6].to(h.dtype).unsqueeze(-1)
        own_pool = (h_own_team * own_mask).sum(dim=1) / own_mask.sum(dim=1).clamp(min=1.0)
        foe_mask = mon_valid[:, 6:12].to(h.dtype).unsqueeze(-1)
        foe_pool = (h_foe * foe_mask).sum(dim=1) / foe_mask.sum(dim=1).clamp(min=1.0)
        h_pool = torch.cat([h_field, own_pool, foe_pool], dim=-1)  # [B, 3*D]

        v_raw = self.value_head(h_pool)
        value = expected_value_from_logits(v_raw, self.config.value_mode, self.value_bin_centers)
        if self.pair_gate is not None:
            pair = self.pair_gate(torch.cat([h_field, h_act0, h_act1], dim=-1))
        else:
            pair = h.new_empty(b, 0)

        if not aux:
            if return_latents:
                if return_v_logits:
                    return logits, value, pair, v_raw, h_foe, h_pool
                return logits, value, pair, h_foe, h_pool
            if return_v_logits:
                return logits, value, pair, v_raw
            return logits, value, pair

        h_all_live = torch.cat([h_own_live, h_foe], dim=1)  # [B, 12, D]
        aux_out = {}
        for name, head in self.aux.items():
            if name in ("hp", "faint", "alive_end", "hp_end"):
                aux_out[name] = head(h_all_live).squeeze(-1)  # [B, 12]
            elif name in ("foe_item", "foe_ability", "foe_moves"):
                aux_out[name] = head(h_foe)  # [B, 6, VOCAB]
            else:
                aux_out[name] = head(h_pool)
        if return_latents:
            if return_v_logits:
                return logits, value, pair, aux_out, v_raw, h_foe, h_pool
            return logits, value, pair, aux_out, h_foe, h_pool
        if return_v_logits:
            return logits, value, pair, aux_out, v_raw
        return logits, value, pair, aux_out


@contextmanager
def frozen_inference_tables(model: nn.Module | None, *, amp: bool = False):
    """Cache weight-only `MoveEncoder` and `movepool` species bag tables for a frozen inference
    phase (`collect()`, `play_match()`, etc.). Always clears the cache on exit and is ignored
    automatically whenever gradients are enabled."""
    if not isinstance(model, LoopedEntityTransformer):
        yield
        return
    dev = next(model.parameters()).device
    use_amp = bool(amp and dev.type == "cuda" and torch.cuda.is_bf16_supported())
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        tables = model.compute_static_tables()
    prev = model._cached_tables
    model._cached_tables = tables
    try:
        yield
    finally:
        model._cached_tables = prev
