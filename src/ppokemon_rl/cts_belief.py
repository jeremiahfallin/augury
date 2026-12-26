"""Ataraxos-style autoregressive joint Closed Team Sheet (CTS) belief Transformer (`ppk-belief`).

Unlike the factorized marginal CTS auxiliary heads in `LoopedEntityTransformer` (which predict
`item`, `ability`, and `moves` independently per foe), `CTSBeliefTransformer` is a dedicated
Encoder-Decoder Transformer that models the **joint distribution** over all 6 opposing Pokémon
sets conditioned on the 29-token CTS-masked public observation:

    P(team_foe | pub_obs) = prod_{j=0..5} [
        P(item_j | pub, <j)
        * P(ability_j | pub, <j, item_j)
        * prod_{r=0..3} P(move_{j,r} | pub, <j, item_j, ability_j, move_{j,<r})
    ]

Key Ataraxos (Nature 2026) design principles applied to Pokémon VGC CTS:
1. **Autoregressive cross-entity & intra-set coupling:** naturally captures VGC Item Clause across
   all 6 foes, 1-Mega-per-team, Assault Vest / Choice Band / Choice Specs <-> 4-attack movesets,
   Flame/Toxic Orb <-> Guts / Toxic Boost / Poison Heal, and team archetype synergy.
2. **Exact public-reveal conditioning:** every publicly revealed item, ability, and move is clamped
   into the causal prefix both during teacher forcing and during sampling, so unrevealed slots
   condition directly on observed reveals while 100% of training gradient focuses on hidden slots.
3. **Heavy regularization for OOD generalization:** attention/residual/FFN dropout (default `0.20`)
   plus optional random reveal dropout during training prevents overfitting to self-play pools and
   improves robustness against unseen human / Reg M-D sets.
4. **Hard-constrained batched world sampling:** encodes the 29-token public state once, then runs
   36 batched causal decoder steps for `W` worlds simultaneously on GPU with exact Pokédex legality,
   Item Clause, 1-Mega-per-team, non-banner ability deduction, and 4-distinct-move masking.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import ppk_py
import torch
from torch import nn
from torch.nn import functional as F

from .agent import load_agent
from .arena import Arena, PolicyPlayer
from .cts import (
    SWITCH_IN_BANNER_ABILITIES,
    SingleEnvCTSTracker,
    VecCTSTracker,
    _FALLBACK_COMPETITIVE_ITEMS,
    _norm,
    cts_dex_maps,
)
from .engine import active_dex_vocab, engine_commit, infer_checkpoint_vocab, random_seed
from .features import OBS_LEN, TEAM_SIZE, symlog
from .structured import (
    FIELD_DIM,
    HISTORY_LEN,
    MON_FEATS,
    MON_KNOWN_COL,
    MON_ROWS,
    SPECIES_FEAT_DIM,
    StructuredBuffers,
    StructuredObs,
    dex_tables_arrays,
)
from .teams import build_species_overrides_list, build_team_pool
from .transformer import COND_VOCAB, EVENT_KINDS, MoveEncoder, RMSNorm, SwiGLU

SLOTS_PER_MON = 6  # 0=item, 1=ability, 2..5=move0..move3
DECODER_LEN = TEAM_SIZE * SLOTS_PER_MON  # 36 autoregressive tokens


@dataclass
class BeliefConfig:
    d_model: int = 256
    n_heads: int = 8
    emb_dim: int = 16
    enc_layers: int = 4
    dec_layers: int = 3
    ffn_mult: float = 2.667
    dropout: float = 0.20


class _EncoderBlock(nn.Module):
    """Pre-RMSNorm + QK-Norm Multi-Head Self-Attention + SwiGLU FFN with dropout."""

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.drop_p = float(dropout)

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(self.drop_p)

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_dim)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, t, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        attn_drop = self.drop_p if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=valid_mask[:, None, None, :],
            dropout_p=attn_drop,
            scale=self.scale,
        )
        out = out.transpose(1, 2).reshape(b, t, d)
        x = x + self.resid_drop(self.out_proj(out))
        x = x + self.resid_drop(self.ffn(self.norm2(x)))
        return x


@dataclass
class DecoderKVCache:
    """Pre-allocated incremental KV-cache for autoregressive `CTSBeliefTransformer` decoding."""

    self_k: list[torch.Tensor]      # per layer: [B, n_heads, max_len, head_dim]
    self_v: list[torch.Tensor]      # per layer: [B, n_heads, max_len, head_dim]
    cross_k: list[torch.Tensor]     # per layer: [B, n_heads, S, head_dim]
    cross_v: list[torch.Tensor]     # per layer: [B, n_heads, S, head_dim]
    enc_valid_mask: torch.Tensor    # [B, 1, 1, S] bool
    base_dec_in: torch.Tensor       # [B, max_len, D] precomputed foe + slot + pos embeddings
    mv_table: torch.Tensor          # [MOVE_VOCAB, 48]
    max_len: int


class _DecoderBlock(nn.Module):
    """Pre-RMSNorm + QK-Norm Causal Self-Attention + Cross-Attention + SwiGLU FFN with dropout."""

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.drop_p = float(dropout)

        # Causal self-attention
        self.norm1 = RMSNorm(d_model)
        self.self_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.self_q_norm = RMSNorm(self.head_dim)
        self.self_k_norm = RMSNorm(self.head_dim)
        self.self_out = nn.Linear(d_model, d_model, bias=False)

        # Cross-attention to encoder tokens
        self.norm2 = RMSNorm(d_model)
        self.cross_q = nn.Linear(d_model, d_model, bias=False)
        self.cross_kv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.cross_q_norm = RMSNorm(self.head_dim)
        self.cross_k_norm = RMSNorm(self.head_dim)
        self.cross_out = nn.Linear(d_model, d_model, bias=False)

        # FFN
        self.norm3 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_dim)
        self.resid_drop = nn.Dropout(self.drop_p)

    def forward(
        self,
        x: torch.Tensor,
        enc_mem: torch.Tensor,
        enc_valid: torch.Tensor,
        causal_mask: torch.Tensor,
    ) -> torch.Tensor:
        b, t, d = x.shape
        s = enc_mem.shape[1]
        attn_drop = self.drop_p if self.training else 0.0

        # 1. Causal self-attention over 0..t-1
        h = self.norm1(x)
        qkv = self.self_qkv(h).reshape(b, t, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.self_q_norm(q).transpose(1, 2)
        k = self.self_k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=causal_mask[:t, :t],
            dropout_p=attn_drop,
            scale=self.scale,
        )
        x = x + self.resid_drop(self.self_out(out.transpose(1, 2).reshape(b, t, d)))

        # 2. Cross-attention to the 29 public encoder tokens
        h2 = self.norm2(x)
        cq = self.cross_q_norm(self.cross_q(h2).reshape(b, t, self.n_heads, self.head_dim)).transpose(1, 2)
        ckv = self.cross_kv(enc_mem).reshape(b, s, 2, self.n_heads, self.head_dim)
        ck, cv = ckv.unbind(dim=2)
        ck = self.cross_k_norm(ck).transpose(1, 2)
        cv = cv.transpose(1, 2)
        cout = F.scaled_dot_product_attention(
            cq, ck, cv,
            attn_mask=enc_valid[:, None, None, :],
            dropout_p=attn_drop,
            scale=self.scale,
        )
        x = x + self.resid_drop(self.cross_out(cout.transpose(1, 2).reshape(b, t, d)))

        # 3. SwiGLU FFN
        x = x + self.resid_drop(self.ffn(self.norm3(x)))
        return x

    def project_cross_kv(self, enc_mem: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Precompute cross-attention `(ck, cv)` of shape `[B, n_heads, S, head_dim]` once."""
        b, s, _ = enc_mem.shape
        ckv = self.cross_kv(enc_mem).reshape(b, s, 2, self.n_heads, self.head_dim)
        ck, cv = ckv.unbind(dim=2)
        ck = self.cross_k_norm(ck).transpose(1, 2)
        cv = cv.transpose(1, 2)
        return ck, cv

    def forward_step(
        self,
        x: torch.Tensor,
        step_idx: int,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cross_k: torch.Tensor,
        cross_v: torch.Tensor,
        enc_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Single-token incremental decode step (`x`: `[B, 1, D]`) updating `k_cache`/`v_cache`."""
        b, _, d = x.shape
        attn_drop = self.drop_p if self.training else 0.0

        # 1. Incremental self-attention: write step_idx, attend over 0..step_idx (no causal mask needed)
        h = self.norm1(x)
        qkv = self.self_qkv(h).reshape(b, 1, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.self_q_norm(q).transpose(1, 2)
        k = self.self_k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        k_cache[:, :, step_idx : step_idx + 1, :] = k if k.dtype == k_cache.dtype else k.to(k_cache.dtype)
        v_cache[:, :, step_idx : step_idx + 1, :] = v if v.dtype == v_cache.dtype else v.to(v_cache.dtype)
        k_all = k_cache[:, :, : step_idx + 1, :]
        v_all = v_cache[:, :, : step_idx + 1, :]
        if k_all.dtype != q.dtype:
            k_all = k_all.to(q.dtype)
            v_all = v_all.to(q.dtype)
        out = F.scaled_dot_product_attention(
            q, k_all, v_all,
            attn_mask=None,
            dropout_p=attn_drop,
            scale=self.scale,
        )
        x = x + self.resid_drop(self.self_out(out.transpose(1, 2).reshape(b, 1, d)))

        # 2. Cross-attention using precomputed encoder K/V
        h2 = self.norm2(x)
        cq = self.cross_q_norm(self.cross_q(h2).reshape(b, 1, self.n_heads, self.head_dim)).transpose(1, 2)
        ck_use = cross_k if cross_k.dtype == cq.dtype else cross_k.to(cq.dtype)
        cv_use = cross_v if cross_v.dtype == cq.dtype else cross_v.to(cq.dtype)
        cout = F.scaled_dot_product_attention(
            cq, ck_use, cv_use,
            attn_mask=enc_valid_mask,
            dropout_p=attn_drop,
            scale=self.scale,
        )
        x = x + self.resid_drop(self.cross_out(cout.transpose(1, 2).reshape(b, 1, d)))

        # 3. SwiGLU FFN
        x = x + self.resid_drop(self.ffn(self.norm3(x)))
        return x


class CTSBeliefTransformer(nn.Module):
    """Autoregressive Encoder-Decoder Transformer for joint CTS opponent set inference."""

    def __init__(self, config: BeliefConfig | None = None):
        super().__init__()
        self.config = config or BeliefConfig()
        c = self.config
        d = c.d_model
        ffn_dim = max(64, int(round(d * c.ffn_mult / 64.0)) * 64)
        e_dim = c.emb_dim
        mv_dim = 48

        _, _, _, species_feat = dex_tables_arrays()
        self.register_buffer("species_feat", torch.from_numpy(species_feat), persistent=False)
        field_num_cols = [i for i in range(FIELD_DIM) if i not in (1, 3)]
        self.register_buffer("field_num_cols", torch.tensor(field_num_cols, dtype=torch.long), persistent=False)

        # Shared dex embeddings (vocab-aligned with Rust ppk_py)
        self.species_emb = nn.Embedding(ppk_py.SPECIES_VOCAB, 32, padding_idx=0)
        self.item_emb = nn.Embedding(ppk_py.ITEM_VOCAB, e_dim, padding_idx=0)
        self.ability_emb = nn.Embedding(ppk_py.ABILITY_VOCAB, e_dim, padding_idx=0)
        self.type_emb = nn.Embedding(ppk_py.TYPE_VOCAB, e_dim, padding_idx=0)
        self.target_emb = nn.Embedding(17, e_dim, padding_idx=0)
        self.cond_emb = nn.Embedding(COND_VOCAB, e_dim, padding_idx=0)
        self.move_enc = MoveEncoder(mv_dim, self.target_emb, self.cond_emb)

        # Encoder tokenizers (identical 29-token layout to LoopedEntityTransformer)
        field_in = len(field_num_cols) + 2 * e_dim + 16
        self.field_proj = nn.Sequential(nn.Linear(field_in, d), RMSNorm(d), nn.SiLU(), nn.Linear(d, d))
        mon_in = 32 + 3 * e_dim + 4 * mv_dim + SPECIES_FEAT_DIM + 6 + MON_FEATS
        self.mon_proj = nn.Sequential(nn.Linear(mon_in, d), RMSNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.event_kind_emb = nn.Embedding(EVENT_KINDS, e_dim, padding_idx=0)
        self.event_side_emb = nn.Embedding(3, 8)
        self.event_recency_emb = nn.Embedding(HISTORY_LEN, e_dim)
        self.event_mon_proj = nn.Linear(d, 32, bias=False)
        self.event_tgt_proj = nn.Linear(d, 32, bias=False)
        hist_in = e_dim + 8 + e_dim + 32 + 32 + mv_dim + 32 + e_dim
        self.hist_proj = nn.Sequential(nn.Linear(hist_in, d), RMSNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.token_type_emb = nn.Embedding(3, d)
        self.register_buffer("recency_idx", torch.arange(HISTORY_LEN, dtype=torch.long), persistent=False)

        # Encoder stack
        self.enc_layers = nn.ModuleList(
            [_EncoderBlock(d, c.n_heads, ffn_dim, c.dropout) for _ in range(c.enc_layers)]
        )
        self.enc_norm = RMSNorm(d)

        # Autoregressive decoder input projections (36 tokens: 6 foes x [item, ab, m0, m1, m2, m3])
        self.slot_emb = nn.Embedding(SLOTS_PER_MON, d)
        self.foe_pos_emb = nn.Embedding(TEAM_SIZE, d)
        self.bos_emb = nn.Parameter(torch.zeros(d))
        self.prev_item_proj = nn.Linear(e_dim, d, bias=False)
        self.prev_ab_proj = nn.Linear(e_dim, d, bias=False)
        self.prev_mv_proj = nn.Linear(mv_dim, d, bias=False)
        self.dec_in_drop = nn.Dropout(c.dropout)

        causal = torch.tril(torch.ones((DECODER_LEN, DECODER_LEN), dtype=torch.bool))
        self.register_buffer("causal_mask", causal, persistent=False)
        self.register_buffer("slot_idx_36", torch.arange(DECODER_LEN, dtype=torch.long) % SLOTS_PER_MON, persistent=False)
        self.register_buffer("foe_idx_36", torch.arange(DECODER_LEN, dtype=torch.long) // SLOTS_PER_MON, persistent=False)

        self.dec_layers = nn.ModuleList(
            [_DecoderBlock(d, c.n_heads, ffn_dim, c.dropout) for _ in range(c.dec_layers)]
        )
        self.dec_norm = RMSNorm(d)

        # Output prediction heads
        self.item_head = nn.Linear(d, ppk_py.ITEM_VOCAB)
        self.ability_head = nn.Linear(d, ppk_py.ABILITY_VOCAB)
        self.move_head = nn.Linear(d, ppk_py.MOVE_VOCAB)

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
        nn.init.normal_(self.bos_emb, std=0.02)

    def encode(
        self, obs: StructuredObs | tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode the 29-token CTS-masked public observation.

        Returns:
            enc_mem: `[B, 29, D]` contextualized encoder tokens
            enc_valid: `[B, 29]` bool validity mask
            mv_table: `[MOVE_VOCAB, 48]` cached physics-grounded move embedding table
        """
        if isinstance(obs, tuple):
            field, mon_ids, mon_feats, history, extra = obs
        else:
            field, mon_ids, mon_feats, history, extra = obs.field, obs.mon_ids, obs.mon_feats, obs.history, obs.extra
        b = field.shape[0]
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

        mv_table = self.move_enc.table()

        # 2. 12 Pokémon tokens [B, 12, D]
        sp_id = mon_ids[..., 0].long().clamp(0, self.species_feat.shape[0] - 1)
        it_id = mon_ids[..., 1].long().clamp(0, self.item_emb.num_embeddings - 1)
        ab_id = mon_ids[..., 2].long().clamp(0, self.ability_emb.num_embeddings - 1)
        mv_ids = mon_ids[..., 3:7].long()
        ty_ids = mon_ids[..., 7:10].long().clamp(0, self.type_emb.num_embeddings - 1)

        mv_vecs = self.move_enc(mv_ids, mv_table).flatten(-2)
        ty_vec = self.type_emb(ty_ids).sum(dim=-2)
        r05_bs = extra[:, 30:102].reshape(b, MON_ROWS, 6)
        mf_scaled = symlog(mon_feats)

        mon_raw = torch.cat([
            self.species_emb(sp_id),
            self.item_emb(it_id),
            self.ability_emb(ab_id),
            ty_vec,
            mv_vecs,
            self.species_feat[sp_id],
            r05_bs,
            mf_scaled,
        ], dim=-1)
        m_tok = self.mon_proj(mon_raw)
        mon_valid = mon_feats[..., MON_KNOWN_COL] > 0.5
        m_tok = (m_tok + self.token_type_emb.weight[1]) * mon_valid.unsqueeze(-1).to(m_tok.dtype)

        # 3. 16 public history tokens [B, 16, D]
        h_kind = history[..., 0].long().clamp(0, EVENT_KINDS - 1)
        h_valid = h_kind > 0
        h_side = history[..., 1].long().clamp(0, 2)
        h_actor = history[..., 2].long()
        h_target = history[..., 3].long()
        h_arg = history[..., 4].long()

        actor_ok = (h_actor >= 0) & (h_actor < MON_ROWS)
        target_ok = (h_target >= 0) & (h_target < MON_ROWS)
        actor_idx = h_actor.clamp(0, MON_ROWS - 1).unsqueeze(-1).expand(-1, -1, d)
        target_idx = h_target.clamp(0, MON_ROWS - 1).unsqueeze(-1).expand(-1, -1, d)
        actor_emb = self.event_mon_proj(torch.gather(m_tok, 1, actor_idx)) * actor_ok.unsqueeze(-1).to(m_tok.dtype)
        target_emb = self.event_tgt_proj(torch.gather(m_tok, 1, target_idx)) * target_ok.unsqueeze(-1).to(m_tok.dtype)

        arg_mv = self.move_enc(torch.where(h_kind == 1, h_arg.clamp(0, mv_table.shape[0] - 1), 0), mv_table)
        arg_sp = self.species_emb(torch.where(h_kind == 4, h_arg.clamp(0, self.species_emb.num_embeddings - 1), 0))
        arg_it = self.item_emb(torch.where(h_kind == 10, h_arg.clamp(0, self.item_emb.num_embeddings - 1), 0))
        arg_ab = self.ability_emb(torch.where(h_kind == 11, h_arg.clamp(0, self.ability_emb.num_embeddings - 1), 0))
        is_cond = (h_kind >= 5) & (h_kind <= 9)
        arg_cd = self.cond_emb(torch.where(is_cond, h_arg.clamp(0, COND_VOCAB - 1), 0))
        arg_other = arg_it + arg_ab + arg_cd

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

        x = torch.cat([f_tok, m_tok, h_tok], dim=1)  # [B, 29, D]
        valid = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=x.device), mon_valid, h_valid], dim=1)
        for blk in self.enc_layers:
            x = blk(x, valid)
        return self.enc_norm(x), valid, mv_table

    def _embed_token(self, tok_id: torch.Tensor, slot: int, mv_table: torch.Tensor) -> torch.Tensor:
        """Embed a previously chosen token ID (`[B]`) according to its slot type (`0..5`)."""
        if slot == 0:
            return self.prev_item_proj(self.item_emb(tok_id.clamp(0, self.item_emb.num_embeddings - 1)))
        if slot == 1:
            return self.prev_ab_proj(self.ability_emb(tok_id.clamp(0, self.ability_emb.num_embeddings - 1)))
        return self.prev_mv_proj(self.move_enc(tok_id.clamp(0, mv_table.shape[0] - 1), mv_table))

    def _build_decoder_inputs(
        self,
        enc_mem: torch.Tensor,
        prev_tokens: torch.Tensor,
        mv_table: torch.Tensor,
        length: int,
    ) -> torch.Tensor:
        """Build `[B, length, D]` decoder inputs combining foe encoder token, slot/pos emb, and prev token."""
        b = enc_mem.shape[0]
        d = self.config.d_model
        foe_mem = enc_mem[:, 7:13, :]  # [B, 6, D] — rows 6..11 in mon_ids are at indices 7..12 of [field, 12 mons, 16 hist]
        foe_idx = self.foe_idx_36[:length]
        slot_idx = self.slot_idx_36[:length]

        # Base query = contextualized foe token + slot type emb + foe position emb
        dec_in = (
            foe_mem[:, foe_idx, :]
            + self.slot_emb(slot_idx).unsqueeze(0)
            + self.foe_pos_emb(foe_idx).unsqueeze(0)
        )

        # Previous-token causal embedding (shifted right by 1; pos 0 gets BOS)
        prev_emb = torch.empty((b, length, d), device=enc_mem.device, dtype=dec_in.dtype)
        prev_emb[:, 0, :] = self.bos_emb.to(dec_in.dtype)
        if length > 1:
            # Position `t` consumes token generated at `t - 1` (whose slot is `(t - 1) % 6`).
            # Vectorize across the 3 token types (item: prev_slot==0, ab: prev_slot==1, move: prev_slot>=2).
            t_pos = torch.arange(1, length, device=enc_mem.device)
            p_slot = (t_pos - 1) % SLOTS_PER_MON
            it_pos = t_pos[p_slot == 0]
            ab_pos = t_pos[p_slot == 1]
            mv_pos = t_pos[p_slot >= 2]
            if it_pos.numel() > 0:
                it_ids = prev_tokens[:, it_pos - 1].clamp(0, self.item_emb.num_embeddings - 1)
                prev_emb[:, it_pos, :] = self.prev_item_proj(self.item_emb(it_ids)).to(dec_in.dtype)
            if ab_pos.numel() > 0:
                ab_ids = prev_tokens[:, ab_pos - 1].clamp(0, self.ability_emb.num_embeddings - 1)
                prev_emb[:, ab_pos, :] = self.prev_ab_proj(self.ability_emb(ab_ids)).to(dec_in.dtype)
            if mv_pos.numel() > 0:
                mv_ids = prev_tokens[:, mv_pos - 1].clamp(0, mv_table.shape[0] - 1)
                prev_emb[:, mv_pos, :] = self.prev_mv_proj(self.move_enc(mv_ids, mv_table)).to(dec_in.dtype)

        return self.dec_in_drop(dec_in + prev_emb)

    def decode_prefix(
        self,
        enc_mem: torch.Tensor,
        enc_valid: torch.Tensor,
        prev_tokens: torch.Tensor,
        mv_table: torch.Tensor,
        length: int,
    ) -> torch.Tensor:
        """Run the causal decoder stack on prefix `0..length-1` -> `[B, length, D]`."""
        x = self._build_decoder_inputs(enc_mem, prev_tokens, mv_table, length)
        for blk in self.dec_layers:
            x = blk(x, enc_mem, enc_valid, self.causal_mask)
        return self.dec_norm(x)

    def init_decode_cache(
        self,
        enc_mem: torch.Tensor,
        enc_valid: torch.Tensor,
        mv_table: torch.Tensor,
        *,
        max_len: int = DECODER_LEN,
        batch_size: int | None = None,
    ) -> DecoderKVCache:
        """Precompute cross-attention K/V, base decoder queries, and pre-allocate self-attention KV caches.

        When `enc_mem` has batch size 1 and `batch_size > 1` (e.g. `W` worlds sharing one public obs),
        cross-attention K/V and base queries are projected once on `B=1` and expanded to `batch_size`.
        """
        enc_b = int(enc_mem.shape[0])
        b = enc_b if batch_size is None else int(batch_size)
        if b != enc_b and enc_b != 1:
            raise ValueError(f"batch_size ({b}) must match enc_mem batch ({enc_b}) unless enc_mem batch is 1")
        if not (1 <= max_len <= DECODER_LEN):
            raise ValueError(f"max_len must be in 1..{DECODER_LEN}, got {max_len}")

        foe_mem = enc_mem[:, 7:13, :]
        foe_idx = self.foe_idx_36[:max_len]
        slot_idx = self.slot_idx_36[:max_len]
        base_dec_in = (
            foe_mem[:, foe_idx, :]
            + self.slot_emb(slot_idx).unsqueeze(0)
            + self.foe_pos_emb(foe_idx).unsqueeze(0)
        )
        if b != enc_b:
            base_dec_in = base_dec_in.expand(b, -1, -1).contiguous()

        cross_k: list[torch.Tensor] = []
        cross_v: list[torch.Tensor] = []
        self_k: list[torch.Tensor] = []
        self_v: list[torch.Tensor] = []
        for blk in self.dec_layers:
            ck, cv = blk.project_cross_kv(enc_mem)
            if b != enc_b:
                ck = ck.expand(b, -1, -1, -1).contiguous()
                cv = cv.expand(b, -1, -1, -1).contiguous()
            cross_k.append(ck)
            cross_v.append(cv)
            self_k.append(torch.empty((b, blk.n_heads, max_len, blk.head_dim), device=enc_mem.device, dtype=ck.dtype))
            self_v.append(torch.empty((b, blk.n_heads, max_len, blk.head_dim), device=enc_mem.device, dtype=cv.dtype))

        enc_valid_mask = enc_valid[:, None, None, :]
        if b != enc_b:
            enc_valid_mask = enc_valid_mask.expand(b, 1, 1, -1)

        return DecoderKVCache(
            self_k=self_k,
            self_v=self_v,
            cross_k=cross_k,
            cross_v=cross_v,
            enc_valid_mask=enc_valid_mask,
            base_dec_in=base_dec_in,
            mv_table=mv_table,
            max_len=max_len,
        )

    def decode_step(
        self,
        step_idx: int,
        prev_tok: torch.Tensor | None,
        cache: DecoderKVCache,
    ) -> torch.Tensor:
        """Decode a single autoregressive step `step_idx` (`0..max_len-1`) using `cache` -> `[B, D]`."""
        b = cache.base_dec_in.shape[0]
        base = cache.base_dec_in[:, step_idx : step_idx + 1, :]
        if step_idx == 0:
            prev_emb = self.bos_emb.to(base.dtype).view(1, 1, -1).expand(b, 1, -1)
        else:
            assert prev_tok is not None, "prev_tok is required for step_idx > 0"
            prev_slot = (step_idx - 1) % SLOTS_PER_MON
            prev_emb = self._embed_token(prev_tok, prev_slot, cache.mv_table).to(base.dtype).unsqueeze(1)
        x = self.dec_in_drop(base + prev_emb)
        for layer_idx, blk in enumerate(self.dec_layers):
            x = blk.forward_step(
                x,
                step_idx,
                cache.self_k[layer_idx],
                cache.self_v[layer_idx],
                cache.cross_k[layer_idx],
                cache.cross_v[layer_idx],
                cache.enc_valid_mask,
            )
        return self.dec_norm(x).squeeze(1)

    def forward_teacher(
        self,
        obs: StructuredObs | tuple[torch.Tensor, ...],
        gt_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Teacher-forced parallel forward pass over all 36 decoder tokens.

        Args:
            obs: CTS-masked public observation (`[B, ...]`)
            gt_tokens: `[B, 36]` int64 ground-truth sequence `[item_0, ab_0, m0_0..m3_0, ..., m3_5]`

        Returns:
            item_logits: `[B, 6, ITEM_VOCAB]`
            ab_logits: `[B, 6, ABILITY_VOCAB]`
            move_logits: `[B, 6, 4, MOVE_VOCAB]`
        """
        enc_mem, enc_valid, mv_table = self.encode(obs)
        h = self.decode_prefix(enc_mem, enc_valid, gt_tokens, mv_table, DECODER_LEN)  # [B, 36, D]
        h6 = h.view(h.shape[0], TEAM_SIZE, SLOTS_PER_MON, -1)
        item_logits = self.item_head(h6[:, :, 0, :])
        ab_logits = self.ability_head(h6[:, :, 1, :])
        move_logits = self.move_head(h6[:, :, 2:6, :])
        return item_logits, ab_logits, move_logits

    @torch.inference_mode()
    def sample_worlds(
        self,
        obs: StructuredObs,
        public_mons: list[dict[str, Any]],
        tracker: SingleEnvCTSTracker,
        row_by_ti: dict[int, int] | None,
        *,
        n_worlds: int = 4,
        temp: float = 1.0,
        cts_prior: str | Path | None = "meta",
        rng: random.Random | None = None,
        amp: bool = True,
        map_world0: bool = True,
        use_kv_cache: bool = True,
    ) -> list[list[dict[str, Any]]]:
        """Sample `n_worlds` coherent, 100%-legal CTS opponent teams in ONE batched GPU rollout.

        When `map_world0=True`, World 0 uses deterministic greedy MAP autoregressive decoding
        (matching `SpreadBeliefTracker.sample_spreads_for_worlds` and Stage-1 Double-Oracle
        opponent screening), while Worlds `1..n_worlds-1` draw stochastically from the posterior.

        Conditions exactly on all publicly revealed items/abilities/moves while enforcing:
        - Pokédex-legal abilities (plus non-banner deduction when `seenOnField`)
        - Pokédex-legal movepools & 4 distinct moves per Pokémon
        - VGC Item Clause across all 6 foes
        - Exact species Mega Stone ownership & at most 1 Mega Stone per team
        """
        dev = next(self.parameters()).device
        use_amp = bool(amp and dev.type == "cuda" and torch.cuda.is_bf16_supported())
        dex = cts_dex_maps(cts_prior)
        py_rng = rng or random.Random()
        temp_f = max(float(temp), 1e-4)

        # Convert single-state numpy StructuredObs -> [1, ...] tensors on `dev`
        obs_t = StructuredObs(
            field=torch.as_tensor(obs.field, dtype=torch.float32, device=dev).unsqueeze(0)
            if obs.field.ndim == 1 else torch.as_tensor(obs.field, dtype=torch.float32, device=dev),
            mon_ids=torch.as_tensor(obs.mon_ids, dtype=torch.long, device=dev).unsqueeze(0)
            if obs.mon_ids.ndim == 2 else torch.as_tensor(obs.mon_ids, dtype=torch.long, device=dev),
            mon_feats=torch.as_tensor(obs.mon_feats, dtype=torch.float32, device=dev).unsqueeze(0)
            if obs.mon_feats.ndim == 2 else torch.as_tensor(obs.mon_feats, dtype=torch.float32, device=dev),
            history=torch.as_tensor(obs.history, dtype=torch.long, device=dev).unsqueeze(0)
            if obs.history.ndim == 2 else torch.as_tensor(obs.history, dtype=torch.long, device=dev),
            extra=torch.as_tensor(obs.extra, dtype=torch.float32, device=dev).unsqueeze(0)
            if obs.extra.ndim == 1 else torch.as_tensor(obs.extra, dtype=torch.float32, device=dev),
        )

        # Map observation foe row 0..5 -> public_mon entry
        pm_by_row: list[dict[str, Any] | None] = [None] * TEAM_SIZE
        if row_by_ti:
            ti_to_pm = {int(pm.get("teamIndex", i)): pm for i, pm in enumerate(public_mons)}
            for ti, row in row_by_ti.items():
                if 0 <= row < TEAM_SIZE and ti in ti_to_pm:
                    pm_by_row[row] = ti_to_pm[ti]
        # Fill any unmapped rows deterministically so every public_mon is covered
        mapped_tis = {int(pm.get("teamIndex", -1)) for pm in pm_by_row if pm is not None}
        free_rows = [r for r in range(TEAM_SIZE) if pm_by_row[r] is None]
        for pm in public_mons:
            ti = int(pm.get("teamIndex", -1))
            if ti not in mapped_tis and free_rows:
                pm_by_row[free_rows.pop(0)] = pm
                mapped_tis.add(ti)

        # Precompute fixed reveals and static legal masks per foe row 0..5
        item_v = self.item_head.out_features
        ab_v = self.ability_head.out_features
        mv_v = self.move_head.out_features

        fixed_tok = np.full((TEAM_SIZE, SLOTS_PER_MON), -1, dtype=np.int64)
        base_item_mask = np.zeros((TEAM_SIZE, item_v), dtype=bool)
        base_ab_mask = np.zeros((TEAM_SIZE, ab_v), dtype=bool)
        base_mv_mask = np.zeros((TEAM_SIZE, mv_v), dtype=bool)
        mega_item_mask = np.zeros(item_v, dtype=bool)
        for mid_i in dex.mega_stone_ids:
            if 0 < mid_i < item_v:
                mega_item_mask[mid_i] = True

        # Track globally revealed items and already-revealed Mega Stones across all foes
        pre_used_items: set[int] = set()
        pre_has_mega = False
        for row in range(TEAM_SIZE):
            pm = pm_by_row[row]
            if pm is None:
                fixed_tok[row, :] = 0
                continue
            ti = int(pm.get("teamIndex", 0))
            ri, ra, rm_ids = tracker.revealed_for_team_index(ti)
            if 0 < ri < item_v:
                pre_used_items.add(ri)
                if ri in dex.mega_stone_ids:
                    pre_has_mega = True
            if pm.get("itemGone"):
                fixed_tok[row, 0] = 0
            elif 0 < ri < item_v:
                fixed_tok[row, 0] = ri
            if 0 < ra < ab_v:
                fixed_tok[row, 1] = ra
            for r_idx, mid_i in enumerate(rm_ids[:4]):
                if 0 < mid_i < mv_v:
                    fixed_tok[row, 2 + r_idx] = mid_i

        # Build static legal masks for unrevealed slots
        for row in range(TEAM_SIZE):
            pm = pm_by_row[row]
            if pm is None:
                continue
            sp_norm = _norm(pm["species"])
            sp_megas = set(dex.mega_stones_by_species.get(sp_norm, ()))
            sp_legal_abs = set(dex.legal_abilities_by_species.get(sp_norm, ()))
            sp_legal_mvs = dex.legal_moves_by_species.get(sp_norm, frozenset())
            seen_on_field = bool(pm.get("seenOnField", False))

            # Legal items: all supported items minus other species' Mega Stones & pre-used items
            for iname, iid in dex.item_to_id.items():
                if not (0 < iid < item_v):
                    continue
                if iid in pre_used_items:
                    continue
                if iid in dex.mega_stone_ids:
                    if pre_has_mega or (dex.mega_stones_by_species and iname not in sp_megas):
                        continue
                base_item_mask[row, iid] = True
            if not base_item_mask[row].any():
                base_item_mask[row, 0] = True

            # Legal abilities: Pokédex-legal abilities (excluding unannounced switch-in banners if seen)
            ab_cands = sp_legal_abs or set(dex.species_abilities.get(sp_norm, ())) or set(dex.all_supported_abilities)
            for aname in ab_cands:
                aid = dex.ability_to_id.get(aname)
                if aid and 0 < aid < ab_v:
                    if seen_on_field and aid in dex.banner_ability_ids:
                        continue
                    base_ab_mask[row, aid] = True
            if not base_ab_mask[row].any():
                for aname in ab_cands:
                    aid = dex.ability_to_id.get(aname)
                    if aid and 0 < aid < ab_v:
                        base_ab_mask[row, aid] = True
            if not base_ab_mask[row].any():
                base_ab_mask[row, 0] = True

            # Legal moves: Pokédex-legal movepool
            mv_cands = sp_legal_mvs or set(dex.species_moves.get(sp_norm, ())) or set(dex.all_supported_moves)
            for mname in mv_cands:
                mid = dex.move_to_id.get(mname)
                if mid and 0 < mid < mv_v:
                    base_mv_mask[row, mid] = True
            if not base_mv_mask[row].any():
                base_mv_mask[row, 0] = True

        # 1. Encode once, expand to W worlds (or initialize incremental KV-cache directly from B=1)
        w = max(1, int(n_worlds))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            enc_mem_1, enc_valid_1, mv_table = self.encode(obs_t)
            kv_cache = (
                self.init_decode_cache(enc_mem_1, enc_valid_1, mv_table, max_len=DECODER_LEN, batch_size=w)
                if use_kv_cache
                else None
            )
        if kv_cache is None:
            enc_mem = enc_mem_1.expand(w, -1, -1).contiguous()
            enc_valid = enc_valid_1.expand(w, -1).contiguous()
        else:
            enc_mem = enc_mem_1
            enc_valid = enc_valid_1

        # 2. Autoregressive batched decoding over all 36 steps (zero GPU-CPU syncs inside loop)
        seq = torch.zeros((w, DECODER_LEN), dtype=torch.long, device=dev)
        base_item_mask_t = torch.from_numpy(base_item_mask).to(dev)
        base_ab_mask_t = torch.from_numpy(base_ab_mask).to(dev)
        base_mv_mask_t = torch.from_numpy(base_mv_mask).to(dev)
        mega_item_mask_t = torch.from_numpy(mega_item_mask).to(dev)

        used_items_t = torch.zeros((w, item_v), dtype=torch.bool, device=dev)
        has_mega_t = torch.full((w,), pre_has_mega, dtype=torch.bool, device=dev)
        used_moves_t = torch.zeros((w, TEAM_SIZE, mv_v), dtype=torch.bool, device=dev)
        row_ar = torch.arange(w, device=dev)

        # Pre-seed revealed moves into `used_moves_t` so hidden slots never duplicate revealed moves
        for row in range(TEAM_SIZE):
            for s in range(2, SLOTS_PER_MON):
                ft = int(fixed_tok[row, s])
                if 0 < ft < mv_v:
                    used_moves_t[:, row, ft] = True

        # Deterministic torch generator seeded from py_rng for reproducible world sampling
        gen = torch.Generator(device=dev)
        gen.manual_seed(py_rng.randrange(1 << 62))

        last_unrev = max(
            (s for s in range(DECODER_LEN) if int(fixed_tok[s // SLOTS_PER_MON, s % SLOTS_PER_MON]) < 0),
            default=-1,
        )

        for step in range(DECODER_LEN):
            row = step // SLOTS_PER_MON
            slot = step % SLOTS_PER_MON
            ft = int(fixed_tok[row, slot])
            if kv_cache is not None:
                if step > last_unrev:
                    seq[:, step] = ft
                    continue
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    prev_tok = None if step == 0 else seq[:, step - 1]
                    h_last = self.decode_step(step, prev_tok, kv_cache)
                    if ft >= 0:
                        seq[:, step] = ft
                        continue
                    if slot == 0:
                        logits = self.item_head(h_last).float()
                    elif slot == 1:
                        logits = self.ability_head(h_last).float()
                    else:
                        logits = self.move_head(h_last).float()
            else:
                if ft >= 0:
                    seq[:, step] = ft
                    continue
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    h_pref = self.decode_prefix(enc_mem, enc_valid, seq, mv_table, step + 1)
                    h_last = h_pref[:, step, :]  # [W, D]
                    if slot == 0:
                        logits = self.item_head(h_last).float()
                    elif slot == 1:
                        logits = self.ability_head(h_last).float()
                    else:
                        logits = self.move_head(h_last).float()

            # Build per-world dynamic legality mask `[W, V]` directly on `dev`
            if slot == 0:
                mask_t = base_item_mask_t[row].unsqueeze(0) & (~used_items_t)
                mask_t = mask_t & (~(has_mega_t.unsqueeze(1) & mega_item_mask_t.unsqueeze(0)))
                empty = ~mask_t.any(dim=-1)
                mask_t[:, 0] |= empty
            elif slot == 1:
                mask_t = base_ab_mask_t[row].unsqueeze(0).expand(w, -1)
            else:
                mask_t = base_mv_mask_t[row].unsqueeze(0) & (~used_moves_t[:, row, :])
                empty = ~mask_t.any(dim=-1)
                mask_t[:, 0] |= empty

            if map_world0 and w == 1:
                picked = torch.argmax(logits.masked_fill(~mask_t, float("-inf")), dim=-1)
            else:
                masked_logits = logits.masked_fill(~mask_t, -1e9) / temp_f
                probs = torch.softmax(masked_logits, dim=-1)
                picked = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)  # [W]
                if map_world0:
                    picked[0] = torch.argmax(logits[0].masked_fill(~mask_t[0], float("-inf")))
            seq[:, step] = picked

            if slot == 0:
                nz = picked > 0
                used_items_t[row_ar, picked] |= nz
                has_mega_t |= nz & mega_item_mask_t[picked]
            elif slot >= 2:
                nz = picked > 0
                used_moves_t[row_ar, row, picked] |= nz

        # 3. Assemble `n_worlds` team set lists aligned with `public_mons` order
        seq_np = seq.cpu().numpy().reshape(w, TEAM_SIZE, SLOTS_PER_MON)
        row_of_ti: dict[int, int] = {}
        for r, pm in enumerate(pm_by_row):
            if pm is not None:
                row_of_ti[int(pm.get("teamIndex", r))] = r

        worlds_out: list[list[dict[str, Any]]] = []
        for wi in range(w):
            team_sets: list[dict[str, Any]] = []
            for pm in public_mons:
                ti = int(pm.get("teamIndex", 0))
                r = row_of_ti.get(ti, 0)
                it_id = int(seq_np[wi, r, 0])
                ab_id = int(seq_np[wi, r, 1])
                mv_ids = [int(seq_np[wi, r, 2 + k]) for k in range(4)]

                item_name = "" if pm.get("itemGone") else dex.id_to_item.get(it_id, "")
                ab_name = dex.id_to_ability.get(ab_id, "")
                if not ab_name:
                    sp_norm = _norm(pm["species"])
                    fallback_ab = dex.legal_abilities_by_species.get(sp_norm) or dex.all_supported_abilities
                    ab_name = fallback_ab[0] if fallback_ab else ""
                moves: list[str] = []
                for mid in mv_ids:
                    mn = dex.id_to_move.get(mid)
                    if mn and mn not in moves:
                        moves.append(mn)
                if len(moves) < 4:
                    sp_norm = _norm(pm["species"])
                    pool = sorted(dex.legal_moves_by_species.get(sp_norm, ())) or list(dex.all_supported_moves)
                    for mn in pool:
                        if len(moves) >= 4:
                            break
                        if mn not in moves:
                            moves.append(mn)
                sdict: dict[str, Any] = {
                    "species": str(pm["species"]),
                    "item": item_name,
                    "ability": ab_name,
                    "moves": moves[:4],
                    "level": int(pm.get("level") or 50),
                }
                gender = pm.get("gender")
                if gender in ("M", "F"):
                    sdict["gender"] = gender
                team_sets.append(sdict)
            worlds_out.append(team_sets)
        return worlds_out


# ---------------------------------------------------------------------------
# Checkpoint persistence with name-aligned vocab remapping
# ---------------------------------------------------------------------------

_BELIEF_VOCAB_PARAM_NS: tuple[tuple[str, str], ...] = (
    ("species_emb.weight", "species"),
    ("item_emb.weight", "items"),
    ("ability_emb.weight", "abilities"),
    ("move_enc.id_emb.weight", "moves"),
    ("cond_emb.weight", "conditions"),
    ("item_head.weight", "items"),
    ("item_head.bias", "items"),
    ("ability_head.weight", "abilities"),
    ("ability_head.bias", "abilities"),
    ("move_head.weight", "moves"),
    ("move_head.bias", "moves"),
)


def remap_belief_state_dict_vocab(
    state_dict: dict[str, torch.Tensor],
    target_model: CTSBeliefTransformer,
    *,
    src_vocab: dict[str, list[str]] | None = None,
    dst_vocab: dict[str, list[str]] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Remap `CTSBeliefTransformer` vocab tensors by canonical Showdown ID across regulations."""
    target_sd = target_model.state_dict()
    vocab_keys = [(k, ns) for k, ns in _BELIEF_VOCAB_PARAM_NS if k in state_dict and k in target_sd]
    shape_mismatch = any(state_dict[k].shape != target_sd[k].shape for k, _ in vocab_keys)
    dst = dst_vocab if dst_vocab is not None else active_dex_vocab()
    src = src_vocab
    if src is None and shape_mismatch:
        src = infer_checkpoint_vocab(state_dict)
    if not shape_mismatch:
        if not src or not dst:
            return state_dict, {"remapped": False}
        if all(src.get(ns) == dst.get(ns) for _, ns in vocab_keys):
            return state_dict, {"remapped": False}
    if not src or not dst:
        raise RuntimeError("CTSBeliefTransformer checkpoint vocab differs and could not be remapped.")

    out = dict(state_dict)
    matched: dict[str, int] = {}
    added: dict[str, int] = {}
    remapped_keys: list[str] = []
    for key, ns in vocab_keys:
        src_t = state_dict[key]
        dst_t = target_sd[key]
        src_names = src.get(ns) or []
        dst_names = dst.get(ns) or []
        if src_t.shape == dst_t.shape and src_names == dst_names:
            continue
        new_t = dst_t.detach().clone().to(device=src_t.device, dtype=src_t.dtype)
        if src_t.shape[0] > 0 and new_t.shape[0] > 0:
            new_t[0] = src_t[0]
        old_idx = {name: i for i, name in enumerate(src_names) if i > 0 and name}
        n_m = n_a = 0
        for new_i, name in enumerate(dst_names):
            if new_i == 0 or new_i >= new_t.shape[0] or not name:
                continue
            oi = old_idx.get(name)
            if oi is not None and oi < src_t.shape[0]:
                new_t[new_i] = src_t[oi]
                n_m += 1
            else:
                n_a += 1
        out[key] = new_t
        remapped_keys.append(key)
        matched[ns] = max(matched.get(ns, 0), n_m)
        added[ns] = max(added.get(ns, 0), n_a)
    return out, {"remapped": bool(remapped_keys), "keys": remapped_keys, "matched": matched, "added": added}


def save_belief_model(path: Path, model: CTSBeliefTransformer, **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    payload: dict[str, Any] = {
        "belief_config": asdict(model.config),
        "model": model.state_dict(),
    }
    if "dex_vocab" not in extra:
        vocab = active_dex_vocab()
        if vocab:
            payload["dex_vocab"] = vocab
    payload.update(extra)
    torch.save(payload, tmp)
    tmp.replace(path)


def load_belief_model(
    path: str | Path, device: str | torch.device = "cpu",
) -> tuple[CTSBeliefTransformer, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = BeliefConfig(**dict(ckpt.pop("belief_config")))
    model = CTSBeliefTransformer(cfg).to(device)
    raw = ckpt.pop("model")
    remapped, info = remap_belief_state_dict_vocab(raw, model, src_vocab=ckpt.get("dex_vocab"))
    model.load_state_dict(remapped)
    if info.get("remapped"):
        ckpt["_vocab_remapped"] = info
    model.eval()
    return model, ckpt


# ---------------------------------------------------------------------------
# Supervised Teacher-Forcing Dataset Collection & Training (`ppk-belief`)
# ---------------------------------------------------------------------------

def build_causal_targets(
    mon_ids: torch.Tensor,
    gt_item: torch.Tensor,
    gt_ab: torch.Tensor,
    gt_moves: torch.Tensor,
    known: torch.Tensor,
    *,
    permute_hidden_moves: bool = True,
    reveal_drop: float = 0.0,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct aligned `[B, 36]` teacher-forcing sequence & exact hidden-only loss masks.

    Revealed items/abilities/moves (seen in `mon_ids[:, 6:12]`) are placed first as exact
    conditioning tokens with `loss_mask = False`; hidden tokens get `loss_mask = True` so 100%
    of gradient focuses on unobserved information.

    Returns:
        gt_seq: `[B, 36]` int64 causal token sequence
        item_mask: `[B, 6]` bool (True where item is hidden & foe is known & gt > 0)
        ab_mask: `[B, 6]` bool (True where ability is hidden & foe is known & gt > 0)
        mv_mask: `[B, 6, 4]` bool (True where move slot is hidden & foe is known & gt > 0)
        obs_mon_ids: `[B, 12, 10]` int64 (with optional `reveal_drop` applied to foe reveals)
    """
    b = gt_item.shape[0]
    dev = gt_item.device
    foe_ids = mon_ids[:, 6:12, :].clone()  # [B, 6, 10]
    obs_mon_ids = mon_ids.clone()

    if reveal_drop > 0.0:
        drop_it = torch.rand((b, TEAM_SIZE), device=dev, generator=generator) < reveal_drop
        drop_ab = torch.rand((b, TEAM_SIZE), device=dev, generator=generator) < reveal_drop
        drop_mv = torch.rand((b, TEAM_SIZE, 4), device=dev, generator=generator) < reveal_drop
        foe_ids[:, :, 1] = torch.where(drop_it, 0, foe_ids[:, :, 1])
        foe_ids[:, :, 2] = torch.where(drop_ab, 0, foe_ids[:, :, 2])
        foe_ids[:, :, 3:7] = torch.where(drop_mv, 0, foe_ids[:, :, 3:7])
        obs_mon_ids[:, 6:12, :] = foe_ids

    rev_it = foe_ids[:, :, 1] > 0
    rev_ab = foe_ids[:, :, 2] > 0
    rev_mv = foe_ids[:, :, 3:7]  # [B, 6, 4], nonzero IDs are revealed moves

    kn = known > 0.5  # [B, 6]
    item_mask = kn & (~rev_it) & (gt_item > 0)
    ab_mask = kn & (~rev_ab) & (gt_ab > 0)

    # Order each foe's 4 moves: revealed moves first (in revealed order), then unrevealed moves
    # (randomly permuted during training so every hidden move slot learns an exchangeable set!).
    # Vectorized via sort keys: revealed gets key in [0, 1), unrevealed gets key in [1, 2) or [2, 3) if 0.
    is_rev_gt = (gt_moves.unsqueeze(-1) == rev_mv.unsqueeze(-2)).any(dim=-1) & (gt_moves > 0)  # [B, 6, 4]
    is_zero = gt_moves <= 0
    if permute_hidden_moves:
        rand_key = torch.rand((b, TEAM_SIZE, 4), device=dev, generator=generator) * 0.9
    else:
        rand_key = torch.arange(4, device=dev, dtype=torch.float32).view(1, 1, 4).expand(b, TEAM_SIZE, 4) * 0.1
    sort_key = torch.where(is_rev_gt, rand_key, torch.where(is_zero, 2.0 + rand_key, 1.0 + rand_key))
    order = torch.argsort(sort_key, dim=-1)
    ordered_mv = torch.gather(gt_moves, -1, order)
    ordered_rev = torch.gather(is_rev_gt, -1, order)
    mv_mask = kn.unsqueeze(-1) & (~ordered_rev) & (ordered_mv > 0)

    gt_seq = torch.zeros((b, TEAM_SIZE, SLOTS_PER_MON), dtype=torch.long, device=dev)
    gt_seq[:, :, 0] = torch.where(kn, gt_item.clamp(min=0), 0)
    gt_seq[:, :, 1] = torch.where(kn, gt_ab.clamp(min=0), 0)
    gt_seq[:, :, 2:6] = torch.where(kn.unsqueeze(-1), ordered_mv.clamp(min=0), 0)
    return gt_seq.view(b, DECODER_LEN), item_mask, ab_mask, mv_mask, obs_mon_ids


def mask_dropped_history(
    history: torch.Tensor,
    orig_mon_ids: torch.Tensor,
    dropped_mon_ids: torch.Tensor,
) -> torch.Tensor:
    """Zero foe history events whose revealed move/item/ability was dropped by `reveal_drop`.

    Prevents the encoder from copying dropped reveals straight out of `history[..., 4]`.
    """
    orig_foe = orig_mon_ids[:, 6:12, :]
    drop_foe = dropped_mon_ids[:, 6:12, :]
    dropped_it = torch.where((orig_foe[:, :, 1] > 0) & (drop_foe[:, :, 1] == 0), orig_foe[:, :, 1], 0)
    dropped_ab = torch.where((orig_foe[:, :, 2] > 0) & (drop_foe[:, :, 2] == 0), orig_foe[:, :, 2], 0)
    dropped_mv = torch.where((orig_foe[:, :, 3:7] > 0) & (drop_foe[:, :, 3:7] == 0), orig_foe[:, :, 3:7], 0)
    if not (dropped_it.any() or dropped_ab.any() or dropped_mv.any()):
        return history

    out = history.clone()
    h_kind = out[..., 0]
    h_side = out[..., 1]
    h_actor = out[..., 2]
    h_arg = out[..., 4]
    is_foe = (h_side == 1) & (h_actor >= 6) & (h_actor < 12)
    foe_j = (h_actor - 6).clamp(0, TEAM_SIZE - 1)  # [B, H]

    d_it_at = torch.gather(dropped_it, 1, foe_j)
    d_ab_at = torch.gather(dropped_ab, 1, foe_j)
    d_mv_at = torch.gather(dropped_mv, 1, foe_j.unsqueeze(-1).expand(-1, -1, 4))  # [B, H, 4]

    kill_mv = is_foe & (h_kind == 1) & (h_arg > 0) & (d_mv_at == h_arg.unsqueeze(-1)).any(dim=-1)
    kill_it = is_foe & (h_kind == 10) & (h_arg > 0) & (d_it_at == h_arg)
    kill_ab = is_foe & (h_kind == 11) & (h_arg > 0) & (d_ab_at == h_arg)
    kill_mg = is_foe & (h_kind == 4) & ((d_it_at > 0) | (d_ab_at > 0))
    kill = kill_mv | kill_it | kill_ab | kill_mg
    if kill.any():
        out = out.masked_fill(kill.unsqueeze(-1), 0)
    return out


def belief_loss(
    item_logits: torch.Tensor,
    ab_logits: torch.Tensor,
    move_logits: torch.Tensor,
    gt_seq: torch.Tensor,
    item_mask: torch.Tensor,
    ab_mask: torch.Tensor,
    mv_mask: torch.Tensor,
    *,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact autoregressive negative log-likelihood on hidden CTS slots (with without-replacement
    move masking so previously-placed moves on the same Pokémon are excluded from the softmax)."""
    b = gt_seq.shape[0]
    gt6 = gt_seq.view(b, TEAM_SIZE, SLOTS_PER_MON)
    gt_it = gt6[:, :, 0]
    gt_ab = gt6[:, :, 1]
    gt_mv = gt6[:, :, 2:6]  # [B, 6, 4]
    ls = float(label_smoothing)

    zero = item_logits.new_tensor(0.0)
    l_it = (
        F.cross_entropy(item_logits[item_mask].float(), gt_it[item_mask], label_smoothing=ls)
        if item_mask.any() else zero
    )
    l_ab = (
        F.cross_entropy(ab_logits[ab_mask].float(), gt_ab[ab_mask], label_smoothing=ls)
        if ab_mask.any() else zero
    )

    # Mask previously conditioned moves `0..r-1` out of slot `r`'s softmax (sampling without replacement!)
    mv_v = move_logits.shape[-1]
    with torch.no_grad():
        prev_mask = torch.zeros(move_logits.shape, dtype=torch.bool, device=move_logits.device)
        for r in range(1, 4):
            for p in range(r):
                pid = gt_mv[:, :, p : p + 1]
                valid_p = pid > 0
                prev_mask[:, :, r, :].scatter_(-1, pid.clamp(0, mv_v - 1), valid_p)
    mv_logits_f = move_logits.float().masked_fill(prev_mask, -1e9)
    if mv_mask.any():
        log_p = F.log_softmax(mv_logits_f[mv_mask], dim=-1)
        tgt_m = gt_mv[mv_mask]
        nll = -log_p.gather(-1, tgt_m.unsqueeze(-1)).squeeze(-1)
        if ls > 0.0:
            # Smooth ONLY over unmasked non-padding move classes (never `-1e9` masked slots!).
            valid_c = ~prev_mask[mv_mask]
            valid_c[:, 0] = False
            denom = valid_c.sum(dim=-1).clamp(min=1).to(log_p.dtype)
            smooth = -log_p.masked_fill(~valid_c, 0.0).sum(dim=-1) / denom
            l_mv = ((1.0 - ls) * nll + ls * smooth).mean()
        else:
            l_mv = nll.mean()
    else:
        l_mv = zero

    # Weighted joint NLL (each hidden Pokémon has 1 item + 1 ability + 4 moves)
    total = l_it + l_ab + 2.0 * l_mv
    return total, {
        "loss": float(total.item()),
        "nll_item": float(l_it.item()),
        "nll_ab": float(l_ab.item()),
        "nll_mv": float(l_mv.item()),
    }


def collect_belief_dataset(
    policy_ckpt: str | Path,
    *,
    battles: int = 3000,
    teams: str = "vgc_mix",
    meta_frac: float = 0.40,
    mutate_frac: float = 0.35,
    pool_size: int = 4096,
    pool_chunks: int = 1,
    envs: int = 64,
    threads: int = 8,
    seed: int = 1,
    device: str = "cuda",
    sample_prob: float = 0.50,
    amp: bool = True,
) -> dict[str, np.ndarray]:
    """Collect CTS-masked `(public_obs, ground_truth_foe_sets)` frames from fast `Arena` self-play.

    With `pool_chunks > 1`, rotates through `pool_chunks` freshly generated team pools & R05
    species overrides so the belief model sees tens of thousands of distinct teams without overfitting.
    """
    rng = random.Random(seed)
    dev = torch.device(device)
    agent, _ = load_agent(policy_ckpt, dev)
    player = PolicyPlayer(agent, str(dev), greedy=False, amp=amp)

    fields_l, mids_l, mfeats_l, hists_l, extras_l = [], [], [], [], []
    gt_it_l, gt_ab_l, gt_mv_l, bid_l = [], [], [], []

    n_chunks = max(1, int(pool_chunks))
    per_chunk = max(1, math.ceil(battles / n_chunks))
    next_bid = 0
    finished_total = 0
    np_rng = np.random.default_rng(seed + 7)
    t0 = time.time()

    for ch in range(n_chunks):
        target_ch = min(per_chunk, battles - finished_total)
        if target_ch <= 0:
            break
        pool, pool_species = build_team_pool(
            teams, rng, mutate_frac=mutate_frac, pool_size=pool_size, meta_frac=meta_frac,
        )
        overrides = build_species_overrides_list(envs, pool_species, mutate_frac, rng)
        arena = Arena(
            envs,
            lambda _k: (player, player),
            rng,
            max_decisions=250,
            team_pool=pool,
            species_overrides=overrides,
            threads=threads,
            fast_rng=True,
            cts=True,
        )
        cur_bid = np.arange(next_bid, next_bid + envs, dtype=np.int32)
        next_bid += envs
        fin_ch = 0
        while fin_ch < target_ch:
            acted, done_list = arena.round()
            rd = acted.get(player)
            if rd is not None and rd.struct is not None and rd.cts_gt is not None:
                st = rd.struct
                gt = rd.cts_gt
                n_row = len(rd.slots)
                keep = (rd.obs[:, 1] == 1.0) | (np_rng.random(n_row) < sample_prob)
                if keep.any():
                    k_idx = np.flatnonzero(keep)
                    fields_l.append(st.field[k_idx].copy())
                    mids_l.append(st.mon_ids[k_idx].copy())
                    mfeats_l.append(st.mon_feats[k_idx].copy())
                    hists_l.append(st.history[k_idx].copy())
                    extras_l.append(st.extra[k_idx].copy())
                    gt_it_l.append(gt.foe_item[k_idx].copy())
                    gt_ab_l.append(gt.foe_ability[k_idx].copy())
                    gt_mv_l.append(gt.foe_moves[k_idx].copy())
                    bid_l.append(cur_bid[rd.slots[k_idx] // 2].copy())
            if done_list:
                fin_ch += len(done_list)
                for fin in done_list:
                    cur_bid[fin.battle] = next_bid
                    next_bid += 1
        finished_total += fin_ch

    dt = time.time() - t0
    out = {
        "field": np.concatenate(fields_l, axis=0).astype(np.float32),
        "mon_ids": np.concatenate(mids_l, axis=0).astype(np.int16),
        "mon_feats": np.concatenate(mfeats_l, axis=0).astype(np.float32),
        "history": np.concatenate(hists_l, axis=0).astype(np.int16),
        "extra": np.concatenate(extras_l, axis=0).astype(np.float32),
        "gt_item": np.concatenate(gt_it_l, axis=0).astype(np.int16),
        "gt_ability": np.concatenate(gt_ab_l, axis=0).astype(np.int16),
        "gt_moves": np.concatenate(gt_mv_l, axis=0).astype(np.int16),
        "battle_id": np.concatenate(bid_l, axis=0).astype(np.int32),
    }
    print(
        f"[belief-collect] {finished_total} battles ({n_chunks} pool chunks) -> "
        f"{len(out['battle_id']):,} CTS frames in {dt:.1f}s ({finished_total / max(dt, 1e-6):.1f} b/s)",
        flush=True,
    )
    return out


@torch.inference_mode()
def evaluate_belief(
    model: CTSBeliefTransformer,
    data: dict[str, np.ndarray],
    indices: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 256,
    amp: bool = True,
) -> dict[str, float]:
    """Evaluate NLL and Top-1/Top-3/R@4 accuracy on hidden CTS foe attributes."""
    model.eval()
    use_amp = bool(amp and device.type == "cuda" and torch.cuda.is_bf16_supported())
    sums = {"loss": 0.0, "nll_item": 0.0, "nll_ab": 0.0, "nll_mv": 0.0}
    n_batches = 0
    it_ok1 = it_ok3 = it_tot = 0
    ab_ok1 = ab_ok3 = ab_tot = 0
    mv_hits = mv_tot = 0

    for start in range(0, len(indices), batch_size):
        idx = indices[start : start + batch_size]
        mon_ids = torch.from_numpy(data["mon_ids"][idx].astype(np.int64)).to(device)
        mon_feats = torch.from_numpy(data["mon_feats"][idx]).to(device)
        obs = StructuredObs(
            field=torch.from_numpy(data["field"][idx]).to(device),
            mon_ids=mon_ids,
            mon_feats=mon_feats,
            history=torch.from_numpy(data["history"][idx].astype(np.int64)).to(device),
            extra=torch.from_numpy(data["extra"][idx]).to(device),
        )
        gt_it = torch.from_numpy(data["gt_item"][idx].astype(np.int64)).to(device)
        gt_ab = torch.from_numpy(data["gt_ability"][idx].astype(np.int64)).to(device)
        gt_mv = torch.from_numpy(data["gt_moves"][idx].astype(np.int64)).to(device)
        known = mon_feats[:, 6:12, MON_KNOWN_COL]

        gt_seq, it_m, ab_m, mv_m, _ = build_causal_targets(
            mon_ids, gt_it, gt_ab, gt_mv, known, permute_hidden_moves=False, reveal_drop=0.0,
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            it_l, ab_l, mv_l = model.forward_teacher(obs, gt_seq)
            _, st = belief_loss(it_l, ab_l, mv_l, gt_seq, it_m, ab_m, mv_m)
        for k in sums:
            sums[k] += st[k]
        n_batches += 1

        # Accuracy on hidden slots
        gt6 = gt_seq.view(-1, TEAM_SIZE, SLOTS_PER_MON)
        if it_m.any():
            pred = it_l[it_m].float()
            tgt = gt6[:, :, 0][it_m]
            top3 = pred.topk(3, dim=-1).indices
            it_ok1 += int((top3[:, 0] == tgt).sum().item())
            it_ok3 += int((top3 == tgt.unsqueeze(-1)).any(dim=-1).sum().item())
            it_tot += int(tgt.numel())
        if ab_m.any():
            pred = ab_l[ab_m].float()
            tgt = gt6[:, :, 1][ab_m]
            top3 = pred.topk(3, dim=-1).indices
            ab_ok1 += int((top3[:, 0] == tgt).sum().item())
            ab_ok3 += int((top3 == tgt.unsqueeze(-1)).any(dim=-1).sum().item())
            ab_tot += int(tgt.numel())
        if mv_m.any():
            # Mask previously conditioned moves 0..r-1 out of slot r (matching belief_loss).
            gt_mv_seq = gt6[:, :, 2:6]
            mv_v = mv_l.shape[-1]
            prev_mask = torch.zeros(mv_l.shape, dtype=torch.bool, device=mv_l.device)
            for r in range(1, 4):
                for p in range(r):
                    pid = gt_mv_seq[:, :, p : p + 1]
                    prev_mask[:, :, r, :].scatter_(-1, pid.clamp(0, mv_v - 1), pid > 0)
            pred_m = mv_l.float().masked_fill(prev_mask, -1e9)[mv_m]
            tgt_m = gt_mv_seq[mv_m]
            top4 = pred_m.topk(4, dim=-1).indices
            mv_hits += int((top4 == tgt_m.unsqueeze(-1)).any(dim=-1).sum().item())
            mv_tot += int(tgt_m.numel())

    out = {k: v / max(n_batches, 1) for k, v in sums.items()}
    out["item_top1"] = it_ok1 / max(it_tot, 1)
    out["item_top3"] = it_ok3 / max(it_tot, 1)
    out["ab_top1"] = ab_ok1 / max(ab_tot, 1)
    out["ab_top3"] = ab_ok3 / max(ab_tot, 1)
    out["mv_top4"] = mv_hits / max(mv_tot, 1)
    return out


def train_belief_model(
    data: dict[str, np.ndarray],
    out_dir: Path,
    *,
    cfg: BeliefConfig | None = None,
    epochs: int = 12,
    batch_size: int = 256,
    lr: float = 3e-4,
    weight_decay: float = 2e-2,
    reveal_drop: float = 0.15,
    label_smoothing: float = 0.05,
    val_frac: float = 0.10,
    seed: int = 1,
    device: str = "cuda",
    amp: bool = True,
    source_ckpt: str = "",
) -> Path:
    """Train a `CTSBeliefTransformer` by battle-split teacher forcing and save `out_dir/best.pt`."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)

    # Split strictly by battle_id so zero frames from validation battles leak into train
    bids = data["battle_id"]
    uniq = np.unique(bids)
    np_rng.shuffle(uniq)
    n_val_b = max(1, int(round(len(uniq) * val_frac)))
    val_b = set(uniq[:n_val_b].tolist())
    val_mask = np.isin(bids, list(val_b))
    train_idx = np.flatnonzero(~val_mask)
    val_idx = np.flatnonzero(val_mask)
    if len(train_idx) == 0:
        train_idx = val_idx

    model = CTSBeliefTransformer(cfg or BeliefConfig()).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[belief-train] {n_params:,} params | train={len(train_idx):,} val={len(val_idx):,} "
        f"| dropout={model.config.dropout:.2f} reveal_drop={reveal_drop:.2f}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * math.ceil(len(train_idx) / batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.05)
    use_amp = bool(amp and dev.type == "cuda" and torch.cuda.is_bf16_supported())
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed + 101)

    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best.pt"
    best_loss = float("inf")
    history: list[dict[str, Any]] = []

    for ep in range(1, epochs + 1):
        model.train()
        order = np_rng.permutation(train_idx)
        tr_loss = 0.0
        tr_steps = 0
        t0 = time.time()

        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            mon_ids = torch.from_numpy(data["mon_ids"][idx].astype(np.int64)).to(dev)
            mon_feats = torch.from_numpy(data["mon_feats"][idx]).to(dev)
            gt_it = torch.from_numpy(data["gt_item"][idx].astype(np.int64)).to(dev)
            gt_ab = torch.from_numpy(data["gt_ability"][idx].astype(np.int64)).to(dev)
            gt_mv = torch.from_numpy(data["gt_moves"][idx].astype(np.int64)).to(dev)
            known = mon_feats[:, 6:12, MON_KNOWN_COL]

            gt_seq, it_m, ab_m, mv_m, obs_mids = build_causal_targets(
                mon_ids, gt_it, gt_ab, gt_mv, known,
                permute_hidden_moves=True, reveal_drop=reveal_drop, generator=gen,
            )
            hist_t = torch.from_numpy(data["history"][idx].astype(np.int64)).to(dev)
            if reveal_drop > 0.0:
                hist_t = mask_dropped_history(hist_t, mon_ids, obs_mids)
            obs = StructuredObs(
                field=torch.from_numpy(data["field"][idx]).to(dev),
                mon_ids=obs_mids,
                mon_feats=mon_feats,
                history=hist_t,
                extra=torch.from_numpy(data["extra"][idx]).to(dev),
            )

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                it_l, ab_l, mv_l = model.forward_teacher(obs, gt_seq)
                loss, _ = belief_loss(
                    it_l, ab_l, mv_l, gt_seq, it_m, ab_m, mv_m, label_smoothing=label_smoothing,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_loss += float(loss.item())
            tr_steps += 1

        val_m = evaluate_belief(model, data, val_idx, dev, batch_size=batch_size, amp=amp)
        dt = time.time() - t0
        mark = ""
        if val_m["loss"] < best_loss:
            best_loss = val_m["loss"]
            save_belief_model(
                best_path, model,
                engine_commit=engine_commit(),
                source_policy=str(source_ckpt),
                epoch=ep,
                val_metrics=val_m,
            )
            mark = " *BEST*"
        history.append({"epoch": ep, "train_loss": tr_loss / max(tr_steps, 1), "val": val_m})
        print(
            f"[belief] ep {ep:2d}/{epochs} ({dt:4.1f}s) | tr={tr_loss / max(tr_steps, 1):.4f} "
            f"| val={val_m['loss']:.4f} (it={val_m['nll_item']:.3f} ab={val_m['nll_ab']:.3f} mv={val_m['nll_mv']:.3f}) "
            f"| it@1={val_m['item_top1']:.1%}(@3={val_m['item_top3']:.1%}) "
            f"ab@1={val_m['ab_top1']:.1%}(@3={val_m['ab_top3']:.1%}) "
            f"mv@4={val_m['mv_top4']:.1%}{mark}",
            flush=True,
        )

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return best_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect CTS data and train an Ataraxos autoregressive belief model")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_col = sub.add_parser("collect", help="Collect CTS-masked belief frames from fast VecEnv battles")
    p_col.add_argument("checkpoint", help="Policy checkpoint for rollouts")
    p_col.add_argument("--out", required=True, help="Output .pt dataset path")
    p_col.add_argument("--battles", type=int, default=3000)
    p_col.add_argument("--teams", default="vgc_mix")
    p_col.add_argument("--meta-frac", type=float, default=0.40)
    p_col.add_argument("--mutate-frac", type=float, default=0.35)
    p_col.add_argument("--pool-size", type=int, default=4096)
    p_col.add_argument("--pool-chunks", type=int, default=5, help="number of fresh team pools rotated during collection")
    p_col.add_argument("--envs", type=int, default=64)
    p_col.add_argument("--threads", type=int, default=8)
    p_col.add_argument("--sample-prob", type=float, default=0.50)
    p_col.add_argument("--seed", type=int, default=1)
    p_col.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p_col.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)

    p_tr = sub.add_parser("train", help="Train CTSBeliefTransformer on a collected dataset")
    p_tr.add_argument("--dataset", required=True, help="Path to collected .pt dataset")
    p_tr.add_argument("--out-dir", required=True, help="Output directory for best.pt and history.json")
    p_tr.add_argument("--d-model", type=int, default=256)
    p_tr.add_argument("--n-heads", type=int, default=8)
    p_tr.add_argument("--enc-layers", type=int, default=4)
    p_tr.add_argument("--dec-layers", type=int, default=3)
    p_tr.add_argument("--dropout", type=float, default=0.20)
    p_tr.add_argument("--reveal-drop", type=float, default=0.15)
    p_tr.add_argument("--label-smoothing", type=float, default=0.05)
    p_tr.add_argument("--epochs", type=int, default=12)
    p_tr.add_argument("--batch-size", type=int, default=256)
    p_tr.add_argument("--lr", type=float, default=3e-4)
    p_tr.add_argument("--weight-decay", type=float, default=2e-2)
    p_tr.add_argument("--seed", type=int, default=1)
    p_tr.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p_tr.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)

    args = ap.parse_args()
    if args.cmd == "collect":
        data = collect_belief_dataset(
            args.checkpoint,
            battles=args.battles,
            teams=args.teams,
            meta_frac=args.meta_frac,
            mutate_frac=args.mutate_frac,
            pool_size=args.pool_size,
            pool_chunks=args.pool_chunks,
            envs=args.envs,
            threads=args.threads,
            seed=args.seed,
            device=args.device,
            sample_prob=args.sample_prob,
            amp=args.amp,
        )
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"data": data, "source_policy": args.checkpoint, "engine_commit": engine_commit()},
            out_p,
            pickle_protocol=4,
        )
        print(f"Saved {len(data['battle_id']):,} frames to {out_p}", flush=True)
    elif args.cmd == "train":
        blob = torch.load(args.dataset, map_location="cpu", weights_only=False)
        data = blob["data"] if "data" in blob else blob
        cfg = BeliefConfig(
            d_model=args.d_model,
            n_heads=args.n_heads,
            enc_layers=args.enc_layers,
            dec_layers=args.dec_layers,
            dropout=args.dropout,
        )
        best = train_belief_model(
            data,
            Path(args.out_dir),
            cfg=cfg,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            reveal_drop=args.reveal_drop,
            label_smoothing=args.label_smoothing,
            seed=args.seed,
            device=args.device,
            amp=args.amp,
            source_ckpt=str(blob.get("source_policy", "")),
        )
        print(f"Best belief model saved to {best}", flush=True)


if __name__ == "__main__":
    main()
