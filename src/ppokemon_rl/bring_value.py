"""Dedicated Closed Team Sheet (CTS) Team Preview Bring-Value & Nash Transformer (`ppk-bring`).

Models the value of Bring-6-Pick-4 choices `(lead_a, lead_b, back_a, back_b)` at Team Preview
directly over the 90 canonical unordered `(lead_pair, back_pair)` combinations (`C(6,2) × C(4,2)`),
supporting both:

1. **Fast marginal valuation (`mode="marginal"`, ~1.5 ms):**
   Evaluates all 90 candidate brings against `THEIR_UNKNOWN` opponent roles in one batched GPU pass
   after encoding the 12 base Pokémon tokens once, then selects via argmax (`greedy=True` or
   `temp<=0`) or z-scored Boltzmann softmax (`temp=0.25`).
2. **Game-theoretic joint Nash solving (`mode="nash"`, ~10 ms):**
   Takes the top `K_my` brings by marginal score (default `K_my=20`), evaluates the full
   `K_my × 90` joint payoff matrix `M[i, j] = tanh(u_joint(i, j) / 2)` over all 90 possible
   opponent brings, adds mild PiKL marginal log-prior regularization, and solves the zero-sum
   Team Preview matrix game via Regret Matching+ (`solve_bayesian_nash_rm_plus`).

Architectural & statistical properties:
- **Zero CTS leakage by construction:** `encode_base_mons()` strictly ignores foe items,
  abilities, moves, and stats even if given an unmasked observation, reading only public foe
  species, types, static Pokédex features, and R05 base stats alongside own full team sets + stats.
- **Exact `S_6 × S_6` slot-permutation invariance:** uses no slot-position embeddings; attention
  and role-grouped mean pooling `[MY_LEAD, MY_BACK, MY_OUT, FOE_ALL]` are strictly invariant to
  arbitrary permutations of own slots `0..5` and foe slots `6..11`.
- **Unbiased asymmetric data collection:** in each battle, one side (`exp_side ∈ {0, 1}`, 50/50)
  explores Team Preview (50% uniform across all 90 brings + 50% high-temp policy) while the other
  side plays a strong sharp Team Preview. Marginal BCE trains strictly on `exp_side` (eliminating
  weak-opponent bias while covering all 90 brings), while joint BCE + mild antisymmetry trains
  on both sides.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import itertools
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

from .actions import COMPONENTS, NULL, PICKS, PREVIEW, REQUEST_STATE, TEAM_PREVIEW
from .agent import choice_logits, load_agent, pad_flat_choices
from .arena import Arena
from .engine import active_dex_vocab, engine_commit
from .features import TEAM_SIZE, symlog
from .search import solve_bayesian_nash_rm_plus
from .structured import (
    MON_ROWS,
    MON_STAT_SLICE,
    SPECIES_FEAT_DIM,
    StructuredObs,
    check_structured_engine,
    dex_tables_arrays,
)
from .teams import build_species_overrides_list, build_team_pool
from .transformer import COND_VOCAB, MoveEncoder, RMSNorm, SwiGLU, frozen_inference_tables

# ---------------------------------------------------------------------------
# Canonical 90 Bring-6-Pick-4 Outcomes & Lookup Tables
# ---------------------------------------------------------------------------

ROLE_MY_LEAD = 0
ROLE_MY_BACK = 1
ROLE_MY_OUT = 2
ROLE_THEIR_UNKNOWN = 3
ROLE_THEIR_LEAD = 4
ROLE_THEIR_BACK = 5
ROLE_THEIR_OUT = 6
NUM_ROLES = 7


def _build_outcome_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute canonical Bring-6-Pick-4 tables for all 90 unordered `(lead_pair, back_pair)` outcomes."""
    seqs: list[tuple[int, int, int, int]] = []
    roles_my: list[list[int]] = []
    roles_opp: list[list[int]] = []
    seq4_to_out = np.full((TEAM_SIZE, TEAM_SIZE, TEAM_SIZE, TEAM_SIZE), -1, dtype=np.int16)

    for la, lb in itertools.combinations(range(TEAM_SIZE), 2):
        rem = [i for i in range(TEAM_SIZE) if i != la and i != lb]
        for ba, bb in itertools.combinations(rem, 2):
            oid = len(seqs)
            seqs.append((la, lb, ba, bb))

            rm = [ROLE_MY_OUT] * TEAM_SIZE
            rm[la] = ROLE_MY_LEAD
            rm[lb] = ROLE_MY_LEAD
            rm[ba] = ROLE_MY_BACK
            rm[bb] = ROLE_MY_BACK
            roles_my.append(rm)

            ro = [ROLE_THEIR_OUT] * TEAM_SIZE
            ro[la] = ROLE_THEIR_LEAD
            ro[lb] = ROLE_THEIR_LEAD
            ro[ba] = ROLE_THEIR_BACK
            ro[bb] = ROLE_THEIR_BACK
            roles_opp.append(ro)

            for l0, l1 in ((la, lb), (lb, la)):
                for b0, b1 in ((ba, bb), (bb, ba)):
                    seq4_to_out[l0, l1, b0, b1] = oid

    return (
        np.asarray(seqs, dtype=np.int64),
        np.asarray(roles_my, dtype=np.int64),
        np.asarray(roles_opp, dtype=np.int64),
        seq4_to_out,
    )


OUTCOME_SEQ, OUTCOME_ROLES_MY, OUTCOME_ROLES_OPP, SEQ4_TO_OUTCOME = _build_outcome_tables()
NUM_OUTCOMES = int(OUTCOME_SEQ.shape[0])  # 90
assert NUM_OUTCOMES == 90


def is_bring6_preview_comps(comps: np.ndarray) -> bool:
    """Return True if a `[L, 4]` choice-component matrix represents a Bring-6-Pick-4 Team Preview."""
    if comps.ndim != 2 or comps.shape[0] <= 1 or comps.shape[1] < PICKS:
        return False
    row0 = comps[0, :PICKS]
    return bool(np.all((row0 >= PREVIEW) & (row0 < NULL)))


def decode_preview_comps(comps: np.ndarray, extra_live_to_ti: np.ndarray | None = None) -> np.ndarray:
    """Map `[L, 4]` Team Preview action component rows to canonical outcome IDs `[L]` in `0..89`
    (`-1` for any row that is not a valid 4-distinct-mon Bring-6-Pick-4 pick)."""
    comps = np.asarray(comps, dtype=np.int64)
    l_cnt = comps.shape[0]
    if l_cnt == 0 or comps.shape[1] < PICKS:
        return np.full(l_cnt, -1, dtype=np.int16)
    c4 = comps[:, :PICKS]
    valid = np.all((c4 >= PREVIEW) & (c4 < NULL), axis=1)
    picks = np.where(valid[:, None], (c4 - PREVIEW) // PICKS, 0)
    valid &= np.all((picks >= 0) & (picks < TEAM_SIZE), axis=1)
    if extra_live_to_ti is not None:
        lt = np.clip(np.rint(np.asarray(extra_live_to_ti[:TEAM_SIZE], dtype=np.float32)).astype(np.int64), 0, TEAM_SIZE - 1)
        picks = lt[picks]
    out = np.full(l_cnt, -1, dtype=np.int16)
    if valid.any():
        p = picks[valid]
        out[valid] = SEQ4_TO_OUTCOME[p[:, 0], p[:, 1], p[:, 2], p[:, 3]]
    return out


def decode_single_preview_comp(comp_row: np.ndarray, extra_live_to_ti: np.ndarray | None = None) -> int:
    """Decode one `[4]` Team Preview component row into a canonical outcome ID `0..89` (or `-1`)."""
    return int(decode_preview_comps(np.asarray(comp_row, dtype=np.int64).reshape(1, -1), extra_live_to_ti)[0])


# ---------------------------------------------------------------------------
# Model Architecture: CTS BringValueTransformer
# ---------------------------------------------------------------------------

@dataclass
class BringConfig:
    d_model: int = 256
    n_heads: int = 8
    emb_dim: int = 16
    n_layers: int = 4
    ffn_mult: float = 2.667
    dropout: float = 0.15


class _BringBlock(nn.Module):
    """Pre-RMSNorm + QK-Norm Multi-Head Self-Attention + SwiGLU FFN with dropout."""

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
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


class BringValueTransformer(nn.Module):
    """Permutation-invariant CTS Bring-6-Pick-4 Value & Joint Payoff Transformer.

    Encodes the 12 base Pokémon tokens once (`encode_base_mons`), then evaluates any batch of
    marginal or joint role assignments (`forward_from_base`) via 4 Pre-RMSNorm/QK-Norm/SwiGLU
    Transformer layers and role-grouped pooling `[MY_LEAD, MY_BACK, MY_OUT, FOE_ALL]`.
    """

    def __init__(self, config: BringConfig | None = None):
        super().__init__()
        self.config = config or BringConfig()
        c = self.config
        d = c.d_model
        ffn_dim = max(64, int(round(d * c.ffn_mult / 64.0)) * 64)
        e_dim = c.emb_dim
        mv_dim = 48

        _, _, _, species_feat = dex_tables_arrays()
        self.register_buffer("species_feat", torch.from_numpy(species_feat), persistent=False)
        self.register_buffer("outcome_roles_my", torch.from_numpy(OUTCOME_ROLES_MY), persistent=False)
        self.register_buffer("outcome_roles_opp", torch.from_numpy(OUTCOME_ROLES_OPP), persistent=False)

        # Shared dex embeddings (vocab-aligned with Rust ppk_py)
        self.species_emb = nn.Embedding(ppk_py.SPECIES_VOCAB, 32, padding_idx=0)
        self.item_emb = nn.Embedding(ppk_py.ITEM_VOCAB, e_dim, padding_idx=0)
        self.ability_emb = nn.Embedding(ppk_py.ABILITY_VOCAB, e_dim, padding_idx=0)
        self.type_emb = nn.Embedding(ppk_py.TYPE_VOCAB, e_dim, padding_idx=0)
        self.target_emb = nn.Embedding(17, e_dim, padding_idx=0)
        self.cond_emb = nn.Embedding(COND_VOCAB, e_dim, padding_idx=0)
        self.move_enc = MoveEncoder(mv_dim, self.target_emb, self.cond_emb)

        # Per-Pokémon base tokenizer:
        # species(32) + item(e) + ability(e) + types(e) + 4 moves(4*mv_dim)
        # + static species_feat(26) + live R05 base stats(6) + own Lv50 stat feats(15) + is_own(1)
        mon_in = 32 + 3 * e_dim + 4 * mv_dim + SPECIES_FEAT_DIM + 6 + 15 + 1
        self.mon_proj = nn.Sequential(
            nn.Linear(mon_in, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        # Role embedding injected after base tokenization (strictly slot-permutation-invariant)
        self.role_emb = nn.Embedding(NUM_ROLES, d)

        # Role-conditioned Transformer backbone
        self.layers = nn.ModuleList(
            [_BringBlock(d, c.n_heads, ffn_dim, c.dropout) for _ in range(c.n_layers)]
        )
        self.final_norm = RMSNorm(d)

        # Role-grouped pooling `[MY_LEAD, MY_BACK, MY_OUT, FOE_ALL]` -> win logit `u` (`P(win) = sigmoid(u)`)
        self.head = nn.Sequential(
            nn.Linear(4 * d, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Dropout(c.dropout),
            nn.Linear(d, 1),
        )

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
        nn.init.orthogonal_(self.head[-1].weight, 0.05)
        if self.head[-1].bias is not None:
            nn.init.zeros_(self.head[-1].bias)

    def encode_base_mons(
        self,
        mon_ids: torch.Tensor,
        own_stats: torch.Tensor,
        r05_bs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode the 12 base Pokémon tokens strictly under CTS rules.

        Args:
            mon_ids: `[B, 12, 10]` int64 (`0..5` own, `6..11` foe). Foe cols `1..7` (item, ability,
                4 moves) are ALWAYS zeroed here so hidden opponent sets can never leak.
            own_stats: `[B, 6, 5]` float32 own Lv50 `[atk, def, spa, spd, spe]`.
            r05_bs: `[B, 12, 6]` float32 public R05 base stats `/ 100.0`.

        Returns:
            base_tok: `[B, 12, D]`
            valid_mask: `[B, 12]` bool (`species_id > 0`)
        """
        b = mon_ids.shape[0]
        dev = mon_ids.device
        dtype = own_stats.dtype

        sp_id = mon_ids[..., 0].long().clamp(0, self.species_feat.shape[0] - 1)
        ty_ids = mon_ids[..., 7:10].long().clamp(0, self.type_emb.num_embeddings - 1)

        # Zero foe item/ability/moves unconditionally for zero-leakage CTS invariance
        z6 = torch.zeros((b, TEAM_SIZE), dtype=torch.long, device=dev)
        z64 = torch.zeros((b, TEAM_SIZE, 4), dtype=torch.long, device=dev)
        it_id = torch.cat([mon_ids[:, :TEAM_SIZE, 1].long().clamp(0, self.item_emb.num_embeddings - 1), z6], dim=1)
        ab_id = torch.cat([mon_ids[:, :TEAM_SIZE, 2].long().clamp(0, self.ability_emb.num_embeddings - 1), z6], dim=1)
        mv_ids = torch.cat([mon_ids[:, :TEAM_SIZE, 3:7].long(), z64], dim=1)

        mv_table = self.move_enc.table()
        mv_vecs = self.move_enc(mv_ids, mv_table).flatten(-2)  # [B, 12, 4*48]
        ty_vec = self.type_emb(ty_ids).sum(dim=-2)  # [B, 12, e_dim]
        sp_feat = self.species_feat[sp_id].to(dtype)

        # Own Lv50 stats + SP/nature delta vs uninvested base Lv50; foe gets exact zeros
        own_bs = torch.where(
            r05_bs[:, :TEAM_SIZE, 1:6] > 0.05,
            r05_bs[:, :TEAM_SIZE, 1:6],
            sp_feat[:, :TEAM_SIZE, 1:6],
        )
        own_base_l50 = own_bs * 100.0 + 20.0
        has_stats = (own_stats.abs().sum(dim=-1, keepdim=True) > 0.5).to(dtype)
        own_stat_feat = torch.cat([
            symlog(own_stats),
            own_stats / 100.0,
            (own_stats - own_base_l50) / 50.0,
        ], dim=-1) * has_stats  # [B, 6, 15]
        foe_stat_feat = torch.zeros((b, TEAM_SIZE, 15), dtype=dtype, device=dev)
        stat_feat = torch.cat([own_stat_feat, foe_stat_feat], dim=1)  # [B, 12, 15]

        is_own = torch.cat([
            torch.ones((b, TEAM_SIZE, 1), dtype=dtype, device=dev),
            torch.zeros((b, TEAM_SIZE, 1), dtype=dtype, device=dev),
        ], dim=1)

        mon_raw = torch.cat([
            self.species_emb(sp_id),
            self.item_emb(it_id),
            self.ability_emb(ab_id),
            ty_vec,
            mv_vecs,
            sp_feat,
            r05_bs.to(dtype),
            stat_feat,
            is_own,
        ], dim=-1)
        base_tok = self.mon_proj(mon_raw)
        valid_mask = sp_id > 0
        # Guarantee at least 1 valid token per row so attention never produces NaN on empty dummy inputs
        any_valid = valid_mask.any(dim=1, keepdim=True)
        valid_mask = torch.where(any_valid, valid_mask, torch.ones_like(valid_mask))
        return base_tok, valid_mask

    def encode_obs(self, obs: StructuredObs) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract strictly CTS-safe inputs from a batched `StructuredObs` and encode base tokens."""
        mon_ids = obs.mon_ids
        mon_feats = obs.mon_feats
        extra = obs.extra
        b = mon_ids.shape[0]
        own_stats = mon_feats[:, :TEAM_SIZE, MON_STAT_SLICE].float()
        r05_bs = extra[:, 30:102].reshape(b, MON_ROWS, 6).float()
        return self.encode_base_mons(mon_ids, own_stats, r05_bs)

    def forward_from_base(
        self,
        base_tok: torch.Tensor,
        valid_mask: torch.Tensor,
        roles: torch.Tensor,
    ) -> torch.Tensor:
        """Score `[N, 12, D]` base tokens under `[N, 12]` role IDs -> `[N]` win logits `u`."""
        x = base_tok + self.role_emb(roles)
        for blk in self.layers:
            x = blk(x, valid_mask)
        x = self.final_norm(x)

        def _masked_mean(mask: torch.Tensor) -> torch.Tensor:
            w = mask.to(x.dtype).unsqueeze(-1)  # [N, 12, 1]
            denom = w.sum(dim=1).clamp(min=1.0)
            return (x * w).sum(dim=1) / denom

        h_lead = _masked_mean((roles == ROLE_MY_LEAD) & valid_mask)
        h_back = _masked_mean((roles == ROLE_MY_BACK) & valid_mask)
        h_out = _masked_mean((roles == ROLE_MY_OUT) & valid_mask)
        foe_mask = torch.zeros_like(valid_mask)
        foe_mask[:, TEAM_SIZE:] = valid_mask[:, TEAM_SIZE:]
        h_foe = _masked_mean(foe_mask)

        pooled = torch.cat([h_lead, h_back, h_out, h_foe], dim=-1)
        return self.head(pooled).squeeze(-1)

    def _run_chunked(
        self,
        base_exp: torch.Tensor,
        valid_exp: torch.Tensor,
        roles_exp: torch.Tensor,
        *,
        max_chunk: int = 2048,
    ) -> torch.Tensor:
        n = base_exp.shape[0]
        if n <= max_chunk:
            return self.forward_from_base(base_exp, valid_exp, roles_exp)
        outs = []
        for s in range(0, n, max_chunk):
            e = min(s + max_chunk, n)
            outs.append(self.forward_from_base(base_exp[s:e], valid_exp[s:e], roles_exp[s:e]))
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def score_marginal(
        self,
        obs: StructuredObs,
        *,
        amp: bool = True,
        max_chunk: int = 2048,
    ) -> torch.Tensor:
        """Evaluate all 90 canonical marginal bring logits `[B, 90]` (`opp_roles = THEIR_UNKNOWN`)."""
        dev = next(self.parameters()).device
        use_amp = bool(amp and dev.type == "cuda" and torch.cuda.is_bf16_supported())
        obs_t = obs.to(dev)
        b = obs_t.mon_ids.shape[0]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            base_tok, valid_mask = self.encode_obs(obs_t)
            base_exp = base_tok.unsqueeze(1).expand(b, NUM_OUTCOMES, MON_ROWS, -1).reshape(b * NUM_OUTCOMES, MON_ROWS, -1)
            valid_exp = valid_mask.unsqueeze(1).expand(b, NUM_OUTCOMES, MON_ROWS).reshape(b * NUM_OUTCOMES, MON_ROWS)
            foe_unk = torch.full((NUM_OUTCOMES, TEAM_SIZE), ROLE_THEIR_UNKNOWN, dtype=torch.long, device=dev)
            roles_90 = torch.cat([self.outcome_roles_my, foe_unk], dim=1)  # [90, 12]
            roles_exp = roles_90.unsqueeze(0).expand(b, NUM_OUTCOMES, MON_ROWS).reshape(b * NUM_OUTCOMES, MON_ROWS)
            logits = self._run_chunked(base_exp, valid_exp, roles_exp, max_chunk=max_chunk)
        return logits.float().view(b, NUM_OUTCOMES)

    @torch.no_grad()
    def score_joint_from_base(
        self,
        base_tok: torch.Tensor,
        valid_mask: torch.Tensor,
        my_outcomes: torch.Tensor,
        opp_outcomes: torch.Tensor | None = None,
        *,
        amp: bool = True,
        max_chunk: int = 2048,
    ) -> torch.Tensor:
        """Evaluate `[B, K_my, K_opp]` joint win logits given precomputed `[B, 12, D]` base tokens."""
        dev = base_tok.device
        use_amp = bool(amp and dev.type == "cuda" and torch.cuda.is_bf16_supported())
        b, k_my = my_outcomes.shape
        if opp_outcomes is None:
            opp_outcomes = torch.arange(NUM_OUTCOMES, dtype=torch.long, device=dev).unsqueeze(0).expand(b, NUM_OUTCOMES)
        k_opp = opp_outcomes.shape[1]
        total_pairs = k_my * k_opp

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            my_r = self.outcome_roles_my[my_outcomes]  # [B, K_my, 6]
            opp_r = self.outcome_roles_opp[opp_outcomes]  # [B, K_opp, 6]
            roles = torch.cat([
                my_r.unsqueeze(2).expand(b, k_my, k_opp, TEAM_SIZE),
                opp_r.unsqueeze(1).expand(b, k_my, k_opp, TEAM_SIZE),
            ], dim=-1).reshape(b * total_pairs, MON_ROWS)
            base_exp = base_tok.unsqueeze(1).expand(b, total_pairs, MON_ROWS, -1).reshape(b * total_pairs, MON_ROWS, -1)
            valid_exp = valid_mask.unsqueeze(1).expand(b, total_pairs, MON_ROWS).reshape(b * total_pairs, MON_ROWS)
            logits = self._run_chunked(base_exp, valid_exp, roles, max_chunk=max_chunk)
        return logits.float().view(b, k_my, k_opp)

    @torch.no_grad()
    def _choose_preview_batch_impl(
        self,
        obs: StructuredObs,
        comps: np.ndarray,
        n_legal: np.ndarray,
        *,
        mode: str = "marginal",
        temp: float = 0.25,
        greedy: bool = False,
        nash_k: int = 20,
        nash_prior_bonus: float = 0.03,
        nash_iters: int = 300,
        nash_min_prob: float = 0.05,
        rng: random.Random | None = None,
        amp: bool = True,
        collect_choice_probs: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray | None] | None]:
        b = len(n_legal)
        dev = next(self.parameters()).device
        use_amp = bool(amp and dev.type == "cuda" and torch.cuda.is_bf16_supported())
        py_rng = rng if rng is not None else random

        out_idx = np.zeros(b, dtype=np.int32)
        out_logp = np.zeros(b, dtype=np.float32)
        out_val = np.zeros(b, dtype=np.float32)
        ok_mask = np.zeros(b, dtype=bool)
        choice_probs_list: list[np.ndarray | None] | None = ([None] * b) if collect_choice_probs else None

        # Decode each row's legal preview choices into canonical 0..89 outcomes
        row_outcomes_list: list[np.ndarray | None] = [None] * b
        allowed_masks = np.zeros((b, NUM_OUTCOMES), dtype=bool)
        mon_ids_np = obs.mon_ids.cpu().numpy() if isinstance(obs.mon_ids, torch.Tensor) else obs.mon_ids
        extra_np = obs.extra.cpu().numpy() if isinstance(obs.extra, torch.Tensor) else obs.extra
        for i in range(b):
            li = int(n_legal[i])
            if li <= 1 or not (mon_ids_np[i, :MON_ROWS, 0] > 0).all():
                continue
            ci = comps[i, :li]
            if not is_bring6_preview_comps(ci):
                continue
            ro = decode_preview_comps(ci, extra_np[i, :TEAM_SIZE])
            valid_ro = ro >= 0
            if not valid_ro.any():
                continue
            row_outcomes_list[i] = ro
            allowed_masks[i, ro[valid_ro]] = True
            ok_mask[i] = True

        valid_rows = np.flatnonzero(ok_mask)
        if len(valid_rows) == 0:
            return out_idx, out_logp, out_val, ok_mask, choice_probs_list

        obs_sub = obs.slice_rows(valid_rows) if isinstance(obs.mon_ids, np.ndarray) else obs.index(
            torch.from_numpy(valid_rows).to(obs.mon_ids.device)
        )
        obs_t = obs_sub.to(dev)
        bv = len(valid_rows)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            base_tok, valid_tok = self.encode_obs(obs_t)
            base_exp = base_tok.unsqueeze(1).expand(bv, NUM_OUTCOMES, MON_ROWS, -1).reshape(bv * NUM_OUTCOMES, MON_ROWS, -1)
            valid_exp = valid_tok.unsqueeze(1).expand(bv, NUM_OUTCOMES, MON_ROWS).reshape(bv * NUM_OUTCOMES, MON_ROWS)
            foe_unk = torch.full((NUM_OUTCOMES, TEAM_SIZE), ROLE_THEIR_UNKNOWN, dtype=torch.long, device=dev)
            roles_90 = torch.cat([self.outcome_roles_my, foe_unk], dim=1)
            roles_exp = roles_90.unsqueeze(0).expand(bv, NUM_OUTCOMES, MON_ROWS).reshape(bv * NUM_OUTCOMES, MON_ROWS)
            u_marg_t = self._run_chunked(base_exp, valid_exp, roles_exp).float().view(bv, NUM_OUTCOMES)

        u_marg_np = u_marg_t.cpu().numpy()

        # Optional joint Nash matrix evaluation on top `nash_k` brings per valid row
        u_joint_np: np.ndarray | None = None
        top_k_idx_np: np.ndarray | None = None
        if mode == "nash":
            k_eff = min(max(2, int(nash_k)), NUM_OUTCOMES)
            top_k_idx_np = np.zeros((bv, k_eff), dtype=np.int64)
            for vi, bi in enumerate(valid_rows):
                masked_u = np.where(allowed_masks[bi], u_marg_np[vi], -1e9)
                order = np.argsort(-masked_u)
                top_k_idx_np[vi] = order[:k_eff]
            my_t = torch.from_numpy(top_k_idx_np).to(dev)
            u_joint_np = self.score_joint_from_base(base_tok, valid_tok, my_t, amp=amp).cpu().numpy()

        for vi, bi in enumerate(valid_rows):
            ro = row_outcomes_list[bi]
            assert ro is not None
            allow = allowed_masks[bi]
            u_m = u_marg_np[vi]
            u_valid = u_m[allow]
            mu = float(u_valid.mean())
            sd = max(float(u_valid.std()), 0.05)
            p_outcome = np.zeros(NUM_OUTCOMES, dtype=np.float64) if collect_choice_probs else None

            if mode == "nash" and u_joint_np is not None and top_k_idx_np is not None:
                cands = top_k_idx_np[vi]
                # Restrict to actually allowed outcomes in case fewer than k_eff are legal
                c_ok = allow[cands]
                cands = cands[c_ok]
                M = np.tanh(0.5 * u_joint_np[vi, c_ok, :]).astype(np.float64)  # [K, 90] in [-1, 1]
                z_k = (u_m[cands] - mu) / sd
                t_prior = max(float(temp), 0.25)
                logits_p = z_k / t_prior
                logits_p -= logits_p.max()
                p_marg_k = np.exp(logits_p)
                p_marg_k /= max(float(p_marg_k.sum()), 1e-12)
                M_reg = M + float(nash_prior_bonus) * np.log(np.maximum(p_marg_k, 0.002))[:, None]
                p_nash, q_nash, _, _ = solve_bayesian_nash_rm_plus(M_reg[None, :, :], iters=nash_iters)
                v_raw = float(p_nash @ M @ q_nash[0])
                if greedy:
                    best_k = int(np.argmax(p_nash))
                    chosen_out = int(cands[best_k])
                    prob_out = float(max(p_nash[best_k], 1e-9))
                    if p_outcome is not None:
                        p_outcome[cands] = p_nash
                else:
                    p_clean = np.where(p_nash >= float(nash_min_prob), p_nash, 0.0)
                    s_clean = float(p_clean.sum())
                    p_clean = p_clean / s_clean if s_clean > 1e-9 else p_nash / max(float(p_nash.sum()), 1e-12)
                    k_pick = py_rng.choices(range(len(cands)), weights=p_clean.tolist(), k=1)[0]
                    chosen_out = int(cands[k_pick])
                    prob_out = float(max(p_clean[k_pick], 1e-9))
                    if p_outcome is not None:
                        p_outcome[cands] = p_clean
                chosen_val = float(np.clip(v_raw, -1.0, 1.0))
            else:
                if greedy or temp <= 0.0:
                    masked_u = np.where(allow, u_m, -1e9)
                    chosen_out = int(np.argmax(masked_u))
                    prob_out = 1.0
                    if p_outcome is not None:
                        p_outcome[chosen_out] = 1.0
                else:
                    z = np.where(allow, (u_m - mu) / sd / float(temp), -1e9)
                    z -= z.max()
                    p_all = np.where(allow, np.exp(z), 0.0)
                    p_all /= max(float(p_all.sum()), 1e-12)
                    chosen_out = int(py_rng.choices(range(NUM_OUTCOMES), weights=p_all.tolist(), k=1)[0])
                    prob_out = float(max(p_all[chosen_out], 1e-9))
                    if p_outcome is not None:
                        p_outcome[:] = p_all
                chosen_val = float(np.tanh(0.5 * u_m[chosen_out]))

            matching_rows = np.flatnonzero(ro == chosen_out)
            if greedy:
                chosen_row = int(matching_rows[0])
            else:
                chosen_row = int(py_rng.choice(matching_rows.tolist()))
            out_idx[bi] = chosen_row
            out_logp[bi] = float(math.log(max(prob_out / max(len(matching_rows), 1), 1e-12)))
            out_val[bi] = chosen_val
            if choice_probs_list is not None and p_outcome is not None:
                c_probs = np.zeros(len(ro), dtype=np.float32)
                for oid in np.flatnonzero(p_outcome > 0.0):
                    rows_o = np.flatnonzero(ro == int(oid))
                    if len(rows_o) > 0:
                        c_probs[rows_o] = float(p_outcome[int(oid)]) / float(len(rows_o))
                s_cp = float(c_probs.sum())
                if s_cp > 1e-9:
                    c_probs /= s_cp
                else:
                    c_probs[chosen_row] = 1.0
                choice_probs_list[bi] = c_probs

        return out_idx, out_logp, out_val, ok_mask, choice_probs_list

    @torch.no_grad()
    def choose_preview_batch(
        self,
        obs: StructuredObs,
        comps: np.ndarray,
        n_legal: np.ndarray,
        *,
        mode: str = "marginal",
        temp: float = 0.25,
        greedy: bool = False,
        nash_k: int = 20,
        nash_prior_bonus: float = 0.03,
        nash_iters: int = 300,
        nash_min_prob: float = 0.05,
        rng: random.Random | None = None,
        amp: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Select Team Preview actions for a batch of `B` Bring-6-Pick-4 decisions.

        Returns `(idx [B], logp [B], value [B], valid_mask [B])`. Any row where `valid_mask[i]` is
        False (e.g. non-6-mon team or non-preview choices) should fall back to the base policy.
        """
        out_idx, out_logp, out_val, ok_mask, _ = self._choose_preview_batch_impl(
            obs, comps, n_legal,
            mode=mode, temp=temp, greedy=greedy,
            nash_k=nash_k, nash_prior_bonus=nash_prior_bonus,
            nash_iters=nash_iters, nash_min_prob=nash_min_prob,
            rng=rng, amp=amp, collect_choice_probs=False,
        )
        return out_idx, out_logp, out_val, ok_mask

    @torch.no_grad()
    def choose_preview_result(
        self,
        obs: StructuredObs,
        comps: np.ndarray,
        *,
        mode: str = "marginal",
        temp: float = 0.25,
        greedy: bool = False,
        nash_k: int = 20,
        nash_prior_bonus: float = 0.03,
        nash_iters: int = 300,
        nash_min_prob: float = 0.05,
        rng: random.Random | None = None,
        amp: bool = True,
    ) -> tuple[int, np.ndarray, float] | None:
        """Single-battle Team Preview decision for `MatrixSearcher` & `PolicyPlayer.act_single`.

        Returns `(chosen_idx, choice_probs [L], value_in_minus1_1)` or `None` if fallback is needed.
        """
        l_cnt = len(comps)
        if l_cnt <= 1 or not is_bring6_preview_comps(comps):
            return None
        s_batched = StructuredObs.stack([obs]) if obs.mon_ids.ndim == 2 else obs
        comps_b = np.ascontiguousarray(comps)[None, :, :]
        n_b = np.array([l_cnt], dtype=np.int64)
        idx_b, _, val_b, ok_b, probs_list = self._choose_preview_batch_impl(
            s_batched, comps_b, n_b,
            mode=mode, temp=temp, greedy=greedy,
            nash_k=nash_k, nash_prior_bonus=nash_prior_bonus,
            nash_iters=nash_iters, nash_min_prob=nash_min_prob,
            rng=rng, amp=amp, collect_choice_probs=True,
        )
        if not ok_b[0]:
            return None
        idx = int(idx_b[0])
        assert probs_list is not None and probs_list[0] is not None
        return idx, probs_list[0], float(val_b[0])


# ---------------------------------------------------------------------------
# Checkpoint Persistence with Name-Aligned Vocab Remapping
# ---------------------------------------------------------------------------

_BRING_VOCAB_PARAM_NS: tuple[tuple[str, str], ...] = (
    ("species_emb.weight", "species"),
    ("item_emb.weight", "items"),
    ("ability_emb.weight", "abilities"),
    ("move_enc.id_emb.weight", "moves"),
    ("cond_emb.weight", "conditions"),
)


def remap_bring_state_dict_vocab(
    state_dict: dict[str, torch.Tensor],
    target_model: BringValueTransformer,
    *,
    src_vocab: dict[str, list[str]] | None = None,
    dst_vocab: dict[str, list[str]] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Remap `BringValueTransformer` vocab embedding tables by canonical Showdown ID across formats."""
    target_sd = target_model.state_dict()
    vocab_keys = [(k, ns) for k, ns in _BRING_VOCAB_PARAM_NS if k in state_dict and k in target_sd]
    shape_mismatch = any(state_dict[k].shape != target_sd[k].shape for k, _ in vocab_keys)
    dst = dst_vocab if dst_vocab is not None else active_dex_vocab()
    src = src_vocab
    if not shape_mismatch:
        if not src or not dst:
            return state_dict, {"remapped": False}
        if all(src.get(ns) == dst.get(ns) for _, ns in vocab_keys):
            return state_dict, {"remapped": False}
    if not src or not dst:
        raise RuntimeError("BringValueTransformer checkpoint vocab differs and could not be remapped.")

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


def save_bring_model(path: Path, model: BringValueTransformer, **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    payload: dict[str, Any] = {
        "bring_config": asdict(model.config),
        "model": model.state_dict(),
    }
    if "dex_vocab" not in extra:
        vocab = active_dex_vocab()
        if vocab:
            payload["dex_vocab"] = vocab
    if "engine_commit" not in extra:
        payload["engine_commit"] = engine_commit()
    payload.update(extra)
    torch.save(payload, tmp)
    tmp.replace(path)


def load_bring_model(
    path: str | Path, device: str | torch.device = "cpu",
) -> tuple[BringValueTransformer, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = BringConfig(**dict(ckpt.pop("bring_config")))
    model = BringValueTransformer(cfg).to(device)
    raw = ckpt.pop("model")
    remapped, info = remap_bring_state_dict_vocab(raw, model, src_vocab=ckpt.get("dex_vocab"))
    model.load_state_dict(remapped)
    if info.get("remapped"):
        ckpt["_vocab_remapped"] = info
    model.eval()
    return model, ckpt


# ---------------------------------------------------------------------------
# Fast Asymmetric Self-Play Dataset Collection (`ppk-bring collect`)
# ---------------------------------------------------------------------------

class _BringCollectorPlayer:
    """Fast `Arena` player for collecting unbiased Bring-6-Pick-4 outcomes.

    - Explorer (`is_explorer=True`): at Team Preview picks uniformly over all 90 canonical brings
      with probability `exp_uniform_prob`, otherwise samples policy at `exp_preview_temp`; from
      Turn 1 onward plays sharp near-greedy (`play_temp`).
    - Strong opponent (`is_explorer=False`): at Team Preview samples policy at sharp
      `strong_preview_temp` (or greedy if `<= 0`); from Turn 1 onward plays at `play_temp`.
    """

    needs_obs = True

    def __init__(
        self,
        agent: torch.nn.Module,
        device: torch.device,
        *,
        is_explorer: bool,
        exp_uniform_prob: float = 0.50,
        exp_preview_temp: float = 2.0,
        strong_preview_temp: float = 0.60,
        play_temp: float = 0.35,
        amp: bool = True,
        loops: int | None = None,
        rng: np.random.Generator | None = None,
    ):
        self.agent = agent
        self.device = device
        self.is_explorer = bool(is_explorer)
        self.exp_uniform_prob = float(exp_uniform_prob)
        self.exp_preview_temp = float(exp_preview_temp)
        self.strong_preview_temp = float(strong_preview_temp)
        self.play_temp = float(play_temp)
        self.amp = bool(amp and device.type == "cuda" and torch.cuda.is_bf16_supported())
        self.needs_structured = bool(getattr(agent, "needs_structured", False))
        self.loops = loops
        self.rng = rng if rng is not None else np.random.default_rng(1)

    @torch.no_grad()
    def act_vec(
        self,
        obs: np.ndarray | StructuredObs,
        flat_comps: np.ndarray,
        offsets: np.ndarray,
        slots: np.ndarray,
    ) -> tuple[np.ndarray, dict]:
        comps, n = pad_flat_choices(flat_comps, offsets, slots)
        b = len(slots)
        is_tp = (n > 1) & (comps[:, 0, 0] >= PREVIEW) & (comps[:, 0, 0] < NULL)

        idx_out = np.zeros(b, dtype=np.int32)
        if self.is_explorer and is_tp.any():
            uni_mask = is_tp & (self.rng.random(b) < self.exp_uniform_prob)
        else:
            uni_mask = np.zeros(b, dtype=bool)

        if uni_mask.any():
            u_rows = np.flatnonzero(uni_mask)
            idx_out[u_rows] = (self.rng.random(len(u_rows)) * n[u_rows]).astype(np.int32)

        need_net = ~uni_mask
        if need_net.any():
            net_rows = np.flatnonzero(need_net)
            if isinstance(obs, StructuredObs):
                obs_sub = obs.slice_rows(net_rows).to(self.device)
            else:
                obs_sub = torch.from_numpy(np.ascontiguousarray(obs[net_rows])).to(self.device)
            comps_t = torch.from_numpy(np.ascontiguousarray(comps[net_rows])).to(self.device)
            n_t = torch.from_numpy(np.ascontiguousarray(n[net_rows])).to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                if self.needs_structured and self.loops is not None:
                    logits, _, pair = self.agent(obs_sub, loops=self.loops)
                else:
                    logits, _, pair = self.agent(obs_sub)
            scores = choice_logits(logits.float(), comps_t, n_t, pair.float(), self.agent.pair_emb)

            tp_sub = is_tp[net_rows]
            tp_temp = self.exp_preview_temp if self.is_explorer else self.strong_preview_temp
            temps = np.where(tp_sub, tp_temp, self.play_temp).astype(np.float32)

            greedy_sub = temps <= 0.0
            chosen_sub = np.zeros(len(net_rows), dtype=np.int32)
            if greedy_sub.any():
                g_i = np.flatnonzero(greedy_sub)
                chosen_sub[g_i] = scores[g_i].argmax(dim=1).cpu().numpy().astype(np.int32)
            if (~greedy_sub).any():
                s_i = np.flatnonzero(~greedy_sub)
                t_tensor = torch.from_numpy(temps[s_i]).to(self.device).unsqueeze(1)
                probs = torch.softmax(scores[s_i] / t_tensor, dim=1)
                chosen_sub[s_i] = torch.multinomial(probs, 1).squeeze(1).cpu().numpy().astype(np.int32)
            idx_out[net_rows] = chosen_sub

        return idx_out, {}


def _resolve_opp_ckpt_paths(raw_specs: list[str]) -> list[Path]:
    """Expand checkpoint files or directories (e.g. `runs/.../exploiters`) into sorted `.pt` paths."""
    out: list[Path] = []
    for spec in raw_specs:
        if not spec:
            continue
        p = Path(spec)
        if p.is_dir():
            out.extend(sorted(x for x in p.glob("*.pt") if x.is_file()))
        elif p.is_file():
            out.append(p)
        else:
            raise FileNotFoundError(f"Opponent checkpoint path not found: {spec}")
    return out


def collect_bring_dataset(
    policy_ckpt: str | Path,
    *,
    opp_ckpts: list[str] | None = None,
    battles: int = 250000,
    teams: str = "vgc_mix",
    meta_frac: float = 0.55,
    mutate_frac: float = 0.35,
    pool_size: int = 8192,
    pool_chunks: int = 20,
    envs: int = 256,
    threads: int = 14,
    exp_uniform_prob: float = 0.50,
    exp_preview_temp: float = 2.0,
    strong_preview_temp: float = 0.60,
    play_temp: float = 0.35,
    seed: int = 1,
    device: str = "cuda",
    amp: bool = True,
    loops: int | None = None,
) -> dict[str, np.ndarray]:
    """Collect asymmetric Bring-6-Pick-4 outcomes via fast CTS `Arena` rollouts.

    In each battle, `exp_side` (50/50 side 0 or side 1) explores Team Preview (`50%` uniform over
    all 90 brings + `50%` high-temp policy) while `strong_side = 1 - exp_side` plays a strong sharp
    Team Preview. When `opp_ckpts` is provided, half the chunks pit `policy_ckpt` against itself
    and half rotate through `opp_ckpts` as `strong_side` (while `policy_ckpt` always pilots
    `exp_side`).
    """
    check_structured_engine()
    rng = random.Random(seed)
    dev = torch.device(device)

    main_agent, _ = load_agent(policy_ckpt, dev)
    if not getattr(main_agent, "needs_structured", False):
        raise ValueError("collect_bring_dataset requires a structured-obs Transformer checkpoint.")

    opp_paths = _resolve_opp_ckpt_paths(opp_ckpts or [])
    opp_agents: list[torch.nn.Module] = [load_agent(p, dev)[0] for p in opp_paths]
    if opp_paths:
        print(
            f"[bring-collect] loaded {len(opp_paths)} opponent checkpoints: "
            + ", ".join(p.name for p in opp_paths),
            flush=True,
        )

    # Pre-allocate compact output buffers (~127 MB for 250,000 battles)
    team_ids = np.zeros((battles, 2, TEAM_SIZE, 10), dtype=np.int16)
    team_stats = np.zeros((battles, 2, TEAM_SIZE, 5), dtype=np.int16)
    team_r05 = np.zeros((battles, 2, TEAM_SIZE, 6), dtype=np.float16)
    bring_out = np.zeros((battles, 2), dtype=np.int16)
    winner_out = np.zeros(battles, dtype=np.int8)
    exp_side_out = np.zeros(battles, dtype=np.int8)
    chunk_out = np.zeros(battles, dtype=np.int16)

    n_chunks = max(1, int(pool_chunks))
    per_chunk = max(1, math.ceil(battles / n_chunks))
    collected = 0
    draws_dropped = 0
    panics_dropped = 0
    t0 = time.time()

    for ch in range(n_chunks):
        target_ch = min(per_chunk, battles - collected)
        if target_ch <= 0:
            break
        use_opp = bool(opp_agents) and (ch % 2 == 1)
        strong_agent = opp_agents[(ch // 2) % len(opp_agents)] if use_opp else main_agent
        strong_label = opp_paths[(ch // 2) % len(opp_paths)].name if use_opp else Path(policy_ckpt).name

        p_exp = _BringCollectorPlayer(
            main_agent, dev, is_explorer=True,
            exp_uniform_prob=exp_uniform_prob, exp_preview_temp=exp_preview_temp,
            strong_preview_temp=strong_preview_temp, play_temp=play_temp,
            amp=amp, loops=loops, rng=np.random.default_rng(seed + 1000 + 2 * ch),
        )
        p_strong = _BringCollectorPlayer(
            strong_agent, dev, is_explorer=False,
            exp_uniform_prob=exp_uniform_prob, exp_preview_temp=exp_preview_temp,
            strong_preview_temp=strong_preview_temp, play_temp=play_temp,
            amp=amp, loops=loops, rng=np.random.default_rng(seed + 1001 + 2 * ch),
        )

        pool, pool_species = build_team_pool(
            teams, rng, mutate_frac=mutate_frac, pool_size=pool_size, meta_frac=meta_frac,
        )
        overrides = build_species_overrides_list(envs, pool_species, mutate_frac, rng)
        arena = Arena(
            envs,
            lambda k, pe=p_exp, ps=p_strong: (pe, ps) if (k % 2 == 0) else (ps, pe),
            rng,
            max_decisions=250,
            team_pool=pool,
            species_overrides=overrides,
            threads=threads,
            fast_rng=True,
            cts=True,
        )

        cur_ids = np.zeros((envs, 2, TEAM_SIZE, 10), dtype=np.int16)
        cur_stats = np.zeros((envs, 2, TEAM_SIZE, 5), dtype=np.int16)
        cur_r05 = np.zeros((envs, 2, TEAM_SIZE, 6), dtype=np.float16)
        cur_bring = np.full((envs, 2), -1, dtype=np.int16)
        cur_exp = np.full(envs, -1, dtype=np.int8)
        cur_ready = np.zeros((envs, 2), dtype=bool)

        ch_got = 0
        ch_t0 = time.time()
        with ExitStack() as stack:
            stack.enter_context(frozen_inference_tables(main_agent, amp=amp))
            if strong_agent is not main_agent:
                stack.enter_context(frozen_inference_tables(strong_agent, amp=amp))
            while ch_got < target_ch:
                acted, done_list = arena.round()
                for pl, rd in acted.items():
                    if rd.struct is None or len(rd.slots) == 0:
                        continue
                    tp_mask = rd.obs[:, REQUEST_STATE] == TEAM_PREVIEW
                    if not tp_mask.any():
                        continue
                    st = rd.struct
                    for k in np.flatnonzero(tp_mask):
                        slot = int(rd.slots[k])
                        b_idx = slot // 2
                        side = slot % 2
                        chosen_comp = rd.comps[k][int(rd.actions[k])]
                        oid = decode_single_preview_comp(chosen_comp, st.extra[k, :TEAM_SIZE])
                        if oid < 0 or not (st.mon_ids[k, :TEAM_SIZE, 0] > 0).all():
                            continue
                        cur_ids[b_idx, side] = st.mon_ids[k, :TEAM_SIZE]
                        cur_stats[b_idx, side] = np.rint(st.mon_feats[k, :TEAM_SIZE, MON_STAT_SLICE]).astype(np.int16)
                        cur_r05[b_idx, side] = st.extra[k, 30:66].reshape(TEAM_SIZE, 6).astype(np.float16)
                        cur_bring[b_idx, side] = oid
                        cur_ready[b_idx, side] = True
                        if pl is p_exp:
                            cur_exp[b_idx] = side

                for fin in done_list:
                    b_idx = fin.battle
                    if fin.reason == "panic":
                        panics_dropped += 1
                    elif fin.reason != "end" or fin.winner not in (0, 1):
                        draws_dropped += 1
                    elif cur_ready[b_idx, 0] and cur_ready[b_idx, 1] and cur_exp[b_idx] in (0, 1):
                        if ch_got < target_ch:
                            team_ids[collected] = cur_ids[b_idx]
                            team_stats[collected] = cur_stats[b_idx]
                            team_r05[collected] = cur_r05[b_idx]
                            bring_out[collected] = cur_bring[b_idx]
                            winner_out[collected] = int(fin.winner)
                            exp_side_out[collected] = int(cur_exp[b_idx])
                            chunk_out[collected] = ch
                            collected += 1
                            ch_got += 1
                    cur_ready[b_idx, :] = False
                    cur_bring[b_idx, :] = -1
                    cur_exp[b_idx] = -1

        dt_ch = time.time() - ch_t0
        tot_dt = time.time() - t0
        exp_wr = float((winner_out[collected - ch_got : collected] == exp_side_out[collected - ch_got : collected]).mean())
        print(
            f"[bring-collect] chunk {ch + 1:2d}/{n_chunks} (vs {strong_label:<18s}) "
            f"+{ch_got:,} ({ch_got / max(dt_ch, 1e-6):.0f} b/s) | total={collected:,}/{battles:,} "
            f"({collected / max(tot_dt, 1e-6):.0f} b/s) | exp_wr={exp_wr:.1%}",
            flush=True,
        )

    dt = time.time() - t0
    overall_exp_wr = float((winner_out[:collected] == exp_side_out[:collected]).mean()) if collected > 0 else 0.0
    print(
        f"[bring-collect] DONE: {collected:,} battles in {dt:.1f}s ({collected / max(dt, 1e-6):.1f} b/s) | "
        f"exp_wr={overall_exp_wr:.1%} | dropped draws={draws_dropped} panics={panics_dropped}",
        flush=True,
    )
    return {
        "team_ids": team_ids[:collected],
        "team_stats": team_stats[:collected],
        "team_r05": team_r05[:collected],
        "bring": bring_out[:collected],
        "winner": winner_out[:collected],
        "exp_side": exp_side_out[:collected],
        "chunk_id": chunk_out[:collected],
    }


# ---------------------------------------------------------------------------
# Supervised Training & Evaluation (`ppk-bring train`)
# ---------------------------------------------------------------------------

def _assemble_perspective(
    team_ids: torch.Tensor,
    team_stats: torch.Tensor,
    team_r05: torch.Tensor,
    side: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build strictly CTS-masked `(mon_ids [B, 12, 10], own_stats [B, 6, 5], r05 [B, 12, 6])`
    for perspective `side` (`0` or `1`)."""
    opp = 1 - side
    own_ids = team_ids[:, side]  # [B, 6, 10]
    foe_ids = torch.zeros_like(own_ids)
    foe_ids[:, :, 0] = team_ids[:, opp, :, 0]       # public species
    foe_ids[:, :, 7:10] = team_ids[:, opp, :, 7:10]  # public types
    mon_ids = torch.cat([own_ids, foe_ids], dim=1)
    own_st = team_stats[:, side].float()
    r05 = torch.cat([team_r05[:, side], team_r05[:, opp]], dim=1).float()
    return mon_ids, own_st, r05


def _batch_bring_loss(
    model: BringValueTransformer,
    team_ids: torch.Tensor,
    team_stats: torch.Tensor,
    team_r05: torch.Tensor,
    bring: torch.Tensor,
    winner: torch.Tensor,
    exp_side: torch.Tensor,
    *,
    joint_weight: float = 1.0,
    anti_weight: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute unbiased marginal BCE (strictly on `exp_side`), symmetric joint BCE (both sides),
    and gentle zero-sum antisymmetry loss in a single batched Transformer pass."""
    b = team_ids.shape[0]
    dev = team_ids.device

    mids_0, st_0, r05_0 = _assemble_perspective(team_ids, team_stats, team_r05, 0)
    mids_1, st_1, r05_1 = _assemble_perspective(team_ids, team_stats, team_r05, 1)

    base_01, valid_01 = model.encode_base_mons(
        torch.cat([mids_0, mids_1], dim=0),
        torch.cat([st_0, st_1], dim=0),
        torch.cat([r05_0, r05_1], dim=0),
    )
    base_0, base_1 = base_01[:b], base_01[b:]
    valid_0, valid_1 = valid_01[:b], valid_01[b:]

    # Gather `exp_side` perspective for unbiased marginal prediction
    e_mask = (exp_side == 1).view(b, 1, 1)
    base_exp = torch.where(e_mask, base_1, base_0)
    valid_exp = torch.where(exp_side.view(b, 1) == 1, valid_1, valid_0)
    b0 = bring[:, 0]
    b1 = bring[:, 1]
    b_exp = torch.where(exp_side == 1, b1, b0)

    r_my0 = model.outcome_roles_my[b0]
    r_opp1 = model.outcome_roles_opp[b1]
    r_my1 = model.outcome_roles_my[b1]
    r_opp0 = model.outcome_roles_opp[b0]
    r_my_exp = model.outcome_roles_my[b_exp]
    r_unk = torch.full((b, TEAM_SIZE), ROLE_THEIR_UNKNOWN, dtype=torch.long, device=dev)

    roles_j0 = torch.cat([r_my0, r_opp1], dim=1)
    roles_j1 = torch.cat([r_my1, r_opp0], dim=1)
    roles_m = torch.cat([r_my_exp, r_unk], dim=1)

    u_all = model.forward_from_base(
        torch.cat([base_0, base_1, base_exp], dim=0),
        torch.cat([valid_0, valid_1, valid_exp], dim=0),
        torch.cat([roles_j0, roles_j1, roles_m], dim=0),
    ).float()
    u_j0, u_j1, u_m = u_all.chunk(3, dim=0)

    y0 = (winner == 0).float()
    y1 = 1.0 - y0
    y_exp = (winner == exp_side).float()

    loss_m = F.binary_cross_entropy_with_logits(u_m, y_exp)
    loss_j = 0.5 * (
        F.binary_cross_entropy_with_logits(u_j0, y0)
        + F.binary_cross_entropy_with_logits(u_j1, y1)
    )
    loss_anti = ((u_j0 + u_j1) ** 2).mean()
    total = loss_m + float(joint_weight) * loss_j + float(anti_weight) * loss_anti

    with torch.no_grad():
        p_m = torch.sigmoid(u_m)
        p_j0 = torch.sigmoid(u_j0)
        p_j1 = torch.sigmoid(u_j1)
        m_acc = float(((p_m >= 0.5).float() == y_exp).float().mean().item())
        j_acc = 0.5 * float(
            (((p_j0 >= 0.5).float() == y0).float().mean() + ((p_j1 >= 0.5).float() == y1).float().mean()).item()
        )
        m_brier = float(((p_m - y_exp) ** 2).mean().item())
        anti_abs = float((u_j0 + u_j1).abs().mean().item())

    return total, {
        "loss": float(total.item()),
        "marg_bce": float(loss_m.item()),
        "joint_bce": float(loss_j.item()),
        "anti_mse": float(loss_anti.item()),
        "anti_abs": anti_abs,
        "marg_acc": m_acc,
        "joint_acc": j_acc,
        "marg_brier": m_brier,
    }


@torch.inference_mode()
def evaluate_bring(
    model: BringValueTransformer,
    data: dict[str, np.ndarray],
    indices: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 512,
    amp: bool = True,
    joint_weight: float = 1.0,
    anti_weight: float = 0.05,
    probe_spread_n: int = 128,
) -> dict[str, float]:
    """Evaluate marginal/joint BCE, accuracy, Brier, antisymmetry, and 90-bring logit spread."""
    model.eval()
    use_amp = bool(amp and device.type == "cuda" and torch.cuda.is_bf16_supported())
    acc: dict[str, float] = {}
    n_tot = 0

    for start in range(0, len(indices), batch_size):
        idx = indices[start : start + batch_size]
        bs = len(idx)
        t_ids = torch.from_numpy(data["team_ids"][idx].astype(np.int64)).to(device)
        t_st = torch.from_numpy(data["team_stats"][idx].astype(np.float32)).to(device)
        t_r05 = torch.from_numpy(data["team_r05"][idx].astype(np.float32)).to(device)
        br = torch.from_numpy(data["bring"][idx].astype(np.int64)).to(device)
        win = torch.from_numpy(data["winner"][idx].astype(np.int64)).to(device)
        ex = torch.from_numpy(data["exp_side"][idx].astype(np.int64)).to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            _, st = _batch_bring_loss(
                model, t_ids, t_st, t_r05, br, win, ex,
                joint_weight=joint_weight, anti_weight=anti_weight,
            )
        for k, v in st.items():
            acc[k] = acc.get(k, 0.0) + v * bs
        n_tot += bs

    out = {k: v / max(n_tot, 1) for k, v in acc.items()}

    # Probe average std & max-min range of predicted win prob across all 90 brings on a val slice
    n_pr = min(probe_spread_n, len(indices))
    if n_pr > 0:
        p_idx = indices[:n_pr]
        t_ids = torch.from_numpy(data["team_ids"][p_idx].astype(np.int64)).to(device)
        t_st = torch.from_numpy(data["team_stats"][p_idx].astype(np.float32)).to(device)
        t_r05 = torch.from_numpy(data["team_r05"][p_idx].astype(np.float32)).to(device)
        mids_0, st_0, r05_0 = _assemble_perspective(t_ids, t_st, t_r05, 0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            base_tok, valid_mask = model.encode_base_mons(mids_0, st_0, r05_0)
            base_exp = base_tok.unsqueeze(1).expand(n_pr, NUM_OUTCOMES, MON_ROWS, -1).reshape(n_pr * NUM_OUTCOMES, MON_ROWS, -1)
            valid_exp = valid_mask.unsqueeze(1).expand(n_pr, NUM_OUTCOMES, MON_ROWS).reshape(n_pr * NUM_OUTCOMES, MON_ROWS)
            foe_unk = torch.full((NUM_OUTCOMES, TEAM_SIZE), ROLE_THEIR_UNKNOWN, dtype=torch.long, device=device)
            roles_90 = torch.cat([model.outcome_roles_my, foe_unk], dim=1)
            roles_exp = roles_90.unsqueeze(0).expand(n_pr, NUM_OUTCOMES, MON_ROWS).reshape(n_pr * NUM_OUTCOMES, MON_ROWS)
            u90 = model._run_chunked(base_exp, valid_exp, roles_exp).float().view(n_pr, NUM_OUTCOMES)
        p90 = torch.sigmoid(u90)
        out["spread_p_std"] = float(p90.std(dim=1).mean().item())
        out["spread_p_range"] = float((p90.max(dim=1).values - p90.min(dim=1).values).mean().item())
        out["spread_u_std"] = float(u90.std(dim=1).mean().item())
    return out


def _split_train_val(
    data: dict[str, np.ndarray],
    val_frac: float,
    np_rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Split battles cleanly into train/val: holds out the final `chunk_id`s when >= 6 chunks exist
    (testing fresh team-pool generalization) and otherwise does a random battle split."""
    n = len(data["winner"])
    chunks = data.get("chunk_id")
    if chunks is not None:
        uniq_c = np.unique(chunks)
        if len(uniq_c) >= 6:
            # Hold out an even number of final chunks (>= 2) when opponent rotation is active
            n_val_c = max(2, int(round(len(uniq_c) * val_frac)))
            if n_val_c % 2 == 1 and n_val_c + 1 < len(uniq_c):
                n_val_c += 1
            n_val_c = min(n_val_c, len(uniq_c) - 1)
            val_c = uniq_c[-n_val_c:]
            val_mask = np.isin(chunks, val_c)
            tr_idx = np.flatnonzero(~val_mask)
            va_idx = np.flatnonzero(val_mask)
            if len(tr_idx) > 0 and len(va_idx) > 0:
                return tr_idx, va_idx, f"chunk-holdout({val_c.tolist()})"
    perm = np_rng.permutation(n)
    n_val = max(1, int(round(n * val_frac)))
    va_idx = perm[:n_val]
    tr_idx = perm[n_val:] if n_val < n else perm
    return tr_idx, va_idx, "random-battle"


def train_bring_model(
    data: dict[str, np.ndarray],
    out_dir: Path,
    *,
    cfg: BringConfig | None = None,
    epochs: int = 20,
    batch_size: int = 512,
    lr: float = 3e-4,
    weight_decay: float = 2e-2,
    joint_weight: float = 1.0,
    anti_weight: float = 0.05,
    val_frac: float = 0.10,
    seed: int = 1,
    device: str = "cuda",
    amp: bool = True,
    source_ckpt: str = "",
) -> Path:
    """Train a `BringValueTransformer` on collected CTS battles and save `out_dir/best.pt`."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)

    train_idx, val_idx, split_desc = _split_train_val(data, val_frac, np_rng)
    model = BringValueTransformer(cfg or BringConfig()).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[bring-train] {n_params:,} params | split={split_desc} | "
        f"train={len(train_idx):,} val={len(val_idx):,} | "
        f"d={model.config.d_model} L={model.config.n_layers} H={model.config.n_heads} "
        f"drop={model.config.dropout:.2f}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * math.ceil(len(train_idx) / batch_size))
    warmup_steps = max(1, min(200, total_steps // 10))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    use_amp = bool(amp and dev.type == "cuda" and torch.cuda.is_bf16_supported())

    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best.pt"
    best_score = float("inf")
    history: list[dict[str, Any]] = []

    for ep in range(1, epochs + 1):
        model.train()
        order = np_rng.permutation(train_idx)
        tr_loss = tr_m = tr_j = 0.0
        tr_steps = 0
        t0 = time.time()

        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            t_ids = torch.from_numpy(data["team_ids"][idx].astype(np.int64)).to(dev)
            t_st = torch.from_numpy(data["team_stats"][idx].astype(np.float32)).to(dev)
            t_r05 = torch.from_numpy(data["team_r05"][idx].astype(np.float32)).to(dev)
            br = torch.from_numpy(data["bring"][idx].astype(np.int64)).to(dev)
            win = torch.from_numpy(data["winner"][idx].astype(np.int64)).to(dev)
            ex = torch.from_numpy(data["exp_side"][idx].astype(np.int64)).to(dev)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss, st = _batch_bring_loss(
                    model, t_ids, t_st, t_r05, br, win, ex,
                    joint_weight=joint_weight, anti_weight=anti_weight,
                )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_loss += st["loss"]
            tr_m += st["marg_bce"]
            tr_j += st["joint_bce"]
            tr_steps += 1

        val_st = evaluate_bring(
            model, data, val_idx, dev,
            batch_size=batch_size, amp=amp,
            joint_weight=joint_weight, anti_weight=anti_weight,
        )
        dt = time.time() - t0
        # Selection score balances marginal BCE (primary) and joint BCE (for Nash solving)
        sel_score = val_st["marg_bce"] + 0.5 * val_st["joint_bce"]
        rec = {
            "epoch": ep,
            "train_loss": tr_loss / max(tr_steps, 1),
            "train_marg_bce": tr_m / max(tr_steps, 1),
            "train_joint_bce": tr_j / max(tr_steps, 1),
            "sel_score": sel_score,
            **{f"val_{k}": v for k, v in val_st.items()},
            "sec": round(dt, 1),
        }
        history.append(rec)
        is_best = sel_score < best_score
        if is_best:
            best_score = sel_score
            save_bring_model(
                best_path,
                model,
                epoch=ep,
                val_metrics=val_st,
                source_ckpt=source_ckpt,
                train_battles=int(len(train_idx)),
                val_battles=int(len(val_idx)),
                engine_commit=engine_commit(),
            )
        star = " *BEST*" if is_best else ""
        print(
            f"  ep {ep:2d}/{epochs} ({dt:4.1f}s) | "
            f"tr_m={rec['train_marg_bce']:.4f} tr_j={rec['train_joint_bce']:.4f} | "
            f"val_m={val_st['marg_bce']:.4f} ({val_st['marg_acc']:.1%}) "
            f"val_j={val_st['joint_bce']:.4f} ({val_st['joint_acc']:.1%}) "
            f"brier={val_st['marg_brier']:.4f} anti={val_st['anti_abs']:.3f} "
            f"spread={val_st.get('spread_p_range', 0.0):.1%}{star}",
            flush=True,
        )

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[bring-train] saved best BringValueTransformer -> {best_path} (best sel_score={best_score:.4f})", flush=True)
    return best_path


# ---------------------------------------------------------------------------
# CLI (`ppk-bring collect` / `ppk-bring train`)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Collect and train CTS BringValueTransformer (`ppk-bring`)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="Collect asymmetric CTS Bring-6-Pick-4 battle outcomes")
    c.add_argument("policy_ckpt", help="Main structured policy checkpoint (pilots Turn 1+ and explorer)")
    c.add_argument("--opp-ckpts", nargs="*", default=[], help="Optional extra opponent checkpoints/dirs for strong side diversity")
    c.add_argument("--out", required=True, help="Output `.pt` dataset path")
    c.add_argument("--battles", type=int, default=250000)
    c.add_argument("--teams", default="vgc_mix")
    c.add_argument("--meta-frac", type=float, default=0.55)
    c.add_argument("--mutate-frac", type=float, default=0.35)
    c.add_argument("--pool-size", type=int, default=8192)
    c.add_argument("--pool-chunks", type=int, default=20)
    c.add_argument("--envs", type=int, default=256)
    c.add_argument("--threads", type=int, default=14)
    c.add_argument("--exp-uniform-prob", type=float, default=0.50)
    c.add_argument("--exp-preview-temp", type=float, default=2.0)
    c.add_argument("--strong-preview-temp", type=float, default=0.60)
    c.add_argument("--play-temp", type=float, default=0.35)
    c.add_argument("--loops", type=int, default=0)
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    c.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)

    t = sub.add_parser("train", help="Train BringValueTransformer from a collected `.pt` dataset")
    t.add_argument("dataset", help="Path to `.pt` dataset saved by `ppk-bring collect`")
    t.add_argument("--out-dir", required=True, help="Output run directory (saves `best.pt` and `history.json`)")
    t.add_argument("--d-model", type=int, default=256)
    t.add_argument("--n-heads", type=int, default=8)
    t.add_argument("--n-layers", type=int, default=4)
    t.add_argument("--dropout", type=float, default=0.15)
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--batch-size", type=int, default=512)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--weight-decay", type=float, default=2e-2)
    t.add_argument("--joint-weight", type=float, default=1.0)
    t.add_argument("--anti-weight", type=float, default=0.05)
    t.add_argument("--val-frac", type=float, default=0.10)
    t.add_argument("--seed", type=int, default=1)
    t.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    t.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)

    args = ap.parse_args()
    if args.cmd == "collect":
        data = collect_bring_dataset(
            args.policy_ckpt,
            opp_ckpts=args.opp_ckpts,
            battles=args.battles,
            teams=args.teams,
            meta_frac=args.meta_frac,
            mutate_frac=args.mutate_frac,
            pool_size=args.pool_size,
            pool_chunks=args.pool_chunks,
            envs=args.envs,
            threads=args.threads,
            exp_uniform_prob=args.exp_uniform_prob,
            exp_preview_temp=args.exp_preview_temp,
            strong_preview_temp=args.strong_preview_temp,
            play_temp=args.play_temp,
            seed=args.seed,
            device=args.device,
            amp=args.amp,
            loops=args.loops or None,
        )
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "data": data,
                "source_ckpt": str(args.policy_ckpt),
                "opp_ckpts": list(args.opp_ckpts or []),
                "teams": args.teams,
                "meta_frac": args.meta_frac,
                "mutate_frac": args.mutate_frac,
                "engine_commit": engine_commit(),
            },
            out_p,
            pickle_protocol=4,
        )
        size_mb = out_p.stat().st_size / (1024 * 1024)
        print(f"[bring-collect] saved dataset -> {out_p} ({size_mb:.1f} MB)", flush=True)
    elif args.cmd == "train":
        blob = torch.load(args.dataset, map_location="cpu", weights_only=False)
        cfg = BringConfig(
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            dropout=args.dropout,
        )
        train_bring_model(
            blob["data"],
            Path(args.out_dir),
            cfg=cfg,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            joint_weight=args.joint_weight,
            anti_weight=args.anti_weight,
            val_frac=args.val_frac,
            seed=args.seed,
            device=args.device,
            amp=args.amp,
            source_ckpt=str(blob.get("source_ckpt", "")),
        )


if __name__ == "__main__":
    main()
