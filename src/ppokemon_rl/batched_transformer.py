"""Explicit batched `(K, B, ...)` forward for `LoopedEntityTransformer` League inference.

Replaces eager `torch.func.vmap` over stacked League snapshot weights with direct
`torch.bmm` / offset-`F.embedding` / fused `F.scaled_dot_product_attention` operations:
- Zero functorch/vmap dispatch overhead in eager mode (Windows & Linux).
- Compiles cleanly on CUDA Linux with `torch.compile(..., dynamic=None)` using static
  `K`-buckets + `mark_static(K)` + `mark_dynamic(B)` (avoiding `dynamic=True` SymInt
  duck-sizing crashes in PyTorch Inductor SDPA lowering).
- Only requires inference-active parameters (omits `aux.*`, `pair_emb`, and precomputed
  `move_enc`/`movepool_gate`/`ability_gate`/`target_emb` weights).
"""

from __future__ import annotations

import importlib.util
import math
from typing import Any

import ppk_py
import torch
from torch.nn import functional as F

from .features import TEAM_SIZE, symlog
from .structured import HISTORY_LEN, MON_ITEM_GONE_COL, MON_MEGA_COL, MON_ROWS, MON_STAT_SLICE
from .transformer import COND_VOCAB, EVENT_KINDS, LoopedEntityTransformer
from .value_loss import expected_value_from_logits

_K_BUCKETS: tuple[int, ...] = (2, 4, 8, 12, 16, 20, 24, 32, 40, 48, 64)


def bucket_k(k: int) -> int:
    """Round snapshot count `k >= 2` up to a small static bucket to cap Inductor recompiles."""
    if k <= 1:
        return k
    for b in _K_BUCKETS:
        if k <= b:
            return b
    return ((k + 7) // 8) * 8


def _blinear(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
    """Batched linear over leading snapshot axis `K`: `x [K, ..., I]`, `w [K, O, I]`."""
    k = x.shape[0]
    mid = x.shape[1:-1]
    x2 = x.reshape(k, -1, x.shape[-1])
    if x2.dtype != w.dtype and not torch.is_autocast_enabled():
        x2 = x2.to(w.dtype)
    y = torch.bmm(x2, w.transpose(1, 2))
    if b is not None:
        y = y + b.to(y.dtype).unsqueeze(1)
    return y.reshape(k, *mid, w.shape[1])


def _bembed(idx: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Batched embedding lookup over leading snapshot axis `K`: `idx [K, ...]`, `w [K, V, D]`."""
    k, v, d = w.shape
    idx_l = idx.long()
    off = torch.arange(k, device=idx_l.device, dtype=torch.long).reshape(
        (k,) + (1,) * (idx_l.ndim - 1)
    ) * v
    return F.embedding(idx_l + off, w.reshape(k * v, d))


def _brmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Batched RMSNorm over last dim `D` with per-snapshot weight `w [K, D]`."""
    d = x.shape[-1]
    y = F.rms_norm(x, (d,), None, eps)
    return y * w.to(y.dtype).reshape((x.shape[0],) + (1,) * (x.ndim - 2) + (d,))


def _bproj_weight(
    p: dict[str, torch.Tensor],
    prefix: str,
    loop_idx: int | None,
    loop_rank: int,
    n_loops: int,
    lora_scale: float,
) -> torch.Tensor:
    w = p[f"{prefix}.weight"]
    if loop_rank <= 0 or loop_idx is None:
        return w
    kk = min(int(loop_idx), n_loops - 1)
    m = p[f"{prefix}.loop_mix"][:, kk]
    la = p[f"{prefix}.lora_a"]
    lb = p[f"{prefix}.lora_b"]
    delta = torch.einsum("kl,klor,klri->koi", m, lb, la) * lora_scale
    return w + delta.to(w.dtype)


def _bblock(
    x: torch.Tensor,
    valid: torch.Tensor,
    p: dict[str, torch.Tensor],
    prefix: str,
    *,
    n_heads: int,
    head_dim: int,
    scale: float,
    loop_idx: int | None = None,
    loop_rank: int = 0,
    n_loops: int = 1,
    lora_scale: float = 1.0,
    q_len: int | None = None,
) -> torch.Tensor:
    """Explicit batched `TransformerBlock.forward` on `x [K, B, T, D]`."""
    k, b, t, d = x.shape
    h = _brmsnorm(x, p[f"{prefix}.norm1.weight"])
    w_qkv = _bproj_weight(p, f"{prefix}.qkv", loop_idx, loop_rank, n_loops, lora_scale)
    qkv = _blinear(h, w_qkv).reshape(k, b, t, 3, n_heads, head_dim)
    q, kk, v = qkv.unbind(dim=3)  # each [K, B, T, H, Dh]
    pruned = q_len is not None and q_len < t
    tq = q_len if pruned else t
    if pruned:
        q = q[:, :, :tq]
        x = x[:, :, :tq]
    q = _brmsnorm(q, p[f"{prefix}.q_norm.weight"]).transpose(2, 3)  # [K, B, H, Tq, Dh]
    kk = _brmsnorm(kk, p[f"{prefix}.k_norm.weight"]).transpose(2, 3)  # [K, B, H, T, Dh]
    v = v.transpose(2, 3)

    # Collapse (K, B) into batch axis for one fused SDPA call.
    kb = k * b
    out = F.scaled_dot_product_attention(
        q.reshape(kb, n_heads, tq, head_dim),
        kk.reshape(kb, n_heads, t, head_dim),
        v.reshape(kb, n_heads, t, head_dim),
        attn_mask=valid.reshape(kb, 1, 1, t),
        scale=scale,
    )
    out = out.reshape(k, b, n_heads, tq, head_dim).transpose(2, 3).reshape(k, b, tq, d)
    w_out = _bproj_weight(p, f"{prefix}.out_proj", loop_idx, loop_rank, n_loops, lora_scale)
    x = x + _blinear(out, w_out)

    h2 = _brmsnorm(x, p[f"{prefix}.norm2.weight"])
    w12 = _bproj_weight(p, f"{prefix}.ffn.w12", loop_idx, loop_rank, n_loops, lora_scale)
    w3 = _bproj_weight(p, f"{prefix}.ffn.w3", loop_idx, loop_rank, n_loops, lora_scale)
    a_g, b_g = _blinear(h2, w12).chunk(2, dim=-1)
    y = F.silu(a_g) * b_g
    return x + _blinear(y, w3)


def _bmlp_norm(x: torch.Tensor, p: dict[str, torch.Tensor], prefix: str) -> torch.Tensor:
    """`Linear -> RMSNorm -> SiLU -> Linear` sequential block (field/mon/movepool/world/hist)."""
    h = _blinear(x, p[f"{prefix}.0.weight"], p[f"{prefix}.0.bias"])
    h = F.silu(_brmsnorm(h, p[f"{prefix}.1.weight"]))
    return _blinear(h, p[f"{prefix}.3.weight"], p[f"{prefix}.3.bias"])


def _bmlp_silu(x: torch.Tensor, p: dict[str, torch.Tensor], prefix: str) -> torch.Tensor:
    """`Linear -> SiLU -> Linear` sequential block (move_query/switch/preview/value)."""
    h = F.silu(_blinear(x, p[f"{prefix}.0.weight"], p[f"{prefix}.0.bias"]))
    return _blinear(h, p[f"{prefix}.2.weight"], p[f"{prefix}.2.bias"])


def required_param_keys(model: LoopedEntityTransformer) -> tuple[str, ...]:
    """Ordered tuple of inference-active parameter keys needed by `BatchedTransformerRunner`
    (excludes `aux.*`, `pair_emb.*`, and weights already folded into `static_tables`)."""
    skip_prefixes = ("aux.", "move_enc.", "movepool_gate.", "ability_gate.", "target_emb.", "pair_emb.")
    return tuple(k for k, _ in model.named_parameters() if not k.startswith(skip_prefixes))


class BatchedTransformerRunner:
    """Explicit `(K, B, ...)` batched inference runner for a `League` `LoopedEntityTransformer` bucket."""

    def __init__(
        self,
        sample_model: LoopedEntityTransformer,
        buffers: dict[str, torch.Tensor],
        *,
        has_movepool_tables: bool,
        device: torch.device,
        amp: bool,
        compile_enabled: bool = True,
    ) -> None:
        c = sample_model.config
        self.cfg = c
        self.d_model = int(c.d_model)
        self.n_heads = int(c.n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.attn_scale = 1.0 / math.sqrt(self.head_dim)
        self.target_scale = 1.0 / math.sqrt(self.d_model)
        self.n_pre = int(c.prelude_layers)
        self.n_core = int(c.core_layers)
        self.n_post = int(c.postlude_layers)
        self.n_loops = int(c.loops)
        self.max_loops = int(c.max_loops)
        self.inj_mode = str(c.inj_mode)
        self.loop_rank = int(c.loop_rank)
        self.lora_scale = 1.0 / math.sqrt(self.loop_rank) if self.loop_rank > 0 else 1.0
        self.species_mode = str(getattr(c, "species_mode", "legacy"))
        self.hide_species = bool(getattr(c, "hide_species", False))
        self.has_movepool = bool(has_movepool_tables and sample_model.movepool_proj is not None and not self.hide_species)
        self.has_world_stats = bool(sample_model.world_stat_proj is not None)
        self.has_pair = bool(sample_model.pair_gate is not None)
        self.value_mode = str(getattr(c, "value_mode", "scalar"))
        self.event_age_emb = bool(getattr(c, "event_age_emb", False))

        self.param_keys = required_param_keys(sample_model)
        self.n_tables = 4 if has_movepool_tables else 1

        # Static shared buffers (identical across all snapshots in this bucket)
        self.species_feat = buffers["species_feat"]
        self.field_num_cols = buffers["field_num_cols"]
        self.recency_idx = buffers["recency_idx"]
        self.weight_only_mask = buffers.get("weight_only_mask")
        self.has_legal_mega = buffers.get("has_legal_mega")
        self.value_bin_centers = buffers.get("value_bin_centers")

        self.n_species = int(self.species_feat.shape[0])
        self.n_items = int(sample_model.item_emb.num_embeddings)
        self.n_abilities = int(sample_model.ability_emb.num_embeddings)
        self.n_types = int(sample_model.type_emb.num_embeddings)
        self.n_species_emb = int(sample_model.species_emb.num_embeddings)
        self.n_moves = int(ppk_py.MOVE_VOCAB)

        self.device = device
        self.amp = amp
        self._compiled_fn: Any = None
        if compile_enabled and device.type == "cuda" and importlib.util.find_spec("triton") is not None:
            torch._dynamo.config.recompile_limit = max(64, int(torch._dynamo.config.recompile_limit))
            torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
            # `dynamic=None` + explicit `mark_static(K)` / `mark_dynamic(B)` avoids Inductor SDPA duck-size crashes.
            self._compiled_fn = torch.compile(self._forward_flat, dynamic=None)

    @property
    def is_compiled(self) -> bool:
        return self._compiled_fn is not None

    def _forward_flat(
        self,
        field: torch.Tensor,
        mon_ids: torch.Tensor,
        mon_feats: torch.Tensor,
        history: torch.Tensor,
        extra: torch.Tensor,
        *tables_and_params: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_t = self.n_tables
        mv_table = tables_and_params[0]
        if n_t == 4:
            sp_mv_bag = tables_and_params[1]
            sp_ab_bag = tables_and_params[2]
            sp_mega_bag = tables_and_params[3]
        else:
            sp_mv_bag = sp_ab_bag = sp_mega_bag = None
        p = dict(zip(self.param_keys, tables_and_params[n_t:]))

        k, b = field.shape[0], field.shape[1]
        dev = field.device
        d = self.d_model

        # 1. Field token [K, B, 1, D]
        w_id = field[..., 1].long().clamp(0, COND_VOCAB - 1)
        t_id = field[..., 3].long().clamp(0, COND_VOCAB - 1)
        f_num = symlog(field[..., self.field_num_cols])
        req_flags = extra[..., 14:30]
        cond_w = p["cond_emb.weight"]
        f_in = torch.cat([f_num, _bembed(w_id, cond_w), _bembed(t_id, cond_w), req_flags], dim=-1)
        tok_type = p["token_type_emb.weight"]  # [K, 3, D]
        f_tok = _bmlp_norm(f_in, p, "field_proj").unsqueeze(2)
        f_tok = f_tok + tok_type[:, 0].to(f_tok.dtype)[:, None, None, :]

        # 2. Pokémon tokens [K, B, 12, D]
        sp_id = mon_ids[..., 0].clamp(0, self.n_species - 1)
        it_id = mon_ids[..., 1].clamp(0, self.n_items - 1)
        ab_id = mon_ids[..., 2].clamp(0, self.n_abilities - 1)
        mv_ids = mon_ids[..., 3:7].clamp(0, mv_table.shape[1] - 1)  # [K, B, 12, 4]
        ty_ids = mon_ids[..., 7:10].clamp(0, self.n_types - 1)  # [K, B, 12, 3]

        mv_vecs = _bembed(mv_ids, mv_table).flatten(-2)  # [K, B, 12, 4*mv_dim]
        ty_vec = _bembed(ty_ids, p["type_emb.weight"]).sum(dim=-2)  # [K, B, 12, e_dim]
        r05_bs = extra[..., 30:102].reshape(k, b, MON_ROWS, 6)

        if self.has_world_stats:
            foe_world = mon_feats[:, :, 6:12, MON_STAT_SLICE]
            has_world = (foe_world.abs().sum(dim=-1, keepdim=True) > 0.5).to(mon_feats.dtype)
            mf_clean = mon_feats.clone()
            mf_clean[:, :, 6:12, MON_STAT_SLICE] = 0.0
            mf_scaled = symlog(mf_clean)
        else:
            foe_world = has_world = None
            mf_scaled = symlog(mon_feats)

        if self.hide_species:
            sp_vec = torch.zeros((k, b, MON_ROWS, 32), device=dev, dtype=ty_vec.dtype)
            sp_feat = torch.zeros((k, b, MON_ROWS, self.species_feat.shape[-1]), device=dev, dtype=ty_vec.dtype)
        elif self.species_mode in ("none", "movepool"):
            sp_vec = torch.zeros((k, b, MON_ROWS, 32), device=dev, dtype=ty_vec.dtype)
            assert self.weight_only_mask is not None
            sp_feat = self.species_feat[sp_id] * self.weight_only_mask
        else:
            sp_vec = _bembed(sp_id, p["species_emb.weight"])
            sp_feat = self.species_feat[sp_id]

        mon_raw = torch.cat([
            sp_vec,
            _bembed(it_id, p["item_emb.weight"]),
            _bembed(ab_id, p["ability_emb.weight"]),
            ty_vec,
            mv_vecs,
            sp_feat,
            r05_bs,
            mf_scaled,
        ], dim=-1)
        m_tok = _bmlp_norm(mon_raw, p, "mon_proj")

        if self.has_movepool:
            assert sp_mv_bag is not None and sp_ab_bag is not None and sp_mega_bag is not None
            assert self.has_legal_mega is not None
            foe_sp = sp_id[:, :, 6:12]  # [K, B, 6]
            unrev_mv_frac = (mv_ids[:, :, 6:12] == 0).to(m_tok.dtype).mean(dim=-1, keepdim=True)
            unrev_ab = (ab_id[:, :, 6:12] == 0).to(m_tok.dtype).unsqueeze(-1)
            unrev_it = (
                (it_id[:, :, 6:12] == 0)
                & (mon_feats[:, :, 6:12, MON_MEGA_COL] < 0.5)
                & (mon_feats[:, :, 6:12, MON_ITEM_GONE_COL] < 0.5)
            ).to(m_tok.dtype).unsqueeze(-1)

            foe_mv_bag = _bembed(foe_sp, sp_mv_bag).to(m_tok.dtype) * unrev_mv_frac
            foe_ab_bag = _bembed(foe_sp, sp_ab_bag).to(m_tok.dtype) * unrev_ab
            foe_mega_bag = _bembed(foe_sp, sp_mega_bag).to(m_tok.dtype) * unrev_it
            foe_can_mega = self.has_legal_mega[foe_sp].to(m_tok.dtype) * unrev_it
            has_any_unrev = ((unrev_mv_frac + unrev_ab + unrev_it) > 0.0).to(m_tok.dtype)

            mp_in = torch.cat([
                foe_mv_bag, foe_ab_bag, foe_mega_bag, foe_can_mega, unrev_mv_frac, unrev_ab,
            ], dim=-1)
            mp_delta = _bmlp_norm(mp_in, p, "movepool_proj") * has_any_unrev
            m_tok = torch.cat([m_tok[:, :, :6], m_tok[:, :, 6:12] + mp_delta], dim=2)

        if self.has_world_stats:
            assert foe_world is not None and has_world is not None
            foe_bs = torch.where(
                r05_bs[:, :, 6:12, 1:6] > 0.05,
                r05_bs[:, :, 6:12, 1:6],
                self.species_feat[sp_id[:, :, 6:12], 1:6],
            )
            foe_base_l50 = foe_bs * 100.0 + 20.0
            w_feat = torch.cat([
                symlog(foe_world),
                foe_world / 100.0,
                (foe_world - foe_base_l50) / 50.0,
            ], dim=-1)
            w_delta = _bmlp_norm(w_feat, p, "world_stat_proj")
            w_delta = w_delta * has_world.to(w_delta.dtype)
            m_tok = torch.cat([m_tok[:, :, :6], m_tok[:, :, 6:12] + w_delta], dim=2)

        mon_valid = mon_feats[..., 1] > 0.5  # [K, B, 12]
        m_tok = (m_tok + tok_type[:, 1].to(m_tok.dtype)[:, None, None, :]) * mon_valid.unsqueeze(-1).to(m_tok.dtype)

        # 3. History tokens [K, B, 16, D]
        h_kind = history[..., 0].clamp(0, EVENT_KINDS - 1)
        h_valid = h_kind > 0
        h_side = history[..., 1].clamp(0, 2)
        h_actor = history[..., 2]
        h_target = history[..., 3]
        h_arg = history[..., 4]

        actor_ok = (h_actor >= 0) & (h_actor < MON_ROWS)
        target_ok = (h_target >= 0) & (h_target < MON_ROWS)
        actor_idx = h_actor.clamp(0, MON_ROWS - 1).unsqueeze(-1).expand(-1, -1, -1, d)
        target_idx = h_target.clamp(0, MON_ROWS - 1).unsqueeze(-1).expand(-1, -1, -1, d)
        actor_emb = _blinear(torch.gather(m_tok, 2, actor_idx), p["event_mon_proj.weight"]) * actor_ok.unsqueeze(-1).to(m_tok.dtype)
        target_emb = _blinear(torch.gather(m_tok, 2, target_idx), p["event_tgt_proj.weight"]) * target_ok.unsqueeze(-1).to(m_tok.dtype)

        arg_mv_id = torch.where(h_kind == 1, h_arg.clamp(0, mv_table.shape[1] - 1), 0)
        arg_mv = _bembed(arg_mv_id, mv_table)
        if self.hide_species or self.species_mode in ("none", "movepool"):
            arg_sp = torch.zeros((k, b, HISTORY_LEN, 32), device=dev, dtype=ty_vec.dtype)
        else:
            arg_sp = _bembed(torch.where(h_kind == 4, h_arg.clamp(0, self.n_species_emb - 1), 0), p["species_emb.weight"])
        arg_it = _bembed(torch.where(h_kind == 10, h_arg.clamp(0, self.n_items - 1), 0), p["item_emb.weight"])
        arg_ab = _bembed(torch.where(h_kind == 11, h_arg.clamp(0, self.n_abilities - 1), 0), p["ability_emb.weight"])
        is_cond = (h_kind >= 5) & (h_kind <= 9)
        arg_cd = _bembed(torch.where(is_cond, h_arg.clamp(0, COND_VOCAB - 1), 0), cond_w)
        arg_other = arg_it + arg_ab + arg_cd

        if self.event_age_emb:
            n_valid = h_valid.sum(dim=-1, keepdim=True)  # [K, B, 1]
            age_idx = (n_valid - 1 - self.recency_idx.view(1, 1, -1)).clamp(0, HISTORY_LEN - 1)  # [K, B, 16]
            rec = _bembed(age_idx, p["event_recency_emb.weight"])  # [K, B, 16, e_dim]
        else:
            rec = p["event_recency_emb.weight"][:, self.recency_idx].unsqueeze(1).expand(-1, b, -1, -1)
        h_raw = torch.cat([
            _bembed(h_kind, p["event_kind_emb.weight"]),
            _bembed(h_side, p["event_side_emb.weight"]),
            rec,
            actor_emb,
            target_emb,
            arg_mv,
            arg_sp,
            arg_other,
        ], dim=-1)
        h_tok = (_bmlp_norm(h_raw, p, "hist_proj") + tok_type[:, 2].to(m_tok.dtype)[:, None, None, :]) * h_valid.unsqueeze(-1).to(m_tok.dtype)

        tokens = torch.cat([f_tok, m_tok, h_tok], dim=2)  # [K, B, 29, D]
        valid = torch.cat([torch.ones((k, b, 1), dtype=torch.bool, device=dev), mon_valid, h_valid], dim=2)
        foe_active = mon_feats[:, :, 6:12, 2:4] > 0.5  # [K, B, 6, 2]

        # 4. Backbone (prelude -> looped core -> postlude) with exact :13 final-block pruning
        entity_q = 1 + MON_ROWS
        has_post = self.n_post > 0
        has_core = self.n_core > 0 and self.n_loops > 0
        blk_kw = {"n_heads": self.n_heads, "head_dim": self.head_dim, "scale": self.attn_scale}

        x0 = tokens
        for bi in range(self.n_pre):
            ql = entity_q if (not has_core and not has_post and bi == self.n_pre - 1) else None
            x0 = _bblock(x0, valid, p, f"prelude.{bi}", q_len=ql, **blk_kw)

        step_w = p["step_emb.weight"]  # [K, max_loops, D]
        if self.inj_mode == "norm_gate":
            x0_n = _brmsnorm(x0, p["inj_norm_x.weight"])
            h = x0
            for lk in range(self.n_loops):
                step = step_w[:, min(lk, self.max_loops - 1)].to(x0_n.dtype)[:, None, None, :]
                if lk == 0:
                    h = x0_n + step
                else:
                    h_n = _brmsnorm(h, p["inj_norm_h.weight"])
                    g_dn = _blinear(torch.cat([x0_n, h_n], dim=-1), p["inj_gate_down.weight"])
                    gate = torch.sigmoid(_blinear(g_dn, p["inj_gate_up.weight"], p["inj_gate_up.bias"]))
                    h = gate * x0_n + (1.0 - gate) * h_n + step
                for bi in range(self.n_core):
                    ql = entity_q if (not has_post and lk == self.n_loops - 1 and bi == self.n_core - 1) else None
                    h = _bblock(
                        h, valid, p, f"core.{bi}",
                        loop_idx=lk, loop_rank=self.loop_rank, n_loops=self.n_loops,
                        lora_scale=self.lora_scale, q_len=ql, **blk_kw,
                    )
        else:
            h = x0
            inj = _blinear(x0, p["inj_proj.weight"])
            for lk in range(self.n_loops):
                step = step_w[:, min(lk, self.max_loops - 1)].to(h.dtype)[:, None, None, :]
                h = _brmsnorm(h + inj + step, p["inj_norm.weight"])
                for bi in range(self.n_core):
                    ql = entity_q if (not has_post and lk == self.n_loops - 1 and bi == self.n_core - 1) else None
                    h = _bblock(
                        h, valid, p, f"core.{bi}",
                        loop_idx=lk, loop_rank=self.loop_rank, n_loops=self.n_loops,
                        lora_scale=self.lora_scale, q_len=ql, **blk_kw,
                    )

        for bi in range(self.n_post):
            ql = entity_q if bi == self.n_post - 1 else None
            h = _bblock(h, valid, p, f"postlude.{bi}", q_len=ql, **blk_kw)

        h = _brmsnorm(h, p["final_norm.weight"])

        # 5. Entity-conditioned policy, value & pair heads
        h_field = h[:, :, 0]        # [K, B, D]
        h_own_team = h[:, :, 1:7]   # [K, B, 6, D]
        h_foe = h[:, :, 7:13]       # [K, B, 6, D]

        own_slot_idx = extra[..., 0:6].long().clamp(0, TEAM_SIZE - 1).unsqueeze(-1).expand(-1, -1, -1, d)
        h_own_live = torch.gather(h_own_team, 2, own_slot_idx)  # [K, B, 6, D]

        h_act0, h_act1 = h_own_live[:, :, 0], h_own_live[:, :, 1]
        h_foe0 = (h_foe * foe_active[..., 0:1].to(h.dtype)).sum(dim=2)
        h_foe1 = (h_foe * foe_active[..., 1:2].to(h.dtype)).sum(dim=2)
        h_targets = torch.stack([h_field, h_act1, h_act0, h_foe0, h_foe1], dim=2)  # [K, B, 5, D]
        k_targets = _blinear(h_targets, p["target_key.weight"])  # [K, B, 5, D]

        req_moves = extra[..., 6:14].long().reshape(k, b, 2, 4).clamp(0, mv_table.shape[1] - 1)
        req_mv_emb = _bembed(req_moves, mv_table)  # [K, B, 2, 4, mv_dim]
        tgt_bias = p["target_bias"].to(h.dtype)[:, None, None, :]  # [K, 1, 1, 5]

        slot_logits_list = []
        for s_idx, h_act in enumerate((h_act0, h_act1)):
            h_act_exp = h_act.unsqueeze(2).expand(-1, -1, 4, -1)
            h_fld_exp = h_field.unsqueeze(2).expand(-1, -1, 4, -1)
            q_mv = _bmlp_silu(torch.cat([h_act_exp, h_fld_exp, req_mv_emb[:, :, s_idx]], dim=-1), p, "move_query")
            base_mg = _blinear(q_mv, p["move_base.weight"], p["move_base.bias"])  # [K, B, 4, 2]
            tgt_scores = torch.matmul(q_mv, k_targets.transpose(-2, -1)) * self.target_scale + tgt_bias  # [K, B, 4, 5]
            mv_logits = (tgt_scores.unsqueeze(-1) + base_mg.unsqueeze(3)).reshape(k, b, 40)

            sw_in = torch.cat([
                h_act.unsqueeze(2).expand(-1, -1, TEAM_SIZE, -1),
                h_own_live,
                h_field.unsqueeze(2).expand(-1, -1, TEAM_SIZE, -1),
            ], dim=-1)
            sw_logits = _bmlp_silu(sw_in, p, "switch_head").squeeze(-1)  # [K, B, 6]

            ps_logit = _blinear(torch.cat([h_act, h_field], dim=-1), p["pass_head.weight"], p["pass_head.bias"])
            slot_logits_list.append(torch.cat([mv_logits, sw_logits, ps_logit], dim=-1))

        pv_in = torch.cat([h_own_live, h_field.unsqueeze(2).expand(-1, -1, TEAM_SIZE, -1)], dim=-1)
        pv_logits = _bmlp_silu(pv_in, p, "preview_head").reshape(k, b, TEAM_SIZE * 4)

        logits = torch.cat([slot_logits_list[0], slot_logits_list[1], pv_logits], dim=-1)
        logits = F.pad(logits, (0, 1))  # NULL slot 118 = 0

        own_mask = mon_valid[:, :, 0:6].to(h.dtype).unsqueeze(-1)
        own_pool = (h_own_team * own_mask).sum(dim=2) / own_mask.sum(dim=2).clamp(min=1.0)
        foe_mask = mon_valid[:, :, 6:12].to(h.dtype).unsqueeze(-1)
        foe_pool = (h_foe * foe_mask).sum(dim=2) / foe_mask.sum(dim=2).clamp(min=1.0)
        h_pool = torch.cat([h_field, own_pool, foe_pool], dim=-1)

        v_raw = _bmlp_silu(h_pool, p, "value_head")
        value = expected_value_from_logits(v_raw, self.value_mode, self.value_bin_centers)
        if self.has_pair:
            pair = _blinear(torch.cat([h_field, h_act0, h_act1], dim=-1), p["pair_gate.weight"], p["pair_gate.bias"])
        else:
            pair = h.new_empty(k, b, 0)
        return logits, value, pair

    @torch.no_grad()
    def __call__(
        self,
        obs_tuple: tuple[torch.Tensor, ...],
        tables: tuple[torch.Tensor, ...],
        param_tensors: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        field, mon_ids, mon_feats, history, extra = obs_tuple
        k, b = int(field.shape[0]), int(field.shape[1])
        use_compiled = self._compiled_fn is not None and k >= 2 and b >= 2
        if use_compiled:
            for t in (field, mon_ids, mon_feats, history, extra):
                torch._dynamo.mark_static(t, 0)
                torch._dynamo.mark_dynamic(t, 1)
            for t in tables:
                torch._dynamo.mark_static(t)
            for t in param_tensors:
                torch._dynamo.mark_static(t)
            fn = self._compiled_fn
        else:
            fn = self._forward_flat
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            return fn(field, mon_ids, mon_feats, history, extra, *tables, *param_tensors)
