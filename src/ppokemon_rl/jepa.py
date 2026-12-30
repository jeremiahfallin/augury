"""Privileged Cross-View JEPA latent alignment for `LoopedEntityTransformer`.

Aligns the CTS (or public-view) student transformer's contextualized foe entity tokens
(`h_foe [B, 6, D_s]`) and pooled value trunk (`h_pool [B, 3*D_s]`) with a stop-gradient
omniscient target encoder (either PPO's `--omniscient-critic` or a frozen OTS/world-stats
teacher checkpoint) evaluated on the unmasked full-information state (`priv_struct`).

Why a training-only predictor module (`JEPAPredictor`)?
- Zero inference overhead and zero checkpoint / `League` / `BatchedTransformerRunner` drift:
  the deployed `LoopedEntityTransformer` architecture is untouched.
- Supports arbitrary student/target widths (`d_student != d_target`).
- Scale-invariant cosine distance loss (`1 - cos(pred, stop_grad(target))`) stays well-conditioned
  even when the target encoder is a live `--omniscient-critic` anchored by return supervision.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .structured import StructuredObs
from .transformer import RMSNorm, frozen_inference_tables


class JEPAPredictor(nn.Module):
    """Two lightweight Pre-RMSNorm MLPs mapping student `(h_foe, h_pool)` into target latent space."""

    def __init__(self, d_student: int, d_target: int):
        super().__init__()
        self.d_student = int(d_student)
        self.d_target = int(d_target)
        d_mid = max(64, max(self.d_student, self.d_target))
        pool_s = 3 * self.d_student
        pool_t = 3 * self.d_target
        pool_mid = max(128, max(self.d_student, self.d_target) * 2)

        self.foe_pred = nn.Sequential(
            RMSNorm(self.d_student),
            nn.Linear(self.d_student, d_mid),
            nn.SiLU(),
            nn.Linear(d_mid, self.d_target),
        )
        self.pool_pred = nn.Sequential(
            RMSNorm(pool_s),
            nn.Linear(pool_s, pool_mid),
            nn.SiLU(),
            nn.Linear(pool_mid, pool_t),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self, h_foe: torch.Tensor, h_pool: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w_dtype = self.foe_pred[1].weight.dtype
        if not torch.is_autocast_enabled():
            if h_foe.dtype != w_dtype:
                h_foe = h_foe.to(w_dtype)
            if h_pool.dtype != w_dtype:
                h_pool = h_pool.to(w_dtype)
        return self.foe_pred(h_foe), self.pool_pred(h_pool)


@torch.no_grad()
def precompute_jepa_targets(
    target_model: torch.nn.Module,
    priv_obs_dev: StructuredObs,
    batch_size: int,
    use_amp: bool,
    *,
    compiled_model: torch.nn.Module | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the stop-grad omniscient target encoder once per update over `priv_obs_dev`.

    Returns `(tgt_foe [N, 6, D_t], tgt_pool [N, 3*D_t])` detached on `priv_obs_dev`'s device
    (stored in BF16 when `use_amp` is active to keep VRAM footprint small).
    """
    was_training = target_model.training
    target_model.eval()
    fwd = target_model if compiled_model is None else compiled_model
    use_tuple = compiled_model is not None
    total = len(priv_obs_dev)
    step = max(1, int(batch_size))
    out_dtype = torch.bfloat16 if use_amp else torch.float32
    foe_parts: list[torch.Tensor] = []
    pool_parts: list[torch.Tensor] = []
    try:
        with frozen_inference_tables(target_model, amp=use_amp):
            for start in range(0, total, step):
                end = min(total, start + step)
                sub = priv_obs_dev.index(slice(start, end))
                inp = sub.as_tuple() if use_tuple else sub
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    _, _, _, h_foe, h_pool = fwd(inp, return_latents=True)
                foe_parts.append(h_foe.detach().to(out_dtype))
                pool_parts.append(h_pool.detach().to(out_dtype))
    finally:
        target_model.train(was_training)
    return torch.cat(foe_parts, dim=0), torch.cat(pool_parts, dim=0)


def jepa_alignment_loss(
    predictor: JEPAPredictor,
    h_foe_s: torch.Tensor,
    h_pool_s: torch.Tensor,
    tgt_foe: torch.Tensor,
    tgt_pool: torch.Tensor,
    foe_valid: torch.Tensor,
    *,
    pool_weight: float = 0.5,
    row_weights: torch.Tensor | None = None,
    ht_denom: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute masked cross-view cosine alignment loss + diagnostics in FP32.

    Args:
        predictor: `JEPAPredictor` mapping student latents -> target latent space.
        h_foe_s: `[B, 6, D_s]` student contextualized foe tokens.
        h_pool_s: `[B, 3*D_s]` student pooled trunk embedding.
        tgt_foe: `[B, 6, D_t]` detached omniscient foe tokens.
        tgt_pool: `[B, 3*D_t]` detached omniscient pooled trunk embedding.
        foe_valid: `[B, 6]` bool mask of visible/known foe slots (`mon_feats[:, 6:12, 1] > 0.5`).
        pool_weight: weight on pooled trunk cosine loss relative to `1.0` on foe tokens.
        row_weights: optional `[B]` Horvitz-Thompson inclusion weights.
        ht_denom: full-rollout HT denominator `n_full * (m_mb / n_kept)`.
    """
    pred_foe, pred_pool = predictor(h_foe_s, h_pool_s)
    pred_foe_f = pred_foe.float()
    pred_pool_f = pred_pool.float()
    tgt_foe_f = tgt_foe.detach().float()
    tgt_pool_f = tgt_pool.detach().float()

    # Per-row masked foe-token cosine similarity & distance [B]
    foe_cos = F.cosine_similarity(pred_foe_f, tgt_foe_f, dim=-1, eps=1e-6)  # [B, 6]
    fv = foe_valid.to(foe_cos.dtype)
    fv_cnt = fv.sum(dim=1)  # [B]
    has_foe = fv_cnt > 0.5
    foe_cos_row = torch.where(has_foe, (foe_cos * fv).sum(dim=1) / fv_cnt.clamp_min(1.0), 1.0)
    foe_dist_row = torch.where(has_foe, 1.0 - foe_cos_row, 0.0)

    # Per-row pooled-trunk cosine similarity & distance [B]
    pool_cos_row = F.cosine_similarity(pred_pool_f, tgt_pool_f, dim=-1, eps=1e-6)  # [B]
    pool_dist_row = 1.0 - pool_cos_row

    pw = max(0.0, float(pool_weight))
    row_loss = (foe_dist_row + pw * pool_dist_row) / (1.0 + pw)

    if row_weights is not None and ht_denom is not None and ht_denom > 0.0:
        w = row_weights.float()
        loss = (w * row_loss).sum() / ht_denom
        w_sum = w.sum().clamp_min(1e-8)
        pool_cos_mean = (w * pool_cos_row).sum() / w_sum
        if has_foe.any():
            w_f = w[has_foe]
            foe_cos_mean = (w_f * foe_cos_row[has_foe]).sum() / w_f.sum().clamp_min(1e-8)
        else:
            foe_cos_mean = pool_cos_mean.new_tensor(1.0)
    else:
        loss = row_loss.mean()
        pool_cos_mean = pool_cos_row.mean()
        foe_cos_mean = foe_cos_row[has_foe].mean() if has_foe.any() else pool_cos_mean.new_tensor(1.0)

    return loss, {
        "jepa_loss": loss.detach(),
        "jepa_foe_cos": foe_cos_mean.detach(),
        "jepa_pool_cos": pool_cos_mean.detach(),
    }
