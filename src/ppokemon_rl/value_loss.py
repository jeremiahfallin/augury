"""Value-head distributions and losses: MSE, Huber, Binary Cross-Entropy (BCE), and HL-Gauss.

Implements Farebrother et al. (2024, "Stop Regressing: Training Value Functions via
Classification for Scalable Deep RL", arXiv 2403.03950) HL-Gauss distributional value heads
and calibrated BCE win-probability value heads alongside legacy scalar MSE/Huber heads.

All value modes map cleanly back to a scalar expected value in `[-1, 1]` at inference time so
downstream callers (`Arena`, `MatrixSearcher`, `League`, `evaluate.py`) stay completely agnostic.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

VALID_VALUE_LOSSES = ("mse", "huber", "bce", "hl_gauss")
VALID_VALUE_MODES = ("scalar", "bce", "hl_gauss")


def value_mode_for_loss(loss_type: str) -> str:
    """Return the matching `AgentConfig.value_mode` for a requested value loss."""
    lt = str(loss_type).lower().strip()
    if lt in ("mse", "huber"):
        return "scalar"
    if lt == "bce":
        return "bce"
    if lt == "hl_gauss":
        return "hl_gauss"
    raise ValueError(f"Unknown value loss {loss_type!r}; expected one of {VALID_VALUE_LOSSES}")


def default_value_loss_for_mode(value_mode: str, *, huber_delta: float = 0.0) -> str:
    """Resolve the default value loss matching a checkpoint's `AgentConfig.value_mode`."""
    vm = str(value_mode or "scalar").lower().strip()
    if vm == "hl_gauss":
        return "hl_gauss"
    if vm == "bce":
        return "bce"
    if vm == "scalar":
        return "huber" if float(huber_delta) > 0.0 else "mse"
    raise ValueError(f"Unknown value_mode {value_mode!r}; expected one of {VALID_VALUE_MODES}")


def hl_gauss_bin_edges(n_bins: int, v_min: float = -1.0, v_max: float = 1.0) -> torch.Tensor:
    """`[n_bins + 1]` uniform bin edges spanning `[v_min, v_max]`."""
    if n_bins < 2:
        raise ValueError(f"HL-Gauss requires n_bins >= 2, got {n_bins}")
    return torch.linspace(float(v_min), float(v_max), int(n_bins) + 1, dtype=torch.float32)


def hl_gauss_bin_centers(n_bins: int, v_min: float = -1.0, v_max: float = 1.0) -> torch.Tensor:
    """`[n_bins]` uniform bin centers spanning `[v_min, v_max]`."""
    edges = hl_gauss_bin_edges(n_bins, v_min=v_min, v_max=v_max)
    return 0.5 * (edges[:-1] + edges[1:])


def expected_value_from_logits(
    v_raw: torch.Tensor,
    value_mode: str,
    bin_centers: torch.Tensor | None = None,
) -> torch.Tensor:
    """Convert raw value-head outputs (`[B, 1]` or `[B, K]`) into scalar expected value `[B]` in `[-1, 1]`."""
    if value_mode == "scalar":
        return v_raw.squeeze(-1)
    if value_mode == "bce":
        # Exact identity: 2 * sigmoid(z) - 1 == tanh(0.5 * z), mapping logit z -> E[win - loss] in [-1, 1].
        return 2.0 * torch.sigmoid(v_raw.squeeze(-1)) - 1.0
    if value_mode == "hl_gauss":
        if bin_centers is None:
            centers = hl_gauss_bin_centers(v_raw.shape[-1]).to(device=v_raw.device, dtype=torch.float32)
        else:
            centers = bin_centers.to(device=v_raw.device, dtype=torch.float32)
        probs = F.softmax(v_raw.float(), dim=-1)
        return (probs * centers).sum(dim=-1).to(v_raw.dtype)
    raise ValueError(f"Unknown value_mode {value_mode!r}; expected one of {VALID_VALUE_MODES}")


def hl_gauss_target_probs(
    targets: torch.Tensor,
    n_bins: int = 51,
    sigma_ratio: float = 0.75,
    v_min: float = -1.0,
    v_max: float = 1.0,
) -> torch.Tensor:
    """Transform scalar targets `y` in `[v_min, v_max]` (`[...]`) into truncated Gaussian
    histogram target probabilities `[..., n_bins]` (Farebrother et al., 2024)."""
    y = targets.float().clamp(float(v_min), float(v_max)).unsqueeze(-1)
    edges = hl_gauss_bin_edges(n_bins, v_min=v_min, v_max=v_max).to(device=y.device, dtype=torch.float32)
    bin_width = (float(v_max) - float(v_min)) / float(n_bins)
    sigma = max(float(sigma_ratio) * bin_width, 1e-6)
    inv_sqrt2_sigma = 1.0 / (math.sqrt(2.0) * sigma)
    cdf = 0.5 * (1.0 + torch.erf((edges - y) * inv_sqrt2_sigma))
    probs = (cdf[..., 1:] - cdf[..., :-1]).clamp(min=0.0)
    z = (cdf[..., -1:] - cdf[..., :1]).clamp(min=1e-8)
    return probs / z


def compute_value_loss(
    v_raw: torch.Tensor,
    targets: torch.Tensor,
    *,
    loss_type: str = "mse",
    value_mode: str = "scalar",
    huber_delta: float = 0.5,
    sigma_ratio: float = 0.75,
) -> torch.Tensor:
    """Compute per-element value loss `[B]` for `mse`, `huber`, `bce`, or `hl_gauss`.

    Args:
        v_raw: raw output from the model's value head (`[B]` or `[B, 1]` for scalar/bce,
            `[B, K]` logits for `hl_gauss`).
        targets: scalar targets in `[-1, 1]` (`[B]`, where +1=win, 0=draw, -1=loss).
    """
    lt = str(loss_type).lower().strip()
    y = targets.float()

    if lt == "hl_gauss":
        if v_raw.ndim < 2 or v_raw.shape[-1] < 2:
            raise ValueError(
                f"loss_type='hl_gauss' requires a distributional value head with >=2 bins, "
                f"got shape {tuple(v_raw.shape)}"
            )
        tgt_probs = hl_gauss_target_probs(y, n_bins=v_raw.shape[-1], sigma_ratio=sigma_ratio)
        log_probs = F.log_softmax(v_raw.float(), dim=-1)
        return -(tgt_probs * log_probs).sum(dim=-1)

    if lt == "bce":
        if v_raw.ndim >= 2 and v_raw.shape[-1] != 1:
            raise ValueError(
                f"loss_type='bce' requires a 1-output value head ([B] or [B, 1]), "
                f"got shape {tuple(v_raw.shape)} (value_mode={value_mode!r})"
            )
        logits = v_raw.float().squeeze(-1)
        p_tgt = ((y + 1.0) * 0.5).clamp(0.0, 1.0)
        return F.binary_cross_entropy_with_logits(logits, p_tgt, reduction="none")

    pred = expected_value_from_logits(v_raw.float(), value_mode)
    if lt == "huber":
        # 2x scaled so |err| <= delta matches MSE curvature (0.5 * err^2 * 2 == err^2).
        return 2.0 * F.huber_loss(pred, y, reduction="none", delta=float(huber_delta))
    if lt == "mse":
        return (pred - y).pow(2)
    raise ValueError(f"Unknown value loss {loss_type!r}; expected one of {VALID_VALUE_LOSSES}")


def compute_static_bce(pred_value: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> float:
    """Held-out win-probability binary cross-entropy diagnostic (nats) from scalar values in `[-1, 1]`.

    Directly comparable across value-head types and to community benchmarks (e.g. Nessie ~0.37-0.38,
    MewsTruck ~0.388).
    """
    with torch.no_grad():
        p_pred = ((pred_value.float() + 1.0) * 0.5).clamp(eps, 1.0 - eps)
        p_tgt = ((targets.float() + 1.0) * 0.5).clamp(0.0, 1.0)
        bce = -(p_tgt * torch.log(p_pred) + (1.0 - p_tgt) * torch.log(1.0 - p_pred))
        return float(bce.mean().item()) if bce.numel() > 0 else 0.0
