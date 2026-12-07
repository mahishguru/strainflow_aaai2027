"""Evaluation metrics. FLD-relevant metrics are the headline; MSE/MAE secondary.

All metrics are masked: only voxels with valid (contact) labels count.
Channel convention: targets[..., 0] = major strain (eps1), [..., 1] = minor (eps2).
"""

from __future__ import annotations

import torch


def masked_mae_rmse(pred, target, mask):
    """Per-channel MAE and RMSE over valid voxels. mask: (B, N) bool."""
    m = mask.unsqueeze(-1).float()
    n = m.sum().clamp(min=1)
    err = (pred - target) * m
    mae = err.abs().sum(dim=(0, 1)) / n
    rmse = (err.pow(2).sum(dim=(0, 1)) / n).sqrt()
    return mae, rmse


def hotspot_iou(pred, target, mask, q: float = 0.95) -> torch.Tensor:
    """IoU of the top-(1-q) fraction eps1 voxels, pred vs true, per sample."""
    ious = []
    for b in range(pred.shape[0]):
        m = mask[b]
        if m.sum() < 20:
            continue
        p1, t1 = pred[b, m, 0], target[b, m, 0]
        thr_p = torch.quantile(p1.float(), q)
        thr_t = torch.quantile(t1.float(), q)
        hp, ht = p1 >= thr_p, t1 >= thr_t
        union = (hp | ht).sum()
        if union > 0:
            ious.append(((hp & ht).sum() / union).float())
    return torch.stack(ious).mean() if ious else torch.tensor(float("nan"))


def p95_abs_error_eps1(pred, target, mask) -> torch.Tensor:
    """95th percentile of |eps1 error| over valid voxels (tail accuracy)."""
    err = (pred[..., 0] - target[..., 0]).abs()[mask]
    if err.numel() == 0:
        return torch.tensor(float("nan"))
    return torch.quantile(err.float(), 0.95)


def flc_keeler(eps2: torch.Tensor, flc0: float = 0.34358) -> torch.Tensor:
    """Dynaform forming limit (crack) curve: eps1_limit(eps2).

    Left branch (eps2 <= 0): flc0 - eps2 (slope -1); right branch:
    flc0 + 0.13 * (1 - exp(-6 * eps2)) (flattening stretch side).
    flc0 default = FLD0 from the FE post-processor source (P000025).
    """
    return torch.where(eps2 <= 0, flc0 - eps2,
                       flc0 + 0.13 * (1.0 - torch.exp(-6.0 * eps2)))


def flc_margin_error(pred, target, mask, flc0: float = 0.34358):
    """MAE of the FLC safety margin m = eps1_limit(eps2) - eps1, plus the
    rate of sign disagreement (safe/unsafe misclassification)."""
    mp = flc_keeler(pred[..., 1], flc0) - pred[..., 0]
    mt = flc_keeler(target[..., 1], flc0) - target[..., 0]
    valid = mask
    mae = (mp - mt).abs()[valid].mean()
    sign_err = ((mp < 0) != (mt < 0)).float()[valid].mean()
    return mae, sign_err


@torch.no_grad()
def evaluate_batch(pred, target, mask) -> dict[str, float]:
    mae, rmse = masked_mae_rmse(pred, target, mask)
    flc_mae, flc_sign = flc_margin_error(pred, target, mask)
    return {
        "hotspot_iou": hotspot_iou(pred, target, mask).item(),
        "p95_abs_err_eps1": p95_abs_error_eps1(pred, target, mask).item(),
        "flc_margin_mae": flc_mae.item(),
        "flc_sign_err": flc_sign.item(),
        "mae_eps1": mae[0].item(),
        "mae_eps2": mae[1].item(),
        "rmse_eps1": rmse[0].item(),
        "rmse_eps2": rmse[1].item(),
    }
