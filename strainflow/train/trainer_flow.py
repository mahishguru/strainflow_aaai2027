"""Flow-matching trainer + sampling-based evaluation for H2.

Training: rectified-flow objective in normalized (eps1, eps2, ezz) space,
masked MSE on velocity over valid (contact) voxels. Same optimizer protocol
as H1 (AdamW, cosine LR, bf16 autocast, grad clip) for comparability.

Validation: draw S samples per input via Euler integration, then report
  - deterministic metrics of the sample MEAN on (eps1, eps2) (evaluate_batch)
  - coverage@90 and mean 90% interval width for eps1 (calibration/sharpness)
  - CRPS (sample-based estimator) for eps1
  - physics diagnostics: |tr(eps)| residual and eps1<eps2 ordering violations
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager, nullcontext

import numpy as np
import os

import torch
from torch.utils.data import DataLoader

from ..eval.metrics import evaluate_batch
from ..models.h2_flow import sample_flow
from .trainer_det import (TargetNormalizer, cosine_lr,
                          load_train_state, save_train_state)


class EMA:
    """Exponential moving average of model weights (fixes late-training sag)."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone()
                       for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(),
                                                     alpha=1 - self.decay)
            else:
                self.shadow[k].copy_(v)

    @contextmanager
    def swap(self, model: torch.nn.Module):
        """Temporarily load EMA weights (for validation / checkpointing)."""
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)
        try:
            yield
        finally:
            model.load_state_dict(backup)


_ANCHOR_BUILDERS = {
    "transolver": ("strainflow.baselines.transolver", "build_transolver"),
    "transolver_plus": ("strainflow.baselines.transolver_plus",
                        "build_transolver_plus"),
    "transolver_plus_nogumbel": ("strainflow.baselines.transolver_plus",
                                 "build_transolver_plus_nogumbel"),
    "gnot": ("strainflow.baselines.gnot", "build_gnot"),
    "unet3d": ("strainflow.baselines.unet3d", "build_unet3d"),
    "fno3d": ("strainflow.baselines.fno3d", "build_fno3d"),
}


def build_anchor_from_ckpt(ck: dict) -> torch.nn.Module:
    """Instantiate the anchor architecture recorded in a checkpoint.

    Supports both our StrainFieldTransformer anchors (args carry dim/depth)
    and baseline-architecture anchors trained by 03_train_baseline.py
    (args carry a "model" name), which share the same forward interface
    (latents, centers, theta, stage, pad_mask)."""
    a = ck["args"]
    if "model" in a:  # baseline-architecture anchor
        import importlib

        mod, fn = _ANCHOR_BUILDERS[a["model"]]
        builder = getattr(importlib.import_module(mod), fn)
        if a.get("features") == "slat2":
            return builder(in_ch=128 + 1 + 5)
        return builder()
    from strainflow.data.paths import FEATURE_CHANNELS
    from strainflow.models.h1_det import StrainFieldTransformer

    return StrainFieldTransformer(
        in_channels=FEATURE_CHANNELS[a.get("features", "slat")],
        dim=a["dim"], depth=a["depth"], n_heads=a["dim"] // 64,
        pe_sigma=a.get("pe_sigma", 10.0),
        pe_nfreq=a.get("pe_nfreq", 32),
        pe_type=a.get("pe_type", "random"),
        latent_gate=a.get("latent_gate", False))


@torch.no_grad()
def make_anchor(anchor_model, anchor_tnorm: TargetNormalizer,
                batch: dict) -> torch.Tensor:
    """Frozen deterministic anchor -> physical (eps1, eps2, ezz=-(e1+e2)).

    ezz is constructed from volume constancy, so tr(anchor) = 0 exactly and
    inference-time trace guidance on the residual is guidance on the full
    prediction.
    """
    pred = anchor_model(batch["latents"], batch["centers"], batch["theta"],
                        batch["stage"], batch["pad_mask"])
    e12 = anchor_tnorm.denorm(pred)
    ezz = -(e12[..., 0] + e12[..., 1])
    return torch.cat([e12, ezz.unsqueeze(-1)], dim=-1)


def targets3(batch: dict) -> torch.Tensor:
    """(eps1, eps2, ezz) target tensor (B, N, 3) from a collated batch."""
    return torch.cat([batch["targets"], batch["ezz"].unsqueeze(-1)], dim=-1)


def fit_tnorm3(dataset, n_samples: int = 64, seed: int = 0) -> TargetNormalizer:
    """3-channel TargetNormalizer over (eps1, eps2, ezz) on valid voxels."""
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(dataset), size=min(n_samples, len(dataset)), replace=False)
    vals = []
    for i in picks:
        s = dataset[int(i)]
        t3 = torch.cat([s["targets"], s["ezz"].unsqueeze(-1)], dim=-1)
        vals.append(t3[s["mask"]])
    v = torch.cat(vals)
    return TargetNormalizer(mean=v.mean(0), std=v.std(0).clamp(min=1e-8))


def train_flow(
    model: torch.nn.Module,
    train_loader: DataLoader,
    tnorm: TargetNormalizer,
    *,
    steps: int,
    lr: float = 3e-4,
    warmup: int = 1000,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    device: str = "cuda",
    log_every: int = 50,
    val_fn=None,
    val_every: int = 0,
    callback=None,
    callback_every: int = 0,
    on_log=None,
    ema_decay: float = 0.0,
    time_dist: str = "uniform",       # "uniform" | "lognorm" (SD3 logit-normal)
    anchor_model=None,                # frozen deterministic anchor (H2.1)
    anchor_tnorm: TargetNormalizer | None = None,
    rnorm: TargetNormalizer | None = None,  # residual normalizer (H2.1)
    state_path=None,
    state_every: int = 1000,
    resume: bool = False,
) -> list[dict]:
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                              enabled=(device == "cuda"))
    ema = EMA(model, ema_decay) if ema_decay > 0 else None

    start_step = 0
    if resume and state_path is not None and os.path.exists(state_path):
        start_step, shadow = load_train_state(state_path, model, opt, device)
        if ema is not None and shadow is not None:
            ema.shadow = shadow

    history, step, t0 = [], start_step, time.time()
    run_loss, run_n = 0.0, 0
    it = iter(train_loader)
    model.train()
    while step < steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(train_loader)
            batch = next(it)
        batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                 for k, v in batch.items()}
        for g in opt.param_groups:
            g["lr"] = cosine_lr(step, steps, warmup, lr)

        y3 = targets3(batch)
        if anchor_model is not None:
            with torch.no_grad(), autocast:
                a3 = make_anchor(anchor_model, anchor_tnorm, batch).float()
            x1 = rnorm.norm(y3 - a3).clamp_(-8.0, 8.0)  # residual space, tail-clamped
            anchor_in = tnorm.norm(a3)        # normalized anchor conditioning
        else:
            x1 = tnorm.norm(y3).clamp_(-8.0, 8.0)
            anchor_in = None
        x0 = torch.randn_like(x1)
        if time_dist == "lognorm":
            t = torch.sigmoid(torch.randn(x1.shape[0], device=device))
        else:
            t = torch.rand(x1.shape[0], device=device)
        x_t = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
        u = x1 - x0

        with autocast:
            v = model(x_t, t, batch["latents"], batch["centers"], batch["theta"],
                      batch["stage"], batch["pad_mask"], anchor=anchor_in)
            m = batch["mask"].unsqueeze(-1).float()
            loss = ((v - u).pow(2) * m).sum() / m.sum().clamp(min=1) / v.shape[-1]
        opt.zero_grad(set_to_none=True)
        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            if ema is not None:
                ema.update(model)
            run_loss += loss.item(); run_n += 1
        else:
            print(f"  [warn] non-finite loss at step {step + 1}; batch skipped",
                  flush=True)
        step += 1
        if state_path is not None and step % state_every == 0:
            save_train_state(state_path, step, model, opt,
                             ema_shadow=(ema.shadow if ema else None))
        if step % log_every == 0 or step == steps:
            rec = {"step": step, "loss": run_loss / max(run_n, 1),
                   "lr": opt.param_groups[0]["lr"], "sec": time.time() - t0}
            history.append(rec)
            print(f"  step {step:>6d}  loss {rec['loss']:.5f}  "
                  f"lr {rec['lr']:.2e}  {rec['sec']:.0f}s", flush=True)
            if on_log is not None:
                on_log(rec)
            run_loss, run_n = 0.0, 0
        if val_fn is not None and val_every and step % val_every == 0:
            with (ema.swap(model) if ema is not None else nullcontext()):
                m = val_fn(model)
                print(f"  [val @{step}] "
                      + "  ".join(f"{k}={v:.4f}" for k, v in m.items()),
                      flush=True)
                if on_log is not None:
                    on_log({"step": step, "val": m})
            model.train()
        if callback is not None and callback_every and step % callback_every == 0:
            with (ema.swap(model) if ema is not None else nullcontext()):
                callback(step, model)
            model.train()
    if ema is not None:
        model.load_state_dict(ema.shadow)  # final weights = EMA
    return history


def _save_partial(path: str, agg: dict, n_done: int, n_total: int) -> None:
    """Atomically checkpoint per-batch metric lists so work is never lost."""
    state = {
        "n_done": n_done,
        "n_total": n_total,
        "agg": agg,
        "metrics": {k: float(np.nanmean(v)) for k, v in agg.items()},
    }
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate_flow(
    model,
    loader: DataLoader,
    tnorm: TargetNormalizer,
    *,
    device: str = "cuda",
    n_samples: int = 8,
    n_steps: int = 25,
    guidance_eta: float = 0.0,
    max_batches: int | None = None,
    seed: int = 0,
    anchor_model=None,
    anchor_tnorm: TargetNormalizer | None = None,
    rnorm: TargetNormalizer | None = None,
    tau: float = 1.0,
    partial_path: str | None = None,
    resume: bool = False,
) -> dict[str, float]:
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    agg: dict[str, list[float]] = {}
    _nb = len(loader)
    if max_batches is not None:
        _nb = min(_nb, max_batches)
    _t0 = time.time()
    _start = 0
    if partial_path and resume and os.path.exists(partial_path):
        with open(partial_path) as f:
            _st = json.load(f)
        agg = {k: list(v) for k, v in _st["agg"].items()}
        _start = int(_st["n_done"])
        print(f"  resuming: {_start}/{_nb} batches already done", flush=True)
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        if i < _start:
            continue
        _k = i - _start
        if _k > 0:
            _el = time.time() - _t0
            print(f"  batch {i}/{_nb}  elapsed={_el / 60:.1f}min  "
                  f"eta={_el / _k * (_nb - i) / 60:.1f}min", flush=True)
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        anchor_in, a3 = None, None
        fm = tnorm  # normalizer of the flow space
        if anchor_model is not None:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=(device == "cuda")):
                a3 = make_anchor(anchor_model, anchor_tnorm, batch).float()
            anchor_in = tnorm.norm(a3)
            fm = rnorm
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=(device == "cuda")):
            xs = sample_flow(model, batch, n_steps=n_steps, n_samples=n_samples,
                             guidance_eta=guidance_eta, tnorm_mean=fm.mean,
                             tnorm_std=fm.std, generator=gen, anchor=anchor_in,
                             tau=tau)
        samples = fm.denorm(xs.float())             # (S, B, N, 3)
        if a3 is not None:
            samples = samples + a3.unsqueeze(0)     # anchor + residual
        mask = batch["mask"]                        # (B, N)
        truth3 = targets3(batch)                    # (B, N, 3)

        # deterministic metrics on the sample mean (eps1, eps2 channels)
        mean_pred = samples.mean(0)
        for k, v in evaluate_batch(mean_pred[..., :2], truth3[..., :2], mask).items():
            agg.setdefault(k, []).append(v)

        s1 = samples[..., 0][:, mask]               # (S, V) eps1 on valid voxels
        t1 = truth3[..., 0][mask]                   # (V,)
        if s1.shape[1] == 0:
            if partial_path:
                _save_partial(partial_path, agg, i + 1, _nb)
            continue
        lo = torch.quantile(s1, 0.05, dim=0)
        hi = torch.quantile(s1, 0.95, dim=0)
        agg.setdefault("coverage90_eps1", []).append(
            ((t1 >= lo) & (t1 <= hi)).float().mean().item())
        agg.setdefault("width90_eps1", []).append((hi - lo).mean().item())
        # CRPS, sample estimator: E|X-y| - 0.5 E|X-X'|
        e_xy = (s1 - t1[None]).abs().mean().item()
        e_xx = (s1[:, None] - s1[None]).abs().mean().item()
        agg.setdefault("crps_eps1", []).append(e_xy - 0.5 * e_xx)
        # physics diagnostics on samples
        tr = samples.sum(-1)[:, mask]
        agg.setdefault("trace_abs_mean", []).append(tr.abs().mean().item())
        order = (samples[..., 0] < samples[..., 1])[:, mask]
        agg.setdefault("order_violation", []).append(order.float().mean().item())
        if partial_path:
            _save_partial(partial_path, agg, i + 1, _nb)
    return {k: float(np.nanmean(v)) for k, v in agg.items()}
