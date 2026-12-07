"""Deterministic trainer for H1."""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..eval.metrics import evaluate_batch


@dataclass
class TargetNormalizer:
    """Per-channel affine normalization of strain targets."""

    mean: torch.Tensor  # (C,)
    std: torch.Tensor   # (C,)

    @classmethod
    def fit(cls, dataset, n_samples: int = 64, seed: int = 0) -> "TargetNormalizer":
        rng = np.random.default_rng(seed)
        picks = rng.choice(len(dataset), size=min(n_samples, len(dataset)), replace=False)
        vals = []
        for i in picks:
            s = dataset[int(i)]
            vals.append(s["targets"][s["mask"]])
        v = torch.cat(vals)
        return cls(mean=v.mean(0), std=v.std(0).clamp(min=1e-8))

    def norm(self, t: torch.Tensor) -> torch.Tensor:
        return (t - self.mean.to(t.device)) / self.std.to(t.device)

    def denorm(self, t: torch.Tensor) -> torch.Tensor:
        return t * self.std.to(t.device) + self.mean.to(t.device)

    def state_dict(self):
        return {"mean": self.mean, "std": self.std}


def masked_loss(pred_n, target_n, mask, kind: str = "huber") -> torch.Tensor:
    """Loss in normalized target space over valid voxels."""
    if kind == "huber":
        per = F.smooth_l1_loss(pred_n, target_n, reduction="none", beta=1.0)
    else:
        per = (pred_n - target_n).pow(2)
    m = mask.unsqueeze(-1).float()
    return (per * m).sum() / m.sum().clamp(min=1) / per.shape[-1]


def cosine_lr(step: int, total: int, warmup: int, base_lr: float) -> float:
    if step < warmup:
        return base_lr * (step + 1) / warmup
    t = (step - warmup) / max(total - warmup, 1)
    return base_lr * 0.5 * (1 + math.cos(math.pi * t))


def save_train_state(path, step, model, opt, ema_shadow=None):
    """Atomically persist full training state for --resume."""
    tmp = f"{path}.tmp"
    torch.save({"step": step, "model": model.state_dict(),
                "opt": opt.state_dict(), "ema": ema_shadow}, tmp)
    os.replace(tmp, path)


def load_train_state(path, model, opt, device="cuda"):
    """Restore training state; returns (start_step, ema_shadow_or_None)."""
    st = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(st["model"])
    opt.load_state_dict(st["opt"])
    ema = st.get("ema")
    if ema is not None:
        ema = {k: v.to(device) for k, v in ema.items()}
    print(f"  [resume] restored step {st['step']} from {path}", flush=True)
    return st["step"], ema


def _fwd_kwargs(model, batch) -> dict:
    """Extra forward kwargs for models with optional inputs (e.g. bdist)."""
    if getattr(model, "use_bdist", False):
        return {"bdist": batch["bdist"]}
    return {}


def train(
    model: torch.nn.Module,
    train_loader: DataLoader,
    tnorm: TargetNormalizer,
    *,
    steps: int,
    lr: float = 3e-4,
    warmup: int = 200,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    device: str = "cuda",
    log_every: int = 50,
    val_loader: DataLoader | None = None,
    val_every: int = 0,
    callback=None,
    callback_every: int = 0,
    on_log=None,
    extra_loss=None,
    state_path=None,
    state_every: int = 1000,
    resume: bool = False,
) -> list[dict]:
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda"))

    start_step = 0
    if resume and state_path is not None and os.path.exists(state_path):
        start_step, _ = load_train_state(state_path, model, opt, device)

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

        with autocast:
            pred_n = model(batch["latents"], batch["centers"], batch["theta"],
                           batch["stage"], batch["pad_mask"], **_fwd_kwargs(model, batch))
            loss = masked_loss(pred_n, tnorm.norm(batch["targets"]), batch["mask"])
            if extra_loss is not None:
                loss = loss + extra_loss(pred_n, batch, tnorm)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()

        run_loss += loss.item(); run_n += 1; step += 1
        if state_path is not None and step % state_every == 0:
            save_train_state(state_path, step, model, opt)
        if step % log_every == 0 or step == steps:
            rec = {"step": step, "loss": run_loss / run_n,
                   "lr": opt.param_groups[0]["lr"],
                   "sec": time.time() - t0}
            history.append(rec)
            print(f"  step {step:>6d}  loss {rec['loss']:.5f}  "
                  f"lr {rec['lr']:.2e}  {rec['sec']:.0f}s", flush=True)
            if on_log is not None:
                on_log(rec)
            run_loss, run_n = 0.0, 0
        if val_loader is not None and val_every and step % val_every == 0:
            m = evaluate(model, val_loader, tnorm, device=device, max_batches=50)
            print(f"  [val @{step}] " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()),
                  flush=True)
            if on_log is not None:
                on_log({"step": step, "val": m})
            model.train()
        if callback is not None and callback_every and step % callback_every == 0:
            callback(step, model)
            model.train()
    return history


@torch.no_grad()
def evaluate(model, loader, tnorm: TargetNormalizer, device: str = "cuda",
             max_batches: int | None = None) -> dict[str, float]:
    model.eval()
    agg: dict[str, list[float]] = {}
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=(device == "cuda")):
            pred_n = model(batch["latents"], batch["centers"], batch["theta"],
                           batch["stage"], batch["pad_mask"], **_fwd_kwargs(model, batch))
        pred = tnorm.denorm(pred_n.float())
        for k, v in evaluate_batch(pred, batch["targets"], batch["mask"]).items():
            agg.setdefault(k, []).append(v)
    return {k: float(np.nanmean(v)) for k, v in agg.items()}
