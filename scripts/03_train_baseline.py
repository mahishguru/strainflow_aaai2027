#!/usr/bin/env python
"""Unified baseline training under the identical protocol as 02_train_s1.py.

Same dataset, split, normalizers, masked Huber loss, FLD metrics, budget,
and seed as StrainFlow H1 - only the operator differs.

Models:
  unet3d   3D U-Net (Cicek et al. 2016), dense 64^3 adapter
  fno3d    Fourier Neural Operator 3D (Li et al. 2021), dense adapter
  gino     Geometry-Informed Neural Operator (Li et al. 2023), GNO-FNO-GNO
  mgn      MeshGraphNets steady-state variant (Pfaff et al. 2021), k-NN graph
  pito     3D ViT patch operator (Guo et al. 2026), data loss
  pito_pi  + volume-constancy physics residual |e1 + e2 + ezz|

Usage:
  python scripts/03_train_baseline.py --model fno3d --smoke
  python scripts/03_train_baseline.py --model unet3d --steps 30000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strainflow.data.dataset import (
    StrainFieldDataset,
    ThetaNormalizer,
    collate_varlen,
    load_index,
    select_split,
)
from strainflow.data.paths import data_root_for
from strainflow.train.trainer_det import TargetNormalizer, evaluate, train


def collate_raw(items):
    """Representation ablation: zero the 24 SLAT channels at collate time."""
    b = collate_varlen(items)
    b["latents"] = torch.zeros_like(b["latents"])
    return b

# model name -> (builder, default batch size fitted for ~10 GB alongside S1)
REGISTRY = {
    "unet3d": ("strainflow.baselines.unet3d", "build_unet3d", 2),
    "fno3d": ("strainflow.baselines.fno3d", "build_fno3d", 2),
    "gino": ("strainflow.baselines.gino", "build_gino", 2),
    "mgn": ("strainflow.baselines.mgn", "build_mgn", 2),
    "pito": ("strainflow.baselines.pito", "build_pito", 2),
    "pito_pi": ("strainflow.baselines.pito", "build_pito", 2),
    "transolver": ("strainflow.baselines.transolver", "build_transolver", 2),
    "transolver_plus": ("strainflow.baselines.transolver_plus", "build_transolver_plus", 2),
    "transolver_plus_nogumbel": ("strainflow.baselines.transolver_plus", "build_transolver_plus_nogumbel", 2),
    "gnot": ("strainflow.baselines.gnot", "build_gnot", 2),
}


def make_collate(base, latent_dropout: float):
    """Wrap a collate with per-sample SLAT-latent dropout (train split only).

    p=0 reproduces the plain SLAT arm; p=1 is equivalent to `--features raw`.
    Intermediate p forces the model to retain a geometry-only pathway so it
    cannot rely solely on family-identifying latent signatures -- which is
    exactly what collapses under geometry shift (ng: 0.670 raw -> 0.320 slat).
    Validation/test collate is left untouched, so latents are always present
    at eval time.
    """
    if latent_dropout <= 0.0:
        return base

    def coll(items):
        b = base(items)
        lat = b["latents"]
        keep = (torch.rand(lat.shape[0]) >= latent_dropout).to(lat.dtype)
        b["latents"] = lat * keep.view(-1, *([1] * (lat.dim() - 1)))
        return b

    return coll


def build_model(name: str, in_ch: int | None = None):
    import importlib

    mod_name, fn_name, _ = REGISTRY[name]
    fn = getattr(importlib.import_module(mod_name), fn_name)
    return fn(in_ch=in_ch) if in_ch is not None else fn()


def make_vol_loss(lam: float):
    """Volume-constancy residual in physical units: |e1 + e2 + ezz|."""

    def extra(pred_n, batch, tnorm):
        pred = tnorm.denorm(pred_n)
        m = batch["mask"]
        resid = (pred[..., 0] + pred[..., 1] + batch["ezz"]).abs()
        return lam * (resid * m).sum() / m.sum().clamp(min=1)

    return extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(REGISTRY))
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--ckpt-every", type=int, default=5000)
    ap.add_argument("--lam-vol", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true",
                    help="resume from <run-dir>/train_state.pt if present")
    ap.add_argument("--regime", default="shipped",
                    choices=["shipped", "family_holdout"])
    ap.add_argument("--holdout", nargs="*", default=[],
                    help="families held out entirely (S2 OOD regime)")
    ap.add_argument("--latent-dropout", type=float, default=0.0,
                    help="per-sample SLAT-latent dropout on the TRAIN split only")
    ap.add_argument("--features", default="slat", choices=["slat", "raw", "slat2"],
                    help="raw = zero SLAT channels; slat2 = TRELLIS-2 128-ch")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.batch is None:
        args.batch = REGISTRY[args.model][2]
    if args.run_dir is None:
        args.run_dir = f"runs/baseline_{args.model}"
    if args.smoke:
        args.steps, args.warmup, args.val_every = 200, 20, 100
        args.ckpt_every = 200
        args.run_dir = f"runs/smoke_{args.model}"

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"model={args.model} device={device} run_dir={run_dir} batch={args.batch}")

    if args.features == "slat2":
        assert args.model in ("pito", "pito_pi", "unet3d", "transolver",
                              "transolver_plus", "transolver_plus_nogumbel",
                              "gnot"), \
            "slat2 features not wired for this model"
    dr = data_root_for(args.features)
    idx = load_index(dr)
    hold = tuple(args.holdout)
    tr_rows = select_split(idx, "train", regime=args.regime, holdout_families=hold)
    va_rows = select_split(idx, "val", regime=args.regime, holdout_families=hold)
    theta_norm = ThetaNormalizer.fit(tr_rows)
    stages = ("beforeSB",)
    need_ezz = args.model == "pito_pi"
    tr_ds = StrainFieldDataset(dr, tr_rows, theta_norm, stages=stages,
                               return_ezz=need_ezz)
    va_ds = StrainFieldDataset(dr, va_rows, theta_norm, stages=stages)
    tnorm = TargetNormalizer.fit(tr_ds)

    coll = collate_raw if args.features == "raw" else collate_varlen
    tr_coll = make_collate(coll, args.latent_dropout)
    print(f"features={args.features} latent_dropout={args.latent_dropout}")
    tr_loader = DataLoader(tr_ds, batch_size=args.batch, shuffle=True,
                           collate_fn=tr_coll, num_workers=args.workers,
                           pin_memory=True, drop_last=True,
                           persistent_workers=args.workers > 0)
    va_loader = DataLoader(va_ds, batch_size=args.batch, shuffle=True,
                           collate_fn=coll, num_workers=2,
                           persistent_workers=True)

    model = build_model(args.model,
                        in_ch=(128 + 1 + 5) if args.features == "slat2" else None)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params={n_params / 1e6:.1f}M  train {len(tr_rows)} / val {len(va_rows)} sims")

    extra_loss = make_vol_loss(args.lam_vol) if need_ezz else None
    log_f = open(run_dir / "train_log.jsonl", "a")
    best = {"hotspot_iou": -1.0}

    def save(step, name, val=None):
        torch.save({"step": step, "model": model.state_dict(),
                    "tnorm": tnorm.state_dict(),
                    "theta_mean": theta_norm.mean, "theta_std": theta_norm.std,
                    "args": vars(args), "val": val}, run_dir / name)

    def on_log(rec):
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        if "val" in rec and rec["val"].get("hotspot_iou", -1) > best["hotspot_iou"]:
            best["hotspot_iou"] = rec["val"]["hotspot_iou"]
            save(rec["step"], "best.pt", val=rec["val"])

    def callback(step, model_):
        save(step, "last.pt")

    with open(run_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    train(model, tr_loader, tnorm, steps=args.steps, lr=args.lr,
          warmup=args.warmup, device=device, val_loader=va_loader,
          val_every=args.val_every, callback=callback,
          callback_every=args.ckpt_every, on_log=on_log,
          extra_loss=extra_loss,
          state_path=str(run_dir / "train_state.pt"), resume=args.resume)

    save(args.steps, "final.pt")
    print("\nFinal full-val evaluation:")
    metrics = evaluate(model, va_loader, tnorm, device=device, max_batches=200)
    for k, v in metrics.items():
        print(f"  {k}: {v:.5f}")
    on_log({"step": args.steps, "final_val": metrics})
    log_f.close()


if __name__ == "__main__":
    main()
