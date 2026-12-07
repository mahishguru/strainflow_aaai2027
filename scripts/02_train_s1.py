#!/usr/bin/env python
"""S1 (in-distribution) training of H1 with architecture-innovation sensors.

Split: shipped `split` column (train/val), all 8 families, both stages.
Sensors (I1-I6, see strainflow/train/sensors.py) run every --sensors-every
steps on a fixed probe batch; results in <run_dir>/sensors.jsonl.

Usage:
  python scripts/02_train_s1.py --run-dir runs/s1_v1 --steps 30000
  python scripts/02_train_s1.py --smoke        # 200-step wiring test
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
from strainflow.data.augment import aug_summary, collate_from_args
from strainflow.data.paths import (FEATURE_CHANNELS, FEATURE_CHOICES,
                                   LADDER_BASE, data_root_for)
from strainflow.models.h1_det import StrainFieldTransformer
from strainflow.train.sensors import SensorSuite
from strainflow.train.trainer_det import TargetNormalizer, evaluate, train


def collate_raw(items):
    """Representation ablation: zero the 24 SLAT channels at collate time.

    Architecture/params identical; the model sees geometry (positional
    encoding of centers) + theta + stage only.
    """
    b = collate_varlen(items)
    b["latents"] = torch.zeros_like(b["latents"])
    return b


def make_collate(features: str, latent_dropout: float = 0.0):
    """Collate with optional per-sample SLAT-latent dropout (train only).

    latent_dropout=0 reproduces the plain arm; 1.0 is equivalent to
    `--features raw`. Intermediate p forces the model to keep a
    geometry-only pathway so it cannot rely solely on family-identifying
    latent signatures, which is what breaks under geometry shift.
    """
    base = collate_raw if features == "raw" else collate_varlen
    if latent_dropout <= 0.0:
        return base

    def coll(items):
        b = base(items)
        lat = b["latents"]
        keep = (torch.rand(lat.shape[0]) >= latent_dropout).to(lat.dtype)
        b["latents"] = lat * keep.view(-1, *([1] * (lat.dim() - 1)))
        return b

    return coll


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="runs/s1_v1")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--sensors-every", type=int, default=2000)
    ap.add_argument("--ckpt-every", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true",
                    help="resume from <run-dir>/train_state.pt if present")
    ap.add_argument("--regime", default="shipped",
                    choices=["shipped", "family_holdout"])
    ap.add_argument("--holdout", nargs="*", default=[],
                    help="families held out entirely (S2 OOD regime)")
    ap.add_argument("--features", default="slat", choices=FEATURE_CHOICES,
                    help="raw = zero SLAT channels (representation ablation); "
                         "slat2 = TRELLIS-2 128-ch tokens (data2/)")
    ap.add_argument("--latent-dropout", type=float, default=0.0,
                    help="per-sample probability of zeroing the SLAT latents "
                         "during TRAINING only (val/probe always keep them)")
    ap.add_argument("--pe-sigma", type=float, default=10.0,
                    help="positional-encoding scale (random: Gaussian std; "
                         "axis: base band, doubled per level)")
    ap.add_argument("--pe-nfreq", type=int, default=32,
                    help="frequencies per PE (axis: per coordinate axis)")
    ap.add_argument("--pe-type", default="random", choices=["random", "axis"],
                    help="random Gaussian Fourier features (v1 default) or "
                         "NeRF-style axis-aligned log-spaced bands")
    ap.add_argument("--latent-gate", action="store_true",
                    help="zero-init scalar gate on the latent pathway")
    ap.add_argument("--latent-noise", type=float, default=0.0,
                    help="std of Gaussian noise added to standardized latents")
    ap.add_argument("--coord-jitter", type=float, default=0.0,
                    help="std of Gaussian noise on token centers "
                         "(one voxel pitch = 1/64 = 0.0156)")
    ap.add_argument("--token-dropout", type=float, default=0.0,
                    help="per-token probability of masking a token out")
    ap.add_argument("--sym-aug", action="store_true",
                    help="random x/y mirrors and x<->y swap of token centers; "
                         "principal strains are invariant, so labels hold")
    ap.add_argument("--smoke", action="store_true", help="200-step wiring test")
    args = ap.parse_args()
    if args.smoke:
        args.steps, args.warmup = 200, 20
        args.val_every = args.sensors_every = 100
        args.ckpt_every = 200
        args.run_dir = "runs/smoke"

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={device} run_dir={run_dir}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # ---- data --------------------------------------------------------- #
    dr = data_root_for(args.features, args.holdout)
    if args.features in LADDER_BASE:
        # E3 ladder variant: record feature provenance (fit families of any
        # PCA/standardization) in the checkpoint args; legacy args unchanged
        from strainflow.data.features import describe

        vars(args).update(describe(args.features, args.holdout))
        print(f"feature variant {args.features}: "
              f"{ {k: v for k, v in vars(args).items() if k.startswith('feature_')} }")
    idx = load_index(dr)
    hold = tuple(args.holdout)
    tr_rows = select_split(idx, "train", regime=args.regime, holdout_families=hold)
    va_rows = select_split(idx, "val", regime=args.regime, holdout_families=hold)
    print(f"regime={args.regime} holdout={list(hold)}: "
          f"train {len(tr_rows)} sims, val {len(va_rows)} sims")

    theta_norm = ThetaNormalizer.fit(tr_rows)
    stages = ("beforeSB",)
    tr_ds = StrainFieldDataset(dr, tr_rows, theta_norm, stages=stages)
    va_ds = StrainFieldDataset(dr, va_rows, theta_norm, stages=stages)
    probe_ds = StrainFieldDataset(dr, va_rows.head(8), theta_norm,
                                  stages=("beforeSB",), return_ezz=True)

    tnorm = TargetNormalizer.fit(tr_ds)
    print(f"target stats: mean={tnorm.mean.tolist()} std={tnorm.std.tolist()}")

    coll = collate_raw if args.features == "raw" else collate_varlen
    tr_coll = collate_from_args(coll, args)
    print(f"features={args.features} aug: {aug_summary(args)}")
    tr_loader = DataLoader(tr_ds, batch_size=args.batch, shuffle=True,
                           collate_fn=tr_coll, num_workers=args.workers,
                           pin_memory=True, drop_last=True,
                           persistent_workers=args.workers > 0)
    va_loader = DataLoader(va_ds, batch_size=args.batch, shuffle=True,
                           collate_fn=coll, num_workers=2,
                           persistent_workers=True)
    probe_batch = coll([probe_ds[i] for i in range(len(probe_ds))])

    # ---- model -------------------------------------------------------- #
    model = StrainFieldTransformer(in_channels=FEATURE_CHANNELS[args.features],
                                   dim=args.dim, depth=args.depth,
                                   n_heads=args.dim // 64,
                                   pe_sigma=args.pe_sigma,
                                   pe_nfreq=args.pe_nfreq,
                                   pe_type=args.pe_type,
                                   latent_gate=args.latent_gate)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: dim={args.dim} depth={args.depth} params={n_params/1e6:.1f}M "
          f"pe={args.pe_type}(sigma={args.pe_sigma}, nfreq={args.pe_nfreq}) "
          f"latent_gate={args.latent_gate}")

    sensors = SensorSuite(probe_batch, tnorm, run_dir / "sensors.jsonl", device=device)
    log_f = open(run_dir / "train_log.jsonl", "a")
    best = {"hotspot_iou": -1.0}

    def on_log(rec):
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        if "val" in rec and rec["val"].get("hotspot_iou", -1) > best["hotspot_iou"]:
            best["hotspot_iou"] = rec["val"]["hotspot_iou"]
            save(rec["step"], "best.pt", val=rec["val"])

    def save(step, name, val=None):
        torch.save({
            "step": step, "model": model.state_dict(),
            "tnorm": tnorm.state_dict(),
            "theta_mean": theta_norm.mean, "theta_std": theta_norm.std,
            "args": vars(args), "val": val,
        }, run_dir / name)

    def callback(step, model_):
        sensors.run(step, model_)
        if step % args.ckpt_every == 0:
            save(step, "last.pt")

    # ---- train -------------------------------------------------------- #
    with open(run_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    train(model, tr_loader, tnorm, steps=args.steps, lr=args.lr,
          warmup=args.warmup, device=device, val_loader=va_loader,
          val_every=args.val_every, callback=callback,
          callback_every=args.sensors_every, on_log=on_log,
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
