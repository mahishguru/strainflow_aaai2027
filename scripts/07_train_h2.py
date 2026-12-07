#!/usr/bin/env python
"""S1 training of the H2 rectified-flow head (StrainFlow headline model).

Same data protocol as v1 (shipped split, all 8 families, both stages), but
targets are (eps1, eps2, ezz) and the objective is flow matching. No physics
loss in training (see memories/repo/physics_h2_verdict.md); trace guidance is
an inference-time option evaluated separately.

Usage:
  nohup python scripts/07_train_h2.py --run-dir runs/h2_flow &
  python scripts/07_train_h2.py --smoke   # wiring test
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
from strainflow.data.paths import FEATURE_CHANNELS, data_root_for
from strainflow.models.h2_flow import StrainFlowTransformer
from strainflow.train.trainer_flow import evaluate_flow, fit_tnorm3, train_flow


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="runs/h2_flow")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--val-samples", type=int, default=8)
    ap.add_argument("--val-steps", type=int, default=25)
    ap.add_argument("--val-batches", type=int, default=12)
    ap.add_argument("--ckpt-every", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true",
                    help="resume from <run-dir>/train_state.pt if present")
    ap.add_argument("--regime", default="shipped",
                    choices=["shipped", "family_holdout"])
    ap.add_argument("--holdout", nargs="*", default=[],
                    help="families held out entirely (S2 OOD regime)")
    ap.add_argument("--features", default="slat", choices=["slat", "slat2"],
                    help="slat2 = TRELLIS-2 128-ch latents (data2/)")
    ap.add_argument("--smoke", action="store_true", help="200-step wiring test")
    args = ap.parse_args()
    if args.smoke:
        args.steps, args.warmup = 200, 20
        args.val_every, args.ckpt_every = 100, 200
        args.val_batches, args.val_samples, args.val_steps = 2, 4, 10
        args.run_dir = "runs/smoke_h2"

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={device} run_dir={run_dir}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # ---- data --------------------------------------------------------- #
    dr = data_root_for(args.features)
    idx = load_index(dr)
    tr_rows = select_split(idx, "train", regime=args.regime,
                           holdout_families=tuple(args.holdout))
    va_rows = select_split(idx, "val", regime=args.regime,
                           holdout_families=tuple(args.holdout))
    print(f"regime={args.regime} holdout={args.holdout}: "
          f"train {len(tr_rows)} / val {len(va_rows)} sims")
    print(f"S1 shipped split: train {len(tr_rows)} sims, val {len(va_rows)} sims")

    theta_norm = ThetaNormalizer.fit(tr_rows)
    stages = ("beforeSB",)
    tr_ds = StrainFieldDataset(dr, tr_rows, theta_norm, stages=stages, return_ezz=True)
    va_ds = StrainFieldDataset(dr, va_rows, theta_norm, stages=stages, return_ezz=True)

    tnorm = fit_tnorm3(tr_ds)
    print(f"target3 stats: mean={tnorm.mean.tolist()} std={tnorm.std.tolist()}")

    tr_loader = DataLoader(tr_ds, batch_size=args.batch, shuffle=True,
                           collate_fn=collate_varlen, num_workers=args.workers,
                           pin_memory=True, drop_last=True,
                           persistent_workers=args.workers > 0)
    va_loader = DataLoader(va_ds, batch_size=args.batch, shuffle=True,
                           collate_fn=collate_varlen, num_workers=2,
                           persistent_workers=True)

    # ---- model -------------------------------------------------------- #
    model = StrainFlowTransformer(in_channels=FEATURE_CHANNELS[args.features],
                                  dim=args.dim, depth=args.depth,
                                  n_heads=args.dim // 64)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: dim={args.dim} depth={args.depth} params={n_params/1e6:.1f}M")

    log_f = open(run_dir / "train_log.jsonl", "a")
    best = {"hotspot_iou": -1.0}

    def save(step, name, val=None):
        torch.save({
            "step": step, "model": model.state_dict(),
            "tnorm": tnorm.state_dict(),
            "theta_mean": theta_norm.mean, "theta_std": theta_norm.std,
            "args": vars(args), "val": val,
        }, run_dir / name)

    def on_log(rec):
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        if "val" in rec and rec["val"].get("hotspot_iou", -1) > best["hotspot_iou"]:
            best["hotspot_iou"] = rec["val"]["hotspot_iou"]
            save(rec["step"], "best.pt", val=rec["val"])

    def val_fn(model_):
        return evaluate_flow(model_, va_loader, tnorm, device=device,
                             n_samples=args.val_samples, n_steps=args.val_steps,
                             max_batches=args.val_batches, seed=args.seed)

    def callback(step, model_):
        if step % args.ckpt_every == 0:
            save(step, "last.pt")

    # ---- train -------------------------------------------------------- #
    with open(run_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    train_flow(model, tr_loader, tnorm, steps=args.steps, lr=args.lr,
               warmup=args.warmup, device=device, val_fn=val_fn,
               val_every=args.val_every, callback=callback,
               callback_every=args.ckpt_every, on_log=on_log,
               state_path=str(run_dir / "train_state.pt"), resume=args.resume)

    save(args.steps, "final.pt")
    print("\nFinal full-val evaluation (S=16):")
    metrics = evaluate_flow(model, va_loader, tnorm, device=device,
                            n_samples=16, n_steps=args.val_steps,
                            max_batches=50, seed=args.seed)
    for k, v in metrics.items():
        print(f"  {k}: {v:.5f}")
    on_log({"step": args.steps, "final_val": metrics})
    log_f.close()


if __name__ == "__main__":
    main()
