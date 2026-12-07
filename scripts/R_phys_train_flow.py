#!/usr/bin/env python
"""Training of the anchored residual flow with a choice of third channel
(Appendix D). Copy of 09_train_h2p.py that adds --ezz-target {global,thickness}.
global (default) = legacy third channel strain_tensor_mean[:,2] (global zz);
thickness = FE through-thickness strain eps_t = tr(E) - e1 - e2.
Everything else is identical to 09_train_h2p.py.

H2.1 "StrainFlow": anchored residual rectified flow (headline model).

Innovations over the plain H2 flow head:
  1. Deterministic anchor: a frozen v1 operator predicts (eps1, eps2); the
     anchor ezz is constructed as -(e1+e2) (volume constancy, exactly zero
     trace). The flow learns the RESIDUAL distribution r = y - anchor, and
     predictions are anchor + sample-mean residual — an error-correcting
     posterior on top of the best deterministic operator, so the mean
     matches-or-beats v1 by construction while keeping calibrated UQ.
  2. EMA weights (decay 0.999) for validation/checkpoints — fixes the
     late-training val sag observed in the plain H2 run.
  3. Logit-normal timestep sampling (SD3) — concentrates capacity at the
     hard mid-trajectory times.
Trace guidance stays exactly valid: tr(anchor) = 0, so guiding the residual
trace guides the full prediction.

Usage:
  python scripts/R_phys_train_flow.py --ezz-target thickness --features slat \
      --anchor-ckpt runs/s1_v1/best.pt --run-dir runs/R_phys_flowT_slat1
  python scripts/R_phys_train_flow.py --smoke --batch 2  # wiring test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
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
from strainflow.models.h2_flow import StrainFlowTransformer
from strainflow.train.trainer_det import TargetNormalizer
from strainflow.train.trainer_flow import (
    evaluate_flow,
    fit_tnorm3,
    build_anchor_from_ckpt,
    make_anchor,
    targets3,
    train_flow,
)


def collate_raw(items):
    """Representation arm: zero the 24 SLAT channels at collate time.

    Architecture/params identical (flow AND its raw-trained anchor); the
    models see geometry (positional encoding of centers) + theta + stage.
    """
    b = collate_varlen(items)
    b["latents"] = torch.zeros_like(b["latents"])
    return b


def make_collate(features: str, latent_dropout: float = 0.0):
    """Collate with optional per-sample SLAT-latent dropout (train only).

    Mirrors 02_train_s1.py so the flow stage is trained under the same
    latent-dropout regime as its (already-dropout-trained) anchor: both the
    frozen anchor forward pass and the flow's own conditioning see the same
    per-sample dropped/kept latents, consistent with what the anchor itself
    saw at anchor-training time.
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


def load_anchor(ckpt_path: str, device: str):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_anchor_from_ckpt(ck)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tn = ck["tnorm"]
    anchor_tnorm = TargetNormalizer(mean=tn["mean"], std=tn["std"])
    return model, anchor_tnorm, ck


def fit_rnorm(anchor_model, anchor_tnorm, ds, device,
              n_batches: int = 32, batch: int = 8,
              coll=collate_varlen) -> TargetNormalizer:
    """Residual normalizer over (y3 - anchor3) on valid voxels."""
    loader = DataLoader(ds, batch_size=batch, shuffle=True,
                        collate_fn=coll, num_workers=2,
                        generator=torch.Generator().manual_seed(0))
    vals = []
    with torch.no_grad():
        for i, b in enumerate(loader):
            if i >= n_batches:
                break
            b = {k: v.to(device) if torch.is_tensor(v) else v
                 for k, v in b.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=(device == "cuda")):
                a3 = make_anchor(anchor_model, anchor_tnorm, b).float()
            r = (targets3(b) - a3)[b["mask"]]
            vals.append(r.cpu())
    v = torch.cat(vals)
    return TargetNormalizer(mean=v.mean(0), std=v.std(0).clamp(min=1e-8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="runs/h2p_flow")
    ap.add_argument("--anchor-ckpt", default="runs/s1_v1/best.pt")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--tdist", default="lognorm", choices=["uniform", "lognorm"])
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
    ap.add_argument("--latent-dropout", type=float, default=0.0,
                    help="per-sample probability of zeroing the SLAT latents "
                         "during TRAINING only (val always keeps them); "
                         "anchor should already be dropout-trained to match")
    ap.add_argument("--features", default="slat", choices=FEATURE_CHOICES,
                    help="anchor must be trained with the same features "
                         "(raw/slat2); slat2 = TRELLIS-2 128-ch tokens")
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
    ap.add_argument("--ezz-target", default="global", choices=["global", "thickness"],
                    help="third flow channel: legacy global zz or FE thickness strain")
    ap.add_argument("--smoke", action="store_true", help="200-step wiring test")
    args = ap.parse_args()
    if args.smoke:
        args.steps, args.warmup = 200, 20
        args.val_every, args.ckpt_every = 100, 200
        args.val_batches, args.val_samples, args.val_steps = 2, 4, 10
        args.run_dir = "runs/smoke_h2p"

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={device} run_dir={run_dir}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # ---- anchor -------------------------------------------------------- #
    anchor_model, anchor_tnorm, ack = load_anchor(args.anchor_ckpt, device)
    print(f"anchor: {args.anchor_ckpt} step={ack['step']} "
          f"(frozen deterministic v1)")

    # ---- data ---------------------------------------------------------- #
    dr = data_root_for(args.features, args.holdout)
    if args.features in LADDER_BASE:
        # E3 ladder variant: record feature provenance (fit families of any
        # PCA/standardization) in the checkpoint args; legacy args unchanged
        from strainflow.data.features import describe

        vars(args).update(describe(args.features, args.holdout))
        print(f"feature variant {args.features}: "
              f"{ {k: v for k, v in vars(args).items() if k.startswith('feature_')} }")
    idx = load_index(dr)
    tr_rows = select_split(idx, "train", regime=args.regime,
                           holdout_families=tuple(args.holdout))
    va_rows = select_split(idx, "val", regime=args.regime,
                           holdout_families=tuple(args.holdout))
    print(f"regime={args.regime} holdout={args.holdout}: "
          f"train {len(tr_rows)} / val {len(va_rows)} sims")

    theta_norm = ThetaNormalizer.fit(tr_rows)
    if not np.allclose(theta_norm.mean, ack["theta_mean"], atol=1e-6):
        print("WARNING: theta stats differ from anchor ckpt "
              "(regime mismatch with anchor training?)")
    stages = ("beforeSB",)
    tr_ds = StrainFieldDataset(dr, tr_rows, theta_norm, stages=stages, return_ezz=True,
                               ezz_kind=args.ezz_target)
    va_ds = StrainFieldDataset(dr, va_rows, theta_norm, stages=stages, return_ezz=True,
                               ezz_kind=args.ezz_target)
    print(f"ezz target: {args.ezz_target}")

    tnorm = fit_tnorm3(tr_ds)  # target3 stats: normalizes anchor conditioning
    coll = collate_raw if args.features == "raw" else collate_varlen
    tr_coll = collate_from_args(coll, args)
    print(f"features={args.features} aug: {aug_summary(args)}")
    if args.features != "slat":
        af = ack["args"].get("features", "slat")
        assert af == args.features, (
            f"{args.features} flow needs a {args.features}-trained anchor, "
            f"got features={af} in {args.anchor_ckpt}")
    rnorm = fit_rnorm(anchor_model, anchor_tnorm, tr_ds, device, coll=coll)
    # Floor the residual std at 10% of the target std: with a near-perfect
    # anchor the raw residual std collapses (~1e-3), which amplifies heavy
    # tails by ~1e3x in normalized space and destabilizes flow training.
    rnorm = TargetNormalizer(mean=rnorm.mean,
                             std=torch.maximum(rnorm.std, 0.1 * tnorm.std))
    print(f"target3 stats: mean={tnorm.mean.tolist()} std={tnorm.std.tolist()}")
    print(f"residual stats: mean={rnorm.mean.tolist()} std={rnorm.std.tolist()}")

    tr_loader = DataLoader(tr_ds, batch_size=args.batch, shuffle=True,
                           collate_fn=tr_coll, num_workers=args.workers,
                           pin_memory=True, drop_last=True,
                           persistent_workers=args.workers > 0)
    va_loader = DataLoader(va_ds, batch_size=args.batch, shuffle=True,
                           collate_fn=coll, num_workers=2,
                           persistent_workers=True)

    # ---- model --------------------------------------------------------- #
    model = StrainFlowTransformer(in_channels=FEATURE_CHANNELS[args.features],
                                  dim=args.dim, depth=args.depth,
                                  n_heads=args.dim // 64, anchor_channels=3,
                                  pe_sigma=args.pe_sigma,
                                  pe_nfreq=args.pe_nfreq,
                                  pe_type=args.pe_type,
                                  latent_gate=args.latent_gate)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: dim={args.dim} depth={args.depth} params={n_params/1e6:.1f}M "
          f"(anchored, ema={args.ema}, tdist={args.tdist})")

    log_f = open(run_dir / "train_log.jsonl", "a")
    best = {"hotspot_iou": -1.0}

    def save(step, name, val=None):
        torch.save({
            "step": step, "model": model.state_dict(),
            "tnorm": tnorm.state_dict(), "rnorm": rnorm.state_dict(),
            "theta_mean": theta_norm.mean, "theta_std": theta_norm.std,
            "anchor_ckpt": str(args.anchor_ckpt), "kind": "h2_anchored",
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
                             max_batches=args.val_batches, seed=args.seed,
                             anchor_model=anchor_model,
                             anchor_tnorm=anchor_tnorm, rnorm=rnorm)

    def callback(step, model_):
        if step % args.ckpt_every == 0:
            save(step, "last.pt")

    # ---- train ----------------------------------------------------------- #
    with open(run_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    train_flow(model, tr_loader, tnorm, steps=args.steps, lr=args.lr,
               warmup=args.warmup, grad_clip=args.grad_clip, device=device, val_fn=val_fn,
               val_every=args.val_every, callback=callback,
               callback_every=args.ckpt_every, on_log=on_log,
               ema_decay=args.ema, time_dist=args.tdist,
               anchor_model=anchor_model, anchor_tnorm=anchor_tnorm,
               rnorm=rnorm,
               state_path=str(run_dir / "train_state.pt"), resume=args.resume)

    save(args.steps, "final.pt")  # model now holds EMA weights
    print("\nFinal full-val evaluation (S=16, EMA weights):")
    metrics = evaluate_flow(model, va_loader, tnorm, device=device,
                            n_samples=16, n_steps=args.val_steps,
                            max_batches=50, seed=args.seed,
                            anchor_model=anchor_model,
                            anchor_tnorm=anchor_tnorm, rnorm=rnorm)
    for k, v in metrics.items():
        print(f"  {k}: {v:.5f}")
    on_log({"step": args.steps, "final_val": metrics})
    log_f.close()


if __name__ == "__main__":
    main()
