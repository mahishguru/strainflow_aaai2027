#!/usr/bin/env python
"""Split-conformal predictive distributions for DETERMINISTIC models.

A point predictor emits no predictive distribution, so Cov@90 / Width@90 /
CRPS are undefined for it. This script gives every deterministic run (raw
baselines and our Stage-1 anchors) a calibrated predictive distribution via
split conformal, so those columns can be filled in instead of left as "--".

Construction
------------
1. Calibrate on the held-in VAL split (never the holdout family), pooling
   per-voxel residuals  r = y - f(x)  of the eps1 channel.
2. At test time the predictive distribution for a voxel is the empirical
   residual distribution shifted to the prediction:

       samples_s(v) = f(x)(v) + r_s ,   r_s ~ pool

   drawn with the SAME number of samples S the flow uses, then scored with
   the exact estimators in strainflow/train/trainer_flow.py:

       lo, hi = 5% / 95% sample quantiles
       cov    = mean( lo <= y <= hi )
       width  = mean( hi - lo )
       CRPS   = E|X - y| - 0.5 E|X - X'|

Because the estimator, the sample count and the test sims are identical to
the flow's, baseline and StrainFlow uncertainty numbers are directly
comparable. Calibration is always in-distribution, so scoring on the holdout
family measures whether the calibration transfers under geometry shift.

Usage:
  python scripts/12_conformal_baseline.py --models s2L_raw_transolver_concave \
      --regime family_holdout --holdout concave_cr150_wa30 \
      --out runs/conformal_ood_baselines.json
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from strainflow.data.dataset import (
    StrainFieldDataset,
    ThetaNormalizer,
    collate_varlen,
    load_index,
    select_split,
)
from strainflow.data.paths import LADDER_BASE, data_root_for
from strainflow.train.trainer_det import TargetNormalizer, _fwd_kwargs

_ev = importlib.import_module("05_eval_test")
RUNS = _ev.RUNS
build_from_ckpt = _ev.build_from_ckpt
collate_raw = _ev.collate_raw   # defined locally in 05_eval_test.py


def _predict(model, batch, tnorm, device):
    batch = {k: (v.to(device) if torch.is_tensor(v) else v)
             for k, v in batch.items()}
    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=(device == "cuda")):
            pred_n = model(batch["latents"], batch["centers"], batch["theta"],
                           batch["stage"], batch["pad_mask"],
                           **_fwd_kwargs(model, batch))
    return tnorm.denorm(pred_n.float()), batch


def calibrate(model, loader, tnorm, device, pool_cap, max_batches):
    """Pool eps1 residuals y - f(x) on the held-in val split."""
    chunks, n = [], 0
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        pred, batch = _predict(model, batch, tnorm, device)
        m = batch["mask"]
        r = (batch["targets"][..., 0][m] - pred[..., 0][m]).detach()
        chunks.append(r)
        n += r.numel()
        if n >= pool_cap:
            break
    pool = torch.cat(chunks)
    if pool.numel() > pool_cap:
        idx = torch.randperm(pool.numel(), device=pool.device)[:pool_cap]
        pool = pool[idx]
    return pool.contiguous()


def score(model, loader, tnorm, device, pool, n_samples, max_batches, seed=0):
    gen = torch.Generator(device=device).manual_seed(seed)
    agg: dict[str, list[float]] = {}
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        pred, batch = _predict(model, batch, tnorm, device)
        m = batch["mask"]
        p1 = pred[..., 0][m]
        t1 = batch["targets"][..., 0][m]
        if p1.numel() == 0:
            continue
        idx = torch.randint(0, pool.numel(), (n_samples, p1.numel()),
                            generator=gen, device=device)
        s1 = p1[None] + pool[idx]                    # (S, V)
        lo = torch.quantile(s1, 0.05, dim=0)
        hi = torch.quantile(s1, 0.95, dim=0)
        agg.setdefault("coverage90_eps1", []).append(
            ((t1 >= lo) & (t1 <= hi)).float().mean().item())
        agg.setdefault("width90_eps1", []).append((hi - lo).mean().item())
        e_xy = (s1 - t1[None]).abs().mean().item()
        e_xx = (s1[:, None] - s1[None]).abs().mean().item()
        agg.setdefault("crps_eps1", []).append(e_xy - 0.5 * e_xx)
    return {k: float(np.nanmean(v)) for k, v in agg.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--ckpt", choices=("best", "final"), default="best")
    ap.add_argument("--regime", default="family_holdout",
                    choices=["shipped", "family_holdout"])
    ap.add_argument("--holdout", nargs="*", default=["concave_cr150_wa30"])
    ap.add_argument("--samples", type=int, default=32,
                    help="must match the flow's --samples for comparability")
    ap.add_argument("--pool", type=int, default=2_000_000,
                    help="max calibration residuals retained")
    ap.add_argument("--calib-batches", type=int, default=200)
    ap.add_argument("--max-batches", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="runs/conformal_baselines.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _cache: dict[str, tuple] = {}

    def data_ctx(features: str):
        # E3 ladder variants need their own tagged root; legacy keys unchanged
        key = (features if features in LADDER_BASE
               else "slat2" if features == "slat2" else "slat")
        if key not in _cache:
            d = data_root_for(key, tuple(args.holdout)
                              if args.regime == "family_holdout" else ())
            idx = load_index(d)
            # calibration is ALWAYS the held-in val split
            ca = select_split(idx, "val", regime="family_holdout",
                              holdout_families=tuple(args.holdout))
            te = select_split(idx, "test", regime=args.regime,
                              holdout_families=tuple(args.holdout))
            _cache[key] = (d, ca, te)
            print(f"[{key}] calib(val, held-in)={len(ca)} sims  "
                  f"test(regime={args.regime})={len(te)} sims", flush=True)
        return _cache[key]

    results: dict[str, dict] = {}
    for name in args.models:
        run_dir, kind, batch = RUNS[name]
        ckpt_path = Path(run_dir) / f"{args.ckpt}.pt"
        if not ckpt_path.exists():
            print(f"[skip] {name}: {ckpt_path} missing", flush=True)
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = build_from_ckpt(name, kind, ckpt)
        model.load_state_dict(ckpt["model"])
        model.to(device).eval()
        theta_norm = ThetaNormalizer(mean=ckpt["theta_mean"],
                                     std=ckpt["theta_std"])
        tn = ckpt["tnorm"]
        tnorm = TargetNormalizer(mean=tn["mean"], std=tn["std"])
        features = ckpt["args"].get("features", "slat")
        coll = collate_raw if features == "raw" else collate_varlen
        need_bdist = kind == "transformer_v2"
        dr, ca_rows, te_rows = data_ctx(features)

        def mk(rows):
            ds = StrainFieldDataset(dr, rows, theta_norm, stages=("beforeSB",),
                                    return_bdist=need_bdist)
            return DataLoader(ds, batch_size=batch, shuffle=False,
                              collate_fn=coll, num_workers=args.workers)

        print(f"\n=== {name} (step {ckpt['step']}, features={features}) ===",
              flush=True)
        pool = calibrate(model, mk(ca_rows), tnorm, device,
                         args.pool, args.calib_batches)
        q = torch.quantile(pool.abs().float(), 0.9).item()
        print(f"  calib pool={pool.numel()} residuals  "
              f"q90(|r|)={q:.5e}", flush=True)
        m = score(model, mk(te_rows), tnorm, device, pool,
                  args.samples, args.max_batches)
        print(f"  cov90={m['coverage90_eps1']:.4f}  "
              f"width90={m['width90_eps1']:.5e}  "
              f"crps={m['crps_eps1']:.5e}", flush=True)
        results[name] = {"ckpt": str(ckpt_path), "step": int(ckpt["step"]),
                         "features": features, "regime": args.regime,
                         "holdout": args.holdout, "samples": args.samples,
                         "calib_pool": int(pool.numel()),
                         "calib_q90_abs_resid": q, "overall": m}
        del model, pool
        if device == "cuda":
            torch.cuda.empty_cache()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
