#!/usr/bin/env python
"""Evaluate all trained models on the shipped TEST split (never seen).

Scores StrainFlow v1, v2, and the 6 baselines on the 3,247 test sims
(both stages), overall and per-family. Uses each run's best.pt (best val
hotspot_iou) and the normalizers stored inside the checkpoint, so the
evaluation is exactly consistent with training.

Usage:
  python scripts/05_eval_test.py                       # all available runs
  python scripts/05_eval_test.py --models s1_v1 s1_v2  # subset
  python scripts/05_eval_test.py --ckpt final          # use final.pt instead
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
from strainflow.data.paths import FEATURE_CHANNELS, LADDER_BASE, data_root_for
from strainflow.train.trainer_det import TargetNormalizer, evaluate

# name -> (run_dir, kind, eval batch size)
RUNS = {
    "s1_v1": ("runs/s1_v1", "transformer", 8),
    "s1_v2": ("runs/s1_v2", "transformer_v2", 8),
    "unet3d": ("runs/baseline_unet3d", "baseline", 2),
    "fno3d": ("runs/baseline_fno3d", "baseline", 2),
    "pito": ("runs/baseline_pito", "baseline", 2),
    "pito_pi": ("runs/baseline_pito_pi", "baseline", 2),  # arch shared with pito
    "mgn": ("runs/baseline_mgn", "baseline", 2),
    "gino": ("runs/baseline_gino", "baseline", 2),
    # raw-geometry representation arm (T1 raw block); features auto-read
    # from each ckpt's args -> latents zeroed at collate
    "raw_v1": ("runs/raw_v1", "transformer", 8),
    "raw_unet3d": ("runs/raw_unet3d", "baseline", 2),
    "raw_fno3d": ("runs/raw_fno3d", "baseline", 2),
    "raw_pito": ("runs/raw_pito", "baseline", 2),
    "raw_pito_pi": ("runs/raw_pito_pi", "baseline", 2),
    "raw_mgn": ("runs/raw_mgn", "baseline", 2),
    "raw_gino": ("runs/raw_gino", "baseline", 2),
    "raw_transolver": ("runs/raw_transolver", "baseline", 2),
    "raw_transolver_plus": ("runs/raw_transolver_plus", "baseline", 2),
    "raw_gnot": ("runs/raw_gnot", "baseline", 2),
    # TRELLIS-2 (128-ch) representation arm; data root auto-selected
    "v1_slat2": ("runs/v1_slat2", "transformer", 8),
    # LOFO retrained runs (evaluate with --regime family_holdout --holdout <fam>)
    "s2_v1_concave": ("runs/s2_v1_concave", "transformer", 8),
    "s2_v2_concave": ("runs/s2_v2_concave", "transformer_v2", 8),
    "s2_unet3d_concave": ("runs/s2_unet3d_concave", "baseline", 2),
    "s2_fno3d_concave": ("runs/s2_fno3d_concave", "baseline", 2),
    "s2_pito_concave": ("runs/s2_pito_concave", "baseline", 2),
    "s2_pito_pi_concave": ("runs/s2_pito_pi_concave", "baseline", 2),
    "s2_mgn_concave": ("runs/s2_mgn_concave", "baseline", 2),
    "s2_gino_concave": ("runs/s2_gino_concave", "baseline", 2),
    "s2_raw_v1_concave": ("runs/s2_raw_v1_concave", "transformer", 8),
    "s2_raw_unet3d_concave": ("runs/s2_raw_unet3d_concave", "baseline", 2),
    "s2_raw_fno3d_concave": ("runs/s2_raw_fno3d_concave", "baseline", 2),
    "s2_raw_pito_concave": ("runs/s2_raw_pito_concave", "baseline", 2),
    "s2_raw_pito_pi_concave": ("runs/s2_raw_pito_pi_concave", "baseline", 2),
    "s2_raw_mgn_concave": ("runs/s2_raw_mgn_concave", "baseline", 2),
    "s2_raw_gino_concave": ("runs/s2_raw_gino_concave", "baseline", 2),
    "s2_raw_transolver_concave": ("runs/s2_raw_transolver_concave", "baseline", 2),
    "s2_raw_transolver_plus_concave": ("runs/s2_raw_transolver_plus_concave", "baseline", 2),
    "s2_raw_gnot_concave": ("runs/s2_raw_gnot_concave", "baseline", 2),
    "s2_v1_slat2_concave": ("runs/s2_v1_slat2_concave", "transformer", 8),
    "pito_slat2": ("runs/pito_slat2", "baseline", 2),
    "unet3d_slat2": ("runs/unet3d_slat2", "baseline", 2),
    "s2_v1_convex": ("runs/s2_v1_convex", "transformer", 8),
    "s2_v1_slat2_convex": ("runs/s2_v1_slat2_convex", "transformer", 8),
    "s2_raw_v1_convex": ("runs/s2_raw_v1_convex", "transformer", 8),
    "s2_raw_fno3d_convex": ("runs/s2_raw_fno3d_convex", "baseline", 2),
    "s2_raw_pito_convex": ("runs/s2_raw_pito_convex", "baseline", 2),
    "s2_raw_mgn_convex": ("runs/s2_raw_mgn_convex", "baseline", 2),
    "s2_raw_transolver_convex": ("runs/s2_raw_transolver_convex", "baseline", 2),
    "s2_raw_transolver_plus_convex": ("runs/s2_raw_transolver_plus_convex", "baseline", 2),
    "raw_transolver_plus_ng": ("runs/raw_transolver_plus_ng", "baseline", 2),
    "s2_raw_transolver_plus_ng_concave": ("runs/s2_raw_transolver_plus_ng_concave", "baseline", 2),
    "s2_raw_transolver_plus_ng_convex": ("runs/s2_raw_transolver_plus_ng_convex", "baseline", 2),
    "s2_raw_gnot_convex": ("runs/s2_raw_gnot_convex", "baseline", 2),
    # Large-family LOFO holdout (concave_cr150_wa30, 5346 sims, 14.2% of
    # databank) input-matched grid: every baseline trained with BOTH slat
    # (real TRELLIS latents) and raw (latents zeroed) arms.
    # large-holdout anchors (Stage-1)
    "s2L_v1_concave": ("runs/s2L_v1_concave", "transformer", 8),
    "s2L_v1_slat2_concave": ("runs/s2L_v1_slat2_concave", "transformer", 8),
    "s2L_raw_v1_concave": ("runs/s2L_raw_v1_concave", "transformer", 8),
    "s2L_v1_dropout_concave": ("runs/s2L_v1_dropout_concave", "transformer", 8),
    "s2L_raw_unet3d_concave": ("runs/s2L_raw_unet3d_concave", "baseline", 2),
    "s2L_raw_fno3d_concave": ("runs/s2L_raw_fno3d_concave", "baseline", 2),
    "s2L_raw_gino_concave": ("runs/s2L_raw_gino_concave", "baseline", 2),
    "s2L_raw_mgn_concave": ("runs/s2L_raw_mgn_concave", "baseline", 2),
    "s2L_raw_pito_concave": ("runs/s2L_raw_pito_concave", "baseline", 2),
    "s2L_raw_pito_pi_concave": ("runs/s2L_raw_pito_pi_concave", "baseline", 2),
    "s2L_raw_transolver_concave": ("runs/s2L_raw_transolver_concave", "baseline", 2),
    "s2L_raw_transolver_plus_concave": ("runs/s2L_raw_transolver_plus_concave", "baseline", 2),
    "s2L_raw_transolver_plus_ng_concave": ("runs/s2L_raw_transolver_plus_ng_concave", "baseline", 2),
    "s2L_raw_gnot_concave": ("runs/s2L_raw_gnot_concave", "baseline", 2),
    # SLAT-feature baseline-architecture lanes (slice bottleneck + latents)
    "s2L_slat_transolver_plus_ng_concave":
        ("runs/s2L_slat_transolver_plus_ng_concave", "baseline", 2),
    "s2L_slat2_transolver_plus_ng_concave":
        ("runs/s2L_slat2_transolver_plus_ng_concave", "baseline", 2),
    "s2L_slat_transolver_plus_concave":
        ("runs/s2L_slat_transolver_plus_concave", "baseline", 2),
    "s2L_slat_transolver_concave":
        ("runs/s2L_slat_transolver_concave", "baseline", 2),
    "s2L_slat_gnot_concave": ("runs/s2L_slat_gnot_concave", "baseline", 2),
    "s2L_slat_unet3d_concave": ("runs/s2L_slat_unet3d_concave", "baseline", 2),
}

BASELINE_BUILDERS = {
    "unet3d": ("strainflow.baselines.unet3d", "build_unet3d"),
    "fno3d": ("strainflow.baselines.fno3d", "build_fno3d"),
    "gino": ("strainflow.baselines.gino", "build_gino"),
    "mgn": ("strainflow.baselines.mgn", "build_mgn"),
    "pito": ("strainflow.baselines.pito", "build_pito"),
    "pito_pi": ("strainflow.baselines.pito", "build_pito"),
    "transolver": ("strainflow.baselines.transolver", "build_transolver"),
    "transolver_plus": ("strainflow.baselines.transolver_plus", "build_transolver_plus"),
    # Gumbel noise is applied only when training, so at eval this is identical
    # to build_transolver_plus; registered so config-based lookup resolves.
    "transolver_plus_nogumbel": ("strainflow.baselines.transolver_plus",
                                 "build_transolver_plus_nogumbel"),
    "gnot": ("strainflow.baselines.gnot", "build_gnot"),
}


def collate_raw(items):
    b = collate_varlen(items)
    b["latents"] = torch.zeros_like(b["latents"])
    return b


def build_from_ckpt(name: str, kind: str, ckpt: dict) -> torch.nn.Module:
    if kind.startswith("transformer"):
        from strainflow.models.h1_det import StrainFieldTransformer

        a = ckpt["args"]
        return StrainFieldTransformer(
            in_channels=FEATURE_CHANNELS[a.get("features", "slat")],
            dim=a["dim"], depth=a["depth"],
            n_heads=a["dim"] // 64,
            use_bdist=(kind == "transformer_v2"),
            pe_sigma=a.get("pe_sigma", 10.0),
            pe_nfreq=a.get("pe_nfreq", 32),
            pe_type=a.get("pe_type", "random"),
            latent_gate=a.get("latent_gate", False))
    import importlib

    try:
        key = next(k for k in sorted(BASELINE_BUILDERS, key=len, reverse=True)
                   if k in name)
    except StopIteration:
        # Sweep runs are not named after their architecture; fall back to the
        # model recorded in the checkpoint. Existing runs still use the name.
        key = ckpt["args"]["model"]
    mod, fn = BASELINE_BUILDERS[key]
    builder = getattr(importlib.import_module(mod), fn)
    if ckpt["args"].get("features") == "slat2":
        return builder(in_ch=128 + 1 + 5)
    return builder()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*",
                    default=sorted(n for n in RUNS if not n.startswith("s2_")))
    ap.add_argument("--ckpt", choices=("best", "final"), default="best")
    ap.add_argument("--regime", default="shipped",
                    choices=["shipped", "family_holdout"])
    ap.add_argument("--holdout", nargs="*", default=["concave_cr100_wa20"],
                    help="holdout families (family_holdout regime only)")
    ap.add_argument("--out", default="runs/test_eval.json")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    # AUTO-REGISTER: sweep runs follow the standard layout, so resolve any
    # unknown name to runs/<name> instead of hand-editing REG every round.
    for _m in (args.models or []):
        if _m not in RUNS:
            _cfg = Path(f"runs/{_m}/config.json")
            _kind, _bs = "baseline", 2
            if _cfg.exists():
                _a = json.loads(_cfg.read_text())
                # baseline runs record a "model" name; ours record dim/depth
                if "model" not in _a:
                    _kind, _bs = "transformer", 8
            RUNS[_m] = (f"runs/{_m}", _kind, _bs)
            print(f"auto-registered {_m} -> runs/{_m} ({_kind})")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _roots: dict[str, tuple] = {}

    def data_ctx(features: str):
        # E3 ladder variants need their own tagged root; legacy keys unchanged
        key = (features if features in LADDER_BASE
               else "slat2" if features == "slat2" else "slat")
        if key not in _roots:
            d = data_root_for(key, tuple(args.holdout)
                              if args.regime == "family_holdout" else ())
            te = select_split(load_index(d), "test", regime=args.regime,
                              holdout_families=tuple(args.holdout))
            _roots[key] = (d, te)
            print(f"TEST split [{key}] regime={args.regime}: {len(te)} sims, "
                  f"{te['family'].nunique()} families, both stages")
        return _roots[key]

    results: dict[str, dict] = {}
    for name in args.models:
        run_dir, kind, batch = RUNS[name]
        ckpt_path = Path(run_dir) / f"{args.ckpt}.pt"
        if not ckpt_path.exists():
            print(f"[skip] {name}: {ckpt_path} missing")
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = build_from_ckpt(name, kind, ckpt)
        model.load_state_dict(ckpt["model"])
        model.to(device).eval()
        theta_norm = ThetaNormalizer(mean=ckpt["theta_mean"], std=ckpt["theta_std"])
        tn = ckpt["tnorm"]
        tnorm = TargetNormalizer(mean=tn["mean"], std=tn["std"])
        need_bdist = kind == "transformer_v2"
        features = ckpt["args"].get("features", "slat")
        coll = collate_raw if features == "raw" else collate_varlen
        dr, te_rows = data_ctx(features)
        fams = sorted(te_rows["family"].unique())
        print(f"\n=== {name} ({ckpt_path}, step {ckpt['step']}, "
              f"features={features}) ===", flush=True)

        per_family: dict[str, dict] = {}
        counts: dict[str, int] = {}
        for fam in fams:
            rows = te_rows[te_rows["family"] == fam]
            ds = StrainFieldDataset(dr, rows, theta_norm,
                                    stages=("beforeSB",),
                                    return_bdist=need_bdist)
            loader = DataLoader(ds, batch_size=batch, shuffle=False,
                                collate_fn=coll,
                                num_workers=args.workers)
            m = evaluate(model, loader, tnorm, device=device, max_batches=None)
            per_family[fam] = m
            counts[fam] = len(ds)
            print(f"  {fam:<24s} n={len(ds):>5d}  iou={m['hotspot_iou']:.4f}  "
                  f"mae_e1={m['mae_eps1']:.5f}  p95={m['p95_abs_err_eps1']:.5f}",
                  flush=True)

        total = sum(counts.values())
        overall = {k: float(sum(per_family[f][k] * counts[f] for f in fams) / total)
                   for k in next(iter(per_family.values()))}
        print("  " + "-" * 70)
        print(f"  {'OVERALL':<24s} n={total:>5d}  iou={overall['hotspot_iou']:.4f}  "
              f"mae_e1={overall['mae_eps1']:.5f}  p95={overall['p95_abs_err_eps1']:.5f}")
        results[name] = {"ckpt": str(ckpt_path), "step": int(ckpt["step"]),
                         "overall": overall, "per_family": per_family,
                         "counts": counts}
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {args.out}")

    if results:
        print("\n=== TEST-SET SUMMARY (overall, weighted by samples) ===")
        hdr = f"{'model':<14s} {'iou':>7s} {'mae_e1':>8s} {'mae_e2':>8s} {'p95_e1':>8s} {'flc_mae':>8s}"
        print(hdr)
        for name, r in sorted(results.items(),
                              key=lambda kv: -kv[1]["overall"]["hotspot_iou"]):
            o = r["overall"]
            print(f"{name:<14s} {o['hotspot_iou']:.4f} {o['mae_eps1']:8.5f} "
                  f"{o['mae_eps2']:8.5f} {o['p95_abs_err_eps1']:8.5f} "
                  f"{o['flc_margin_mae']:8.5f}")


if __name__ == "__main__":
    main()
