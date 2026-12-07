#!/usr/bin/env python
"""Evaluate an H2 flow checkpoint on a chosen split with optional eta sweep.

Point and probabilistic metrics on the shipped test split (Tables 1 and 2)
and the trace-guidance sweep (Appendix D). Inference-only (~5 GB at batch 8).

Usage:
  # test metrics, S = 32
  python scripts/08_eval_h2.py --samples 32 --max-batches 50 \
      --out runs/h2_flow/eval_test_s32.json
  # guidance-strength sweep
  python scripts/08_eval_h2.py --samples 8 --max-batches 12 \
      --eta 0.0 0.01 0.05 0.1 --out runs/h2_flow/eval_eta_sweep.json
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
from strainflow.train.trainer_det import TargetNormalizer
from strainflow.train.trainer_flow import evaluate_flow

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/h2_flow/best.pt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--regime", default="shipped",
                    choices=["shipped", "family_holdout"])
    ap.add_argument("--holdout", nargs="*", default=[])
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--tau", type=float, default=1.0,
                    help="sampling temperature: scales initial noise")
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--eta", type=float, nargs="*", default=[0.0])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-batches", type=int, default=50)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--anchor-ckpt", default=None,
                    help="override anchor ckpt path for anchored (h2p) models")
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true",
                    help="continue from <out>.partial_eta<eta>.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ca = ck["args"]
    anchored = "rnorm" in ck
    model = StrainFlowTransformer(
        in_channels=FEATURE_CHANNELS[ca.get("features", "slat")],
        dim=ca["dim"], depth=ca["depth"],
        n_heads=ca["dim"] // 64,
        anchor_channels=3 if anchored else 0,
        pe_sigma=ca.get("pe_sigma", 10.0),
        pe_nfreq=ca.get("pe_nfreq", 32),
        pe_type=ca.get("pe_type", "random"),
        latent_gate=ca.get("latent_gate", False))
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    tnorm = TargetNormalizer(mean=ck["tnorm"]["mean"], std=ck["tnorm"]["std"])
    theta_norm = ThetaNormalizer(mean=ck["theta_mean"], std=ck["theta_std"])
    anchor_model, anchor_tnorm, rnorm = None, None, None
    if anchored:
        from strainflow.train.trainer_flow import build_anchor_from_ckpt

        anchor_path = args.anchor_ckpt or ck["anchor_ckpt"]
        ak = torch.load(anchor_path, map_location="cpu", weights_only=False)
        anchor_model = build_anchor_from_ckpt(ak)
        anchor_model.load_state_dict(ak["model"])
        anchor_model.to(device).eval()
        anchor_tnorm = TargetNormalizer(mean=ak["tnorm"]["mean"],
                                        std=ak["tnorm"]["std"])
        rnorm = TargetNormalizer(mean=ck["rnorm"]["mean"], std=ck["rnorm"]["std"])
        print(f"anchored flow: anchor={anchor_path} (step {ak['step']})")
    print(f"ckpt={args.ckpt} step={ck['step']} "
          f"(train-val iou={ck['val']['hotspot_iou']:.4f})" if ck.get("val")
          else f"ckpt={args.ckpt} step={ck['step']}")

    features = ca.get("features", "slat")
    dr = data_root_for(features, ca.get("holdout") or ())
    idx = load_index(dr)
    rows = select_split(idx, args.split, regime=args.regime,
                        holdout_families=tuple(args.holdout))
    ds = StrainFieldDataset(dr, rows, theta_norm,
                            stages=("beforeSB",), return_ezz=True)

    def collate_raw(items):
        b = collate_varlen(items)
        b["latents"] = torch.zeros_like(b["latents"])
        return b

    coll = collate_raw if features == "raw" else collate_varlen
    print(f"split={args.split} regime={args.regime} holdout={args.holdout}: "
          f"{len(rows)} sims / {len(ds)} samples; features={features} "
          f"S={args.samples} steps={args.steps} max_batches={args.max_batches}")

    results = {"ckpt": args.ckpt, "step": ck["step"], "split": args.split,
               "regime": args.regime, "holdout": args.holdout,
               "samples": args.samples, "steps": args.steps,
               "tau": args.tau,
               "max_batches": args.max_batches, "eta": {}}
    for eta in args.eta:
        # fresh loader with fixed seed => identical batch subset per eta
        loader = DataLoader(ds, batch_size=args.batch, shuffle=True,
                            collate_fn=coll, num_workers=args.workers,
                            generator=torch.Generator().manual_seed(0))
        m = evaluate_flow(model, loader, tnorm, device=device,
                          n_samples=args.samples, n_steps=args.steps,
                          guidance_eta=eta, max_batches=args.max_batches,
                          seed=0, anchor_model=anchor_model,
                          anchor_tnorm=anchor_tnorm, rnorm=rnorm,
                          tau=args.tau,
                          partial_path=(f"{args.out}.partial_eta{eta}.json"
                                        if args.out else None),
                          resume=args.resume)
        results["eta"][str(eta)] = m
        print(f"eta={eta}: " + " ".join(f"{k}={v:.5f}" for k, v in m.items()))

    out = args.out or f"runs/h2_flow/eval_{args.split}.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
