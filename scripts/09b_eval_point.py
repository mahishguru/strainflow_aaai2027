#!/usr/bin/env python
"""Lean point-metric eval for anchored flows: IoU/MAE/P95/FLC on the sample
MEAN, plus the deterministic ANCHOR on the same sims (matched comparison).
Skips the O(S^2 V) CRPS/quantile uncertainty metrics that make 08_eval_h2
take hours, so we can sweep S={32,64,128} on the full test cheaply to test
whether the flow mean edges the anchor (stage2 vs stage1).
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strainflow.data.dataset import (StrainFieldDataset, ThetaNormalizer,
    collate_varlen, load_index, select_split)
from strainflow.data.paths import FEATURE_CHANNELS, data_root_for
from strainflow.models.h2_flow import StrainFlowTransformer, sample_flow
from strainflow.train.trainer_det import TargetNormalizer
from strainflow.train.trainer_flow import make_anchor, targets3
from strainflow.eval.metrics import evaluate_batch


def eval_point(model, loader, tnorm, *, device, n_samples, n_steps, max_batches,
               anchor_model, anchor_tnorm, rnorm, seed=0):
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    fagg: dict[str, list[float]] = {}
    aagg: dict[str, list[float]] = {}
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        batch = {k: v.to(device) if torch.is_tensor(v) else v
                 for k, v in batch.items()}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=(device == "cuda")):
            a3 = make_anchor(anchor_model, anchor_tnorm, batch).float()
        anchor_in = tnorm.norm(a3)
        fm = rnorm
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=(device == "cuda")):
            xs = sample_flow(model, batch, n_steps=n_steps, n_samples=n_samples,
                             guidance_eta=0.0, tnorm_mean=fm.mean,
                             tnorm_std=fm.std, generator=gen, anchor=anchor_in,
                             tau=1.0)
        samples = fm.denorm(xs.float()) + a3.unsqueeze(0)  # (S,B,N,3)
        mask = batch["mask"]
        truth3 = targets3(batch)
        mean_pred = samples.mean(0)
        for k, v in evaluate_batch(mean_pred[..., :2], truth3[..., :2], mask).items():
            fagg.setdefault(k, []).append(v)
        for k, v in evaluate_batch(a3[..., :2], truth3[..., :2], mask).items():
            aagg.setdefault(k, []).append(v)
        if (i + 1) % 25 == 0:
            print(f"  batch {i+1}", flush=True)
    return ({k: float(np.nanmean(v)) for k, v in fagg.items()},
            {k: float(np.nanmean(v)) for k, v in aagg.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--anchor-ckpt", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--regime", default="shipped",
                    choices=["shipped", "family_holdout"])
    ap.add_argument("--holdout", nargs="*", default=[])
    ap.add_argument("--samples", type=int, nargs="+", default=[32])
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-batches", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ca = ck["args"]
    assert "rnorm" in ck, "this lean eval is for anchored flows only"
    model = StrainFlowTransformer(
        in_channels=FEATURE_CHANNELS[ca.get("features", "slat")],
        dim=ca["dim"], depth=ca["depth"], n_heads=ca["dim"] // 64,
        anchor_channels=3)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    tnorm = TargetNormalizer(mean=ck["tnorm"]["mean"], std=ck["tnorm"]["std"])
    theta_norm = ThetaNormalizer(mean=ck["theta_mean"], std=ck["theta_std"])
    rnorm = TargetNormalizer(mean=ck["rnorm"]["mean"], std=ck["rnorm"]["std"])
    from strainflow.models.h1_det import StrainFieldTransformer
    anchor_path = args.anchor_ckpt or ck["anchor_ckpt"]
    ak = torch.load(anchor_path, map_location="cpu", weights_only=False)
    aa = ak["args"]
    anchor_model = StrainFieldTransformer(
        in_channels=FEATURE_CHANNELS[aa.get("features", "slat")],
        dim=aa["dim"], depth=aa["depth"], n_heads=aa["dim"] // 64)
    anchor_model.load_state_dict(ak["model"])
    anchor_model.to(device).eval()
    anchor_tnorm = TargetNormalizer(mean=ak["tnorm"]["mean"], std=ak["tnorm"]["std"])
    print(f"flow={args.ckpt} step={ck['step']} | anchor={anchor_path} step={ak['step']}")

    features = ca.get("features", "slat")
    dr = data_root_for(features)
    idx = load_index(dr)
    rows = select_split(idx, args.split, regime=args.regime,
                        holdout_families=tuple(args.holdout))
    ds = StrainFieldDataset(dr, rows, theta_norm, stages=("beforeSB",),
                            return_ezz=True)
    print(f"split={args.split} regime={args.regime} holdout={args.holdout}: "
          f"{len(rows)} sims; features={features} S={args.samples} "
          f"steps={args.steps} max_batches={args.max_batches}", flush=True)

    results = {"ckpt": args.ckpt, "anchor_ckpt": anchor_path, "step": ck["step"],
               "split": args.split, "regime": args.regime, "holdout": args.holdout,
               "steps": args.steps, "max_batches": args.max_batches,
               "anchor": None, "flow_by_S": {}}
    for S in args.samples:
        loader = DataLoader(ds, batch_size=args.batch, shuffle=True,
                            collate_fn=collate_varlen, num_workers=args.workers,
                            generator=torch.Generator().manual_seed(0))
        fm, am = eval_point(model, loader, tnorm, device=device, n_samples=S,
                            n_steps=args.steps, max_batches=args.max_batches,
                            anchor_model=anchor_model, anchor_tnorm=anchor_tnorm,
                            rnorm=rnorm, seed=0)
        results["flow_by_S"][str(S)] = fm
        results["anchor"] = am  # identical across S (deterministic)
        print(f"S={S}: FLOW iou={fm['hotspot_iou']:.4f} mae1={fm['mae_eps1']:.6f}"
              f" p95={fm['p95_abs_err_eps1']:.6f} | ANCHOR iou={am['hotspot_iou']:.4f}"
              f" mae1={am['mae_eps1']:.6f}", flush=True)
        # incremental dump so partial results persist if a later S is killed
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"wrote {args.out} (through S={S})", flush=True)


if __name__ == "__main__":
    main()
