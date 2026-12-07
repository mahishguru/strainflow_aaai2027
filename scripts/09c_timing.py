#!/usr/bin/env python
"""One-off inference timing for the Efficiency paragraph.
Per-part wall-clock (batch=1) for (a) deterministic anchor forward and
(b) full S-sample flow sampling, on a single GPU, using CUDA events.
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
from strainflow.train.trainer_flow import make_anchor
from strainflow.models.h1_det import StrainFieldTransformer


def load(ckpt, anchor_ckpt, device):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    ca = ck["args"]
    model = StrainFlowTransformer(
        in_channels=FEATURE_CHANNELS[ca.get("features", "slat")],
        dim=ca["dim"], depth=ca["depth"], n_heads=ca["dim"] // 64,
        anchor_channels=3)
    model.load_state_dict(ck["model"]); model.to(device).eval()
    tnorm = TargetNormalizer(mean=ck["tnorm"]["mean"], std=ck["tnorm"]["std"])
    theta_norm = ThetaNormalizer(mean=ck["theta_mean"], std=ck["theta_std"])
    rnorm = TargetNormalizer(mean=ck["rnorm"]["mean"], std=ck["rnorm"]["std"])
    anchor_path = anchor_ckpt or ck["anchor_ckpt"]
    ak = torch.load(anchor_path, map_location="cpu", weights_only=False)
    aa = ak["args"]
    anchor_model = StrainFieldTransformer(
        in_channels=FEATURE_CHANNELS[aa.get("features", "slat")],
        dim=aa["dim"], depth=aa["depth"], n_heads=aa["dim"] // 64)
    anchor_model.load_state_dict(ak["model"]); anchor_model.to(device).eval()
    anchor_tnorm = TargetNormalizer(mean=ak["tnorm"]["mean"], std=ak["tnorm"]["std"])
    return model, anchor_model, tnorm, anchor_tnorm, rnorm, theta_norm, ca.get("features", "slat")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--anchor-ckpt", default=None)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--nparts", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, anchor_model, tnorm, anchor_tnorm, rnorm, theta_norm, features = \
        load(args.ckpt, args.anchor_ckpt, device)
    dr = data_root_for(features); idx = load_index(dr)
    rows = select_split(idx, "test", regime="shipped", holdout_families=())
    ds = StrainFieldDataset(dr, rows, theta_norm, stages=("beforeSB",), return_ezz=True)
    loader = DataLoader(ds, batch_size=1, shuffle=False,
                        collate_fn=collate_varlen, num_workers=2)

    def ev(): return (torch.cuda.Event(enable_timing=True),
                      torch.cuda.Event(enable_timing=True))

    a_ms, f_ms, ntok = [], [], []
    for i, batch in enumerate(loader):
        if i >= args.warmup + args.nparts:
            break
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        torch.cuda.synchronize(); t0, t1 = ev(); t0.record()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            a3 = make_anchor(anchor_model, anchor_tnorm, batch).float()
        t1.record(); torch.cuda.synchronize(); am = t0.elapsed_time(t1)
        anchor_in = tnorm.norm(a3); fm = rnorm
        gen = torch.Generator(device=device).manual_seed(0)
        torch.cuda.synchronize(); s0, s1 = ev(); s0.record()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            _ = sample_flow(model, batch, n_steps=args.steps, n_samples=args.samples,
                            guidance_eta=0.0, tnorm_mean=fm.mean, tnorm_std=fm.std,
                            generator=gen, anchor=anchor_in, tau=1.0)
        s1.record(); torch.cuda.synchronize(); fms = s0.elapsed_time(s1)
        if i >= args.warmup:
            a_ms.append(am); f_ms.append(fms); ntok.append(int(batch["mask"].sum().item()))
    res = {"ckpt": args.ckpt, "features": features, "samples": args.samples,
           "steps": args.steps, "n_measured": len(a_ms),
           "mean_tokens": float(np.mean(ntok)),
           "anchor_ms_mean": float(np.mean(a_ms)), "anchor_ms_std": float(np.std(a_ms)),
           "flow_ms_mean": float(np.mean(f_ms)), "flow_ms_std": float(np.std(f_ms)),
           "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
