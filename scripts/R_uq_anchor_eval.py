#!/usr/bin/env python
"""Deterministic anchor evaluation (Table-2 style) + per-voxel cache.

Same loader as 08/09b (batch 8, shuffle, generator seed 0, full split, no
holdout exclusion), so the batch order matches R_phys_flow_eval caches for
the same feature set. Metrics = mean of per-batch evaluate_batch means, plus
thickness columns (-(e1+e2) vs FE eps_t / global zz).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from R_uq_common import ThickDataset, collate_thick, load_anchor  # noqa: E402
from R_phys_flow_eval import thick_metrics  # noqa: E402
from strainflow.data.dataset import load_index, select_split  # noqa: E402
from strainflow.data.paths import data_root_for  # noqa: E402
from strainflow.eval.metrics import evaluate_batch  # noqa: E402
from strainflow.train.trainer_det import _fwd_kwargs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-batches", type=int, default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = "cuda"
    A = load_anchor(args.ckpt, device)
    if A["args"].get("use_bdist") or "lam_zz" in A["args"] and "zz_label" not in A["args"]:
        print("note: legacy v2 ckpt", flush=True)
    dr = data_root_for(A["features"])
    rows = select_split(load_index(dr), args.split, regime="shipped")
    ds = ThickDataset(dr, rows, A["theta_norm"], stages=("beforeSB",))
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, collate_fn=collate_thick,
                        num_workers=args.workers, generator=torch.Generator().manual_seed(0))
    nb = len(loader) if args.max_batches is None else min(len(loader), args.max_batches)
    if args.cache_dir:
        Path(args.cache_dir).mkdir(parents=True, exist_ok=True)
    agg: dict[str, list] = {}
    t0 = time.time()
    model, tn = A["anchor"], A["anchor_tnorm"]
    for i, batch in enumerate(loader):
        if i >= nb:
            break
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            pn = model(batch["latents"], batch["centers"], batch["theta"], batch["stage"],
                       batch["pad_mask"], **_fwd_kwargs(model, batch))
        p = tn.denorm(pn.float())
        m = batch["mask"]
        for k, v in evaluate_batch(p, batch["targets"], m).items():
            agg.setdefault(k, []).append(v)
        if m.any():
            for k, v in thick_metrics("proj", -(p[..., 0] + p[..., 1]), batch).items():
                agg.setdefault(k, []).append(v)
        if args.cache_dir:
            np.savez(Path(args.cache_dir) / f"b{i:05d}.npz",
                     sim_id=batch["sim_id"].cpu().numpy(),
                     nvox=m.sum(1).cpu().numpy().astype(np.int32),
                     y1=batch["targets"][..., 0][m].cpu().numpy(),
                     y2=batch["targets"][..., 1][m].cpu().numpy(),
                     a1=p[..., 0][m].cpu().numpy(), a2=p[..., 1][m].cpu().numpy())
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{nb} {time.time()-t0:.0f}s iou={np.nanmean(agg['hotspot_iou']):.4f}",
                  flush=True)
    out = {"ckpt": args.ckpt, "step": A["step"], "features": A["features"], "split": args.split,
           "n_sims": len(rows), "n_batches": nb, "batch": args.batch, "wall_s": time.time() - t0,
           "metrics": {k: float(np.nanmean(v)) for k, v in agg.items()}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out + ".tmp", "w") as f:
        json.dump(out, f, indent=2)
    os.replace(args.out + ".tmp", args.out)
    print(json.dumps(out["metrics"], indent=1))


if __name__ == "__main__":
    main()
