#!/usr/bin/env python
"""Why does the anchored residual flow not beat its anchor OOD?

CPU-only analysis of existing per-voxel caches written by scripts/R_phys_flow_eval.py
(keys y1, a1, r1 = (S, N) physical residual samples, nvox, coords). For each cache dir:

  e   = y1 - a1                      anchor error on eps1 (what the flow should correct)
  rb  = mean_s r1                    flow mean correction (prediction = a1 + rb)
  sd  = std_s r1                     per-voxel flow spread

Reports (pooled over voxels, eps1):
  MAE anchor / flow-mean / single sample (S=1) / mean of first 4,
  correction size mean|rb| vs mean|e|, corr(rb, e), slope e~rb, fraction of anchor MSE removed,
  bias decomposition of e: global mean, per-sim constant, coarse 8^3-block field (low-frequency)
  and remainder; same decomposition of rb; corr(rb, e) at block level,
  spread: mean sd, mean|e|/mean sd, |e|/sd > 1.645 fraction (raw 90% miss rate under Gaussian).
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np


def seg_mean(v, seg, n):
    s = np.bincount(seg, weights=v, minlength=n)
    c = np.bincount(seg, minlength=n)
    return s / np.maximum(c, 1)


def analyze(cache_dir: str, max_files: int | None = None, block: int = 8) -> dict:
    fs = sorted(glob.glob(str(Path(cache_dir) / "b*.npz")))
    if max_files:
        fs = fs[:max_files]
    acc = {k: [] for k in ["e", "rb", "sd", "r0", "rb4", "e_sim", "rb_sim", "e_blk", "rb_blk"]}
    for f in fs:
        z = np.load(f)
        y1 = z["y1"].astype(np.float64)
        a1 = z["a1"].astype(np.float64)
        r1 = z["r1"].astype(np.float64)
        e = y1 - a1
        rb = r1.mean(0)
        acc["e"].append(e)
        acc["rb"].append(rb)
        acc["sd"].append(r1.std(0, ddof=1))
        acc["r0"].append(r1[0])
        acc["rb4"].append(r1[:4].mean(0))
        nv = z["nvox"].astype(np.int64)
        sim = np.repeat(np.arange(len(nv)), nv)
        c = z["coords"].astype(np.int64) // block
        nb = 64 // block + 1
        blk = sim * nb ** 3 + c[:, 0] * nb * nb + c[:, 1] * nb + c[:, 2]
        _, blk = np.unique(blk, return_inverse=True)
        nblk = blk.max() + 1
        acc["e_sim"].append(seg_mean(e, sim, len(nv))[sim])
        acc["rb_sim"].append(seg_mean(rb, sim, len(nv))[sim])
        acc["e_blk"].append(seg_mean(e, blk, nblk)[blk])
        acc["rb_blk"].append(seg_mean(rb, blk, nblk)[blk])
    A = {k: np.concatenate(v) for k, v in acc.items()}
    e, rb, sd = A["e"], A["rb"], A["sd"]
    mse_e = float(np.mean(e ** 2))
    slope = float(np.dot(e, rb) / max(np.dot(rb, rb), 1e-30))
    out = {
        "cache": cache_dir, "n_batches": len(fs), "n_vox": int(e.size),
        "mae_anchor": float(np.abs(e).mean()),
        "mae_flow_mean_S32": float(np.abs(e - rb).mean()),
        "mae_flow_S1": float(np.abs(e - A["r0"]).mean()),
        "mae_flow_mean_S4": float(np.abs(e - A["rb4"]).mean()),
        "mae_flow_best_scaled": float(np.abs(e - slope * rb).mean()),
        "rmse_anchor": mse_e ** 0.5,
        "rmse_flow_mean": float(np.mean((e - rb) ** 2)) ** 0.5,
        "mean_abs_e": float(np.abs(e).mean()),
        "mean_abs_rb": float(np.abs(rb).mean()),
        "ratio_abs_rb_over_abs_e": float(np.abs(rb).mean() / np.abs(e).mean()),
        "corr_rb_e": float(np.corrcoef(rb, e)[0, 1]),
        "slope_e_on_rb": slope,
        "frac_mse_removed_by_rb": 1.0 - float(np.mean((e - rb) ** 2)) / mse_e,
        "mean_e": float(e.mean()),
        "mean_rb": float(rb.mean()),
        # anchor-error decomposition (fractions of mean e^2)
        "e_frac_global_mean": float(e.mean() ** 2 / mse_e),
        "e_frac_per_sim_const": float(np.mean(A["e_sim"] ** 2) / mse_e),
        "e_frac_block_field": float(np.mean(A["e_blk"] ** 2) / mse_e),
        "rb_frac_block_field": float(np.mean(A["rb_blk"] ** 2) / max(np.mean(rb ** 2), 1e-30)),
        "corr_rb_e_block": float(np.corrcoef(A["rb_blk"], A["e_blk"])[0, 1]),
        "corr_rb_e_sim": float(np.corrcoef(A["rb_sim"], A["e_sim"])[0, 1]),
        "corr_rb_e_within_block": float(np.corrcoef(rb - A["rb_blk"], e - A["e_blk"])[0, 1]),
        "mean_sd": float(sd.mean()),
        "median_sd": float(np.median(sd)),
        "ratio_abs_e_over_sd": float(np.abs(e).mean() / sd.mean()),
        "frac_abs_resid_over_sd_gt_1.645": float(np.mean(np.abs(e - rb) > 1.645 * sd)),
        "corr_sd_abs_err": float(np.corrcoef(sd, np.abs(e - rb))[0, 1]),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("caches", nargs="+")
    ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {}
    for c in a.caches:
        r = analyze(c, a.max_files)
        res[Path(c).name] = r
        print(json.dumps(r, indent=1), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
