#!/usr/bin/env python
"""E8 (CPU): round-trip error of the 2D encoding and the steep-wall statistic.

Round trip: ground truth -> target image (exactly the fp16 LS-splat images
the DDPMs train on, runs/R_2d_data/<fam>/img.npy) -> bilinear sampling at
the projected voxel xy -> scored against the ground truth with
strainflow.eval.metrics.evaluate_batch, aggregated like 05_eval_test.py
(per family, batches of 8 sims in csv order). Also reports the plain linear
(Delaunay) splat, |S P y - y| (MAE / P95 only; stored as |.| at build time).

Steep wall: per voxel |n_z| of the closest tool-mesh face. Over all valid
(contact) voxels of all sims, beforeSB:
  hotspot voxels = top-5% eps1 per sim (same quantile rule as hotspot_iou)
  FLC-violating voxels = FE margin flc_keeler(eps2) - eps1 < 0
Fractions with |n_z| < 0.5 and median 1/|n_z| inside vs outside hotspots.

Writes runs/R_2d_data/stats.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strainflow.eval.metrics import evaluate_batch, flc_keeler  # noqa: E402
from strainflow.twod.data import T1, fold_rows, load_family  # noqa: E402


def main():
    root = Path("runs/R_2d_data")
    names = sorted(p.name for p in root.iterdir() if (p / "img.npy").exists())
    fams = {n: load_family(root, n) for n in names}
    out = {"families": names}

    # ---------------- round trip ----------------
    def roundtrip(parts):
        per_family, counts, lin_abs = {}, {}, []
        for name, rows in parts:
            f = fams[name]
            img = np.load(f.img_path, mmap_mode="r")
            sims = np.load(root / name / "sims.npz")
            agg = {}
            for s in range(0, len(rows), 8):
                r = rows[s:s + 8]
                I = np.asarray(img[r]).astype(np.float32).reshape(len(r), 2, -1)
                pred = (I[:, :, f.samp_idx] * f.samp_w[None, None]).sum(-1).transpose(0, 2, 1)
                for k, v in evaluate_batch(torch.from_numpy(pred), torch.from_numpy(f.y[r]),
                                           torch.from_numpy(f.m[r])).items():
                    agg.setdefault(k, []).append(v)
            per_family[name] = {k: float(np.nanmean(v)) for k, v in agg.items()}
            counts[name] = len(rows)
            la = sims["rt_lin_abs"][rows][..., 0].astype(np.float32)
            lin_abs.append(la[f.m[rows]])
            print(name, per_family[name]["mae_eps1"], per_family[name]["hotspot_iou"], flush=True)
        tot = sum(counts.values())
        overall = {k: sum(per_family[f][k] * counts[f] for f in counts) / tot
                   for k in next(iter(per_family.values()))}
        la = np.concatenate(lin_abs)
        return {"ls_splat": {"overall": overall, "per_family": per_family, "counts": counts},
                "linear_splat_pooled": {"mae_eps1": float(la.mean()),
                                        "p95_abs_err_eps1": float(np.quantile(la, 0.95))}}

    ind = fold_rows(fams, "indist")
    ood = fold_rows(fams, "ood")
    out["roundtrip_indist_test"] = roundtrip(ind["test"])
    out["roundtrip_T1"] = roundtrip(ood["test"])
    out["roundtrip_V"] = roundtrip(ood["select"])

    # ---------------- steep wall ----------------
    nz_all, hot_all, flc_all, fam_rows = [], [], [], {}
    for name in names:
        f = fams[name]
        nzs, hots, flcs = [], [], []
        for i in range(len(f.sim_id)):
            m = f.m[i]
            if m.sum() < 20:
                continue
            e1, e2 = f.y[i, m, 0], f.y[i, m, 1]
            thr = np.quantile(e1, 0.95)
            hots.append(e1 >= thr)
            margin = flc_keeler(torch.from_numpy(e2)).numpy() - e1
            flcs.append(margin < 0)
            nzs.append(f.nz_vox[m])
        nz, hot, flc = np.concatenate(nzs), np.concatenate(hots), np.concatenate(flcs)
        fam_rows[name] = {
            "n_valid_voxels": int(len(nz)),
            "frac_steep_all": float((nz < 0.5).mean()),
            "frac_steep_hot": float((nz[hot] < 0.5).mean()),
            "frac_steep_flc": float((nz[flc] < 0.5).mean()) if flc.any() else None,
            "n_flc_voxels": int(flc.sum()),
            "median_comp_hot": float(np.median(1 / nz[hot])),
            "median_comp_nonhot": float(np.median(1 / nz[~hot])),
            "min_nz_family_voxels": float(f.nz_vox.min()),
        }
        nz_all.append(nz); hot_all.append(hot); flc_all.append(flc)
        print(name, fam_rows[name], flush=True)
    nz, hot, flc = np.concatenate(nz_all), np.concatenate(hot_all), np.concatenate(flc_all)
    out["steepwall"] = {
        "pooled": {
            "n_valid_voxels": int(len(nz)), "n_hot": int(hot.sum()), "n_flc": int(flc.sum()),
            "frac_steep_all": float((nz < 0.5).mean()),
            "frac_steep_hot": float((nz[hot] < 0.5).mean()),
            "frac_steep_flc": float((nz[flc] < 0.5).mean()) if flc.any() else None,
            "median_comp_hot": float(np.median(1 / nz[hot])),
            "median_comp_nonhot": float(np.median(1 / nz[~hot])),
            "mean_comp_hot": float(np.mean(1 / nz[hot])),
            "mean_comp_nonhot": float(np.mean(1 / nz[~hot])),
            "p90_comp_hot": float(np.quantile(1 / nz[hot], 0.9)),
            "max_comp": float((1 / nz).max()),
            # threshold sensitivity (wa30 walls sit at |n_z| = 0.500 exactly)
            "by_threshold": {str(t): {"all": float((nz < t).mean()),
                                      "hot": float((nz[hot] < t).mean()),
                                      "flc": float((nz[flc] < t).mean())}
                             for t in (0.3, 0.5, 0.51, 0.9)},
        },
        "per_family": fam_rows,
    }
    (root / "stats.json").write_text(json.dumps(out, indent=2))
    print("wrote", root / "stats.json")


if __name__ == "__main__":
    main()
