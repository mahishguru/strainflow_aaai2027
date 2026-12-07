#!/usr/bin/env python
"""E8 (CPU): round-trip error at the Meyer-Mohr literal resolution (64x64).

GT voxels -> 256 LS-splat image (img.npy) -> 4x4 average pool (the MM target
image) -> bilinear sampling at the projected voxel xy (64 px grid) -> scored
with strainflow.eval.metrics.evaluate_batch, aggregated like 05_eval_test.py.
Writes runs/R_2d_data/stats_rt64.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strainflow.eval.metrics import evaluate_batch  # noqa: E402
from strainflow.twod.data import LOW, fold_rows, load_family  # noqa: E402


def main():
    root = Path("runs/R_2d_data")
    names = sorted(p.name for p in root.iterdir() if (p / "img.npy").exists())
    fams = {n: load_family(root, n) for n in names}
    out = {"res": LOW}

    def rt(parts):
        per_family, counts = {}, {}
        for name, rows in parts:
            f = fams[name]
            imgs = f.images(rows, LOW).reshape(len(rows), 2, -1)
            agg = {}
            for s in range(0, len(rows), 8):
                I = imgs[s:s + 8]
                r = rows[s:s + 8]
                pred = (I[:, :, f.samp_idx64] * f.samp_w64[None, None]).sum(-1).transpose(0, 2, 1)
                for k, v in evaluate_batch(torch.from_numpy(np.ascontiguousarray(pred)),
                                           torch.from_numpy(f.y[r]),
                                           torch.from_numpy(f.m[r])).items():
                    agg.setdefault(k, []).append(v)
            per_family[name] = {k: float(np.nanmean(v)) for k, v in agg.items()}
            counts[name] = len(rows)
            print(name, per_family[name]["hotspot_iou"], per_family[name]["mae_eps1"], flush=True)
        tot = sum(counts.values())
        overall = {k: sum(per_family[f][k] * counts[f] for f in counts) / tot
                   for k in next(iter(per_family.values()))}
        return {"overall": overall, "per_family": per_family, "counts": counts}

    ind, ood = fold_rows(fams, "indist"), fold_rows(fams, "ood")
    out["roundtrip_indist_test"] = rt(ind["test"])
    out["roundtrip_T1"] = rt(ood["test"])
    out["roundtrip_V"] = rt(ood["select"])
    (root / "stats_rt64.json").write_text(json.dumps(out, indent=2))
    print("wrote", root / "stats_rt64.json")


if __name__ == "__main__":
    main()
