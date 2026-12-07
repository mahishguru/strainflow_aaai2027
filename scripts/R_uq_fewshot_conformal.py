#!/usr/bin/env python
"""Few-shot conformal calibration on T2/T3 (Appendix E). CPU only.

Uses the cached S=32 predictions of the main-protocol SLAT-2 flow on all 500 sims of a cross-die geometry.
Calibration = first k E12 shot-pool sims (default_rng(seed).permutation(pool)[:k]); test = the 244 E12 eval sims.
Reference rows (k=0): calibration on V or on in-distribution val caches, tested on the same 244 sims.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from R_uq_analyze import calib_flow, load_cache  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def subset(c, sims):
    """Restrict a loaded cache dict to the parts whose sim id is in `sims` (keeps cache order)."""
    sims = set(int(s) for s in sims)
    keep_part = np.array([int(s) in sims for s in c["_sim"]])
    vox = np.repeat(keep_part, c["_nvox"])
    out = {}
    for k, v in c.items():
        if k in ("r1", "r2"):
            out[k] = v[:, vox]
        elif k in ("_sim", "_nvox", "_batch_of_part"):
            out[k] = v[keep_part]
        elif k == "files":
            out[k] = v
        else:
            out[k] = v[vox]
    return out


def summarize(d):
    v = d["levels"]["0.9"]
    return {"raw_cov90": v["raw_cov"], "raw_w90": v["raw_width"], "cqr_cov90": v["cqr_cov"], "cqr_w90": v["cqr_width"],
            "norm_cov90": v["norm_cov"], "norm_w90": v["norm_width"], "part_cov90": d["part90"]["part_cov"],
            "part_voxel_cov": d["part90"]["voxel_cov"], "part_w90": d["part90"]["width"],
            "n_cal_parts": d["n_val_parts"], "n_test_parts": d["n_test_parts"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow", default="R_flow_ours_slat2_r10_st4k_s0")
    ap.add_argument("--sets", nargs="+", default=["T2", "T3"])
    ap.add_argument("--ks", type=int, nargs="+", default=[16, 64, 256])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--split-dir", default=str(ROOT / "data/protocol/crossdie_splits"))
    ap.add_argument("--out", default=str(ROOT / "runs/R_uq_analysis/fewshot_conformal.json"))
    a = ap.parse_args()
    cr = ROOT / "runs/R_uq_cache"
    refs = {"V": load_cache(cr / f"{a.flow}_V_sel"), "val": load_cache(cr / f"{a.flow}_val_sel")}
    res = {"flow": a.flow, "split_dir": a.split_dir, "rows": []}
    for T in a.sets:
        sp = json.load(open(Path(a.split_dir) / f"{T}.json"))
        ev = np.array(sp["eval_ids"], dtype=np.int64)
        sha = hashlib.sha1(np.sort(ev).tobytes()).hexdigest()
        assert sha == sp["eval_sha1"], f"{T}: eval sha1 mismatch"
        pool = np.array(sp["pool_ids"], dtype=np.int64)
        c = load_cache(cr / f"{a.flow}_{T}_sel")
        assert set(ev) | set(pool) <= set(int(s) for s in c["_sim"]), "cache lacks split sims"
        ct = subset(c, ev)
        for name, cv in refs.items():
            res["rows"].append({"set": T, "cal": name, "k": 0, "seed": None, **summarize(calib_flow(cv, ct))})
        for k in a.ks:
            for seed in a.seeds:
                shots = np.sort(np.random.default_rng(seed).permutation(pool)[:k])
                cv = subset(c, shots)
                r = {"set": T, "cal": f"{T} shots", "k": k, "seed": seed, **summarize(calib_flow(cv, ct))}
                res["rows"].append(r)
                print(T, k, seed, {x: round(y, 4) for x, y in r.items() if isinstance(y, float)}, flush=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
