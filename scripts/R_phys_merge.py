#!/usr/bin/env python
"""Merge sharded R_phys_flow_eval JSONs exactly (concatenate per-batch lists,
mean of per-batch means), optionally restricted to batch indices < --max-batch.
Usage: R_phys_merge.py out.json in1.json in2.json ... [--max-batch 100]"""
import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--max-batch", type=int, default=None)
    a = ap.parse_args()
    per, meta, seen = {}, None, set()
    for f in a.inputs:
        d = json.load(open(f))
        meta = meta or {k: v for k, v in d.items() if k not in ("metrics", "per_batch", "shard", "wall_s")}
        pb = d["per_batch"]
        bi = pb["batch_index"]
        # keys with one entry per batch (all except those skipped for empty masks; checked below)
        for k, v in pb.items():
            if len(v) != len(bi):
                raise ValueError(f"{f}: key {k} has {len(v)} entries vs {len(bi)} batches")
            for i, x in zip(bi, v):
                if a.max_batch is not None and i >= a.max_batch:
                    continue
                per.setdefault(k, {})[i] = x
        seen.update(bi)
    idx = sorted(per["batch_index"])
    if len(idx) != len(set(idx)):
        raise ValueError("duplicate batches")
    out = dict(meta)
    out["inputs"] = a.inputs
    out["n_batches_merged"] = len(idx)
    out["batch_index_range"] = [min(idx), max(idx)]
    out["metrics"] = {k: float(np.nanmean([v[i] for i in idx])) for k, v in per.items()
                      if k != "batch_index"}
    json.dump(out, open(a.out, "w"), indent=2)
    print(a.out, len(idx), "batches")


if __name__ == "__main__":
    main()
