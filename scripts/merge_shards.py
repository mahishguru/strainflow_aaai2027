"""Merge sharded flow-eval partials.

evaluate_flow() accumulates one float per batch per metric in `agg`, and the
reported number is np.nanmean over that list.  Shards cover disjoint, contiguous
batch ranges, so concatenating the lists in shard order reproduces exactly the
per-batch sequence a single unsharded run would have produced.
"""
import argparse, glob, json
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("pattern")
ap.add_argument("--out", required=True)
a = ap.parse_args()

files = sorted(glob.glob(a.pattern), key=lambda f: int(f.split("_sh")[1].split(".")[0]))
if not files:
    raise SystemExit(f"no shards matched {a.pattern}")

merged, total, expected = {}, 0, None
for f in files:
    d = json.load(open(f))
    total += len(next(iter(d["agg"].values()))) if d["agg"] else 0
    expected = d["n_total"]
    print(f"  {f.split('/')[-1]:52s} n_done={d['n_done']:4d}")
    for k, v in d["agg"].items():
        merged.setdefault(k, []).extend(v)

n = len(next(iter(merged.values())))
metrics = {k: float(np.nanmean(v)) for k, v in merged.items()}
cov = n / expected if expected else 0.0
print(f"\nmerged batches: {n}/{expected}  ({cov:.1%} coverage)")
if n != expected:
    print("  !! INCOMPLETE - not reportable against full-holdout baselines")
for k in sorted(metrics):
    print(f"  {k:24s} {metrics[k]:.6g}")

json.dump({"n_batches": n, "n_total": expected, "complete": n == expected,
           "metrics": metrics, "shards": files}, open(a.out, "w"), indent=2)
print(f"\nwrote {a.out}")
