#!/usr/bin/env python
"""Build a manifest of all cached predictions (runs/*/pred_cache/*.npz).

The NPZ cache written by 10_make_figures.py is the persistent prediction
store: per part it holds centers (N,3), gt (N,2|3), pred (N,2), sigma (N,)
for flow ckpts, t_mm, plus metadata (family/split/regime/stage/S/ckpt/step;
older files lack the metadata keys and are resolved via the data index).

Output: runs/pred_cache_manifest.csv, one row per NPZ:
  run, sim, family, split, stage, samples, step, n_voxels, mae_e1,
  max_gt_e1, has_sigma, t_mm, path

Usage:
  python scripts/13_pred_manifest.py            # scan + write manifest
  python scripts/13_pred_manifest.py --print    # also pretty-print table
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strainflow.data.dataset import load_index
from strainflow.data.paths import data_root_for

FNAME_RE = re.compile(r"^(?P<sim>.+)_(?P<stage>beforeSB|afterSB)"
                      r"_S(?P<S>\d+)_step(?P<step>\d+)\.npz$")


def family_lookup():
    """sim name -> family, pooled over both data roots (lazy)."""
    table = {}
    for kind in ("slat", "raw"):
        try:
            idx = load_index(data_root_for(kind))
            table.update(idx["family"].to_dict())
        except Exception:
            pass
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--out", default="runs/pred_cache_manifest.csv")
    ap.add_argument("--print", action="store_true", dest="do_print")
    args = ap.parse_args()

    files = sorted(Path(args.runs_dir).glob("*/pred_cache/*.npz"))
    fam_table = None
    rows = []
    for f in files:
        m = FNAME_RE.match(f.name)
        if not m:
            print(f"[skip] unparseable name: {f}")
            continue
        d = np.load(f, allow_pickle=False)
        gt, pred = d["gt"], d["pred"]
        if "family" in d:
            family = str(d["family"])
        else:                                   # pre-metadata cache files
            if fam_table is None:
                fam_table = family_lookup()
            sim_key = int(m["sim"]) if m["sim"].isdigit() else m["sim"]
            family = fam_table.get(sim_key, "?")
        rows.append({
            "run": f.parent.parent.name,
            "sim": m["sim"],
            "family": family,
            "split": str(d["split"]) if "split" in d else "?",
            "stage": m["stage"],
            "samples": int(m["S"]),
            "step": int(m["step"]),
            "n_voxels": len(gt),
            "mae_e1": float(np.abs(pred[:, 0] - gt[:, 0]).mean()),
            "max_gt_e1": float(gt[:, 0].max()),
            "has_sigma": int(d["sigma"].ndim > 0),
            "t_mm": float(d["t_mm"]),
            "path": str(f),
        })

    out = Path(args.out)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows
                           else ["run"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} cached predictions -> {out}")

    if args.do_print and rows:
        cols = ["run", "sim", "family", "stage", "samples", "n_voxels",
                "mae_e1"]
        widths = {c: max(len(c), *(len(str(r[c])) for r in rows))
                  for c in cols}
        print("  ".join(c.ljust(widths[c]) for c in cols))
        for r in rows:
            print("  ".join(str(r[c]).ljust(widths[c]) for c in cols))


if __name__ == "__main__":
    main()
