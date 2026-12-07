"""E7 step 4: correlate per-family OOD distance with per-family OOD error.

Inputs
  --dist   distances.json from R_dist_compute.py
  --errors one of
           * a CSV with columns family,model,<metric...> (preferred, unambiguous)
           * a markdown file (e.g. results/ood_table.md): every pipe table is
             scanned; a table is used if its rows (first column) or its header cells
             contain family names from distances.json. Numeric cells are parsed
             ("0.675 +- 0.01" -> 0.675). The table's caption-less identity is
             '<table#>:<row-or-col label>'.
Output: Spearman/Pearson of each distance metric vs each error series across the
families present in both (n is printed; with n<5 treat as descriptive only).

  python scripts/R_dist_correlate.py --dist results/distances.json \
      --errors results/ood_table.md --out results/distance_vs_error.md
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

DIST_KEYS = [("slat1", "knn_med"), ("slat1", "frac_p99"), ("slat1", "maha_mean"),
             ("slat2", "knn_med"), ("slat2", "frac_p99"), ("slat2", "maha_mean"),
             ("geom", "chamfer_nn_mm"), ("geom", "haus95_nn_mm"), ("geom", "w1_curv_nn")]
NUM = re.compile(r"[-+]?\d*\.\d+|[-+]?\d+")


def num(cell: str):
    m = NUM.search(cell.replace("**", ""))
    return float(m.group()) if m else None


def md_series(path: Path, fams: list[str]) -> dict[str, dict[str, float]]:
    """Return {series_name: {family: value}} from pipe tables."""
    series = {}
    tables, cur = [], []
    for line in path.read_text().splitlines():
        if line.strip().startswith("|"):
            cur.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif cur:
            tables.append(cur)
            cur = []
    if cur:
        tables.append(cur)

    def fam_of(label):
        for f in fams:
            if f in label:
                return f
        return None

    for ti, t in enumerate(tables):
        t = [r for r in t if not all(set(c) <= set("-: ") for c in r)]
        if len(t) < 2:
            continue
        header, body = t[0], t[1:]
        col_fams = [fam_of(h) for h in header]
        if any(col_fams):  # families as columns, rows = models/metrics
            for r in body:
                for j, f in enumerate(col_fams):
                    if f and j < len(r) and num(r[j]) is not None:
                        series.setdefault(f"t{ti}:{r[0]}", {})[f] = num(r[j])
        else:  # families as rows
            for r in body:
                f = fam_of(r[0])
                if not f:
                    continue
                for j in range(1, min(len(r), len(header))):
                    if num(r[j]) is not None:
                        series.setdefault(f"t{ti}:{header[j]}", {})[f] = num(r[j])
    return series


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dist", required=True)
    ap.add_argument("--errors", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-n", type=int, default=3)
    a = ap.parse_args()
    d = json.loads(Path(a.dist).read_text())
    rows = d["rows"]
    fams = sorted(rows, key=len, reverse=True)  # longest first for substring matching
    ep = Path(a.errors)
    if ep.suffix == ".csv":
        df = pd.read_csv(ep)
        series = {}
        for c in df.columns:
            if c in ("family", "model"):
                continue
            for _, r in df.iterrows():
                series.setdefault(f"{r.get('model', 'm')}:{c}", {})[r["family"]] = float(r[c])
    else:
        series = md_series(ep, fams)
    L = [f"# Distance vs OOD error (E7)\n", f"dist: `{a.dist}`; errors: `{a.errors}`\n",
         "| error series | distance | n | Spearman rho (p) | Pearson r (p) |", "|---|---|---|---|---|"]
    for name, vals in series.items():
        common = [f for f in vals if f in rows]
        if len(common) < a.min_n:
            continue
        y = np.array([vals[f] for f in common])
        for sp, k in DIST_KEYS:
            x = np.array([rows[f].get(sp, {}).get(k, np.nan) for f in common], dtype=float)
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < a.min_n or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
                continue
            rs = spearmanr(x[ok], y[ok])
            rp = pearsonr(x[ok], y[ok])
            L.append(f"| {name} | {sp}.{k} | {ok.sum()} | {rs.statistic:.2f} ({rs.pvalue:.2g}) | "
                     f"{rp.statistic:.2f} ({rp.pvalue:.2g}) |")
    Path(a.out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
