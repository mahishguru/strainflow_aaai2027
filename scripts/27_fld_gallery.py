#!/usr/bin/env python
"""Appendix FLD gallery (camera-ready), with the FLD of the DDACS dataset
paper (scripts/fld_heinzelmann.py). Replaces figs/figA3 (24_figA345_
galleries.py), which stitched 10_make_figures.py tiles drawn with the old
parametric FLD.

Same points as the old figure, rebuilt from the prediction caches (CPU):
  in distribution  runs/h2p_flow (SLAT-1 flow, step 12000), shipped test
                   split: the first part of each of the 8 families and the
                   worst part (sim 31534, largest eps1-MAE of the S=4 scan)
                   in full, plus 300 random voxels (rng seed 0) of every
                   len(rows)//200-th test part -> 103,450 voxels
  concave holdout  runs/s2_h2p_concave (family holdout concave_cr100_wa20,
                   step 30000): the first part in full plus 300 voxels of
                   every holdout part -> 64,152 voxels
These are exactly the selections 10_make_figures.py made for the tiles.

Usage (from the repo root):
  python scripts/27_fld_gallery.py [--inadequate-stretch]
Output: figs/figA3_heinz/figA3.{png,pdf}
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from strainflow.data.dataset import load_index, select_split  # noqa: E402
from strainflow.data.paths import data_root_for  # noqa: E402


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


f4 = _load("fig4compose", "15_fig5_compose.py")
fldh = f4.fldh

WORST_SIM = 31534


def _cache(run, name):
    f = sorted((ROOT / run / "pred_cache").glob(f"{name}_beforeSB_S32_*.npz"))
    if not f:
        sys.exit(f"missing cache for sim {name} in {run}")
    d = np.load(f[0], allow_pickle=False)
    return d["gt"], d["pred"]


def pooled(run, regime, holdout, n_parts, worst=None):
    """Replicates the pooled FLD selection of 10_make_figures.main()."""
    rows = select_split(load_index(data_root_for("slat")), "test",
                        regime=regime, holdout_families=tuple(holdout))
    fams = sorted(rows["family"].unique())
    pick = [rows[rows["family"] == f].iloc[0].name for f in fams[:n_parts]]
    if worst is not None:
        pick.append(worst)
    gts, pds = [], []
    for name in pick:
        g, p = _cache(run, name)
        gts.append(g)
        pds.append(p)
    rng = np.random.default_rng(0)
    for name in rows.iloc[:: max(1, len(rows) // 200)].index:
        g, p = _cache(run, name)
        keep = rng.choice(len(g), size=min(300, len(g)), replace=False)
        gts.append(g[keep])
        pds.append(p[keep])
    return [{"gt": np.concatenate(gts), "pred": np.concatenate(pds)}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inadequate-stretch", action="store_true")
    ap.add_argument("--figscale", type=float, default=0.9)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--out", default="figs/figA3_heinz/figA3")
    args = ap.parse_args()

    sets = [("in-distribution test (pooled parts)",
             pooled("runs/h2p_flow", "shipped", (), 8, WORST_SIM), 103450),
            ("concave holdout (pooled parts)",
             pooled("runs/s2_h2p_concave", "family_holdout",
                    ("concave_cr100_wa20",), 4), 64152)]

    sc = args.figscale
    fig = plt.figure(figsize=(5.7 * 2 * sc, 6.8 * 2 * sc + 1.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 0.07],
                          wspace=0.08, hspace=0.50, left=0.10, right=0.98,
                          top=0.915, bottom=0.03)
    first = None
    for r, (label, parts, n_expect) in enumerate(sets):
        n = len(parts[0]["gt"])
        assert n == n_expect, (label, n, n_expect)
        ax_gt = fig.add_subplot(gs[r, 0], sharey=first)
        ax_pd = fig.add_subplot(gs[r, 1], sharey=ax_gt)
        first = first or ax_gt
        zg = f4.fld_panel_heinzelmann(ax_gt, parts, "gt",
                                      args.inadequate_stretch)
        zp = f4.fld_panel_heinzelmann(ax_pd, parts, "pred",
                                      args.inadequate_stretch)
        ax_gt.set_ylabel("major true strain $\\varepsilon_1$", fontsize=21)
        plt.setp(ax_pd.get_yticklabels(), visible=False)
        ax_gt.set_title("ground truth", fontsize=21, pad=8)
        ax_pd.set_title("StrainFlow prediction", fontsize=21, pad=8)
        # row header centred over both panels
        bb0, bb1 = ax_gt.get_position(), ax_pd.get_position()
        fig.text((bb0.x0 + bb1.x1) / 2, bb0.y1 + 0.036,
                 f"{label}, {n:,} voxels", ha="center", va="bottom",
                 fontsize=21, fontweight="bold")
        print(f"{label}: {n:,} voxels, zone accuracy "
              f"{(zp == zg).mean() * 100:.2f}%")

    lax = fig.add_subplot(gs[2, :])
    lax.axis("off")
    ids = fldh.zone_ids(args.inadequate_stretch) + [fldh.INVALID]
    h, l = first.get_legend_handles_labels()
    handles = [hh for hh, ll in zip(h, l) if "FLC" in ll]
    labels = [ll for ll in l if "FLC" in ll]
    handles += [mpatches.Patch(color=fldh.ZONE_COLORS[i]) for i in ids]
    labels += [fldh.ZONE_NAMES[i] for i in ids]
    lax.legend(handles, labels, loc="center", ncol=(len(handles) + 1) // 2,
               fontsize=17, frameon=False, handlelength=1.4,
               handleheight=1.1, columnspacing=1.0, handletextpad=0.45,
               borderaxespad=0)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=args.dpi)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"-> {out}.png / .pdf")


if __name__ == "__main__":
    main()
