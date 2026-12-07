#!/usr/bin/env python
"""A-Fig 5 (appendix): field gallery, re-rendered in the Fig-3 template.

Six representative families (two per shape class). For each family, four
panels rendered fresh from the cached flow predictions (no GPU): ground
truth, prediction, absolute error, and per-voxel flow standard deviation of
the major strain, with clean column headers, the family name as a row header,
and external colorbars at Fig-3 font sizes.

Usage (from the repo root):
  PYVISTA_OFF_SCREEN=true python scripts/25_figA5_gallery.py
Outputs: figs/figA5/figA5.{png,pdf} (+ tiles/)
"""
from __future__ import annotations

import glob
import importlib.util
import os
import re
import sys
from pathlib import Path

import numpy as np
import pyvista as pv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

_spec = importlib.util.spec_from_file_location(
    "makefigs", HERE / "10_make_figures.py")
makefigs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(makefigs)
makefigs.pv = pv

CACHE = HERE.parent / "runs" / "h2p_flow" / "pred_cache"

# family -> representative sim with an S32 cache (two per shape class)
FAMILIES = [
    ("rectangular_cr30_wa10", 16043),
    ("rectangular_cr40_br5_wa10", 1044),
    ("concave_cr50_br5_wa30", 8185),
    ("concave_cr150_br5_wa10", 2096),
    ("convex_cr100_br5_wa30", 9102),
    ("convex_cr150_br5_wa10", 6043),
]
COL_TITLES = ["ground truth", "prediction", r"$|$error$|$", r"flow $\sigma$"]

# Fig-3 template font sizes
FS_COL = 30      # column titles (very top, bold, largest)
FS_FAM = 25      # per-row geometry header (top of each row)
FS_ROW = 25      # left vertical shape-class label
FS_CBAR = 17     # colorbar label
FS_TICK = 14     # colorbar ticks


def cache_file(sim):
    hits = sorted(glob.glob(str(CACHE / f"{sim}_*_S32_*.npz")))
    if not hits:
        raise FileNotFoundError(f"no S32 cache for sim {sim}")
    return hits[0]


def autocrop(fname, margin=8):
    from PIL import Image
    im = Image.open(fname)
    bbox = im.getchannel("A").getbbox()
    if bbox:
        l, t, r, b = bbox
        l, t = max(l - margin, 0), max(t - margin, 0)
        r, b = min(r + margin, im.width), min(b + margin, im.height)
        im.crop((l, t, r, b)).save(fname)


def shape_class(fam):
    return fam.split("_")[0]


def param_label(fam):
    return "/".join(fam.split("_")[1:])


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    plt.rcParams.update({"font.family": "DejaVu Sans",
                         "mathtext.fontset": "dejavusans",
                         "savefig.dpi": 220})

    tiles = HERE.parent / "figs" / "figA5" / "tiles"
    tiles.mkdir(parents=True, exist_ok=True)

    rows = []
    for fam, sim in FAMILIES:
        d = np.load(cache_file(sim))
        centers = d["centers"].astype(np.float64)
        gt1 = d["gt"][:, 0].astype(np.float64)
        pd1 = d["pred"][:, 0].astype(np.float64)
        sig = d["sigma"].astype(np.float64)
        err = np.abs(pd1 - gt1)
        both = np.concatenate([gt1, pd1])
        sclim = (float(np.percentile(both, 1)), float(np.percentile(both, 99)))
        eclim = (0.0, float(np.percentile(err, 99)))
        gclim = (0.0, float(np.percentile(sig, 99)))
        panels = [("gt", gt1, sclim, "viridis"), ("pred", pd1, sclim, "viridis"),
                  ("err", err, eclim, "magma"), ("sig", sig, gclim, "magma")]
        paths = []
        for name, v, cl, cmap in panels:
            f = tiles / f"{fam}_{name}.png"
            makefigs._render_field_pv("", centers, v, cl, cmap, str(f),
                                      show_bar=False)
            autocrop(f)
            paths.append(str(f))
        rows.append(dict(fam=fam, paths=paths,
                         clims=(sclim, sclim, eclim, gclim),
                         cmaps=("viridis", "viridis", "magma", "magma")))
        print(f"  {fam}: sim {sim} rendered")

    nrow = len(rows)
    fig = plt.figure(figsize=(15.5, 3.05 * nrow + 0.6))
    subfigs = fig.subfigures(nrow, 1, hspace=0.06)
    for r, row in enumerate(rows):
        sf = subfigs[r]
        sf.supylabel(shape_class(row["fam"]), fontsize=FS_ROW)
        axes = sf.subplots(1, 4)
        if r == 0:
            # column headers at the very top; geometry header on its own line
            # clearly below them and above the images
            sf.subplots_adjust(left=0.07, top=0.66, bottom=0.05)
            sf.text(0.5, 0.74, param_label(row["fam"]),
                    ha="center", va="center", fontsize=FS_FAM)
        else:
            sf.subplots_adjust(left=0.07, top=0.88, bottom=0.05)
            sf.suptitle(param_label(row["fam"]), fontsize=FS_FAM, y=0.97)
        for c, ax in enumerate(axes):
            ax.imshow(plt.imread(row["paths"][c]))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(COL_TITLES[c], fontsize=FS_COL,
                             fontweight="bold", pad=58)
            # colorbar: pred shares strain bar; err and sig get their own
            if c in (1, 2, 3):
                cl, cmap = row["clims"][c], row["cmaps"][c]
                sm = ScalarMappable(norm=Normalize(*cl), cmap=cmap)
                cax = make_axes_locatable(ax).append_axes(
                    "right", size="5%", pad=0.08)
                cb = sf.colorbar(sm, cax=cax)
                cb.ax.tick_params(labelsize=FS_TICK)
                cb.formatter.set_powerlimits((-2, 3))
                cb.ax.yaxis.get_offset_text().set_fontsize(FS_TICK - 2)
    out = HERE.parent / "figs" / "figA5" / "figA5"
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"A-Fig 5 -> {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
