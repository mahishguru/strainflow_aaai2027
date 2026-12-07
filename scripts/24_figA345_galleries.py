#!/usr/bin/env python
"""A-Fig 3/4 (appendix): qualitative galleries composed from the reference
data_run tiles (checkpoint-robust, consistent with Fig 6 / A-Fig 6-7).

  A-Fig 3  FLD gallery: pooled forming-limit diagrams, in-distribution test
           and OOD (concave holdout), showing zone-structure reproduction.
  A-Fig 4  Formability-zone gallery: predicted vs GT safety zones on the tool
           active surface across the geometry families, worst case and OOD.

A-Fig 5 (field gallery) is re-rendered in the Fig-3 template by
scripts/25_figA5_gallery.py.

Pure image composition (no GPU). Usage (from the repo root):
  python scripts/24_figA345_galleries.py
Outputs: figs/figA3/figA3.{png,pdf}, figs/figA4/figA4.{png,pdf}
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "figs" / "data_run"
plt.rcParams.update({"font.family": "DejaVu Sans",
                     "mathtext.fontset": "dejavusans",
                     "savefig.dpi": 200})

_spec = importlib.util.spec_from_file_location(
    "makefigs", HERE / "10_make_figures.py")
makefigs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(makefigs)

FAMILIES = [
    ("rectangular_cr30_wa10", "rectangular cr30/wa10"),
    ("rectangular_cr40_wa30", "rectangular cr40/wa30"),
    ("concave_cr50_wa10", "concave cr50/wa10"),
    ("concave_cr100_wa20", "concave cr100/wa20"),
    ("concave_cr150_wa30", "concave cr150/wa30"),
    ("convex_cr100_wa10", "convex cr100/wa10"),
    ("convex_cr150_wa10", "convex cr150/wa10"),
    ("convex_cr150_wa30", "convex cr150/wa30"),
]


def load(path):
    return np.asarray(Image.open(str(path)).convert("RGB"))


def crop_black(arr, thr=16, margin=6):
    m = arr.max(-1) > thr
    if not m.any():
        return arr
    ys, xs = np.where(m)
    y0, y1 = max(ys.min() - margin, 0), min(ys.max() + margin, arr.shape[0])
    x0, x1 = max(xs.min() - margin, 0), min(xs.max() + margin, arr.shape[1])
    return arr[y0:y1, x0:x1]


# Each formability tile is a 900x800 PyVista screenshot that carries its own
# small vertical scalar bar: the colour strip sits at x = 801..836 and the zone
# annotations are typeset to its left, partly over the part silhouette. A-Fig 4
# strips that per-tile legend and shows one large shared legend at the bottom.
BAR_X0 = 798      # colour strip and its "formability" title start here
ANN_X0 = 605      # leftmost column reached by the zone annotations


def load_rgba(path):
    return np.asarray(Image.open(str(path)).convert("RGBA"))


def annotation_mask(tiles, grow=2):
    """Pixels of the baked-in zone annotations. The tiles share one camera and
    one scalar-bar layout, so the glyphs are dark, neutral and at identical
    positions in every tile; intersecting over all tiles isolates them from the
    part's own dark silhouette edges, which move from tile to tile."""
    m = None
    for a in tiles:
        rgb = a[..., :3].astype(np.int16)
        dark = ((a[..., 3] > 8) & (rgb.max(-1) < 125)
                & ((rgb.max(-1) - rgb.min(-1)) < 45))
        m = dark if m is None else (m & dark)
    m[:, :ANN_X0] = False
    return ndimage.binary_dilation(m, iterations=grow)


def strip_legend(a, mask):
    """Inpaint the annotation glyphs with their nearest surviving neighbour and
    drop the colour strip, leaving the rendered part alone."""
    _, (iy, ix) = ndimage.distance_transform_edt(mask, return_indices=True)
    out = a[iy, ix].copy()
    out[:, BAR_X0:, 3] = 0
    return out


def common_box(tiles, pad=8):
    """Union alpha bounding box over all cleaned tiles. One box is applied to
    every panel so the parts keep a common scale."""
    y0 = x0 = 10 ** 9
    y1 = x1 = -1
    for a in tiles:
        m = a[..., 3] > 8
        if not m.any():
            continue
        ys, xs = np.where(m)
        y0, y1 = min(y0, int(ys.min())), max(y1, int(ys.max()))
        x0, x1 = min(x0, int(xs.min())), max(x1, int(xs.max()))
    h, w = tiles[0].shape[:2]
    return (max(y0 - pad, 0), min(y1 + pad, h - 1),
            max(x0 - pad, 0), min(x1 + pad, w - 1))


def on_white(a, box):
    """Crop to the shared box and flatten the transparent render onto white."""
    y0, y1, x0, x1 = box
    sub = a[y0:y1 + 1, x0:x1 + 1].astype(np.float32)
    alpha = sub[..., 3:4] / 255.0
    return (sub[..., :3] * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)


def fig_a3():
    tiles = [("fld_h2p_flow_test.png", "in-distribution test (pooled parts)"),
             ("fld_ood_concave_test.png", "OOD: concave holdout (pooled)")]
    fig, axes = plt.subplots(2, 1, figsize=(13.0, 12.0))
    for ax, (fn, lbl) in zip(axes, tiles):
        ax.imshow(load(SRC / fn))
        ax.set_title(lbl, fontsize=22, fontweight="bold", pad=8)
        ax.axis("off")
    fig.suptitle("Forming-limit diagrams: predicted vs ground-truth zone "
                 "structure", fontsize=26, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, "figA3")


def fig_a4():
    rows = [(f, lbl, "h2p_flow") for f, lbl in FAMILIES]
    rows.append(("worst", "worst-case part", "h2p_flow"))
    rows.append(("concave_cr100_wa20", "OOD concave cr100/wa20",
                 "ood_concave"))
    ncol = 4  # 2 families per row (GT|pred each)
    nrow = int(np.ceil(len(rows) / 2))

    tiles = {(fam, kind): load_rgba(
                 SRC / f"formability_{tag}_{fam}_{kind}.png")
             for fam, _, tag in rows for kind in ("gt", "pred")}
    mask = annotation_mask(list(tiles.values()))
    tiles = {k: strip_legend(a, mask) for k, a in tiles.items()}
    box = common_box(list(tiles.values()))

    fig = plt.figure(figsize=(15.2, 3.25 * nrow + 2.6))
    gs = fig.add_gridspec(nrow + 1, ncol,
                          height_ratios=[1.0] * nrow + [0.52],
                          hspace=0.58, wspace=0.02,
                          left=0.005, right=0.995, top=0.885, bottom=0.008)
    for k, (fam, lbl, _) in enumerate(rows):
        r, cpair = k // 2, (k % 2) * 2
        for j, kind in enumerate(("gt", "pred")):
            ax = fig.add_subplot(gs[r, cpair + j])
            ax.imshow(on_white(tiles[(fam, kind)], box))
            ax.set_title("ground truth" if kind == "gt" else "prediction",
                         fontsize=24, pad=6)
            ax.axis("off")
            if kind == "gt":
                # x = 1 in axes coords is the seam between the pair, so the
                # family label is centred over both panels and cannot collide
                # with the neighbouring pair.
                ax.text(1.0, 1.20, lbl, transform=ax.transAxes,
                        ha="center", va="bottom", fontsize=28,
                        fontweight="bold")

    # one large shared legend replaces the per-tile PyVista scalar bars
    clax = fig.add_subplot(gs[nrow, :])
    clax.axis("off")
    handles = [mpatches.Patch(color=c, label=n)
               for c, n in zip(makefigs.ZONE_COLORS, makefigs.ZONE_NAMES)]
    clax.legend(handles, list(makefigs.ZONE_NAMES), loc="center",
                ncol=3, fontsize=27, frameon=False,
                handlelength=1.5, handleheight=1.3, columnspacing=2.2,
                handletextpad=0.6, labelspacing=0.6, borderaxespad=0)

    fig.suptitle("Formability safety zones on the tool active surface:\n"
                 "prediction vs ground truth", fontsize=34,
                 fontweight="bold", y=0.998, va="top")
    _save(fig, "figA4")



def _save(fig, name):
    out = HERE.parent / "figs" / name / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"{name} -> {out.with_suffix('.png')}")


if __name__ == "__main__":
    fig_a3()
    fig_a4()
