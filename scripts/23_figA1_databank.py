#!/usr/bin/env python
"""A-Fig 1 (appendix): databank overview.

For each of the 18 geometry families, renders the final-stage (afterSB) GT
major-strain field of a representative simulation (median blankholder force)
on the Fig-3 smoothed midsurface, arranged in a 3 x 6 grid grouped by shape
type, with per-family simulation counts and a shared colorbar. Shows the
breadth of the databank and the shared field vocabulary.

Pure CPU (pyvista offscreen). Usage (from the repo root):
  PYVISTA_OFF_SCREEN=true python scripts/23_figA1_databank.py
Outputs: figs/figA1/figA1.{png,pdf} (+ tiles/)
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pyvista as pv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from strainflow.data.dataset import load_index, load_npz_arrays
from strainflow.data.paths import (SCALAR_FIELDS, default_data_root,
                                    default_data_root2)

_spec = importlib.util.spec_from_file_location(
    "makefigs", HERE / "10_make_figures.py")
makefigs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(makefigs)
makefigs.pv = pv

STAGE = "beforeSB"
CMAP = "viridis"


def _autocrop(fname, margin=18):
    from PIL import Image
    im = Image.open(fname)
    bbox = im.getchannel("A").getbbox()
    if bbox:
        l, t, r, b = bbox
        l, t = max(l - margin, 0), max(t - margin, 0)
        r, b = min(r + margin, im.width), min(b + margin, im.height)
        im.crop((l, t, r, b)).save(fname)


def render_tile(centers, values, clim, fname):
    mesh = makefigs._fine_midsurface(centers.astype(np.float64), values)
    pl = pv.Plotter(off_screen=True, window_size=(1100, 950),
                    lighting="light_kit")
    pl.add_mesh(mesh, scalars="v", cmap=CMAP, clim=clim, smooth_shading=True,
                specular=0.5, specular_power=15, ambient=0.3, diffuse=0.9,
                show_scalar_bar=False)
    try:
        pl.enable_ssao(radius=0.04, bias=0.008)
        pl.enable_anti_aliasing("msaa")
    except Exception:
        pass
    pl.view_isometric()
    pl.reset_camera()
    pl.camera.zoom(1.25)
    pl.screenshot(fname, transparent_background=True)
    pl.close()
    _autocrop(fname)


def representative(rows, dr1):
    rows = rows.sort_values("blankholder_force").reset_index(drop=True)
    mid = len(rows) // 2
    for off in range(len(rows)):
        j = mid + (off + 1) // 2 * (1 if off % 2 else -1)
        if not 0 <= j < len(rows):
            continue
        sim = int(rows.iloc[j]["index"])
        lab = load_npz_arrays(dr1.label_npz(sim))
        if np.isfinite(lab[f"major_strain_{STAGE}"]).any():
            return sim, lab
    raise RuntimeError("no finite-strain sim")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figs/figA1/figA1")
    args = ap.parse_args()
    dr1, dr2 = default_data_root(), default_data_root2()
    out = Path(args.out)
    tiles = out.parent / "tiles"
    tiles.mkdir(parents=True, exist_ok=True)

    idx = load_index(dr1)
    counts = idx["family"].value_counts().to_dict()
    fams = sorted(idx["family"].unique())
    order = ([f for f in fams if f.startswith("rectangular")]
             + [f for f in fams if f.startswith("concave")]
             + [f for f in fams if f.startswith("convex")])

    data, pooled = [], []
    for fam in order:
        sim, lab = representative(idx[idx["family"] == fam], dr1)
        centers = np.load(dr1.encoding_path(fam, SCALAR_FIELDS[0]))[
            "voxel_centers"].astype(np.float64)
        v = lab[f"major_strain_{STAGE}"].astype(np.float64)
        fin = np.isfinite(v)
        from scipy.spatial import cKDTree
        vfill = v.copy()
        vfill[~fin] = v[fin][cKDTree(centers[fin]).query(centers[~fin])[1]]
        data.append((fam, sim, centers, vfill))
        pooled.append(v[fin])
        print(f"  {fam}: sim {sim}, n={counts[fam]}")
    clim = (float(np.percentile(np.concatenate(pooled), 3)),
            float(np.percentile(np.concatenate(pooled), 97)))
    print(f"shared clim {clim}")

    for fam, sim, centers, vfill in data:
        render_tile(centers, vfill, clim, str(tiles / f"{fam}.png"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    plt.rcParams.update({"font.family": "DejaVu Sans",
                         "mathtext.fontset": "dejavusans"})
    ncol = 6
    fig, axes = plt.subplots(3, ncol, figsize=(24.0, 12.6))
    row_lbl = ["rectangular", "concave", "convex"]
    for k, (fam, sim, centers, vfill) in enumerate(data):
        ax = axes[k // ncol, k % ncol]
        ax.imshow(np.asarray(Image.open(str(tiles / f"{fam}.png"))))
        short = fam.split("_", 1)[1]
        ax.set_title(f"{short}\n(n={counts[fam]})", fontsize=20, pad=6)
        ax.axis("off")
    for r, lbl in enumerate(row_lbl):
        axes[r, 0].text(-0.08, 0.5, lbl, transform=axes[r, 0].transAxes,
                        fontsize=24, fontweight="bold", rotation=90,
                        va="center", ha="right")
    fig.suptitle(r"Databank: 18 tool-geometry families, deep-drawn "
                 r"major strain $\varepsilon_1$ of a representative part",
                 fontsize=28, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0.02, 0.04, 0.94, 0.97))
    cax = fig.add_axes([0.955, 0.12, 0.012, 0.72])
    cb = matplotlib.colorbar.ColorbarBase(
        cax, cmap=plt.get_cmap(CMAP),
        norm=matplotlib.colors.Normalize(*clim))
    cb.set_label(r"major strain $\varepsilon_1$", fontsize=24)
    cb.ax.tick_params(labelsize=20)
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"A-Fig 1 -> {out.with_suffix('.png')} / .pdf")


if __name__ == "__main__":
    main()
