#!/usr/bin/env python
"""A-Fig 2 (appendix): SLAT representation the operator consumes.

Renders, for ONE tool geometry, the sparse active-voxel token cloud colored
by a PCA-3 -> RGB embedding of the structured latent channels, for both
TRELLIS-1 (24 ch) and TRELLIS-2 (96 ch texture) generations. Same camera, so
the panels read as the same object under two encodings.

Pure CPU (pyvista offscreen). Usage (from the repo root):
  PYVISTA_OFF_SCREEN=true python scripts/22_figA2_slat.py \
      --family rectangular_cr30_wa10
Outputs: figs/figA2/figA2.{png,pdf} (+ intermediate voxel PNGs)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pyvista as pv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from strainflow.data.paths import (SCALAR_FIELDS, default_data_root,
                                    default_data_root2)


def _autocrop(fname, margin=24):
    from PIL import Image
    im = Image.open(fname)
    bbox = im.getchannel("A").getbbox()
    if bbox:
        l, t, r, b = bbox
        l, t = max(l - margin, 0), max(t - margin, 0)
        r, b = min(r + margin, im.width), min(b + margin, im.height)
        im.crop((l, t, r, b)).save(fname)


def pca_rgb(X, lo=2.0, hi=98.0):
    """Per-voxel latent (N, C) -> RGB in [0,1] from the top-3 PCA scores."""
    X = np.asarray(X, np.float64)
    X = X - X.mean(0, keepdims=True)
    s = X.std(0, keepdims=True)
    s[s == 0] = 1.0
    X = X / s
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    P = U[:, :3] * S[:3]
    rgb = np.zeros((len(X), 3))
    for i in range(3):
        a, b = np.percentile(P[:, i], [lo, hi])
        rgb[:, i] = np.clip((P[:, i] - a) / (b - a + 1e-12), 0, 1)
    return rgb


def render_rgb_voxels(centers, rgb, fname, zoom=1.1):
    cloud = pv.PolyData(centers.astype(np.float64))
    cloud["rgb"] = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    glyph = cloud.glyph(geom=pv.Cube(x_length=1 / 64, y_length=1 / 64,
                                     z_length=1 / 64),
                        scale=False, orient=False)
    pl = pv.Plotter(off_screen=True, window_size=(1600, 1200),
                    lighting="light_kit")
    pl.add_mesh(glyph, scalars="rgb", rgb=True, ambient=0.35, diffuse=0.85,
                specular=0.25, specular_power=10, show_scalar_bar=False)
    try:
        pl.enable_ssao(radius=0.04, bias=0.008)
        pl.enable_anti_aliasing("msaa")
    except Exception:
        pass
    pl.view_isometric()
    pl.reset_camera()
    pl.camera.zoom(zoom)
    pl.screenshot(fname, transparent_background=True)
    pl.close()
    _autocrop(fname)


def load_concat_latent(dr, family, key):
    """Concatenate the per-descriptor-field latents into one (N, C) array."""
    lat, centers = [], None
    for sf in SCALAR_FIELDS:
        z = np.load(dr.encoding_path(family, sf))
        k = key if key in z else "latent"
        lat.append(np.asarray(z[k], np.float64))
        if centers is None:
            centers = np.asarray(z["voxel_centers"], np.float64)
    return np.concatenate(lat, axis=1), centers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="rectangular_cr30_wa10")
    ap.add_argument("--out", default="figs/figA2/figA2")
    args = ap.parse_args()

    dr1, dr2 = default_data_root(), default_data_root2()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    l1, c1 = load_concat_latent(dr1, args.family, "latent")
    l2, c2 = load_concat_latent(dr2, args.family, "texture_latent")
    print(f"T1 latent {l1.shape} vox {c1.shape} | T2 latent {l2.shape} "
          f"vox {c2.shape}")

    p1 = str(out.parent / "_slat1_rgb.png")
    p2 = str(out.parent / "_slat2_rgb.png")
    render_rgb_voxels(c1, pca_rgb(l1), p1)
    render_rgb_voxels(c2, pca_rgb(l2), p2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    plt.rcParams.update({"font.family": "DejaVu Sans",
                         "mathtext.fontset": "dejavusans"})
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 6.6))
    titles = [f"TRELLIS-1 latent ({l1.shape[1]} ch)",
              f"TRELLIS-2 latent ({l2.shape[1]} ch)"]
    for ax, p, t in zip(axes, [p1, p2], titles):
        ax.imshow(np.asarray(Image.open(p)))
        ax.set_title(t, fontsize=26, fontweight="bold", pad=10)
        ax.axis("off")
    fig.suptitle("sparse active-voxel tokens, PCA-3 of latent channels "
                 "mapped to RGB", fontsize=20, y=0.045)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out.with_suffix(".png"), dpi=320, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"A-Fig 2 -> {out.with_suffix('.png')} / .pdf")


if __name__ == "__main__":
    main()
