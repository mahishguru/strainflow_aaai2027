#!/usr/bin/env python
"""Compose the geometry-shift figure (camera-ready Fig. 5) from figs/fig_shift/parts.npz.

Columns: a training family (test-split simulations), the held-out concave family,
cross die 8 mm, cross die 12 mm (median-IoU part of 32 simulations each,
protocol SLAT-2 operator, seed 0).
Rows: FE major strain, predicted major strain (shared colour scale), and the
hotspot sets behind the hotspot-IoU metric (top 5% of eps1 per part).
Rendering identical to Fig. 3 (10_make_figures._fine_midsurface, isometric).

Usage: python scripts/26_fig_shift_compose.py   (CPU only; run 26_fig_shift_data.py first)
"""
import importlib.util, json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.patches import Patch
import pyvista as pv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
_spec = importlib.util.spec_from_file_location("makefigs", HERE / "10_make_figures.py")
makefigs = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(makefigs)

D = HERE.parent / "figs/fig_shift"; P = D / "panels"; P.mkdir(exist_ok=True)
Z = np.load(D / "parts.npz"); META = json.loads((D / "parts.json").read_text())["parts"]
COLS = [("train", "In distribution"), ("concave", "Held-out concave"), ("cross8", "Cross die, 8 mm"), ("cross12", "Cross die, 12 mm")]
CLIM = (0.0, 0.25)                      # shared eps1 scale, as in Fig. 3
# hotspot categories: 0 neither, 1 predicted only, 2 FE only (missed), 3 both; distinct in greyscale too
HOT_COLORS = ["#B4B4B4", "#56B4E9", "#D55E00", "#111111"]
HOT_LABELS = ["predicted only", "FE only (missed)", "in both"]
W, SCALE = 7.0, 0.75                    # native width (in) and the \\includegraphics fraction of \\textwidth
FS = 9.0 / SCALE                        # prints at 9 pt (AAAI minimum for text inside figures)
plt.rcParams.update({"font.size": FS, "font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})


def render(centers, vals, fname, categorical=False):
    pl = pv.Plotter(off_screen=True, window_size=(1800, 1600), lighting="light_kit")
    mesh = makefigs._fine_midsurface(centers, vals, categorical=categorical)
    if categorical:
        mesh = mesh.point_data_to_cell_data()
        pl.add_mesh(mesh, scalars="v", cmap=ListedColormap(HOT_COLORS), clim=(-0.5, 3.5),
                    smooth_shading=True, specular=0.15, specular_power=12, ambient=0.35, diffuse=0.85,
                    show_scalar_bar=False)
    else:
        pl.add_mesh(mesh, scalars="v", cmap="viridis", clim=CLIM, smooth_shading=True, specular=0.4,
                    specular_power=12, ambient=0.3, diffuse=0.9, show_scalar_bar=False)
    pl.enable_ssao(radius=0.05); pl.enable_anti_aliasing("msaa")
    pl.view_isometric()
    pl.screenshot(str(fname), transparent_background=True); pl.close()
    return plt.imread(fname)


def union_crop(imgs, pad=12):
    ys, xs = zip(*[np.where(im[..., 3] > 0.01) for im in imgs])
    y0, y1 = min(y.min() for y in ys) - pad, max(y.max() for y in ys) + pad + 1
    x0, x1 = min(x.min() for x in xs) - pad, max(x.max() for x in xs) + pad + 1
    h, w = imgs[0].shape[:2]
    return max(y0, 0), min(y1, h), max(x0, 0), min(x1, w)


panels, stats = {}, {}
for tag, _ in COLS:
    c, gt, pd = Z[f"{tag}_centers"].astype(np.float64), Z[f"{tag}_gt"][:, 0], Z[f"{tag}_pred"][:, 0]
    ht, hp = gt >= np.quantile(gt, 0.95), pd >= np.quantile(pd, 0.95)
    cat = (hp.astype(int) + 2 * ht.astype(int)).astype(float)
    iou = (ht & hp).sum() / (ht | hp).sum()
    assert abs(iou - META[tag]["iou"]) < 5e-3, (tag, iou, META[tag]["iou"])
    stats[tag] = {"iou": float(iou), "mae": float(np.abs(pd - gt).mean()), "gt_max": float(gt.max()), "pred_max": float(pd.max())}
    ims = [render(c, gt, P / f"{tag}_gt.png"), render(c, pd, P / f"{tag}_pred.png"),
           render(c, cat, P / f"{tag}_hot.png", categorical=True)]
    y0, y1, x0, x1 = union_crop(ims)
    panels[tag] = [im[y0:y1, x0:x1] for im in ims]
    print(tag, stats[tag], panels[tag][0].shape, flush=True)

# ------------------------------------------------------------------ layout (inches at native width W)
left, top, bot = 0.34, 0.52, 0.44
n = len(COLS)
cw = (W - left) / n
asp = max(p[0].shape[0] / p[0].shape[1] for p in panels.values())
rh = cw * asp
H = top + 3 * rh + bot
fig = plt.figure(figsize=(W, H))
ROWS = ["FE reference", "Prediction", "Hotspots"]
for j, (tag, title) in enumerate(COLS):
    for i in range(3):
        ax = fig.add_axes([(left + j * cw) / W, (bot + (2 - i) * rh) / H, cw / W, rh / H])
        im = panels[tag][i]
        ax.imshow(im, interpolation="lanczos"); ax.axis("off")
        ax.set_anchor("C")
    xc = (left + (j + 0.5) * cw) / W
    fig.text(xc, 1 - 0.03 / H, title, ha="center", va="top", fontsize=FS)
    fig.text(xc, 1 - 0.27 / H, "IoU %.2f, MAE %.1f" % (stats[tag]["iou"], stats[tag]["mae"] * 1e3), ha="center", va="top", fontsize=FS)
for i, lab in enumerate(ROWS):
    fig.text(0.15 / W, (bot + (2 - i) * rh + rh / 2) / H, lab, rotation=90, ha="center", va="center", fontsize=FS)
# bottom line: colour bar for eps1 (rows 1-2), legend for the hotspot row
yb = 0.27
fig.text((left + 0.02) / W, yb / H, r"$\varepsilon_1$", ha="left", va="center", fontsize=FS * 1.1)
cax = fig.add_axes([(left + 0.30) / W, (yb - 0.055) / H, 1.40 / W, 0.11 / H])
cb = fig.colorbar(plt.cm.ScalarMappable(Normalize(*CLIM), "viridis"), cax=cax, orientation="horizontal", extend="max")
cb.set_ticks([0, 0.1, 0.2]); cb.ax.tick_params(labelsize=FS, length=3, pad=2)
fig.legend(handles=[Patch(facecolor=c, edgecolor="0.25", linewidth=0.5, label=l) for c, l in zip(HOT_COLORS[1:][::-1], HOT_LABELS[::-1])],
           loc="center right", bbox_to_anchor=(1.0, yb / H), ncol=3, fontsize=FS, frameon=False, handlelength=1.0, handleheight=0.9,
           columnspacing=1.0, borderpad=0.0, handletextpad=0.35, borderaxespad=0.15)
out = D / "fig_shift"
fig.savefig(str(out) + ".png", dpi=600, facecolor="white")
(D / "stats.json").write_text(json.dumps(stats, indent=1))
print("wrote", out, "native size in", W, round(H, 2), "print height in", round(H * SCALE, 2))
