#!/usr/bin/env python
"""Compose Fig 5 (main story figure) from the prediction cache — pure CPU.

Composite: AutoForm-style FLD, GT vs H2.1 prediction (and best prior),
pooled over all cached S=32 test parts (zones classified per-sim FLC0),
over a shared formability-zone legend strip.

Formability zones painted on the midsurface geometry of a representative
part (median eps1-MAE) are still rendered standalone into <out dir>/panels/,
together with the standalone FLD panels.

FLC caveat (in caption): parametric Keeler-Brazier DP600, no measured FLC
in the databank. Do not headline absolute FLC numbers.

Usage:
  python scripts/15_fig5_compose.py                    # defaults
  python scripts/15_fig5_compose.py --sim 10889        # force rep part
  python scripts/15_fig5_compose.py --max-sims 100
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


makefigs = _load("makefigs", "10_make_figures.py")
fig3c = _load("fig3compose", "14_fig3_compose.py")
fldh = _load("fld_heinzelmann", "fld_heinzelmann.py")


def fld_panel_heinzelmann(ax, parts, which, with_inadequate,
                          e2_lim=(-0.35, 0.26236), e1_lim=(-0.05, 0.55)):
    """One FLD axis with the forming limit diagram of the DDACS dataset
    paper (scripts/fld_heinzelmann.py). Pairs with eps1 < eps2 (possible
    only for predictions) are drawn black and counted as 'invalid'."""
    fldh.draw_background(ax, e2_lim, e1_lim, with_inadequate)
    e = np.concatenate([p["gt"] if which == "gt" else p["pred"]
                        for p in parts])
    z = fldh.classify(e[:, 0], e[:, 1], with_inadequate)
    ok = z != fldh.INVALID
    ax.scatter(e[ok, 1], e[ok, 0], s=5.0,
               c=np.asarray(fldh.ZONE_COLORS)[z[ok]],
               alpha=0.5, rasterized=True, zorder=1)
    # invalid pairs on top so they stay visible below the eps1 = eps2 line
    ax.scatter(e[~ok, 1], e[~ok, 0], s=5.0, c=fldh.ZONE_COLORS[fldh.INVALID],
               alpha=0.8, rasterized=True, zorder=4)
    frac = np.bincount(z, minlength=len(fldh.ZONE_NAMES)) / len(z) * 100
    ids = fldh.zone_ids(with_inadequate) + [fldh.INVALID]
    strip = "\n".join(f"{fldh.ZONE_NAMES[i]}:  {frac[i]:.1f}%"
                      for i in ids if frac[i] >= 0.05)
    ax.text(0.965, 0.965, strip, transform=ax.transAxes, ha="right",
            va="top", fontsize=17, linespacing=1.45, zorder=6,
            bbox=dict(facecolor="white", alpha=0.55, edgecolor="none",
                      boxstyle="round,pad=0.4"))
    ax.set_xlim(*e2_lim)
    ax.set_ylim(*e1_lim)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.1))
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.1))
    ax.set_xlabel("minor true strain $\\varepsilon_2$", fontsize=21)
    ax.tick_params(labelsize=17)
    ax.grid(alpha=0.25)
    return z


def fld_panel(ax, parts, which, n_value, flc0_draw):
    """One FLD axis: pooled (eps2, eps1) cloud colored by per-sim zones,
    on the full 7-region Dynaform background."""
    band_draw = makefigs.SM
    e2_lim = (-0.45, 0.4)
    e1_lim = (-0.05, max(0.45, flc0_draw * 1.6))
    makefigs.draw_fld_background(ax, flc0_draw, band_draw, e2_lim, e1_lim)

    zs, e1s, e2s = [], [], []
    for p in parts:
        e = p["gt"] if which == "gt" else p["pred"]
        flc0 = makefigs.kb_flc0(float(p["t_mm"]), n_value)
        band = makefigs.SM
        zs.append(makefigs.classify_zones(e[:, 0], e[:, 1], flc0, band))
        e1s.append(e[:, 0])
        e2s.append(e[:, 1])
    z = np.concatenate(zs)
    e1 = np.concatenate(e1s)
    e2 = np.concatenate(e2s)
    ax.scatter(e2, e1, s=5.0, c=np.asarray(makefigs.ZONE_COLORS)[z],
               alpha=0.5, rasterized=True)
    frac = np.bincount(z, minlength=len(makefigs.ZONE_NAMES)) / len(z) * 100
    strip = "\n".join(f"{n}:  {f:.1f}%"
                      for n, f in zip(makefigs.ZONE_NAMES, frac)
                      if f >= 0.05)
    ax.text(0.965, 0.965, strip, transform=ax.transAxes, ha="right",
            va="top", fontsize=17, linespacing=1.45, zorder=6,
            bbox=dict(facecolor="white", alpha=0.55, edgecolor="none",
                      boxstyle="round,pad=0.4"))
    ax.set_xlim(*e2_lim)
    ax.set_ylim(*e1_lim)
    ax.set_xlabel("minor true strain $\\varepsilon_2$", fontsize=21)
    ax.tick_params(labelsize=17)
    ax.grid(alpha=0.25)
    return frac


def zone_render(part, which, n_value, fname):
    """Formability zones on the smooth midsurface -> cropped RGBA PNG."""
    import pyvista as pv
    e = part["gt"] if which == "gt" else part["pred"]
    flc0 = makefigs.kb_flc0(float(part["t_mm"]), n_value)
    band = makefigs.SM
    z = makefigs.classify_zones(e[:, 0], e[:, 1], flc0, band)
    cmap = matplotlib.colors.ListedColormap(makefigs.ZONE_COLORS)
    pl = pv.Plotter(off_screen=True, window_size=(900, 800),
                    lighting="light_kit")
    mesh = makefigs._tool_surface(part["centers"], z.astype(float),
                                  part["family"], categorical=True)
    mesh = mesh.point_data_to_cell_data()
    pl.add_mesh(mesh, scalars="v", cmap=cmap, clim=(-0.5, 5.5),
                smooth_shading=True, specular=0.4, specular_power=12,
                ambient=0.3, diffuse=0.9, show_scalar_bar=False)
    pl.enable_ssao(radius=0.05)
    pl.enable_anti_aliasing("msaa")
    pl.view_isometric()
    pl.screenshot(fname, transparent_background=True)
    pl.close()
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/h2p_flow")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--max-sims", type=int, default=None,
                    help="cap on parts pooled into the FLD cloud")
    ap.add_argument("--sim", default=None,
                    help="representative part for the zone renders "
                         "(default: median eps1-MAE)")
    ap.add_argument("--n-value", type=float, default=0.14)
    ap.add_argument("--prior-run", default="runs/raw_transolver",
                    help="best prior method pred cache (S=0 keys); adds "
                         "a third column (FLD + zones). '' disables")
    ap.add_argument("--prior-label", default="Transolver")
    ap.add_argument("--prior-title", default="best prior ({label})",
                    help="title of the prior panel; {label} = --prior-label")
    ap.add_argument("--figscale", type=float, default=1.0,
                    help="shrink the canvas at fixed font sizes "
                         "(camera-ready: 0.8, text prints larger)")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--legend-fontsize", type=float, default=17.5)
    ap.add_argument("--legend-colsep", type=float, default=1.1)
    ap.add_argument("--fld", choices=["dynaform", "heinzelmann"],
                    default="dynaform",
                    help="FLD of the FLD panels: 'dynaform' = parametric "
                         "Keeler-Brazier-type curve (FLC0 0.344); "
                         "'heinzelmann' = DDACS dataset paper FLD "
                         "(FLC0 0.279, used in the paper). Zone renders on the "
                         "tool surface always use 'dynaform'.")
    ap.add_argument("--inadequate-stretch", action="store_true",
                    help="heinzelmann FLD: add the inadequate-stretch zone")
    ap.add_argument("--out", default="figs/fig5/fig5")
    args = ap.parse_args()

    if not makefigs.HAS_PV:
        sys.exit("pyvista required for Fig 5 composition")

    parts = fig3c.load_cache(Path(args.run), args.samples)
    if not parts:
        sys.exit(f"no S={args.samples} caches in {args.run}")
    if args.max_sims:
        parts = parts[: args.max_sims]

    prior_by_sim = {}
    if args.prior_run:
        prior_by_sim = {p["sim"]: p
                        for p in fig3c.load_cache(Path(args.prior_run), 0)}
        shared = [p for p in parts if p["sim"] in prior_by_sim]
        if shared:
            parts = shared  # identical sim pool in all three FLD clouds
            print(f"prior pool: {len(parts)} shared sims with "
                  f"{args.prior_run}")
        else:
            print("[warn] no shared sims with prior cache -> "
                  "prior column disabled")
            prior_by_sim = {}

    if args.sim:
        rep = next((p for p in parts if p["sim"] == str(args.sim)), None)
        if rep is None:
            sys.exit(f"sim {args.sim} not in cache")
    else:
        cand = sorted(parts, key=lambda p: p["mae"])
        rep = cand[len(cand) // 2]
    flc0_draw = makefigs.kb_flc0(
        float(np.median([float(p["t_mm"]) for p in parts])), args.n_value)
    print(f"FLD pool: {len(parts)} parts | rep part: sim {rep['sim']} "
          f"({rep['family']}, MAE {rep['mae']:.6f}) | "
          f"FLC0(draw) {flc0_draw:.3f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    panel_dir = out.parent / "panels"
    panel_dir.mkdir(exist_ok=True)
    for f in panel_dir.glob("*.png"):
        f.unlink()

    # standalone zone renders (also used in the composite)
    rep_prior = prior_by_sim.get(rep["sim"]) if prior_by_sim else None
    variants = [("gt", rep), ("pred", rep)]
    if rep_prior is not None:
        variants.append(("prior", rep_prior))
    zone_pngs, zone_ids = {}, {}
    for which, src in variants:
        f = panel_dir / f"zones_{rep['family']}_{rep['sim']}_{which}.png"
        zone_ids[which] = zone_render(
            src, "gt" if which == "gt" else "pred", args.n_value, str(f))
        zone_pngs[which] = f
    agree = float((zone_ids["gt"] == zone_ids["pred"]).mean()) * 100
    agree_prior = None
    if "prior" in zone_ids and len(zone_ids["prior"]) == len(zone_ids["gt"]):
        agree_prior = float(
            (zone_ids["gt"] == zone_ids["prior"]).mean()) * 100
    keys = [w for w, _ in variants]
    imgs = [plt.imread(zone_pngs[w]) for w in keys]
    y0, y1, x0, x1 = fig3c._union_bbox(imgs, pad=10)
    imgs = [im[y0:y1, x0:x1] for im in imgs]
    for im, w in zip(imgs, keys):
        plt.imsave(zone_pngs[w], im)

    # composite
    n_cols = 3 if prior_by_sim else 2
    fig = plt.figure(figsize=(5.7 * n_cols * args.figscale,
                              6.8 * args.figscale))
    gs = fig.add_gridspec(2, n_cols,
                          height_ratios=[1.05, 0.10],
                          wspace=0.08, hspace=0.28,
                          left=0.06, right=0.99, top=0.93, bottom=0.03)
    ax_gt = fig.add_subplot(gs[0, 0])
    ax_pd = fig.add_subplot(gs[0, 1], sharey=ax_gt)
    heinz = args.fld == "heinzelmann"
    if heinz:
        zgt = fld_panel_heinzelmann(ax_gt, parts, "gt",
                                    args.inadequate_stretch)
        zpd = fld_panel_heinzelmann(ax_pd, parts, "pred",
                                    args.inadequate_stretch)
        print(f"pooled zone accuracy ({len(zgt):,} voxels): StrainFlow "
              f"{(zpd == zgt).mean() * 100:.2f}%")
    else:
        fld_panel(ax_gt, parts, "gt", args.n_value, flc0_draw)
        fld_panel(ax_pd, parts, "pred", args.n_value, flc0_draw)
    ax_gt.set_ylabel("major true strain $\\varepsilon_1$", fontsize=21)
    ax_gt.set_title("ground truth", fontsize=23, pad=10)
    ax_pd.set_title("StrainFlow prediction", fontsize=23, pad=10)
    plt.setp(ax_pd.get_yticklabels(), visible=False)
    if prior_by_sim:
        ax_pr = fig.add_subplot(gs[0, 2], sharey=ax_gt)
        prior_parts = [prior_by_sim[p["sim"]] for p in parts]
        if heinz:
            zpr = fld_panel_heinzelmann(ax_pr, prior_parts, "pred",
                                        args.inadequate_stretch)
            print(f"pooled zone accuracy: {args.prior_label} "
                  f"{(zpr == zgt).mean() * 100:.2f}%")
        else:
            fld_panel(ax_pr, prior_parts, "pred", args.n_value, flc0_draw)
        ax_pr.set_title(args.prior_title.format(label=args.prior_label),
                        fontsize=23, pad=10)
        plt.setp(ax_pr.get_yticklabels(), visible=False)

    # one unified legend: crack FLC curve + the six formability zones
    clax = fig.add_subplot(gs[1, :])
    clax.axis("off")
    h, l = ax_gt.get_legend_handles_labels()
    curve = [(hh, ll) for hh, ll in zip(h, l) if "FLC" in ll]
    if heinz:
        ids = fldh.zone_ids(args.inadequate_stretch) + [fldh.INVALID]
        names = [fldh.ZONE_NAMES[i] for i in ids]
        cols = [fldh.ZONE_COLORS[i] for i in ids]
    else:
        names, cols = makefigs.ZONE_NAMES, makefigs.ZONE_COLORS
    zone_h = [mpatches.Patch(color=c, label=n) for c, n in zip(cols, names)]
    handles = [hh for hh, _ in curve] + zone_h
    labels = [ll for _, ll in curve] + list(names)
    clax.legend(handles, labels, loc="center", ncol=len(handles),
                fontsize=args.legend_fontsize, frameon=False,
                handlelength=1.4, handleheight=1.1,
                columnspacing=args.legend_colsep,
                handletextpad=0.45, borderaxespad=0)

    fig.savefig(out.with_suffix(".png"), dpi=args.dpi)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)

    # standalone FLD panels
    def _panel(a1, pp, which):
        if heinz:
            fld_panel_heinzelmann(a1, pp, which, args.inadequate_stretch)
        else:
            fld_panel(a1, pp, which, args.n_value, flc0_draw)

    for which, name in (("gt", "fld_gt"), ("pred", "fld_pred")):
        f1, a1 = plt.subplots(figsize=(5.8, 5.2))
        _panel(a1, parts, which)
        a1.legend(loc="upper right", fontsize=10, framealpha=0.9)
        a1.set_ylabel("major true strain $\\varepsilon_1$", fontsize=14)
        f1.tight_layout()
        f1.savefig(panel_dir / f"{name}.png", dpi=300)
        plt.close(f1)
    if prior_by_sim:
        f1, a1 = plt.subplots(figsize=(5.8, 5.2))
        _panel(a1, [prior_by_sim[p["sim"]] for p in parts], "pred")
        a1.legend(loc="upper right", fontsize=10, framealpha=0.9)
        a1.set_ylabel("major true strain $\\varepsilon_1$", fontsize=14)
        f1.tight_layout()
        f1.savefig(panel_dir / "fld_prior.png", dpi=300)
        plt.close(f1)

    print(f"panels -> {panel_dir}/")
    msg = f"Fig 5 -> {out}.png / .pdf  (zone agreement {agree:.1f}%"
    if agree_prior is not None:
        msg += f" | prior {agree_prior:.1f}%"
    print(msg + ")")


if __name__ == "__main__":
    main()
