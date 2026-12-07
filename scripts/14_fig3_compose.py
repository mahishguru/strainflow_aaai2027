#!/usr/bin/env python
"""Compose Fig 3 from the prediction cache (pure CPU, no model/GPU).

Default layout "models" (paper Fig 3): ONE geometry, 3x4 grid, rows =
models (ours anchored flow on TRELLIS-1 SLAT, ours det. on SLAT-2, best
prior method on raw features), cols = GT eps1 | pred eps1 | |err| |
sigma (det. rows state "no uncertainty estimate").

Layout "families" (appendix): rows = representative in-dist parts
(diverse families) + worst case + one OOD part; cols = GT | pred |
|err| | prior |err| | sigma.

Usage:
  python scripts/14_fig3_compose.py                       # models 3x4
  python scripts/14_fig3_compose.py --sim 3949            # pick geometry
  python scripts/14_fig3_compose.py --layout families --out figs/afig_triptychs/afig
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from strainflow.data.dataset import load_index
from strainflow.data.paths import data_root_for

# import render helpers from 10_make_figures (module name starts with digit)
_spec = importlib.util.spec_from_file_location(
    "makefigs", HERE / "10_make_figures.py")
makefigs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(makefigs)


def load_cache(run_dir: Path, samples: int):
    """All cached parts of a run at the given S -> list of dicts.
    Family read from NPZ metadata; older cache files resolved via index."""
    fam_table = None
    parts = []
    for f in sorted((run_dir / "pred_cache").glob(f"*_S{samples}_*.npz")):
        d = np.load(f, allow_pickle=False)
        sim = f.name.split("_")[0]
        if "family" in d:
            family = str(d["family"])
        else:
            if fam_table is None:
                fam_table = load_index(
                    data_root_for("slat"))["family"].to_dict()
            key = int(sim) if sim.isdigit() else sim
            family = fam_table.get(key, "?")
        parts.append({
            "sim": sim,
            "family": family,
            "centers": d["centers"], "gt": d["gt"], "pred": d["pred"],
            "sigma": d["sigma"] if d["sigma"].ndim else None,
            "t_mm": float(d["t_mm"]) if "t_mm" in d else 0.95,
            "mae": float(np.abs(d["pred"][:, 0] - d["gt"][:, 0]).mean()),
            "path": f,
        })
    return parts


GRID = 64          # label / SLAT active-voxel lattice
CMAP_UQ = "turbo"  # err / sigma colormap (log scale, high visibility)


def _zone_png(part, n_value, fname, which="pred"):
    """Formability zones (pred or gt) on the smooth midsurface
    (categorical render, same window/camera as _render_field_pv so
    union-crop alignment holds). Returns the zone labels."""
    import matplotlib.colors
    import pyvista as pv
    flc0 = makefigs.kb_flc0(float(part["t_mm"]), n_value)
    band = makefigs.SM
    e = part[which]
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


def render_row(part, panel_dir: Path, key: str, clim_strain, clim_err,
               clim_sig, prior=None):
    """Render panels for one part -> dict name -> cropped RGBA image.
    Shared clims across the whole figure; no embedded scalar bars.
    GT/pred on the smoothed midsurface; err/sigma directly on the
    active voxels (cube glyphs) with a shared log scale. `prior` is an
    optional cached part of a prior method (same sim) whose |error| is
    rendered on the same log error scale.
    Cropped panels are kept in panel_dir as standalone building blocks."""
    gt1 = part["gt"][:, 0]
    pd1 = part["pred"][:, 0]
    err = np.abs(pd1 - gt1)
    panels = [("gt", part["centers"], gt1, clim_strain, "viridis",
               False, True),
              ("pred", part["centers"], pd1, clim_strain, "viridis",
               False, True),
              ("err", part["centers"], err, clim_err, CMAP_UQ,
               True, False)]
    if prior is not None:
        perr = np.abs(prior["pred"][:, 0] - prior["gt"][:, 0])
        panels.append(("err_prior", prior["centers"], perr, clim_err,
                       CMAP_UQ, True, False))
    if part["sigma"] is not None and clim_sig is not None:
        panels.append(("sigma", part["centers"], part["sigma"], clim_sig,
                       CMAP_UQ, True, False))
    imgs, files, names = [], [], []
    for name, centers, vals, cl, cmap, log, surf in panels:
        f = panel_dir / f"{key}_{name}.png"
        makefigs._render_field_pv("", centers, vals, cl, cmap,
                                  str(f), surface=surf, show_bar=False,
                                  log_scale=log,
                                  family=part["family"] if surf else None)
        imgs.append(plt.imread(f))
        files.append(f)
        names.append(name)
    # union crop over the row (same camera/geometry -> identical framing);
    # overwrite panel files with the cropped versions
    y0, y1, x0, x1 = _union_bbox(imgs, pad=10)
    imgs = [im[y0:y1, x0:x1] for im in imgs]
    for im, f in zip(imgs, files):
        plt.imsave(f, im)
    return dict(zip(names, imgs))


def _zone_agree(cp, zp, cg, zg):
    """Zone agreement on the intersection of voxel centers. Models on
    different feature roots (raw vs slat) can have slightly different
    contact masks, so a direct elementwise compare can shape-mismatch."""
    if len(zp) == len(zg) and np.allclose(cp, cg):
        return float((zp == zg).mean())
    kp = np.round(np.asarray(cp) * 1e3).astype(np.int64)
    kg = np.round(np.asarray(cg) * 1e3).astype(np.int64)
    gm = {tuple(k): z for k, z in zip(kg, zg)}
    hits = [gm[tuple(k)] == z for k, z in zip(kp, zp) if tuple(k) in gm]
    return float(np.mean(hits)) if hits else float("nan")


def _union_bbox(imgs, pad=10):
    """Union alpha bounding box over a list of RGBA arrays."""
    ys, xs = [], []
    for im in imgs:
        yy, xx = np.where(im[..., 3] > 0.01)
        ys.append((yy.min(), yy.max()))
        xs.append((xx.min(), xx.max()))
    h, w = imgs[0].shape[:2]
    y0 = max(0, min(a for a, _ in ys) - pad)
    y1 = min(h, max(b for _, b in ys) + pad + 1)
    x0 = max(0, min(a for a, _ in xs) - pad)
    x1 = min(w, max(b for _, b in xs) + pad + 1)
    return y0, y1, x0, x1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", default="models",
                    choices=["models", "families"],
                    help="models: 3x4 model comparison on ONE geometry "
                         "(paper Fig 3); families: 4x5 per-family grid "
                         "(appendix)")
    ap.add_argument("--indist-run", default="runs/h2p_flow")
    ap.add_argument("--ood-run", default="runs/s2_h2p_concave")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--families", nargs="*", default=None,
                    help="in-dist families for the representative rows "
                         "(default: pick 2 diverse ones automatically)")
    ap.add_argument("--out", default="figs/fig3/fig3",
                    help="composite path stem; panels go to "
                         "<out dir>/panels/")
    ap.add_argument("--prior-run", default="runs/baseline_pito_pi",
                    help="best prior method pred cache (S=0 keys) for the "
                         "in-dist rows; '' disables the prior column")
    ap.add_argument("--prior-ood-run", default="runs/s2_pito_pi_concave",
                    help="LOFO-retrained prior cache for the OOD row")
    ap.add_argument("--prior-label", default="PITO-PI")
    # models-layout args (defaults = all-OOD comparison on the LOFO
    # holdout family; every model retrained without that family)
    ap.add_argument("--ours-run", default="runs/s2_h2p_concave",
                    help="our flow model (row 1); default = LOFO OOD ckpt")
    ap.add_argument("--ours-label",
                    default="StrainFlow (ours)\nSLAT-1",
                    help="row-1 column title")
    ap.add_argument("--row2-run", default="runs/s2_h2p_slat2_concave",
                    help="second model; default = our SLAT-2 flow OOD ckpt")
    ap.add_argument("--row2-label", default="StrainFlow (ours)\nSLAT-2")
    ap.add_argument("--row2-samples", type=int, default=32,
                    help="cache sample key for row 2 (32 for flow runs)")
    ap.add_argument("--row3-run", default="runs/s2_raw_transolver_concave",
                    help="recent prior method on raw features (det.)")
    ap.add_argument("--row3-label", default="Transolver\nraw features")
    ap.add_argument("--row3-samples", type=int, default=0,
                    help="cache sample key for row 3")
    ap.add_argument("--row4-run", default="runs/s2_raw_gnot_concave")
    ap.add_argument("--row4-label", default="GNOT\nraw features")
    ap.add_argument("--row4-samples", type=int, default=0)
    ap.add_argument("--row5-run", default=None)
    ap.add_argument("--row5-label", default=None)
    ap.add_argument("--row5-samples", type=int, default=0)
    ap.add_argument("--n-value", type=float, default=0.14)
    ap.add_argument("--family", default=None,
                    help="models layout: geometry family (default: "
                         "best-populated family in --ours-run cache)")
    ap.add_argument("--sim", default=None,
                    help="models layout: explicit sim id (default: "
                         "median-MAE part)")
    args = ap.parse_args()

    if not makefigs.HAS_PV:
        sys.exit("pyvista required for Fig 3 composition")

    if args.layout == "models":
        compose_models(args)
    else:
        compose_families(args)


def compose_models(args):
    """Paper Fig 3: ONE geometry (default: OOD holdout family), rows =
    models, cols = GT eps1 | pred eps1 | |err| | predicted formability
    zones (with zone-agreement vs GT). Rows: ours anchored flow, ours
    deterministic, best prior on raw features — all LOFO-retrained
    without the holdout family, so every row is a fair OOD test."""
    ours = load_cache(Path(args.ours_run), args.samples)
    if not ours:
        sys.exit(f"no S={args.samples} caches in {args.ours_run}")

    if args.sim is not None:
        pick = next((p for p in ours if p["sim"] == str(args.sim)), None)
        if pick is None:
            sys.exit(f"sim {args.sim} not in {args.ours_run} cache")
    else:
        fams = {}
        for p in ours:
            fams.setdefault(p["family"], []).append(p)
        fam = args.family or max(fams, key=lambda f: len(fams[f]))
        cand = sorted(fams[fam], key=lambda p: p["mae"])
        pick = cand[len(cand) // 2]                 # median MAE, honest
    sim = pick["sim"]

    rows = [(args.ours_label, pick)]
    extra = [(args.row2_run, args.row2_label, args.row2_samples),
             (args.row3_run, args.row3_label, args.row3_samples),
             (args.row4_run, args.row4_label, args.row4_samples),
             (args.row5_run, args.row5_label, args.row5_samples)]
    for run, label, S in [(r, l, S) for r, l, S in extra if r]:
        m = {p["sim"]: p for p in load_cache(Path(run), S)}
        if sim not in m:
            sys.exit(f"sim {sim} not cached in {run} "
                     f"(run scripts/18_cache_baselines.py)")
        rows.append((label, m[sim]))
    print(f"geometry: {pick['family']} sim {sim}")
    for label, p in rows:
        print(f"  {label.replace(chr(10), ' ')}: MAE={p['mae']:.6f}")

    # shared clims across all models
    all_gt = rows[0][1]["gt"][:, 0]
    all_pd = np.concatenate([p["pred"][:, 0] for _, p in rows])
    clim_strain = (float(min(all_gt.min(), all_pd.min())),
                   float(max(all_gt.max(), all_pd.max())))
    all_err = np.concatenate(
        [np.abs(p["pred"][:, 0] - p["gt"][:, 0]) for _, p in rows])
    clim_err = (max(float(np.percentile(all_err, 1)), 1e-5),
                float(np.percentile(all_err, 99)))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    panel_dir = out.parent / "panels"
    panel_dir.mkdir(exist_ok=True)
    for f in panel_dir.glob("*.png"):
        f.unlink()

    col_titles = ["FE ground truth"] + [lbl for lbl, _ in rows]
    row_titles = ["major strain $\\varepsilon_1$",
                  "$|$error$|$ vs FE",
                  "formability zones"]

    # render everything uncropped, then ONE global union crop so all
    # panels share identical framing
    raws, meta = [], []   # meta: (grid_row, grid_col, kind, part)
    gt_part = rows[0][1]
    f = panel_dir / "gt_eps1.png"
    makefigs._render_field_pv("", gt_part["centers"], gt_part["gt"][:, 0],
                              clim_strain, "viridis", str(f),
                              surface=True, show_bar=False)
    raws.append(plt.imread(f)); meta.append((0, 0, f, None))
    f = panel_dir / "gt_zones.png"
    zg = _zone_png(gt_part, args.n_value, str(f), which="gt")
    raws.append(plt.imread(f)); meta.append((2, 0, f, None))

    annots = {}
    for k, (label, part) in enumerate(rows):
        c = k + 1
        key = f"m{k}_{part['sim']}"
        f = panel_dir / f"{key}_pred.png"
        makefigs._render_field_pv("", part["centers"], part["pred"][:, 0],
                                  clim_strain, "viridis", str(f),
                                  surface=True, show_bar=False)
        raws.append(plt.imread(f)); meta.append((0, c, f, None))
        err = np.abs(part["pred"][:, 0] - part["gt"][:, 0])
        f = panel_dir / f"{key}_err.png"
        makefigs._render_field_pv("", part["centers"], err, clim_err,
                                  CMAP_UQ, str(f), surface=False,
                                  show_bar=False, log_scale=True)
        raws.append(plt.imread(f)); meta.append((1, c, f, None))
        f = panel_dir / f"{key}_zones.png"
        zp = _zone_png(part, args.n_value, str(f), which="pred")
        raws.append(plt.imread(f)); meta.append((2, c, f, None))
        annots[(1, c)] = f"MAE {part['mae']:.1e}"
        agree = _zone_agree(part["centers"], zp,
                            gt_part["centers"], zg)
        annots[(2, c)] = f"{100.0 * agree:.1f}% agree"

    y0, y1, x0, x1 = _union_bbox(raws, pad=10)
    raws = [im[y0:y1, x0:x1] for im in raws]
    for im, (_, _, f, _) in zip(raws, meta):
        plt.imsave(f, im)

    n_rows, n_cols = 3, 1 + len(rows)
    # grid rows: strain | strain cbar | error | zones | FLD legend
    fig = plt.figure(figsize=(3.1 * n_cols, 2.55 * n_rows + 1.3))
    gs = fig.add_gridspec(n_rows + 2, n_cols,
                          height_ratios=[1.0, 0.12] + [1.0] * (n_rows - 1)
                          + [0.10],
                          wspace=0.02, hspace=0.16,
                          left=0.06, right=0.995, top=0.92, bottom=0.02)
    cells = {}
    for im, (r, c, _, _) in zip(raws, meta):
        cells[(r, c)] = im
    zone_ids = set(np.unique(zg))

    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LogNorm, Normalize
    from matplotlib.ticker import ScalarFormatter

    def _cbar_in(ax, clim, cmap, label, log=False):
        ax.axis("off")
        cax = ax.inset_axes([0.10, 0.48, 0.80, 0.13])
        norm = LogNorm(*clim) if log else Normalize(*clim)
        sm = ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.set_label(label, fontsize=18)
        cb.ax.tick_params(labelsize=14)
        if not log:
            fmt = ScalarFormatter(useMathText=True)
            fmt.set_powerlimits((-2, 3))
            cb.formatter = fmt
            cb.update_ticks()

    for r in range(n_rows):
        gr = r if r == 0 else r + 1  # skip the strain-cbar grid row
        for c in range(n_cols):
            ax = fig.add_subplot(gs[gr, c])
            if (r, c) in cells:
                ax.imshow(cells[(r, c)])
                ax.axis("off")
            elif (r, c) == (1, 0):
                # GT has zero error: use the cell for the error colorbar
                _cbar_in(ax, clim_err, CMAP_UQ,
                         "$|$error$|$ (log scale)", log=True)
            else:
                ax.axis("off")
            if r == 0:
                ax.set_title(col_titles[c], fontsize=21, pad=8)
            if c == 0:
                ax.text(-0.05, 0.5, row_titles[r], transform=ax.transAxes,
                        rotation=90, va="center", ha="center", fontsize=21)
            if (r, c) in annots:
                ax.text(0.5, -0.005, annots[(r, c)],
                        transform=ax.transAxes, ha="center", va="top",
                        fontsize=17, color="0.15")

    def _cbar(spec, clim, cmap, label, log=False, yshift=0.0):
        cax = fig.add_subplot(spec)
        if yshift:
            b = cax.get_position()
            cax.set_position([b.x0, b.y0 + yshift,
                              b.width, b.height])
        norm = LogNorm(*clim) if log else Normalize(*clim)
        sm = ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.set_label(label, fontsize=19)
        cb.ax.tick_params(labelsize=15)
        if not log:
            fmt = ScalarFormatter(useMathText=True)
            fmt.set_powerlimits((-2, 3))
            cb.formatter = fmt
            cb.update_ticks()

    c0 = max(1, (n_cols - 2) // 2)
    _cbar(gs[1, c0:c0 + 2], clim_strain, "viridis",
          "major strain $\\varepsilon_1$", yshift=0.02)

    # FLD zone legend: show the full zone taxonomy for reference
    from matplotlib.patches import Patch
    lax = fig.add_subplot(gs[n_rows + 1, :])
    lax.axis("off")
    handles = [Patch(facecolor=makefigs.ZONE_COLORS[z],
                     label=makefigs.ZONE_NAMES[z])
               for z in range(len(makefigs.ZONE_NAMES))]
    lax.legend(handles=handles, loc="center", ncol=len(handles),
               fontsize=15, frameon=False, handlelength=1.2,
               handleheight=1.2, columnspacing=1.0, handletextpad=0.45,
               borderaxespad=0)

    fig.savefig(out.with_suffix(".png"), dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"panels -> {panel_dir}/")
    print(f"Fig 3 (models, cols=GT+{len(rows)} models) -> {out}.png / .pdf")


def compose_families(args):
    indist = load_cache(Path(args.indist_run), args.samples)
    if not indist:
        sys.exit(f"no S={args.samples} caches in {args.indist_run}")

    # representative rows: per-family median-MAE part (honest pick)
    fams = {}
    for p in indist:
        fams.setdefault(p["family"], []).append(p)
    if args.families:
        chosen_fams = args.families
    else:  # 2 diverse families: one concave, one convex, best populated
        conc = sorted((f for f in fams if f.startswith("concave")),
                      key=lambda f: -len(fams[f]))
        conv = sorted((f for f in fams if f.startswith("convex")),
                      key=lambda f: -len(fams[f]))
        chosen_fams = [x for x in (conc[:1] + conv[:1]) if x]
    rows = []
    for fam in chosen_fams:
        cand = sorted(fams.get(fam, []), key=lambda p: p["mae"])
        if not cand:
            print(f"[warn] no cached parts for family {fam}, skipping")
            continue
        p = cand[len(cand) // 2]                    # median MAE
        rows.append((f"{fam}\n(median)", p, False))

    # worst case among all cached S=32 in-dist parts
    worst = max(indist, key=lambda p: p["mae"])
    rows.append((f"worst case\n{worst['family']}", worst, False))

    # OOD row (LOFO holdout ckpt)
    ood = load_cache(Path(args.ood_run), args.samples)
    if ood:
        p = sorted(ood, key=lambda p: p["mae"])[len(ood) // 2]
        rows.append((f"OOD holdout\n{p['family']}", p, True))
    else:
        print(f"[warn] no OOD cache in {args.ood_run} yet — Fig 3 "
              "rendered without OOD row (rerun when job 2 lands)")

    for label, p, _ in rows:
        print(f"row: {label.replace(chr(10), ' ')}  sim={p['sim']}  "
              f"MAE={p['mae']:.6f}")

    # best prior method |error| panels: every row (in-dist rows from the
    # shipped prior cache, the OOD row from the LOFO-retrained prior)
    prior_row = {}
    if args.prior_run:
        prior_map = {p["sim"]: p
                     for p in load_cache(Path(args.prior_run), 0)}
        prior_ood_map = {}
        if args.prior_ood_run:
            prior_ood_map = {p["sim"]: p for p in
                             load_cache(Path(args.prior_ood_run), 0)}
        for i, (label, p, is_ood) in enumerate(rows):
            src = prior_ood_map if is_ood else prior_map
            if p["sim"] in src:
                prior_row[i] = src[p["sim"]]
                print(f"prior ({args.prior_label}) row {i}: "
                      f"MAE={prior_row[i]['mae']:.6f}"
                      f"{' (LOFO ckpt)' if is_ood else ''}")
            else:
                print(f"[warn] prior cache missing sim {p['sim']} "
                      f"(row {i})")

    # global clims: ONE strain scale for all GT/pred panels; err & sigma
    # share log-scale ranges (worst row would otherwise crush the
    # median rows to black on a linear scale)
    all_gt = np.concatenate([p["gt"][:, 0] for _, p, _ in rows])
    all_pd = np.concatenate([p["pred"][:, 0] for _, p, _ in rows])
    clim_strain = (float(min(all_gt.min(), all_pd.min())),
                   float(max(all_gt.max(), all_pd.max())))
    all_err = np.abs(all_pd - all_gt)
    if prior_row:
        perr = np.concatenate(
            [np.abs(p["pred"][:, 0] - p["gt"][:, 0])
             for p in prior_row.values()])
        all_err = np.concatenate([all_err, perr])
    clim_err = (max(float(np.percentile(all_err, 1)), 1e-5),
                float(np.percentile(all_err, 99)))
    sigs = [p["sigma"] for _, p, _ in rows if p["sigma"] is not None]
    if sigs:
        ps = np.concatenate(sigs)
        clim_sig = (max(float(np.percentile(ps, 1)), 1e-5),
                    float(np.percentile(ps, 99)))
    else:
        clim_sig = (1e-5, 1.0)

    # render + assemble
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    panel_dir = out.parent / "panels"
    panel_dir.mkdir(exist_ok=True)
    for f in panel_dir.glob("*.png"):    # drop panels from previous runs
        f.unlink()
    col_names = ["gt", "pred", "err"]
    col_titles = {"gt": "ground truth $\\varepsilon_1$",
                  "pred": "prediction $\\varepsilon_1$",
                  "err": "StrainFlow $|$error$|$",
                  "err_prior": f"best prior $|$error$|$\n"
                               f"({args.prior_label})",
                  "sigma": "flow $\\sigma(\\varepsilon_1)$"}
    if prior_row:
        col_names.append("err_prior")
    col_names.append("sigma")
    n_rows, n_cols = len(rows), len(col_names)
    fig = plt.figure(figsize=(3.1 * n_cols, 2.55 * n_rows + 0.55))
    gs = fig.add_gridspec(n_rows + 1, n_cols,
                          height_ratios=[1.0] * n_rows + [0.05],
                          wspace=0.02, hspace=0.12,
                          left=0.035, right=0.995, top=0.955, bottom=0.075)
    for i, (label, part, is_ood) in enumerate(rows):
        key = f"row{i}_{part['family']}_{part['sim']}"
        imgs = render_row(part, panel_dir, key, clim_strain, clim_err,
                          clim_sig, prior=prior_row.get(i))
        for j, cname in enumerate(col_names):
            ax = fig.add_subplot(gs[i, j])
            if cname in imgs:
                ax.imshow(imgs[cname])
            ax.axis("off")
            if i == 0:
                ax.set_title(col_titles[cname], fontsize=13, pad=6)
            if j == 0:
                ax.text(-0.05, 0.5, label, transform=ax.transAxes,
                        rotation=90, va="center", ha="center", fontsize=11)
            # quantitative anchors under the speckled UQ maps
            if cname == "err":
                ax.text(0.5, -0.005, f"MAE {part['mae']:.1e}",
                        transform=ax.transAxes, ha="center", va="top",
                        fontsize=10.5, color="0.15")
            elif cname == "err_prior" and i in prior_row:
                ax.text(0.5, -0.005, f"MAE {prior_row[i]['mae']:.1e}",
                        transform=ax.transAxes, ha="center", va="top",
                        fontsize=10.5, color="0.15")

    # shared colorbars: strain spans cols 0-1, err col 2, sigma col 3
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LogNorm, Normalize
    from matplotlib.ticker import ScalarFormatter

    def _cbar(spec, clim, cmap, label, log=False):
        cax = fig.add_subplot(spec)
        norm = LogNorm(*clim) if log else Normalize(*clim)
        sm = ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.set_label(label, fontsize=11)
        cb.ax.tick_params(labelsize=9)
        if not log:
            fmt = ScalarFormatter(useMathText=True)
            fmt.set_powerlimits((-2, 3))
            cb.formatter = fmt
            cb.update_ticks()

    _cbar(gs[n_rows, 0:2], clim_strain, "viridis",
          "major strain $\\varepsilon_1$")
    err_span = gs[n_rows, 2:4] if prior_row else gs[n_rows, 2]
    _cbar(err_span, clim_err, CMAP_UQ,
          "$|$error$|$", log=True)
    _cbar(gs[n_rows, n_cols - 1], clim_sig, CMAP_UQ,
          "flow $\\sigma(\\varepsilon_1)$", log=True)

    fig.savefig(out.with_suffix(".png"), dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"panels -> {panel_dir}/  ({n_rows * n_cols} files)")
    print(f"Fig 3 -> {out}.png / .pdf  ({n_rows} rows)")


if __name__ == "__main__":
    main()
