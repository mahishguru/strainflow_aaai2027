"""Figure 1 input/latent/target assets.

Renders, for ONE example geometry family:
  (a) 3 figures: the tool active surface (source mesh from the TRELLIS-2
      encoding npz) colored by each scalar descriptor field
      (gaussian_curvature, mean_curvature, shape_index) with a colorbar.
  (b) 3 x 2 figures: the active SLAT voxels (cube glyphs) colored by the
      channel-mean of the respective structured latent -- TRELLIS-1 (8ch per
      field) and TRELLIS-2 (32ch texture latent per field). No colorbar.
  (c) 2 x 2 figures: GT major/minor strain (afterSB) of one representative
      simulation -- on the active voxels (cube glyphs, no colorbar) and
      smoothed on the active surface (Fig-3-style fine midsurface, with
      colorbar). Shared clim per component.

Usage (from the repo root):
  python scripts/19_fig1_inputs.py --family rectangular_cr30_br10_wa30
Outputs: figs/fig1/<family>/{input,slat1,slat2,strain}_*.png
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
from strainflow.data.paths import SCALAR_FIELDS, default_data_root, default_data_root2

# Fig-3 render helpers (module name starts with a digit)
_spec = importlib.util.spec_from_file_location(
    "makefigs", HERE / "10_make_figures.py")
makefigs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(makefigs)

FIELD_LABEL = {
    "gaussian_curvature": "Gaussian curv.",
    "mean_curvature": "mean curv.",
    "shape_index": "shape index",
}

BAR = dict(vertical=True, title_font_size=28, label_font_size=24,
           n_labels=5, fmt="%.3g", width=0.05, position_x=0.88,
           position_y=0.25, height=0.5)


def _plotter():
    return pv.Plotter(off_screen=True, window_size=(1600, 1200),
                      lighting="light_kit")


def _frame(pl, zoom):
    """Isometric view fitted so nothing crops."""
    pl.view_isometric()
    pl.reset_camera()
    pl.camera.zoom(zoom)


def _autocrop(fname, margin=20):
    """Trim transparent margins, keep a small uniform border."""
    from PIL import Image
    im = Image.open(fname)
    bbox = im.getchannel("A").getbbox()
    if bbox:
        l, t, r, b = bbox
        l, t = max(l - margin, 0), max(t - margin, 0)
        r, b = min(r + margin, im.width), min(b + margin, im.height)
        im.crop((l, t, r, b)).save(fname)


def render_surface(verts, faces, centers, scalar, title, fname, cmap, clim,
                   nsub=0):
    """Tool active surface colored by a per-voxel scalar (interpolated)."""
    cells = np.hstack([np.full((len(faces), 1), 3, dtype=np.int64),
                       faces.astype(np.int64)]).ravel()
    surf = pv.PolyData(verts.astype(np.float64), cells)
    if nsub:  # remesh: linear subdivision (shape-preserving) so the
        surf = surf.subdivide(nsub, subfilter="linear")  # interpolation
    cloud = pv.PolyData(centers.astype(np.float64))      # resolves sub-voxel
    cloud["v"] = scalar
    surf = surf.interpolate(cloud, radius=2.0 / 64, sharpness=4,
                            null_value=np.nan)
    bad = ~np.isfinite(surf["v"])
    if bad.any():  # zero-weight vertices -> nearest voxel value
        from scipy.spatial import cKDTree
        nn = cKDTree(centers).query(surf.points[bad])[1]
        surf["v"][bad] = np.asarray(scalar)[nn]
    surf = surf.compute_normals(auto_orient_normals=True,
                                consistent_normals=True)
    pl = _plotter()
    pl.add_mesh(surf, scalars="v", cmap=cmap, clim=clim,
                smooth_shading=True, specular=0.5, specular_power=15,
                ambient=0.3, diffuse=0.9,
                show_scalar_bar=True,
                scalar_bar_args=dict(title=title, **BAR))
    pl.enable_ssao(radius=0.04, bias=0.008)
    pl.enable_anti_aliasing("msaa")
    _frame(pl, zoom=1.0)
    pl.camera.SetWindowCenter(0.22, 0.0)  # shift mesh left, clear of the bar
    pl.screenshot(fname, transparent_background=True)
    pl.close()
    _autocrop(fname, margin=28)


def render_bare_surface(verts, faces, fname):
    """Plain tool active surface, no scalar field."""
    cells = np.hstack([np.full((len(faces), 1), 3, dtype=np.int64),
                       faces.astype(np.int64)]).ravel()
    surf = pv.PolyData(verts.astype(np.float64), cells)
    surf = surf.compute_normals(auto_orient_normals=True,
                                consistent_normals=True)
    pl = _plotter()
    pl.add_mesh(surf, color="#b9bec7",
                smooth_shading=True, specular=0.5, specular_power=15,
                ambient=0.3, diffuse=0.9, show_scalar_bar=False)
    pl.enable_ssao(radius=0.04, bias=0.008)
    pl.enable_anti_aliasing("msaa")
    _frame(pl, zoom=1.1)
    pl.screenshot(fname, transparent_background=True)
    pl.close()
    _autocrop(fname, margin=28)


def render_voxels(centers, values, fname, cmap, clim):
    """Active SLAT voxels as cube glyphs colored by a per-voxel value."""
    cloud = pv.PolyData(centers.astype(np.float64))
    cloud["v"] = values
    glyph = cloud.glyph(geom=pv.Cube(x_length=1 / 64, y_length=1 / 64,
                                     z_length=1 / 64),
                        scale=False, orient=False)
    pl = _plotter()
    pl.add_mesh(glyph, scalars="v", cmap=cmap, clim=clim,
                ambient=0.35, diffuse=0.85, specular=0.25,
                specular_power=10, show_scalar_bar=False)
    pl.enable_ssao(radius=0.04, bias=0.008)
    pl.enable_anti_aliasing("msaa")
    _frame(pl, zoom=1.1)
    pl.screenshot(fname, transparent_background=True)
    pl.close()
    _autocrop(fname)


def render_strain_surface(centers, values, title, fname, cmap, clim):
    """Fig-3-style smoothed midsurface colored by a strain field."""
    makefigs.pv = pv  # ensure same pyvista module
    mesh = makefigs._fine_midsurface(centers.astype(np.float64), values)
    pl = _plotter()
    pl.add_mesh(mesh, scalars="v", cmap=cmap, clim=clim,
                smooth_shading=True, specular=0.5, specular_power=15,
                ambient=0.3, diffuse=0.9,
                show_scalar_bar=True,
                scalar_bar_args=dict(title=title, **BAR))
    pl.enable_ssao(radius=0.04, bias=0.008)
    pl.enable_anti_aliasing("msaa")
    _frame(pl, zoom=1.0)
    pl.camera.SetWindowCenter(0.22, 0.0)
    pl.screenshot(fname, transparent_background=True)
    pl.close()
    _autocrop(fname, margin=28)


def sym_clim(x, pct=99.0):
    m = float(np.percentile(np.abs(x), pct))
    return (-m, m)


def robust_clim(x, lo=1.0, hi=99.0):
    return (float(np.percentile(x, lo)), float(np.percentile(x, hi)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="rectangular_cr30_br10_wa30")
    ap.add_argument("--sim", type=int, default=None,
                    help="sim id for the strain panels (default: median "
                         "blankholder-force sim of the family)")
    ap.add_argument("--stage", default="afterSB",
                    choices=["beforeSB", "afterSB"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--fld", choices=["dynaform", "heinzelmann"],
                    default="dynaform",
                    help="FLD of panel (d): 'dynaform' = parametric Keeler-Brazier-type "
                         "curve (FLC0 0.344); 'heinzelmann' = DDACS dataset paper "
                         "(FLC0 0.279, scripts/fld_heinzelmann.py)")
    args = ap.parse_args()

    dr1, dr2 = default_data_root(), default_data_root2()
    out = Path(args.out or Path(__file__).resolve().parents[1]
               / "figs" / "fig1" / args.family)
    out.mkdir(parents=True, exist_ok=True)

    for sf in SCALAR_FIELDS:
        z2 = np.load(dr2.encoding_path(args.family, sf))
        z1 = np.load(dr1.encoding_path(args.family, sf))

        if sf == SCALAR_FIELDS[0]:
            # bare tool active surface, nothing plotted
            render_bare_surface(z2["source_vertices"], z2["source_faces"],
                                str(out / "tool_surface.png"))

        # (a) tool active surface with the raw descriptor field
        render_surface(z2["source_vertices"], z2["source_faces"],
                       z2["voxel_centers"], z2["scalar"].astype(np.float64),
                       FIELD_LABEL[sf], str(out / f"input_{sf}.png"),
                       cmap="coolwarm", clim=sym_clim(z2["scalar"]))
        # standalone horizontal colorbar for the input field
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figc, axc = plt.subplots(figsize=(6.5, 1.1), dpi=300)
        figc.subplots_adjust(left=0.05, right=0.95, top=0.9, bottom=0.55)
        cb = matplotlib.colorbar.ColorbarBase(
            axc, cmap=plt.get_cmap("coolwarm"),
            norm=matplotlib.colors.Normalize(*sym_clim(z2["scalar"])),
            orientation="horizontal")
        cb.set_label(FIELD_LABEL[sf], fontsize=24)
        cb.ax.tick_params(labelsize=22)
        cb.ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        figc.savefig(out / f"cbar_input_{sf}.png", transparent=True,
                     bbox_inches="tight")
        plt.close(figc)

        # (b) structured latents: channel-mean on active voxels (no colorbar)
        l1 = z1["latent"].astype(np.float64).mean(axis=1)
        render_voxels(z1["voxel_centers"], l1,
                      str(out / f"slat1_{sf}.png"),
                      cmap="viridis", clim=robust_clim(l1))

        l2 = z2["texture_latent"].astype(np.float64).mean(axis=1)
        render_voxels(z2["voxel_centers"], l2,
                      str(out / f"slat2_{sf}.png"),
                      cmap="viridis", clim=robust_clim(l2))
        print(f"[{sf}] done")

    # (c) GT major/minor strain: active voxels + smoothed active surface
    idx = load_index(dr1)
    rows = idx[idx["family"] == args.family]
    if args.sim is not None:
        row = rows[rows["index"] == args.sim].iloc[0]
        sim = int(row["index"])
        lab = load_npz_arrays(dr1.label_npz(sim))
    else:  # median blankholder force, skipping sims lacking the stage
        rows = rows.sort_values("blankholder_force").reset_index(drop=True)
        mid = len(rows) // 2
        for off in range(len(rows)):
            j = mid + (off + 1) // 2 * (1 if off % 2 else -1)
            if not 0 <= j < len(rows):
                continue
            sim = int(rows.iloc[j]["index"])
            lab = load_npz_arrays(dr1.label_npz(sim))
            if np.isfinite(lab[f"major_strain_{args.stage}"]).any():
                break
        else:
            raise RuntimeError(f"no sim with finite {args.stage} strain")
    centers = np.load(dr1.encoding_path(args.family, SCALAR_FIELDS[0])
                      )["voxel_centers"].astype(np.float64)
    zmesh = np.load(dr2.encoding_path(args.family, SCALAR_FIELDS[0]))
    for comp, label in (("major", "major strain"), ("minor", "minor strain")):
        v = lab[f"{comp}_strain_{args.stage}"].astype(np.float64)
        fin = np.isfinite(v)
        clim = robust_clim(v[fin])
        render_voxels(centers[fin], v[fin],
                      str(out / f"strain_{comp}_voxels.png"),
                      cmap="viridis", clim=clim)
        # full footprint for the smooth surface: NaN -> nearest finite
        from scipy.spatial import cKDTree
        vfill = v.copy()
        vfill[~fin] = v[fin][cKDTree(centers[fin]).query(centers[~fin])[1]]
        render_strain_surface(centers, vfill, label,
                              str(out / f"strain_{comp}_surface.png"),
                              cmap="viridis", clim=clim)
        # strain projected onto the remeshed tool active surface (crisp
        # geometry, same mesh as the input panels)
        render_surface(zmesh["source_vertices"], zmesh["source_faces"],
                       centers, vfill, label,
                       str(out / f"strain_{comp}_mesh.png"),
                       cmap="viridis", clim=clim, nsub=2)
        # standalone colorbar (transparent, big fonts)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figc, axc = plt.subplots(figsize=(1.6, 5.2), dpi=300)
        figc.subplots_adjust(left=0.05, right=0.35, top=0.93, bottom=0.05)
        cb = matplotlib.colorbar.ColorbarBase(
            axc, cmap=plt.get_cmap("viridis"),
            norm=matplotlib.colors.Normalize(*clim))
        cb.set_label(label, fontsize=20)
        cb.ax.tick_params(labelsize=17)
        figc.savefig(out / f"cbar_strain_{comp}.png", transparent=True,
                     bbox_inches="tight")
        plt.close(figc)
        # horizontal variant with much larger tick fonts
        figh, axh = plt.subplots(figsize=(7.5, 1.3), dpi=300)
        figh.subplots_adjust(left=0.05, right=0.95, top=0.9, bottom=0.55)
        cbh = matplotlib.colorbar.ColorbarBase(
            axh, cmap=plt.get_cmap("viridis"),
            norm=matplotlib.colors.Normalize(*clim),
            orientation="horizontal")
        cbh.set_label(label, fontsize=28)
        cbh.ax.tick_params(labelsize=26)
        cbh.ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        figh.savefig(out / f"cbar_strain_{comp}_h.png", transparent=True,
                     bbox_inches="tight")
        plt.close(figh)
        print(f"[strain {comp}] sim {sim} done")

    # (d) GT formability: FLD diagram + zones on the tool active surface
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    e1 = lab[f"major_strain_{args.stage}"].astype(np.float64)
    e2 = lab[f"minor_strain_{args.stage}"].astype(np.float64)
    fin = np.isfinite(e1) & np.isfinite(e2)
    heinz = args.fld == "heinzelmann"
    if heinz:
        import importlib.util as _ilu
        _sp = _ilu.spec_from_file_location(
            "fld_heinzelmann", Path(__file__).resolve().parent
            / "fld_heinzelmann.py")
        fldh = _ilu.module_from_spec(_sp)
        _sp.loader.exec_module(fldh)
        zone_colors = fldh.ZONE_COLORS
        classify = lambda a, b: fldh.classify(a, b, False)  # noqa: E731
    else:
        flc0 = makefigs.kb_flc0()
        zone_colors = makefigs.ZONE_COLORS
        classify = lambda a, b: makefigs.classify_zones(  # noqa: E731
            a, b, flc0, makefigs.SM)
    z = classify(e1[fin], e2[fin])

    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=300)
    if heinz:
        e2_lim, e1_lim = (-0.35, 0.26236), (-0.05, 0.55)
        fldh.draw_background(ax, e2_lim, e1_lim, False)
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.2))
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.1))
    else:
        e2_lim = (-0.45, 0.4)
        e1_lim = (-0.05, flc0 * 1.6)
        makefigs.draw_fld_background(ax, flc0, makefigs.SM, e2_lim, e1_lim)
    ax.scatter(e2[fin], e1[fin], s=13,
               c=np.asarray(zone_colors)[z],
               edgecolors="k", linewidths=0.15, rasterized=True)
    ax.set_xlim(*e2_lim)
    ax.set_ylim(*e1_lim)
    ax.set_xlabel("minor true strain $\\varepsilon_2$", fontsize=21)
    ax.set_ylabel("major true strain $\\varepsilon_1$", fontsize=21)
    ax.tick_params(labelsize=20)
    ax.grid(alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    if heinz:
        import matplotlib.patches as _mp
        ids = fldh.zone_ids(False)
        handles = handles + [_mp.Patch(color=fldh.ZONE_COLORS[i])
                             for i in ids]
        labels = labels + [fldh.ZONE_NAMES[i] for i in ids]
    fig.tight_layout()
    fig.savefig(out / "fld_diagram.png", transparent=True)
    plt.close(fig)

    # legend as a standalone image
    figl = plt.figure(figsize=(2.6, 1.6), dpi=300)
    figl.legend(handles, labels, loc="center", fontsize=11,
                framealpha=0.0)
    figl.savefig(out / "fld_legend.png", transparent=True,
                 bbox_inches="tight")
    plt.close(figl)

    # zones painted on the remeshed tool mesh (categorical, GT)
    zfull = classify(np.where(fin, e1, np.nan), np.where(fin, e2, np.nan))
    from scipy.spatial import cKDTree
    zfull[~fin] = zfull[fin][cKDTree(centers[fin]).query(centers[~fin])[1]]
    makefigs.pv = pv
    mesh = makefigs._tool_surface(centers, zfull.astype(float),
                                  args.family, categorical=True)
    mesh = mesh.point_data_to_cell_data()
    pl = _plotter()
    pl.add_mesh(mesh, scalars="v",
                cmap=matplotlib.colors.ListedColormap(zone_colors),
                clim=(-0.5, 5.5), smooth_shading=True,
                specular=0.5, specular_power=15, ambient=0.3, diffuse=0.9,
                show_scalar_bar=False)
    pl.enable_ssao(radius=0.04, bias=0.008)
    pl.enable_anti_aliasing("msaa")
    _frame(pl, zoom=1.1)
    pl.screenshot(str(out / "fld_zones_mesh.png"), transparent_background=True)
    pl.close()
    _autocrop(str(out / "fld_zones_mesh.png"))
    print(f"[fld] sim {sim} done")

    print("wrote", out)


if __name__ == "__main__":
    main()
