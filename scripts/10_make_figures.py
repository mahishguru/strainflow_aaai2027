#!/usr/bin/env python
"""Paper figures: strain-field triptychs, FLD scatter, FLC-margin fields.

Works with deterministic ckpts (v1/v2-style) and anchored flow ckpts
(H2.1, auto-detected via "rnorm"). Inference-only, safe alongside training.

Figures produced in --out (default figs/):
  triptych_<tag>.png     GT eps1 | pred eps1 | |err| (+ flow sigma panel)
  margin_<tag>.png       FLC safety margin m = FLC(eps2) - eps1 over geometry
  fld_<split>.png        FLD: (eps2, eps1) cloud + Keeler-Brazier curve,
                         GT vs prediction panels (AutoForm-style zones)

FLC caveat (stated on every figure): the databank ships NO measured FLC.
The curve is parametric Keeler-Brazier for DP600 (FLC0 from per-sim sheet
thickness and n-value, default n=0.14). Do not headline absolute FLC claims.

Usage:
  python scripts/10_make_figures.py --ckpt runs/h2p_flow/best.pt
  python scripts/10_make_figures.py --ckpt runs/s1_v1/best.pt --n-parts 4
  python scripts/10_make_figures.py --ckpt runs/s2_h2p_concave/best.pt \
      --regime family_holdout --holdout concave_cr100_wa20 --tag ood
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strainflow.data.dataset import (
    StrainFieldDataset,
    ThetaNormalizer,
    collate_varlen,
    load_index,
    select_split,
)
from strainflow.data.paths import (
    FEATURE_CHANNELS,
    SCALAR_FIELDS,
    data_root_for,
    default_data_root2,
)
from strainflow.train.trainer_det import TargetNormalizer

try:
    import pyvista as pv

    HAS_PV = True
except ImportError:
    HAS_PV = False


# --------------------------------------------------------------------- #
# FLC (Dynaform source values: single material curve for all parts)
# --------------------------------------------------------------------- #
FLD0 = 0.34358   # major true strain at plane strain (crack-curve apex)


def kb_flc0(thickness_mm: float = None, n_value: float = 0.14) -> float:
    """Material FLC0: fixed value from the FE post-processor (Dynaform).
    Supersedes the old Keeler-Brazier thickness formula; the arguments
    are kept so existing call sites need no change."""
    return FLD0


def kb_curve(e2: np.ndarray, flc0: float) -> np.ndarray:
    """Dynaform crack (forming-limit) curve: drawing side flc0 - e2
    (slope -1), stretch side flc0 + 0.13 (1 - exp(-6 e2)) (flattening)."""
    e2 = np.asarray(e2, dtype=float)
    return np.where(e2 <= 0, flc0 - e2,
                    flc0 + 0.13 * (1.0 - np.exp(-6.0 * e2)))


# Dynaform formability zones: the FLD is split into 6 regions by the
# crack curve, the risk curve (crack - SM), and the boundary lines
# through the origin: safe-left e1 = -1.56 e2, safe-right e1 = e2,
# wrinkle tendency e1 = -e2 (the e1 = -0.62 e2 wrinkle line is drawn
# for reference but does not split a zone).
SM = 0.07356                      # safety margin (risk = crack - SM)
ZONE_NAMES = ["inadequate stretch", "wrinkle", "wrinkle tendency",
              "safe", "risk of crack", "crack"]
ZONE_COLORS = ["#9e9e9e", "#f0a8e0", "#00c8ff",
               "#33dd33", "#ffff00", "#ff0000"]


def classify_zones(e1: np.ndarray, e2: np.ndarray, flc0: float,
                   band: float = SM) -> np.ndarray:
    """Per-voxel zone id from (eps1, eps2), Dynaform convention. Later
    rules override earlier ones (crack strongest):
      0 inadequate stretch  e2 >= 0 and e1 < e2       (below safe line)
      1 wrinkle             e2 < 0 and e1 <  -e2      (below cyan)
      2 wrinkle tendency    e2 < 0 and e1 <  -1.56 e2 (below safe line)
      3 safe
      4 risk of crack       e1 >= crack - SM
      5 crack               e1 >= crack
    """
    flc = kb_curve(e2, flc0)
    z = np.full(e1.shape, 3, dtype=int)
    neg = e2 < 0
    z[neg & (e1 < -1.56 * e2)] = 2
    z[neg & (e1 < -e2)] = 1
    z[~neg & (e1 < e2)] = 0
    z[e1 >= flc - band] = 4
    z[e1 >= flc] = 5
    return z


def draw_fld_background(ax, flc0: float, band: float, e2_lim, e1_lim):
    """Paint the 6 Dynaform formability regions + boundary curves on an
    FLD axis (tints match ZONE_COLORS so scatter points read on top)."""
    # background raster classified EXACTLY like the scatter points, so the
    # tints can never disagree with the zone colors (no overlapping fills)
    E2, E1 = np.meshgrid(np.linspace(*e2_lim, 800),
                         np.linspace(*e1_lim, 800))
    Z = classify_zones(E1.ravel(), E2.ravel(), flc0, band).reshape(E1.shape)
    ax.imshow(Z, origin="lower", aspect="auto",
              extent=(e2_lim[0], e2_lim[1], e1_lim[0], e1_lim[1]),
              cmap=matplotlib.colors.ListedColormap(ZONE_COLORS),
              vmin=-0.5, vmax=5.5, alpha=0.25, interpolation="nearest",
              zorder=0)
    # boundary lines, Dynaform colors (crack/risk drawn from e2 = -0.30)
    e2c = np.linspace(max(e2_lim[0], -0.30), e2_lim[1], 400)
    ax.plot(e2c, kb_curve(e2c, flc0), color="#ff0000", lw=4.0, zorder=3,
            label=f"crack FLC (FLC0={flc0:.3f})")
    ax.plot(e2c, kb_curve(e2c, flc0) - band, color="#ffff00", lw=3.2,
            zorder=3, label="risk of crack")
    e2n = np.linspace(e2_lim[0], 0.0, 2)
    e2p = np.linspace(0.0, e2_lim[1], 2)
    ax.plot(e2n, -1.56 * e2n, color="#33dd33", lw=3.2, zorder=3,
            label="safe")
    ax.plot(e2p, e2p, color="#33dd33", lw=3.2, zorder=3)
    ax.plot(e2n, -e2n, color="#00c8ff", lw=3.2, zorder=3,
            label="wrinkle tendency")
    ax.plot(e2n, -0.62 * e2n, color="#f0a8e0", lw=3.2, zorder=3,
            label="wrinkle")
    ax.axvline(0.0, color="k", lw=0.6, alpha=0.6, zorder=3)


# --------------------------------------------------------------------- #
# Model loading + prediction
# --------------------------------------------------------------------- #
def load_models(ck, ckpt_path: str, device: str):
    """Build predictor from an already-loaded checkpoint dict. Returns
    predict_fn(batch) -> dict(pred (N,2) physical, sigma (N,) or None)."""
    ca = ck["args"]
    features = ck_features(ck)
    tnorm = TargetNormalizer(mean=ck["tnorm"]["mean"], std=ck["tnorm"]["std"])
    is_flow = ck_is_flow(ck)

    if not is_flow:
        arch = ca.get("model")
        if arch:  # prior-work baseline (03_train_baseline.py ckpt)
            import importlib

            BASELINE_BUILDERS = {
                "unet3d": ("strainflow.baselines.unet3d", "build_unet3d"),
                "fno3d": ("strainflow.baselines.fno3d", "build_fno3d"),
                "gino": ("strainflow.baselines.gino", "build_gino"),
                "mgn": ("strainflow.baselines.mgn", "build_mgn"),
                "pito": ("strainflow.baselines.pito", "build_pito"),
                "pito_pi": ("strainflow.baselines.pito", "build_pito"),
                "transolver": ("strainflow.baselines.transolver", "build_transolver"),
                "gnot": ("strainflow.baselines.gnot", "build_gnot"),
            }
            mod, fn = BASELINE_BUILDERS[arch]
            builder = getattr(importlib.import_module(mod), fn)
            model = (builder(in_ch=128 + 1 + 5) if features == "slat2"
                     else builder())
        else:
            from strainflow.models.h1_det import StrainFieldTransformer

            model = StrainFieldTransformer(
                in_channels=FEATURE_CHANNELS[features], dim=ca["dim"],
                depth=ca["depth"], n_heads=ca["dim"] // 64)
        model.load_state_dict(ck["model"])
        model.to(device).eval()

        @torch.no_grad()
        def predict(batch):
            p = model(batch["latents"], batch["centers"], batch["theta"],
                      batch["stage"], batch["pad_mask"])
            return {"pred": tnorm.denorm(p)[0], "sigma": None}

        predict.model = model          # exposed for 16_perturbation.py
        predict.tnorm = tnorm
        return predict

    # anchored flow (H2.1)
    from strainflow.models.h1_det import StrainFieldTransformer
    from strainflow.models.h2_flow import StrainFlowTransformer, sample_flow
    from strainflow.train.trainer_flow import make_anchor

    anchored = "rnorm" in ck
    model = StrainFlowTransformer(
        in_channels=FEATURE_CHANNELS[features], dim=ca["dim"],
        depth=ca["depth"], n_heads=ca["dim"] // 64,
        anchor_channels=3 if anchored else 0)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    anchor_model, anchor_tnorm, fm = None, None, tnorm
    if anchored:
        ak = torch.load(ck["anchor_ckpt"], map_location="cpu", weights_only=False)
        aa = ak["args"]
        anchor_model = StrainFieldTransformer(
            in_channels=FEATURE_CHANNELS[aa.get("features", "slat")],
            dim=aa["dim"], depth=aa["depth"], n_heads=aa["dim"] // 64)
        anchor_model.load_state_dict(ak["model"])
        anchor_model.to(device).eval()
        anchor_tnorm = TargetNormalizer(mean=ak["tnorm"]["mean"],
                                        std=ak["tnorm"]["std"])
        fm = TargetNormalizer(mean=ck["rnorm"]["mean"], std=ck["rnorm"]["std"])

    @torch.no_grad()
    def predict(batch, n_samples=32, n_steps=25):
        anchor_in, a3 = None, None
        if anchor_model is not None:
            a3 = make_anchor(anchor_model, anchor_tnorm, batch).float()
            anchor_in = tnorm.norm(a3)
        xs = sample_flow(model, batch, n_steps=n_steps, n_samples=n_samples,
                         generator=torch.Generator(device).manual_seed(0),
                         anchor=anchor_in)
        samples = fm.denorm(xs.float())
        if a3 is not None:
            samples = samples + a3.unsqueeze(0)      # (S, 1, N, 3)
        return {"pred": samples.mean(0)[0, :, :2],
                "sigma": samples[..., 0].std(0)[0]}

    predict.model = model              # exposed for 16_perturbation.py
    predict.anchor_model = anchor_model
    predict.anchor_tnorm = anchor_tnorm
    predict.tnorm = tnorm
    predict.fm = fm
    return predict


def ck_features(ck) -> str:
    return ck["args"].get("features", "slat")


def ck_is_flow(ck) -> bool:
    return any(k.startswith("t_emb.") for k in ck["model"])


# --------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------- #
CAM = "iso"


def _fine_midsurface(centers, values, res=256, sig_vox=1.0,
                     categorical=False):
    """Smooth midsurface from 64^3 voxel centers. The blank is a shallow
    height field, so we resample z onto a fine xy grid and apply a
    NaN-aware Gaussian to the HEIGHT ONLY (1 voxel sigma kills the
    lattice staircase). Scalars are then interpolated in 3D with a
    Gaussian kernel (radius 2 voxels) — xy-plane interpolation streaks
    on the wall where z is multi-valued. Categorical fields use
    nearest-neighbor assignment (no averaging across zone labels)."""
    from scipy.interpolate import griddata
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree
    xy, z = centers[:, :2], centers[:, 2]
    xi = np.linspace(xy[:, 0].min(), xy[:, 0].max(), res)
    yi = np.linspace(xy[:, 1].min(), xy[:, 1].max(), res)
    XX, YY = np.meshgrid(xi, yi)
    P = np.c_[XX.ravel(), YY.ravel()]
    inside = cKDTree(xy).query(P)[0] < 1.0 / 64   # honest footprint
    ZZ = griddata(xy, z, P, method="linear")
    ok = inside & ~np.isnan(ZZ)
    Zg = np.where(ok, np.nan_to_num(ZZ), 0.0).reshape(res, res)
    Wg = ok.reshape(res, res).astype(float)
    sig = sig_vox * res / 64
    Zs = gaussian_filter(Zg, sig) / np.maximum(gaussian_filter(Wg, sig),
                                               1e-9)
    surf = pv.PolyData(np.c_[P[ok], Zs.ravel()[ok]])
    surf = surf.delaunay_2d(alpha=2.5 / 64)
    if categorical:
        idx = cKDTree(centers).query(surf.points)[1]
        surf["v"] = np.asarray(values)[idx]
    else:
        cloud = pv.PolyData(centers)
        cloud["v"] = values
        surf = surf.interpolate(cloud, radius=2.0 / 64, sharpness=4)
    return surf.compute_normals(auto_orient_normals=True,
                                consistent_normals=True)


_TOOL_MESH_CACHE: dict = {}


def _tool_mesh(family: str, nsub: int = 2):
    """Remeshed tool active surface of a family (exact source mesh from
    the TRELLIS-2 encoding npz, linear-subdivided for sub-voxel
    interpolation). Cached per family."""
    key = (family, nsub)
    if key not in _TOOL_MESH_CACHE:
        z = np.load(default_data_root2().encoding_path(
            family, SCALAR_FIELDS[0]))
        faces = z["source_faces"].astype(np.int64)
        cells = np.hstack([np.full((len(faces), 1), 3, dtype=np.int64),
                           faces]).ravel()
        surf = pv.PolyData(z["source_vertices"].astype(np.float64), cells)
        if nsub:
            surf = surf.subdivide(nsub, subfilter="linear")
        _TOOL_MESH_CACHE[key] = surf
    return _TOOL_MESH_CACHE[key].copy()


def _tool_surface(centers, values, family, categorical=False):
    """Per-voxel field projected onto the remeshed tool active surface.
    Continuous fields: Gaussian-kernel interpolation (radius 2 voxels)
    with nearest-voxel fill for zero-weight vertices. Categorical fields:
    nearest-voxel assignment (no averaging across zone labels)."""
    from scipy.spatial import cKDTree
    surf = _tool_mesh(family)
    if categorical:
        idx = cKDTree(centers).query(surf.points)[1]
        surf["v"] = np.asarray(values)[idx]
    else:
        cloud = pv.PolyData(np.asarray(centers, dtype=np.float64))
        cloud["v"] = values
        surf = surf.interpolate(cloud, radius=2.0 / 64, sharpness=4,
                                null_value=np.nan)
        bad = ~np.isfinite(surf["v"])
        if bad.any():
            nn = cKDTree(centers).query(surf.points[bad])[1]
            surf["v"][bad] = np.asarray(values)[nn]
    return surf.compute_normals(auto_orient_normals=True,
                                consistent_normals=True)


def _render_field_pv(ax_title, centers, values, clim, cmap, fname,
                     surface=True, show_bar=True, log_scale=False,
                     family=None):
    """Render a per-voxel field. Default: smooth midsurface via fine
    height-field resampling (_fine_midsurface); family given -> exact
    remeshed tool active surface (_tool_surface, crisper geometry).
    surface=False falls back to cube glyphs on the voxel lattice.
    show_bar=False suppresses the embedded scalar bar (external
    matplotlib colorbars instead)."""
    pl = pv.Plotter(off_screen=True, window_size=(900, 800),
                    lighting="light_kit")
    vals = (np.maximum(values, clim[0]) if log_scale else values)
    bar = ({"title": ax_title, "vertical": True} if show_bar else None)
    if surface:
        mesh = (_tool_surface(centers, vals, family) if family
                else _fine_midsurface(centers, vals))
        pl.add_mesh(mesh, scalars="v", cmap=cmap, clim=clim,
                    log_scale=log_scale,
                    smooth_shading=True, specular=0.4, specular_power=12,
                    ambient=0.3, diffuse=0.9,
                    show_scalar_bar=show_bar, scalar_bar_args=bar)
        pl.enable_ssao(radius=0.05)
        pl.enable_anti_aliasing("msaa")
    else:
        cloud = pv.PolyData(centers)
        cloud["v"] = vals
        glyph = cloud.glyph(geom=pv.Cube(x_length=1 / 64, y_length=1 / 64,
                                         z_length=1 / 64),
                            scale=False, orient=False)
        pl.add_mesh(glyph, scalars="v", cmap=cmap, clim=clim,
                    log_scale=log_scale,
                    show_scalar_bar=show_bar, scalar_bar_args=bar)
    pl.view_isometric()
    pl.screenshot(fname, transparent_background=True)
    pl.close()


def _render_field_mpl(ax, centers, values, clim, cmap, title):
    order = np.argsort(centers[:, 1])  # crude depth sort
    sc = ax.scatter(centers[order, 0], centers[order, 2], c=values[order],
                    s=4, cmap=cmap, vmin=clim[0], vmax=clim[1], marker="s")
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")
    ax.axis("off")
    return sc


def triptych(tag, centers, gt1, pd1, sigma, out_dir):
    err = np.abs(pd1 - gt1)
    clim = (float(min(gt1.min(), pd1.min())), float(max(gt1.max(), pd1.max())))
    panels = [("GT eps1", gt1, clim, "viridis"),
              ("pred eps1", pd1, clim, "viridis"),
              ("|err| eps1", err, (0.0, float(np.percentile(err, 99))), "magma")]
    if sigma is not None:
        panels.append(("flow sigma eps1", sigma,
                       (0.0, float(np.percentile(sigma, 99))), "magma"))
    if HAS_PV:
        tmp = []
        for i, (title, vals, cl, cmap) in enumerate(panels):
            f = out_dir / f"_tmp_{tag}_{i}.png"
            _render_field_pv(title, centers, vals, cl, cmap, str(f))
            tmp.append((f, title))
        fig, axes = plt.subplots(1, len(tmp), figsize=(4 * len(tmp), 4))
        for ax, (f, title) in zip(np.atleast_1d(axes), tmp):
            ax.imshow(plt.imread(f))
            ax.set_title(title, fontsize=10)
            ax.axis("off")
            f.unlink()
    else:
        fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4))
        for ax, (title, vals, cl, cmap) in zip(np.atleast_1d(axes), panels):
            sc = _render_field_mpl(ax, centers, vals, cl, cmap, title)
            fig.colorbar(sc, ax=ax, fraction=0.046)
    fig.suptitle(tag, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / f"triptych_{tag}.png", dpi=220)
    plt.close(fig)


def margin_field(tag, centers, e1, e2, flc0, out_dir):
    m = kb_curve(e2, flc0) - e1
    clim = (0.0, float(np.percentile(m, 99)))
    if HAS_PV:
        _render_field_pv(f"FLC margin (FLC0={flc0:.3f})", centers, m, clim,
                         "RdYlGn", str(out_dir / f"margin_{tag}.png"))
    else:
        fig, ax = plt.subplots(figsize=(5, 5))
        sc = _render_field_mpl(ax, centers, m, clim, "RdYlGn",
                               f"FLC margin (KB, FLC0={flc0:.3f})")
        fig.colorbar(sc, ax=ax, fraction=0.046)
        fig.savefig(out_dir / f"margin_{tag}.png", dpi=220)
        plt.close(fig)


def formability_field(tag, centers, e1, e2, flc0, band, out_dir):
    """FLD zones painted onto the midsurface geometry (AutoForm formability
    view): each voxel colored by its zone in the (eps2, eps1) plane."""
    z = classify_zones(e1, e2, flc0, band)
    cmap = matplotlib.colors.ListedColormap(ZONE_COLORS)
    if HAS_PV:
        pl = pv.Plotter(off_screen=True, window_size=(900, 800),
                        lighting="light_kit")
        mesh = _fine_midsurface(centers, z.astype(float), categorical=True)
        mesh.rename_array("v", "zone")
        # categorical zones: cell data, no interpolation across triangles
        mesh = mesh.point_data_to_cell_data()
        pl.add_mesh(mesh, scalars="zone", cmap=cmap, clim=(-0.5, 5.5),
                    smooth_shading=True, specular=0.4, specular_power=12,
                    ambient=0.3, diffuse=0.9,
                    annotations={i: n for i, n in enumerate(ZONE_NAMES)},
                    scalar_bar_args={"title": "formability", "vertical": True,
                                     "n_labels": 0})
        pl.enable_ssao(radius=0.05)
        pl.enable_anti_aliasing("msaa")
        pl.view_isometric()
        pl.screenshot(str(out_dir / f"formability_{tag}.png"),
                      transparent_background=True)
        pl.close()
    else:
        fig, ax = plt.subplots(figsize=(5, 5))
        _render_field_mpl(ax, centers, z, (-0.5, 5.5), cmap,
                          f"formability (KB FLC0={flc0:.3f})")
        fig.savefig(out_dir / f"formability_{tag}.png", dpi=220)
        plt.close(fig)


def fld_figure(gt, pred, flc0, out_path, title):
    """AutoForm-style FLD: GT panel vs prediction panel.

    gt/pred: (V, 2) arrays of (eps1, eps2). Zones follow the Dynaform
    convention (crack, risk of crack, safe, wrinkle tendency, wrinkle,
    inadequate stretch).
    """
    band = SM                        # Dynaform safety margin below the FLC
    e2_lim = (-0.45, 0.4)
    e1_lim = (-0.05, max(0.45, flc0 * 1.6))

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    for ax, (e, label) in zip(axes, [(gt, "ground truth"), (pred, "prediction")]):
        draw_fld_background(ax, flc0, band, e2_lim, e1_lim)
        # strain cloud, colored by formability zone (matches geometry view)
        z = classify_zones(e[:, 0], e[:, 1], flc0, band)
        ax.scatter(e[:, 1], e[:, 0], s=1.5,
                   c=np.asarray(ZONE_COLORS)[z], alpha=0.5, rasterized=True)
        # zone-area strip (AutoForm-style percentages)
        frac = np.bincount(z, minlength=len(ZONE_NAMES)) / len(z) * 100
        strip = "   ".join(f"{n}: {f:.1f}%"
                           for n, f in zip(ZONE_NAMES, frac) if f > 0)
        ax.text(0.5, -0.16, strip, transform=ax.transAxes, ha="center",
                fontsize=6)
        ax.set_xlim(*e2_lim)
        ax.set_ylim(*e1_lim)
        ax.set_xlabel("minor true strain  eps2")
        ax.set_title(label, fontsize=11)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("major true strain  eps1")
    handles = [matplotlib.patches.Patch(color=c, label=n)
               for c, n in zip(ZONE_COLORS, ZONE_NAMES)]
    axes[0].legend(handles=handles, loc="upper right", fontsize=6.5,
                   framealpha=0.9)
    fig.suptitle(title + "  [FLC: parametric Keeler-Brazier DP600 — "
                 "no measured curve in databank]", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


# --------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/h2p_flow/best.pt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--regime", default="shipped",
                    choices=["shipped", "family_holdout"])
    ap.add_argument("--holdout", nargs="*", default=[])
    ap.add_argument("--stage", default="beforeSB",
                    choices=["beforeSB", "afterSB"])
    ap.add_argument("--n-parts", type=int, default=4,
                    help="parts for triptych/margin figures (one per family, "
                         "then worst-case among candidates)")
    ap.add_argument("--fld-sims", type=int, default=200,
                    help="extra sims pooled into the FLD cloud")
    ap.add_argument("--pick-worst", type=int, default=0,
                    help="scan this many candidate rows (cheap S=4 flow / det "
                         "forward) and add the worst eps1-MAE part as an extra "
                         "triptych row tagged 'worst'")
    ap.add_argument("--triptych-only", action="store_true",
                    help="skip margin/formability/FLD outputs (Fig 3 assets)")
    ap.add_argument("--samples", type=int, default=32, help="flow samples S")
    ap.add_argument("--n-value", type=float, default=0.14,
                    help="DP600 hardening exponent for KB FLC0")
    ap.add_argument("--tag", default=None, help="filename suffix")
    ap.add_argument("--no-cache", action="store_true",
                    help="force fresh inference, ignore/overwrite pred cache")
    ap.add_argument("--out", default="figs")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not HAS_PV:
        print("[warn] pyvista not installed -> matplotlib fallback renders. "
              "pip install pyvista for paper-quality 3D panels.")

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    features = ck_features(ck)
    is_flow = ck_is_flow(ck)
    cache_dir = Path(args.ckpt).parent / "pred_cache"
    cache_dir.mkdir(exist_ok=True)
    print(f"ckpt={args.ckpt} step={ck['step']} features={features} "
          f"flow={is_flow}  cache={cache_dir}")
    dr = data_root_for(features)
    idx = load_index(dr)
    rows = select_split(idx, args.split, regime=args.regime,
                        holdout_families=tuple(args.holdout))
    theta_norm = ThetaNormalizer(mean=ck["theta_mean"], std=ck["theta_std"])
    tag_base = args.tag or Path(args.ckpt).parent.name

    fams = sorted(rows["family"].unique())
    pick = []
    for fam in fams[: args.n_parts]:
        pick.append(rows[rows["family"] == fam].iloc[0])
    print(f"parts: {[r['family'] for r in pick]}  stage={args.stage}")
    predict = None  # built lazily on first cache miss

    def run_one(row, n_samples=None):
        """Predict one part, NPZ-cached per (ckpt step, sim, stage, S).
        Cache hits are pure CPU: re-rendering figures needs no GPU."""
        S = (n_samples or args.samples) if is_flow else 0
        cf = cache_dir / (f"{row.name}_{args.stage}_S{S}"
                          f"_step{ck['step']}.npz")
        if cf.exists() and not args.no_cache:
            d = np.load(cf, allow_pickle=False)
            sigma = d["sigma"] if d["sigma"].ndim else None
            return (d["centers"], d["gt"], d["pred"], sigma,
                    float(d["t_mm"]))
        nonlocal predict
        if predict is None:
            predict = load_models(ck, args.ckpt, device)
        ds = StrainFieldDataset(dr, rows.loc[[row.name]], theta_norm,
                                stages=(args.stage,), return_ezz=True)
        s = ds[0]
        batch = collate_varlen([s])
        if features == "raw":
            batch["latents"] = torch.zeros_like(batch["latents"])
        batch = {k: v.to(device) if torch.is_tensor(v) else v
                 for k, v in batch.items()}
        out = predict(batch) if not is_flow else predict(
            batch, n_samples=n_samples or args.samples)
        mask = s["mask"].numpy()
        pred = out["pred"].float().cpu().numpy()[mask]
        gt = s["targets"].numpy()[mask]
        centers = s["centers"].numpy()[mask]
        sigma = (out["sigma"].float().cpu().numpy()[mask]
                 if out["sigma"] is not None else None)
        t_mm = float(row.get("sheet_metal_thickness", 1.0))
        np.savez_compressed(cf, centers=centers, gt=gt, pred=pred,
                            sigma=sigma if sigma is not None
                            else np.float32(0), t_mm=t_mm,
                            family=str(row["family"]), split=args.split,
                            regime=args.regime, stage=args.stage,
                            samples=S, ckpt=args.ckpt, step=ck["step"])
        return centers, gt, pred, sigma, t_mm

    worst_name = None
    if args.pick_worst > 0:
        cand = rows.iloc[:: max(1, len(rows) // args.pick_worst)]
        worst_mae, worst_row = -1.0, None
        for i, (_, row) in enumerate(cand.iterrows()):
            _, gt, pred, _, _ = run_one(row, n_samples=4)
            mae = float(np.abs(pred[:, 0] - gt[:, 0]).mean())
            if mae > worst_mae:
                worst_mae, worst_row = mae, row
            if (i + 1) % 25 == 0:
                print(f"  worst-scan {i + 1}/{len(cand)} "
                      f"(current worst MAE={worst_mae:.5f})")
        print(f"worst case: {worst_row['family']} sim={worst_row.name} "
              f"eps1-MAE={worst_mae:.5f}")
        worst_name = worst_row.name
        pick.append(worst_row)

    # per-part triptych + margin fields
    fld_gt, fld_pd, thicknesses = [], [], []
    for row in pick:
        centers, gt, pred, sigma, t_mm = run_one(row)
        suffix = "worst" if row.name == worst_name else row["family"]
        tag = f"{tag_base}_{suffix}"
        flc0 = kb_flc0(t_mm, args.n_value)
        band = SM
        triptych(tag, centers, gt[:, 0], pred[:, 0], sigma, out_dir)
        if not args.triptych_only:
            margin_field(tag, centers, pred[:, 0], pred[:, 1], flc0, out_dir)
            formability_field(f"{tag}_pred", centers, pred[:, 0], pred[:, 1],
                              flc0, band, out_dir)
            formability_field(f"{tag}_gt", centers, gt[:, 0], gt[:, 1],
                              flc0, band, out_dir)
        fld_gt.append(gt)
        fld_pd.append(pred)
        thicknesses.append(t_mm)
        print(f"  {tag}: N={len(gt)}  t={t_mm}mm  done")

    if args.triptych_only:
        print(f"figures -> {out_dir}/ (triptych only)")
        return

    # pooled FLD cloud over more sims (subsampled voxels)
    extra = rows.iloc[:: max(1, len(rows) // args.fld_sims)]
    rng = np.random.default_rng(0)
    for _, row in extra.iterrows():
        centers, gt, pred, _, t_mm = run_one(row)
        keep = rng.choice(len(gt), size=min(300, len(gt)), replace=False)
        fld_gt.append(gt[keep])
        fld_pd.append(pred[keep])
        thicknesses.append(t_mm)
    gt_all = np.concatenate(fld_gt)
    pd_all = np.concatenate(fld_pd)
    flc0 = kb_flc0(float(np.median(thicknesses)), args.n_value)
    fld_figure(gt_all, pd_all, flc0,
               out_dir / f"fld_{tag_base}_{args.split}.png",
               f"FLD — {tag_base}, {args.split} "
               f"({args.regime}), {len(gt_all):,} voxels")
    print(f"FLD cloud: {len(gt_all):,} voxels, "
          f"max GT eps1={gt_all[:, 0].max():.3f}, FLC0={flc0:.3f}")
    print(f"figures -> {out_dir}/")


if __name__ == "__main__":
    main()
