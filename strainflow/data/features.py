"""Input-study feature variants (Table 4 / Appendix J of the paper).

Every variant reuses the identical backbone; only the per-token input
features (the `latents` tensor) change. Variants are resolved through the
shared loading path: `paths.data_root_for(features, holdout)` returns a
DataRoot tagged with `feature`, and `dataset.load_family_inputs` dispatches
here for tagged roots. Old features (slat, raw, slat2) never reach this module.

Variants (channels):
  rawcurv      3   per-voxel curvature scalars the encoder saw (gaussian,
                   mean, shape_index; TRELLIS-2 npz `scalar_<field>`, row-aligned
                   with latent_coords), per-channel standardized with
                   training-family token statistics. No encoder.
  randfam     24   one fixed N(0, 1) code per family (seeded by family name),
                   identical for all voxels: pure family-identity control.
  slat2_shape 32   TRELLIS-2 shape latent only.
  slat2_tex   96   TRELLIS-2 texture latents only (3 curvature renders x 32).
  slat2_pca24 24   TRELLIS-2 128-ch tokens, centered and projected on the top
                   24 principal axes fit on TRAINING-family tokens only.
  slat1_rp128 128  TRELLIS-1 24-ch tokens lifted to 128 by a fixed random
                   matrix with orthonormal columns (width, no information).

Fitted quantities (rawcurv mean/std, PCA mean/basis) are fit on
FIT = all families minus (protocol holdout H  union  run holdout), each family's
tokens counted once. For in-distribution runs and for every run whose holdout
is a subset of H this is the same fixed set (13 families), stored in
assets/feat_fitH.npz. Other holdouts get their own cached asset file, so a
held-out family is never part of a fit.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import replace
from pathlib import Path

import numpy as np

# Pre-registered OOD protocol (docs/protocol.md): T1 + V families.
PROTOCOL_HOLDOUT = (
    "concave_cr150_wa30",
    "convex_cr100_br5_wa30",
    "convex_cr100_br10_wa30",
    "rectangular_cr30_br5_wa30",
    "rectangular_cr30_br10_wa30",
)

# name -> (base dataset kind, channels)
VARIANTS = {
    "rawcurv": ("trellis2", 3),
    "randfam": ("slat", 24),
    "slat2_shape": ("trellis2", 32),
    "slat2_tex": ("trellis2", 96),
    "slat2_pca24": ("trellis2", 24),
    "slat1_rp128": ("slat", 128),
}
FITTED = ("rawcurv", "slat2_pca24")

ASSET_DIR = Path(__file__).resolve().parent / "assets"
RP_SEED = 0
PCA_DIM = 24


def family_code(family: str, dim: int = 24) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(family.encode()).digest()[:8], "little")
    return np.random.default_rng(seed).standard_normal(dim).astype(np.float32)


def rp_matrix(d_in: int = 24, d_out: int = 128, seed: int = RP_SEED) -> np.ndarray:
    """(d_out, d_in) matrix with orthonormal columns (norm preserving lift)."""
    g = np.random.default_rng(seed).standard_normal((d_out, d_in))
    q, r = np.linalg.qr(g)
    q = q * np.sign(np.diag(r))[None, :]  # make the factorization unique
    return q.astype(np.float32)


def fit_families(all_families: list[str], holdout=()) -> list[str]:
    excl = set(PROTOCOL_HOLDOUT) | set(holdout)
    return sorted(f for f in all_families if f not in excl)


def asset_tag(holdout=()) -> str:
    extra = sorted(set(holdout) - set(PROTOCOL_HOLDOUT))
    if not extra:
        return "fitH"
    return "fitH_" + hashlib.sha1(",".join(extra).encode()).hexdigest()[:10]


def _scalars(dr, family: str):
    from strainflow.data.join import load_npz_arrays
    from strainflow.data.paths import SCALAR_FIELDS

    cols, ref = [], None
    for sf in SCALAR_FIELDS:
        a = load_npz_arrays(dr.encoding_path(family, sf))
        if ref is None:
            ref = a["latent_coords"]
        elif not np.array_equal(ref, a["latent_coords"]):
            raise ValueError(f"{family}/{sf}: latent_coords differ across descriptors")
        s = a[f"scalar_{sf}"]
        if s.shape != (len(ref),):
            raise ValueError(f"{family}/{sf}: scalar shape {s.shape} vs {len(ref)} tokens")
        cols.append(s.astype(np.float64))
    return np.stack(cols, axis=1)


def _fit(dr2, holdout=()) -> dict:
    """Fit rawcurv stats and SLAT-2 PCA on FIT-family tokens (TRELLIS-2 root)."""
    from strainflow.data.dataset import load_family_inputs

    fams = fit_families(dr2.families(), holdout)
    base = replace(dr2, feature="", holdout=())
    curv = np.concatenate([_scalars(base, f) for f in fams])
    lat = np.concatenate([load_family_inputs(base, f).latents.astype(np.float64)
                          for f in fams])
    mu = lat.mean(0)
    cov = np.cov(lat - mu, rowvar=False)
    w, v = np.linalg.eigh(cov)
    order = np.argsort(w)[::-1]
    w, v = w[order], v[:, order]
    # deterministic sign: largest-|.| entry of each axis positive
    sgn = np.sign(v[np.abs(v).argmax(0), np.arange(v.shape[1])])
    v = v * sgn[None, :]
    return {
        "fit_families": np.array(fams),
        "n_tokens": np.int64(len(lat)),
        "rawcurv_mean": curv.mean(0).astype(np.float32),
        "rawcurv_std": curv.std(0).astype(np.float32),
        "pca_mean": mu.astype(np.float32),
        "pca_basis": v[:, :PCA_DIM].astype(np.float32),  # (128, 24)
        "pca_evr": (w / w.sum()).astype(np.float32),
        "rp_matrix": rp_matrix(),
    }


def load_assets(holdout=(), *, refit: bool = False) -> dict:
    from strainflow.data.paths import default_data_root2

    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    path = ASSET_DIR / f"feat_{asset_tag(holdout)}.npz"
    if refit or not path.exists():
        d = _fit(default_data_root2(), holdout)
        tmp = path.with_suffix(f".tmp{os.getpid()}.npz")
        np.savez(tmp, **d)
        os.replace(tmp, path)
    with np.load(path) as z:
        out = {k: z[k] for k in z.files}
    out["path"] = str(path)
    leak = set(out["fit_families"].tolist()) & set(holdout)
    if leak:
        raise RuntimeError(f"feature asset {path} was fit on held-out {sorted(leak)}")
    return out


_ASSET_CACHE: dict = {}


def _assets(holdout) -> dict:
    key = asset_tag(holdout)
    if key not in _ASSET_CACHE:
        _ASSET_CACHE[key] = load_assets(holdout)
    return _ASSET_CACHE[key]


def describe(features: str, holdout=()) -> dict:
    """Provenance recorded in checkpoint args for new variants."""
    if features not in VARIANTS:
        return {}
    d = {"feature_variant": features, "feature_channels": VARIANTS[features][1]}
    if features in FITTED:
        a = _assets(tuple(holdout))
        d["feature_asset"] = Path(a["path"]).name
        d["feature_fit_families"] = a["fit_families"].tolist()
    return d


def load_variant_inputs(dr, family: str):
    """FamilyInputs for a tagged DataRoot (dr.feature in VARIANTS)."""
    from strainflow.data.dataset import FamilyInputs, load_family_inputs

    feat = dr.feature
    base_dr = replace(dr, feature="", holdout=())
    base = load_family_inputs(base_dr, family)
    lat = base.latents
    if feat == "rawcurv":
        a = _assets(dr.holdout)
        s = _scalars(base_dr, family)
        lat = (s - a["rawcurv_mean"]) / a["rawcurv_std"]
    elif feat == "randfam":
        lat = np.broadcast_to(family_code(family, 24), (len(lat), 24))
    elif feat == "slat2_shape":
        lat = lat[:, :32]
    elif feat == "slat2_tex":
        lat = lat[:, 32:]
    elif feat == "slat2_pca24":
        a = _assets(dr.holdout)
        lat = (lat.astype(np.float64) - a["pca_mean"]) @ a["pca_basis"]
    elif feat == "slat1_rp128":
        lat = lat.astype(np.float64) @ rp_matrix().T.astype(np.float64)
    else:
        raise ValueError(f"unknown feature variant {feat}")
    lat = np.ascontiguousarray(lat, dtype=np.float32)
    if lat.shape != (len(base.coords), VARIANTS[feat][1]):
        raise ValueError(f"{feat}/{family}: latents shape {lat.shape}")
    return FamilyInputs(latents=lat, coords=base.coords, centers=base.centers)


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(description="fit/print E3 feature assets")
    ap.add_argument("--holdout", nargs="*", default=[])
    ap.add_argument("--refit", action="store_true")
    a = ap.parse_args()
    d = load_assets(tuple(a.holdout), refit=a.refit)
    print(json.dumps({
        "path": d["path"], "fit_families": d["fit_families"].tolist(),
        "n_tokens": int(d["n_tokens"]),
        "rawcurv_mean": d["rawcurv_mean"].tolist(),
        "rawcurv_std": d["rawcurv_std"].tolist(),
        "pca24_explained_var": float(d["pca_evr"][:PCA_DIM].sum()),
        "pca_evr_head": d["pca_evr"][:8].round(4).tolist(),
    }, indent=1))
