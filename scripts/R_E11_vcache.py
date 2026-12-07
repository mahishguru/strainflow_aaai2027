#!/usr/bin/env python
"""E11 voxel-field task (the deep-drawing protocol transferred to ShapeNet-Car).

Token set: the TRELLIS active voxels of each car = TRELLIS-2 latent coords
(64^3, canonical integer identity, as the deep-drawing labels). Every method
gets the same tokens and the same targets; only the per-token features differ.

Targets (analogue of compute_voxel_labels.py: every FE blank triangle is
assigned to the nearest active voxel and its values are averaged): every car
surface quad is split into 2 triangles, each triangle is sampled on a fixed
barycentric lattice (--per-tri points), pressure is linearly interpolated from
the vertex pressures, every sample is assigned to the nearest active token
centre (cKDTree in the normalized unit-cube frame), and a token's target is the
mean over its samples. Tokens with no sample are invalid (masked, as the
deep-drawing NaN tokens).

Features (all on the same tokens):
  vzero  : 3 zero channels (positions only; the deep-drawing "raw" baseline input)
  vraw   : 6 ch = sample-mean vertex normal (3, renormalized) + sample-mean
           curvature descriptors (gaussian, mean, shape_index per face, 3);
           tokens without samples take the values of the nearest sample;
           the trainer standardizes channels 3..5 with train-car statistics
  vslat1 : TRELLIS-1 latents (24 ch), integer-joined; tokens absent from the
           TRELLIS-1 voxel set get zeros (fraction recorded)
  vslat2 : TRELLIS-2 shape 32 + 3 x texture 32 (128 ch)

Requires: --ddgf = path to the geometric preprocessing code of the tool
surfaces (curvature descriptors, module core.mesh_utils), which is NOT part of
this release; needs igl.
Usage: python R_E11_vcache.py --cars D --t1 E1 --t2 E2 --ddgf G --out C --features vzero vraw vslat1 vslat2
"""
from __future__ import annotations

import argparse
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

FIELDS = ["gaussian_curvature", "mean_curvature", "shape_index"]
KEY = lambda c: (c[:, 0].astype(np.int64) * 64 + c[:, 1]) * 64 + c[:, 2]


def lattice(n):
    """Barycentric lattice with about n interior points (deterministic)."""
    k = int(np.ceil((np.sqrt(8 * n + 1) - 1) / 2))
    pts = [((i + 1 / 3) / k, (j + 1 / 3) / k) for i in range(k) for j in range(k - i)]
    b = np.array(pts)
    return np.c_[1 - b.sum(1), b]  # (m, 3)


def t2_tokens(enc):
    ds = [np.load(enc / f"{f}_trellis2_encoding.npz") for f in FIELDS]
    common = KEY(ds[0]["latent_coords"])
    for d in ds[1:]:
        common = np.intersect1d(common, KEY(d["latent_coords"]))
    parts, coords = [], None
    for j, d in enumerate(ds):
        _, idx, _ = np.intersect1d(KEY(d["latent_coords"]), common, return_indices=True)
        if j == 0:
            coords = d["latent_coords"][idx].astype(np.int64)
            parts.append(d["shape_latent"][idx])
        parts.append(d["texture_latent"][idx])
    return coords, np.concatenate(parts, 1).astype(np.float32)


def t1_on(coords, enc1):
    lats, cen = [], None
    for f in FIELDS:
        d = np.load(enc1 / f"{f}_slat_encoding.npz")
        cen = d["voxel_centers"]
        lats.append(d["latent"])
    c1 = np.round((cen + 0.5) * 64 - 0.5).astype(np.int64)
    lat = np.concatenate(lats, 1)
    k1, kq = KEY(c1), KEY(coords)
    o = np.argsort(k1)
    pos = np.clip(np.searchsorted(k1[o], kq), 0, len(k1) - 1)
    hit = k1[o][pos] == kq
    out = np.zeros((len(coords), lat.shape[1]), np.float32)
    out[hit] = lat[o[pos[hit]]]
    return out, float(hit.mean())


def build(args):
    car, t1, t2, ddgf, feats, per_tri = args
    sys.path.insert(0, str(Path(ddgf) / "Preprocessing_pipeline"))
    from scipy.spatial import cKDTree
    from core.mesh_utils import compute_curvature_scalars, MeshProcessor
    name = car.stem
    d = np.load(car)
    used = d["used"]
    remap = np.cumsum(used) - 1
    nz = dict(np.load(Path(t2) / name / "norm.npz"))
    v = d["verts"][used].astype(np.float64) @ nz["R"].T
    quads = remap[d["quads"].astype(np.int64)]
    p = d["press"][used].astype(np.float64)
    nrm = d["normal"][used].astype(np.float64) @ nz["R"].T
    scal = compute_curvature_scalars(v, quads)  # per quad, same as the encoders
    vn = (v - nz["centroid"]) * nz["scale"]
    tris = MeshProcessor.quad_to_triangles(quads)
    tri_q = np.repeat(np.arange(len(quads)), 2)
    B = lattice(per_tri)  # (m, 3)
    P = np.einsum("mk,tkd->tmd", B, vn[tris]).reshape(-1, 3)
    pv = np.einsum("mk,tk->tm", B, p[tris]).reshape(-1)
    nv = np.einsum("mk,tkd->tmd", B, nrm[tris]).reshape(-1, 3)
    cv = np.stack([np.repeat(scal[f][tri_q], len(B)) for f in FIELDS], 1)
    coords, lat2 = t2_tokens(Path(t2) / name)
    cen = ((coords + 0.5) / 64 - 0.5).astype(np.float32)
    dist, tok = cKDTree(cen).query(P)
    K = len(cen)
    cnt = np.bincount(tok, minlength=K)
    valid = cnt > 0
    tgt = np.bincount(tok, pv, minlength=K) / np.maximum(cnt, 1)
    rec = {"name": name, "split": "test" if name.startswith("param0__") else "train",
           "centers": cen, "coords": coords.astype(np.int16), "tgt": tgt.astype(np.float32), "valid": valid,
           "coverage": float(valid.mean()), "map_dist_mean": float(dist.mean() * 64)}
    out = {}
    for ft in feats:
        r = dict(rec)
        if ft == "vzero":
            r["lat"] = np.zeros((K, 3), np.float16)
        elif ft == "vraw":
            n = np.stack([np.bincount(tok, nv[:, k], minlength=K) for k in range(3)], 1)
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            c = np.stack([np.bincount(tok, cv[:, k], minlength=K) for k in range(3)], 1) / np.maximum(cnt, 1)[:, None]
            if (~valid).any():  # tokens without samples: features of the nearest surface sample
                _, ns = cKDTree(P).query(cen[~valid])
                n[~valid] = nv[ns] / np.maximum(np.linalg.norm(nv[ns], axis=1, keepdims=True), 1e-12)
                c[~valid] = cv[ns]
            r["lat"] = np.concatenate([n, c], 1).astype(np.float32)  # float32: raw curvature has tiny values
        elif ft == "vslat2":
            r["lat"] = lat2.astype(np.float16)
        elif ft == "vslat1":
            l1, frac = t1_on(coords, Path(t1) / name)
            r["lat"] = l1.astype(np.float16)
            r["t1_token_fraction"] = frac
        out[ft] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cars", required=True)
    ap.add_argument("--t1", required=True)
    ap.add_argument("--t2", required=True)
    ap.add_argument("--ddgf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--features", nargs="+", default=["vzero", "vraw", "vslat2"])
    ap.add_argument("--per-tri", type=int, default=10)
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    cars = sorted(Path(a.cars).glob("param*__*.npz"))
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(build, [(c, a.t1, a.t2, a.ddgf, a.features, a.per_tri) for c in cars], chunksize=4))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for ft in a.features:
        recs = [r[ft] for r in res]
        cov = np.array([r["coverage"] for r in recs])
        print(f"{ft}: {len(recs)} cars, tokens median {int(np.median([len(r['centers']) for r in recs]))}, "
              f"coverage mean {cov.mean():.3f} min {cov.min():.3f}, ch {recs[0]['lat'].shape[1]}"
              + (f", T1 token fraction mean {np.mean([r['t1_token_fraction'] for r in recs]):.4f}" if ft == "vslat1" else ""),
              flush=True)
        tmp = Path(a.out) / f".{ft}.pkl.tmp"
        with open(tmp, "wb") as f:
            pickle.dump({"feature": ft, "records": recs, "missing": [], "task": "voxel"}, f, protocol=4)
        tmp.rename(Path(a.out) / f"{ft}.pkl")


if __name__ == "__main__":
    main()
