#!/usr/bin/env python
"""E11 ShapeNet-Car: build one in-memory training cache per feature set.

Feature sets (tokens / channels):
  slat1  : TRELLIS-1 voxels, 3 fields x 8 = 24 ch  (Trellis1 layout)
  slat2  : TRELLIS-2 latent voxels, shape 32 + 3 x texture 32 = 128 ch
  zero1  : slat1 token set, latents zeroed (24 ch of zeros)
  zero2  : slat2 token set, latents zeroed (128 ch of zeros)
  mesh   : raw surface vertices as tokens, features = Transolver point
           normals (3 ch, rotated to the same z-up frame)
  mesh_slat1 / mesh_slat2 : mesh tokens, features = normals + the SLAT
           latent of the nearest encoder token (3+24 / 3+128 ch)

Target join (voxel feature sets): every surface vertex is assigned to the
64^3 cell containing it (same unit-cube frame as the encoders); a token's
target is the mean pressure of the vertices in its cell, or the pressure of
the nearest vertex if its cell holds none. Evaluation maps each vertex to its
nearest active token centre (v2t). The join's own error (GT -> tokens ->
vertices) is stored per car: join_rel_l2 over the 3586 car-surface vertices,
join_rel_l2_all over all 3682 points of quadpress_smpl.vtk (Transolver's
surface set includes 96 points that belong to no cell and lie off the car;
they map to the nearest token).

Usage: python R_E11_cache.py --cars <cars_dir> --t1 <enc_t1_dir> --t2 <enc_t2_dir> --out <cache_dir> --features slat1 slat2 zero1 zero2 mesh
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

FIELDS = ["gaussian_curvature", "mean_curvature", "shape_index"]


def norm_verts(verts, nz, clip=True):
    v = (verts.astype(np.float64) @ nz["R"].T - nz["centroid"]) * nz["scale"]
    return np.clip(v, -0.5 + 1e-6, 0.5 - 1e-6) if clip else v


def load_tokens(kind, enc_dir: Path):
    if kind == "t1":
        lats, cen = [], None
        for f in FIELDS:
            d = np.load(enc_dir / f"{f}_slat_encoding.npz")
            if cen is None:
                cen = d["voxel_centers"]
            else:
                assert np.array_equal(cen, d["voxel_centers"]), "T1 voxel sets differ across fields"
            lats.append(d["latent"])
        return cen.astype(np.float32), np.concatenate(lats, 1)
    ds = [np.load(enc_dir / f"{f}_trellis2_encoding.npz") for f in FIELDS]
    key = lambda c: (c[:, 0].astype(np.int64) * 64 + c[:, 1]) * 64 + c[:, 2]
    common = key(ds[0]["latent_coords"])
    for d in ds[1:]:
        common = np.intersect1d(common, key(d["latent_coords"]))
    parts, coords = None, None
    for j, d in enumerate(ds):
        k = key(d["latent_coords"])
        _, idx, _ = np.intersect1d(k, common, return_indices=True)
        if j == 0:
            coords = d["latent_coords"][idx]
            parts = [d["shape_latent"][idx]]
        parts.append(d["texture_latent"][idx])
    cen = ((coords.astype(np.float32) + 0.5) / 64 - 0.5)
    return cen.astype(np.float32), np.concatenate(parts, 1)


def build(car_npz: Path, feat: str, t1: Path, t2: Path):
    d = np.load(car_npz)
    name = car_npz.stem
    press = d["press"].astype(np.float32)
    used = d["used"].astype(bool)
    rec = {"name": name, "split": "test" if name.startswith("param0__") else "train",
           "press": press, "used": used,
           "drag": {k: d[k] for k in ("drag_quads", "cell_area", "cell_nz", "frontal_A", "shear_term", "cd_gt")}}
    if feat.startswith("mesh"):
        nz = dict(np.load(t2 / name / "norm.npz"))  # same normalization as encode_t1
        vn = norm_verts(d["verts"], nz, clip=False)  # all 3682 points, as Transolver's input
        lat = (d["normal"].astype(np.float64) @ nz["R"].T)
        if feat != "mesh":  # mesh_slat1 / mesh_slat2: append the latent of the nearest token
            kind = "t1" if feat.endswith("slat1") else "t2"
            cen, tl = load_tokens(kind, (t1 if kind == "t1" else t2) / name)
            _, nn = cKDTree(cen).query(norm_verts(d["verts"], nz))
            lat = np.concatenate([lat, tl[nn]], 1)
        rec.update(centers=vn.astype(np.float32),
                   lat=lat.astype(np.float16),
                   tgt=press.copy(), v2t=np.arange(len(press), dtype=np.int32), join_rel_l2=0.0,
                   join_rel_l2_all=0.0)
        return rec
    kind = "t1" if feat in ("slat1", "zero1") else "t2"
    enc = (t1 if kind == "t1" else t2) / name
    nz = dict(np.load(enc / "norm.npz"))
    cen, lat = load_tokens(kind, enc)
    if feat.startswith("zero"):
        lat = np.zeros_like(lat)
    vn_all = norm_verts(d["verts"], nz)
    vn = vn_all[used]
    press_all = press
    press = press_all[used]
    # vertex -> containing cell; cell -> token
    cell_v = np.clip(np.floor((vn + 0.5) * 64), 0, 63).astype(np.int64)
    cell_t = np.clip(np.floor((cen.astype(np.float64) + 0.5) * 64), 0, 63).astype(np.int64)
    kv = (cell_v[:, 0] * 64 + cell_v[:, 1]) * 64 + cell_v[:, 2]
    kt = (cell_t[:, 0] * 64 + cell_t[:, 1]) * 64 + cell_t[:, 2]
    order = np.argsort(kt)
    pos = np.searchsorted(kt[order], kv)
    pos = np.clip(pos, 0, len(kt) - 1)
    hit = kt[order][pos] == kv
    tok_of_v = np.where(hit, order[pos], -1)
    tgt = np.zeros(len(cen), np.float64)
    cnt = np.zeros(len(cen), np.int64)
    np.add.at(tgt, tok_of_v[hit], press[hit])
    np.add.at(cnt, tok_of_v[hit], 1)
    empty = cnt == 0
    _, nv = cKDTree(vn).query(cen[empty])
    tgt[~empty] /= cnt[~empty]
    tgt[empty] = press[nv]
    rec["vpos"] = norm_verts(d["verts"], nz, clip=False).astype(np.float32)
    rec["vnormal"] = (d["normal"].astype(np.float64) @ nz["R"].T).astype(np.float16)
    _, v2t = cKDTree(cen).query(vn_all)  # all points (the 96 off-car points map to the nearest token)
    back = tgt[v2t]
    join = float(np.linalg.norm(back[used] - press) / np.linalg.norm(press))
    join_all = float(np.linalg.norm(back - press_all) / np.linalg.norm(press_all))
    rec.update(centers=cen, lat=lat.astype(np.float16), tgt=tgt.astype(np.float32),
               v2t=v2t.astype(np.int32), join_rel_l2=join, join_rel_l2_all=join_all,
               frac_v_in_token_cell=float(hit.mean()), frac_tok_with_vertex=float((~empty).mean()))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cars", required=True)
    ap.add_argument("--t1", required=True)
    ap.add_argument("--t2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--features", nargs="+", default=["slat1", "slat2", "zero1", "zero2", "mesh"])
    ap.add_argument("--allow-missing", action="store_true")
    a = ap.parse_args()
    cars = sorted(Path(a.cars).glob("param*__*.npz"))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for feat in a.features:
        recs, miss = [], []
        for c in cars:
            try:
                recs.append(build(c, feat, Path(a.t1), Path(a.t2)))
            except FileNotFoundError as e:
                miss.append(c.stem)
        if miss and not a.allow_missing:
            raise SystemExit(f"{feat}: {len(miss)} cars missing encodings, e.g. {miss[:3]}")
        ntr = sum(r["split"] == "train" for r in recs)
        nte = len(recs) - ntr
        j = np.array([r["join_rel_l2"] for r in recs if r["split"] == "test"])
        K = np.array([len(r["centers"]) for r in recs])
        print(f"{feat}: {len(recs)} cars (train {ntr}, test {nte}, missing {len(miss)}), "
              f"tokens median {int(np.median(K)) if len(K) else 0} max {K.max() if len(K) else 0}, "
              f"ch {recs[0]['lat'].shape[1] if recs else 0}, "
              f"join rel-L2 (test mean) {j.mean() if len(j) else float('nan'):.5f}", flush=True)
        tmp = Path(a.out) / f".{feat}.pkl.tmp"
        with open(tmp, "wb") as f:
            pickle.dump({"feature": feat, "records": recs, "missing": miss}, f, protocol=4)
        tmp.rename(Path(a.out) / f"{feat}.pkl")  # atomic rename


if __name__ == "__main__":
    main()
