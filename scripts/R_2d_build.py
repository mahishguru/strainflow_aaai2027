#!/usr/bin/env python
"""E8: build the 2D height-field image dataset (CPU).

Per family (out/<family>/):
  geom.npz   H, Km, Kg, nz_img, inside (256x256 static input channels)
             u (N,2) projected voxel xy (closest mesh point), nz_vox (N,)
             |n_z| of the closest mesh face, dist_vox (N,) voxel->mesh dist,
             samp_idx (N,4) int32 / samp_w (N,4) f32 bilinear sample operator,
             n_dropped (voxels qhull merged in the linear splat), n_overlap
  sims.npz   sim_id (n,), split (n,), theta_raw (n,4), y (n,N,2) f32
             (eps1, eps2 beforeSB, NaN->0), m (n,N) bool valid mask,
             rt_lin_abs (n,N,2) f16 |S P y - y| (linear Delaunay splat),
             rt_ls_abs (n,N,2) f16 |S I - y| (least-squares splat used for
             the image targets)
  img.npy    (n,2,256,256) f16 target images I = argmin |S I - y_f|^2 +
             lam |grad I|^2 (y_f = y on valid voxels, linear-splat fill
             elsewhere)

Usage: python scripts/R_2d_build.py [--families ...] [--workers 18]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strainflow.data.dataset import THETA_COLS, load_index  # noqa: E402
from strainflow.data.paths import DataRoot, default_data_root2  # noqa: E402
from strainflow.twod.geometry import (RES, closest_points_on_mesh,  # noqa: E402
                                      curvature_maps, face_normals,
                                      height_map, sample_operator,
                                      sample_weights,
                                      splat_operator)

LAM = 1e-4


def laplacian(res: int):
    I = sp.identity(res)
    D = sp.diags([-1, 1], [0, 1], shape=(res - 1, res))
    Dx, Dy = sp.kron(I, D), sp.kron(D, I)
    return (Dx.T @ Dx + Dy.T @ Dy).tocsc()


def build_family(args_tuple):
    root, kind, fam, out_root, max_sims = args_tuple
    from scipy.sparse.linalg import factorized

    dr = DataRoot(Path(root), kind)
    out = Path(out_root) / fam
    if (out / "img.npy").exists() and (out / "sims.npz").exists():
        return fam, "exists"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    z = np.load(dr.encoding_path(fam, "mean_curvature"))
    v = z["source_vertices"].astype(np.float64)
    f = z["source_faces"].astype(np.int64)
    c = z["voxel_centers"].astype(np.float64)
    N = len(c)
    q, fid = closest_points_on_mesh(c, v, f)
    nz_vox = np.abs(face_normals(v, f)[fid, 2])
    dist = np.linalg.norm(q - c, axis=1)
    u = q[:, :2]
    H, inside, n_overlap = height_map(v, f, RES)
    Km, Kg, nz_img = curvature_maps(H, RES)
    P, n_drop = splat_operator(u, RES)
    S = sample_operator(u, RES)
    samp_idx, samp_w = sample_weights(u, RES)
    samp_idx, samp_w = samp_idx.astype(np.int32), samp_w.astype(np.float32)
    np.savez(out / "geom.npz", H=H.astype(np.float32), Km=Km.astype(np.float32),
             Kg=Kg.astype(np.float32), nz_img=nz_img.astype(np.float32),
             inside=inside, u=u.astype(np.float32), nz_vox=nz_vox.astype(np.float32),
             dist_vox=dist.astype(np.float32), samp_idx=samp_idx, samp_w=samp_w,
             n_dropped=n_drop, n_overlap=n_overlap,
             centers=c.astype(np.float32))

    csv = __import__("pandas").read_csv(dr.simulations_csv(fam))
    if max_sims:
        csv = csv.iloc[:max_sims]
    n = len(csv)
    solve = factorized((S.T @ S + LAM * laplacian(RES)).tocsc())
    St = S.T.tocsr()
    img = np.lib.format.open_memmap(out / "img.npy.tmp", mode="w+",
                                    dtype=np.float16, shape=(n, 2, RES, RES))
    Y = np.zeros((n, N, 2), np.float32)
    M = np.zeros((n, N), bool)
    rt_lin = np.zeros((n, N, 2), np.float16)
    rt_ls = np.zeros((n, N, 2), np.float16)
    for i, sid in enumerate(csv["index"].to_numpy()):
        a = np.load(dr.label_npz(int(sid)))
        y = np.stack([a["major_strain_beforeSB"], a["minor_strain_beforeSB"]], 1)
        y = y.astype(np.float64)
        if len(y) != N:
            raise ValueError(f"{fam}/{sid}: {len(y)} label voxels vs {N}")
        m = np.isfinite(y).all(1)
        y0 = np.nan_to_num(y)
        num = P @ (y0 * m[:, None])
        den = P @ m.astype(np.float64)
        lin = np.where(den[:, None] > 1e-6, num / np.maximum(den[:, None], 1e-6), 0.0)
        rt_lin[i] = np.abs(S @ lin - y0)
        yf = np.where(m[:, None], y0, S @ lin)
        I = np.stack([solve(St @ yf[:, k]) for k in range(2)], 0)
        rt_ls[i] = np.abs(S @ I.T - y0)
        img[i] = I.reshape(2, RES, RES).astype(np.float16)
        Y[i] = y0
        M[i] = m
    img.flush()
    del img
    np.savez(out / "sims.npz", sim_id=csv["index"].to_numpy(),
             split=csv["split"].to_numpy().astype(str),
             theta_raw=csv[list(THETA_COLS)].to_numpy(np.float64),
             y=Y, m=M, rt_lin_abs=rt_lin, rt_ls_abs=rt_ls)
    os.replace(out / "img.npy.tmp", out / "img.npy")
    return fam, f"n={n} N={N} dropped={n_drop} overlap={n_overlap} {time.time() - t0:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="TRELLIS-2 dataset root")
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--out", default="runs/R_2d_data")
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--max-sims", type=int, default=0, help="debug")
    args = ap.parse_args()
    dr = DataRoot(Path(args.root), "trellis2") if args.root else default_data_root2()
    fams = args.families or dr.families()
    jobs = [(str(dr.root), dr.kind, fm, args.out, args.max_sims) for fm in fams]
    # biggest families first
    sizes = {fm: len(__import__("pandas").read_csv(dr.simulations_csv(fm))) for fm in fams}
    jobs.sort(key=lambda j: -sizes[j[2]])
    from multiprocessing import Pool

    with Pool(min(args.workers, len(jobs))) as pool:
        for fam, msg in pool.imap_unordered(build_family, jobs):
            print(f"{fam:<28s} {msg}", flush=True)


if __name__ == "__main__":
    main()
