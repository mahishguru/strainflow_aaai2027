#!/usr/bin/env python
"""E8 (CPU): 64x64 target images for the Meyer-Mohr literal resolution.

Same least-squares splat as R_2d_build.py, solved directly on the 64 px grid:
I64 = argmin |S64 I - y_f|^2 + lam |grad I|^2, with y_f = GT on valid voxels
and the 256-px LS image sampled at invalid (no-contact) voxels. (4x4 average
pooling of the 256 images loses far more: see stats_rt64.json.)
Writes runs/R_2d_data/<fam>/img64.npy (n, 2, 64, 64) f32.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from R_2d_build import LAM, laplacian  # noqa: E402
from strainflow.twod.geometry import RES, sample_operator  # noqa: E402

LOW = 64


def one(fam_dir: str):
    from scipy.sparse.linalg import factorized

    d = Path(fam_dir)
    if (d / "img64.npy").exists():
        return d.name, "exists"
    g = np.load(d / "geom.npz")
    s = np.load(d / "sims.npz")
    u = g["u"].astype(np.float64)
    S64 = sample_operator(u, LOW)
    S256 = sample_operator(u, RES)
    solve = factorized((S64.T @ S64 + LAM * laplacian(LOW)).tocsc())
    St = S64.T.tocsr()
    img = np.load(d / "img.npy", mmap_mode="r")
    y, m = s["y"].astype(np.float64), s["m"]
    n = len(y)
    out = np.zeros((n, 2, LOW, LOW), np.float32)
    for i in range(n):
        I256 = np.asarray(img[i]).astype(np.float64).reshape(2, -1)
        fill = (S256 @ I256.T)
        yf = np.where(m[i][:, None], y[i], fill)
        out[i] = np.stack([solve(St @ yf[:, k]) for k in range(2)]).reshape(2, LOW, LOW)
    np.save(d / "img64.npy.tmp.npy", out)
    os.replace(d / "img64.npy.tmp.npy", d / "img64.npy")
    return d.name, f"n={n}"


def main():
    root = Path("runs/R_2d_data")
    dirs = sorted(str(p) for p in root.iterdir() if (p / "img.npy").exists())
    from multiprocessing import Pool

    with Pool(18) as pool:
        for name, msg in pool.imap_unordered(one, dirs):
            print(name, msg, flush=True)


if __name__ == "__main__":
    main()
