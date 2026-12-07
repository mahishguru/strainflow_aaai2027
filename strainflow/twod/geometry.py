"""2D height-field encoding of the deep-drawing tools (top-view baselines of the geometry-shift table).

Frame: the TRELLIS-2 normalized frame, identical to `voxel_centers`
(x, y in [-0.5, 0.5], z = height axis; source_vertices already live in it).
Image convention: img[row, col] with row <-> y, col <-> x; pixel (r, c) has
centre (x, y) = (-0.5 + (c + 0.5) / R, -0.5 + (r + 0.5) / R).

Per family we build
  * static input channels (H, mean curvature, gaussian curvature, |n_z|, mask)
  * u_k: the xy of the closest mesh point of every voxel k (the "projected"
    position of the voxel in the top view) + the mesh |n_z| there
  * a splat operator P (R*R x N, sparse): piecewise-linear interpolation of
    voxel values over the Delaunay triangulation of the u_k (target images)
  * a sample operator S (N x R*R, sparse): bilinear sampling at u_k (inverse
    map; predictions are scored on the original voxels).

Steep walls: voxels stacked in one 64^3 column are separated in u by their
closest-point xy, so a wall of ~9 voxel layers spans only a few pixels at
R = 256. Voxels whose u coincide (closer than qhull's tolerance) are dropped
from the triangulation by qhull; they still receive a value through S. Both
effects are measured by the round-trip error S @ P @ y - y on ground truth.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter
from scipy.spatial import Delaunay

RES = 256


def pixel_centers(res: int = RES) -> tuple[np.ndarray, np.ndarray]:
    c = -0.5 + (np.arange(res) + 0.5) / res
    X, Y = np.meshgrid(c, c)  # X[r, c] = x(c), Y[r, c] = y(r)
    return X, Y


def face_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-30)


def closest_points_on_mesh(p: np.ndarray, v: np.ndarray, f: np.ndarray,
                           chunk: int = 128, k_cand: int = 64):
    """Exact closest point of each p on a triangle mesh (Ericson, RTCD 5.1.5).

    Candidates: the k_cand triangles whose centroids are nearest to p
    (triangles are small relative to a voxel, so this is exact in practice;
    we also verify against brute force in the build script on one family).
    Returns (closest_xyz (P,3), face_index (P,))."""
    from scipy.spatial import cKDTree

    A, B, C = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cent = (A + B + C) / 3.0
    _, cand = cKDTree(cent).query(p, k=min(k_cand, len(f)))
    out = np.zeros_like(p)
    fid = np.zeros(len(p), dtype=np.int64)
    for s in range(0, len(p), chunk):
        idx = cand[s:s + chunk]                      # (c, K)
        P = p[s:s + chunk, None, :]                   # (c, 1, 3)
        q = _closest_pt_tri(P, A[idx], B[idx], C[idx])  # (c, K, 3)
        d = ((q - P) ** 2).sum(-1)
        j = d.argmin(1)
        out[s:s + chunk] = q[np.arange(len(j)), j]
        fid[s:s + chunk] = idx[np.arange(len(j)), j]
    return out, fid


def _closest_pt_tri(p, a, b, c):
    """Vectorized closest point on triangle(s) abc to p; broadcasting arrays."""
    ab, ac, ap = b - a, c - a, p - a
    d1 = (ab * ap).sum(-1); d2 = (ac * ap).sum(-1)
    bp = p - b
    d3 = (ab * bp).sum(-1); d4 = (ac * bp).sum(-1)
    cp = p - c
    d5 = (ab * cp).sum(-1); d6 = (ac * cp).sum(-1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    eps = 1e-30
    # interior default
    denom = 1.0 / np.where(np.abs(va + vb + vc) < eps, eps, va + vb + vc)
    v_ = vb * denom; w_ = vc * denom
    res = a + ab * v_[..., None] + ac * w_[..., None]
    # edge bc
    w_bc = (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) < eps, eps,
                                (d4 - d3) + (d5 - d6))
    m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    res = np.where(m[..., None], b + (c - b) * w_bc[..., None], res)
    # edge ac
    w_ac = d2 / np.where(np.abs(d2 - d6) < eps, eps, d2 - d6)
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    res = np.where(m[..., None], a + ac * w_ac[..., None], res)
    # edge ab
    v_ab = d1 / np.where(np.abs(d1 - d3) < eps, eps, d1 - d3)
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    res = np.where(m[..., None], a + ab * v_ab[..., None], res)
    # vertices
    res = np.where(((d6 >= 0) & (d5 <= d6))[..., None], c + 0 * res, res)
    res = np.where(((d3 >= 0) & (d4 <= d3))[..., None], b + 0 * res, res)
    res = np.where(((d1 <= 0) & (d2 <= 0))[..., None], a + 0 * res, res)
    return res


def height_map(v: np.ndarray, f: np.ndarray, res: int = RES):
    """Top-view height H(x, y) of the tool mesh by exact rasterization
    (barycentric interpolation inside each triangle's xy footprint).
    Returns (H, inside, n_overlap): inside=False where no triangle covers the
    pixel (H filled with the nearest covered value); n_overlap = pixels hit
    by >1 triangle with |dz| > 1e-4 (0 for a strict height field)."""
    from scipy.ndimage import distance_transform_edt

    H = np.full((res, res), np.nan)
    hits = np.zeros((res, res), np.int32)
    n_overlap = 0
    tri = v[f]                                         # (F, 3, 3)
    lo = np.floor((tri[:, :, :2].min(1) + 0.5) * res - 0.5).astype(int)
    hi = np.ceil((tri[:, :, :2].max(1) + 0.5) * res - 0.5).astype(int)
    lo = lo.clip(0, res - 1); hi = hi.clip(0, res - 1)
    for t in range(len(f)):
        (c0, r0), (c1, r1) = lo[t], hi[t]
        cc, rr = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
        px = -0.5 + (cc + 0.5) / res; py = -0.5 + (rr + 0.5) / res
        a, b, c = tri[t]
        det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(det) < 1e-18:
            continue
        l1 = ((b[1] - c[1]) * (px - c[0]) + (c[0] - b[0]) * (py - c[1])) / det
        l2 = ((c[1] - a[1]) * (px - c[0]) + (a[0] - c[0]) * (py - c[1])) / det
        l3 = 1 - l1 - l2
        m = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
        if not m.any():
            continue
        z = l1 * a[2] + l2 * b[2] + l3 * c[2]
        r_, c_ = rr[m], cc[m]
        old = H[r_, c_]
        n_overlap += int((np.isfinite(old) & (np.abs(old - z[m]) > 1e-4)).sum())
        H[r_, c_] = np.where(np.isfinite(old), np.maximum(old, z[m]), z[m])
        hits[r_, c_] += 1
    inside = np.isfinite(H)
    if not inside.all():
        _, (ri, ci) = distance_transform_edt(~inside, return_indices=True)
        H = H[ri, ci]
    return H, inside, n_overlap


def curvature_maps(H: np.ndarray, res: int = RES, smooth_px: float = 1.0):
    """Mean / gaussian curvature and |n_z| of the graph z = H(x, y)."""
    h = 1.0 / res
    Hs = gaussian_filter(H, smooth_px, mode="nearest") if smooth_px > 0 else H
    Hy, Hx = np.gradient(Hs, h)
    Hxy, Hxx = np.gradient(Hx, h)
    Hyy, _ = np.gradient(Hy, h)
    g = 1.0 + Hx ** 2 + Hy ** 2
    Km = ((1 + Hy ** 2) * Hxx - 2 * Hx * Hy * Hxy + (1 + Hx ** 2) * Hyy) / (2 * g ** 1.5)
    Kg = (Hxx * Hyy - Hxy ** 2) / g ** 2
    nz = 1.0 / np.sqrt(g)
    return Km, Kg, nz


def splat_operator(u: np.ndarray, res: int = RES):
    """Sparse P (res*res, N): linear interpolation of voxel values at the
    pixel centres over the Delaunay triangulation of the projected xy u.
    Pixels outside the convex hull get an all-zero row. Returns (P, n_dropped)
    where n_dropped = voxels qhull merged as coincident (no own vertex)."""
    tri = Delaunay(u)
    X, Y = pixel_centers(res)
    q = np.stack([X.ravel(), Y.ravel()], 1)
    s = tri.find_simplex(q)
    ok = s >= 0
    T = tri.transform[s[ok]]                       # (M, 3, 2)
    b = np.einsum("mij,mj->mi", T[:, :2], q[ok] - T[:, 2])
    w = np.concatenate([b, 1 - b.sum(1, keepdims=True)], 1).clip(0, 1)
    w /= w.sum(1, keepdims=True)
    verts = tri.simplices[s[ok]]                   # (M, 3)
    rows = np.repeat(np.nonzero(ok)[0], 3)
    P = sp.csr_matrix((w.ravel(), (rows, verts.ravel())),
                      shape=(res * res, len(u)))
    used = np.zeros(len(u), bool)
    used[np.unique(tri.simplices)] = True
    return P, int((~used).sum())


def sample_weights(u: np.ndarray, res: int = RES):
    """Bilinear sampling at xy = u (pixel-centre convention, border clamp;
    equals F.grid_sample(align_corners=False, padding_mode='border') at 2u).
    Returns flat pixel indices (N, 4) int64 and weights (N, 4)."""
    fx = ((u[:, 0] + 0.5) * res - 0.5).clip(0, res - 1)
    fy = ((u[:, 1] + 0.5) * res - 0.5).clip(0, res - 1)
    x0 = np.floor(fx).astype(np.int64).clip(0, res - 2)
    y0 = np.floor(fy).astype(np.int64).clip(0, res - 2)
    tx, ty = fx - x0, fy - y0
    idx = np.stack([y0 * res + x0, y0 * res + x0 + 1,
                    (y0 + 1) * res + x0, (y0 + 1) * res + x0 + 1], 1)
    w = np.stack([(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty], 1)
    return idx, w


def sample_operator(u: np.ndarray, res: int = RES):
    """Sparse S (N, res*res) built from sample_weights."""
    idx, w = sample_weights(u, res)
    rows = np.repeat(np.arange(len(u)), 4)
    return sp.csr_matrix((w.ravel(), (rows, idx.ravel())), shape=(len(u), res * res))


def family_descriptor(family: str) -> dict:
    """Parametric descriptor parsed from the family name (Meyer-Mohr vector):
    shape class one-hot, corner radius cr, wall angle wa, base radius br
    (0 if absent)."""
    parts = family.split("_")
    d = {"shape": parts[0], "cr": 0.0, "wa": 0.0, "br": 0.0}
    for p in parts[1:]:
        for key in ("cr", "wa", "br"):
            if p.startswith(key):
                d[key] = float(p[len(key):])
    return d


SHAPES = ("concave", "convex", "rectangular")


def descriptor_vector(family: str) -> np.ndarray:
    """Raw Meyer-Mohr-style geometry block (Meyer & Mohr 2025):
    shape one-hot (3), cr, wa, br (0 if absent), has_br flag. Raises KeyError
    for a geometry outside the parametric family space."""
    d = family_descriptor(family)
    if d["shape"] not in SHAPES:
        raise KeyError(f"{family}: shape class outside the parametric space {SHAPES}")
    oh = [1.0 if d["shape"] == s else 0.0 for s in SHAPES]
    return np.array(oh + [d["cr"], d["wa"], d["br"], float(d["br"] > 0)], dtype=np.float32)
