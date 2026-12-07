#!/usr/bin/env python
"""E11 ShapeNet-Car: extract the surface mesh + pressure of every car into a
compact npz (one per car), plus the per-cell terms needed for the drag
coefficient, replicating Transolver's Car-Design-ShapeNetCar code
(thuml/Transolver: dataset/dataset.py get_normal, utils/drag_coefficient.py).

Split = Transolver fold_id=0: param0 (100 cars) = test, param1..8 (789) = train.

Output <out>/<param>__<id>.npz (and <out>_full/<same>.npz with the official
Transolver x=[pos,sdf,normal], y=[velo,press], surf mask over volume+surface points) with
  verts (N,3) f32, quads (M,4) i32, press (N,) f32, normal (N,3) f32
  (Transolver point normals), velo_surf (N,3) f32,
  cell_area (M,), cell_nz (M,), frontal_A, shear_term, cd_gt
  (Cd(p) = 2/(nu^2 A rho) * (-sum(p_cell*area*nz) + shear_term),
   p_cell = mean of the quad's 4 point pressures = vtkPointDataToCellData).

Usage: python R_E11_prep_cars.py <training_data_dir> <out_dir> [--workers 32]
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def _load(fn):
    import vtk
    r = vtk.vtkUnstructuredGridReader()
    r.SetFileName(fn)
    r.Update()
    return r.GetOutput()


def _poly(ug):
    import vtk
    f = vtk.vtkDataSetSurfaceFilter()
    f.SetInputData(ug)
    f.Update()
    return f.GetOutput()


def get_normal_transolver(ug):
    """Verbatim logic of Transolver dataset.get_normal (point normals)."""
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    poly = _poly(ug)
    nf = vtk.vtkPolyDataNormals()
    nf.SetInputData(poly)
    nf.SetAutoOrientNormals(1)
    nf.SetConsistency(1)
    nf.SetComputeCellNormals(1)
    nf.SetComputePointNormals(0)
    nf.Update()
    ug.GetCellData().SetNormals(nf.GetOutput().GetCellData().GetNormals())
    c2p = vtk.vtkCellDataToPointData()
    c2p.SetInputData(ug)
    c2p.Update()
    normal = vtk_to_numpy(c2p.GetOutput().GetPointData().GetNormals()).astype(np.double)
    normal /= (np.max(np.abs(normal), axis=1, keepdims=True) + 1e-8)
    normal /= (np.linalg.norm(normal, axis=1, keepdims=True) + 1e-8)
    return normal


def cell_normals_drag(ug):
    """drag_coefficient.get_normal: cell normals of the surface poly data."""
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    poly = _poly(ug)
    nf = vtk.vtkPolyDataNormals()
    nf.SetInputData(poly)
    nf.SetAutoOrientNormals(1)
    nf.SetConsistency(1)
    nf.SetComputeCellNormals(1)
    nf.SetComputePointNormals(0)
    nf.Update()
    return vtk_to_numpy(nf.GetOutput().GetCellData().GetNormals())


def poly_quads(ug):
    """Quads of the surface poly data, in the cell order used for drag."""
    import vtk
    poly = _poly(ug)
    cells = poly.GetPolys()
    cells.InitTraversal()
    idl = vtk.vtkIdList()
    quads = []
    while cells.GetNextCell(idl):
        if idl.GetNumberOfIds() == 4:
            quads.append([idl.GetId(k) for k in range(4)])
    from vtk.util.numpy_support import vtk_to_numpy
    pts = vtk_to_numpy(poly.GetPoints().GetData())
    return np.asarray(quads, np.int64), pts


def process(args):
    root, rel, out_dir = args
    from scipy.spatial import ConvexHull
    from vtk.util.numpy_support import vtk_to_numpy
    out = Path(out_dir) / (rel.replace("/", "__") + ".npz")
    if out.exists():
        return rel, "skip"
    fp = os.path.join(root, rel, "quadpress_smpl.vtk")
    fv = os.path.join(root, rel, "hexvelo_smpl.vtk")
    if not (os.path.exists(fp) and os.path.exists(fv)):
        return rel, "missing"
    ugp = _load(fp)
    ugv = _load(fv)
    press = vtk_to_numpy(ugp.GetPointData().GetScalars()).astype(np.float64).reshape(-1)
    pts = vtk_to_numpy(ugp.GetPoints().GetData()).astype(np.float64)
    velo = vtk_to_numpy(ugv.GetPointData().GetVectors())
    pv = vtk_to_numpy(ugv.GetPoints().GetData())
    vd = {tuple(p): velo[i] for i, p in enumerate(pv)}
    velo_surf = np.array([vd[tuple(p)] if tuple(p) in vd else np.zeros(3) for p in pts.astype(pv.dtype)])
    normal = get_normal_transolver(_load(fp))

    # drag terms (utils/drag_coefficient.py)
    cells = vtk_to_numpy(ugp.GetCells().GetData()).reshape(-1, 5)[:, 1:]
    ugd = _load(fp)
    nz = cell_normals_drag(ugd)[:, -1]
    q_poly, ppts = poly_quads(ugd)
    # vtkDataSetSurfaceFilter drops points not used by any cell (renumbering);
    # cells keep their order, so use the grid's own quads on the grid points
    # (same geometry and same point data as the poly cells used upstream).
    q = cells.astype(np.int64)
    assert len(q_poly) == len(q) == len(nz), (len(q_poly), len(q), len(nz))
    assert np.allclose(ppts[q_poly], pts[q]), "poly cell order differs from grid cell order"
    ppts = pts
    p1, p2, p3, p4 = (ppts[q[:, k]] for k in range(4))
    area = 0.5 * (np.linalg.norm(np.cross(p2 - p1, p3 - p1), axis=1)
                  + np.linalg.norm(np.cross(p3 - p1, p4 - p1), axis=1))
    A = ConvexHull(pts[:, :2]).volume
    u = velo_surf
    u1, u2, u3, u4 = (u[q[:, k]] for k in range(4))
    du_dx = (u2 - u1 + u3 - u4) / (np.linalg.norm(p2 - p1 + p3 - p4, axis=1) + 1e-8)[:, None]
    du_dy = (u3 - u1 + u4 - u2) / (np.linalg.norm(p3 - p1 + p4 - p2, axis=1) + 1e-8)[:, None]
    du_dz = (u4 - u1 + u2 - u3) / (np.linalg.norm(p4 - p1 + p2 - p3, axis=1) + 1e-8)[:, None]
    grad_u = du_dx + du_dy + du_dz
    shear = -np.dot(grad_u[:, -1] * area, nz) * 1.8e-5
    nu, rho = 72 / 3.6, 0.3
    p_cell = press[q].mean(1)
    cd_gt = 2 / (nu ** 2 * A * rho) * np.sum(-np.dot(p_cell * area, nz) + shear)

    # official Transolver full input (dataset.get_datalist, raw/unnormalized):
    # exterior volume points + surface points, x = [pos, sdf, normal], y = [velo, press]
    from sklearn.neighbors import NearestNeighbors
    nbrs = NearestNeighbors(n_neighbors=1).fit(pts.astype(pv.dtype))
    dists, ind = nbrs.kneighbors(pv)
    neis = pts.astype(pv.dtype)[ind[:, 0]]
    normal_velo = (pv - neis) / (dists + 1e-8)
    sdf_velo = dists.reshape(-1)
    surface = {tuple(p) for p in pts.astype(pv.dtype)}
    ext = np.array([i for i, p in enumerate(pv) if tuple(p) not in surface], dtype=np.int64)
    x_ext = np.c_[pv[ext], sdf_velo[ext], normal_velo[ext]]
    y_ext = np.c_[velo[ext], np.zeros(len(ext))]
    x_surf = np.c_[pts, np.zeros(len(pts)), normal]
    y_surf = np.c_[velo_surf, press]
    np.savez_compressed(Path(out_dir + "_full") / out.name,
                        x=np.concatenate([x_ext, x_surf]).astype(np.float32),
                        y=np.concatenate([y_ext, y_surf]).astype(np.float32),
                        surf=np.concatenate([np.zeros(len(ext), bool), np.ones(len(pts), bool)]))

    np.savez_compressed(
        out, verts=pts.astype(np.float32), quads=cells.astype(np.int32),
        used=np.isin(np.arange(len(pts)), cells),
        drag_quads=q.astype(np.int32), press=press.astype(np.float32),
        normal=normal.astype(np.float32), velo_surf=velo_surf.astype(np.float32),
        cell_area=area, cell_nz=nz.astype(np.float64), frontal_A=A,
        shear_term=shear, cd_gt=cd_gt, rel=rel)
    return rel, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    Path(a.out.rstrip("/") + "_full").mkdir(parents=True, exist_ok=True)
    a.out = a.out.rstrip("/")
    rels = []
    for i in range(9):
        fold = f"param{i}"
        for f in sorted(os.listdir(os.path.join(a.root, fold))):
            if os.path.isdir(os.path.join(a.root, fold, f)):
                rels.append(f"{fold}/{f}")
    print(f"{len(rels)} sample dirs", flush=True)
    if a.limit:
        rels = rels[: a.limit]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(process, [(a.root, r, a.out) for r in rels]))
    from collections import Counter
    print(Counter(s for _, s in res))
    for r, s in res:
        if s not in ("ok", "skip"):
            print(r, s)
    with open(Path(a.out) / "index.txt", "w") as f:
        for r, s in res:
            if s in ("ok", "skip"):
                f.write(f"{r}\t{'test' if r.startswith('param0/') else 'train'}\n")


if __name__ == "__main__":
    sys.exit(main())
