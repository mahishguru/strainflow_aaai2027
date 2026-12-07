"""E7: how far out of distribution is each held-out geometry?

Per query family (held-out: T1, V, optional cross-die T2/T3) and, as an
in-distribution reference, per TRAINING family under a leave-sibling-group-out
view (the family and its br-siblings are removed from the pool), we compute

  latent (SLAT-1 24ch, SLAT-2 128ch; per-channel standardized with POOL stats):
    knn_med / knn_p90 : per-token 1-NN Euclidean distance to the pooled tokens
                        of the pool families (exact, no subsampling needed)
    frac_p99          : fraction of query tokens whose 1-NN distance exceeds the
                        P99 of the reference (training, leave-sibling-group-out)
                        1-NN distances
    maha_mean         : Mahalanobis distance of the family mean token from the
                        pool token distribution (pool token covariance + ridge)
    lat_chamfer_nn    : symmetric token-set Chamfer (mean 1-NN, both ways) to the
                        nearest single pool family, and that family's name
  encoder-free (source surface mesh + voxel curvature descriptors from the dataset):
    chamfer_nn_mm     : symmetric Chamfer (mean NN, mm) between area-uniform surface
                        samples of the normalized source surface meshes, to the nearest pool
                        family
    w1_curv_nn        : mean over {mean curv, gaussian curv, shape index} of the
                        Wasserstein-1 between per-voxel descriptor distributions,
                        each divided by the pooled training std of that descriptor,
                        to the nearest pool family (and to the pooled training set)

Every metric of a held-out family is then expressed as ratio to the median of
the reference values, and as a percentile rank among the reference values.

Usage (from the repo root):
  python scripts/R_dist_compute.py --out results/distances.json
  # cross-die test families in a separate Trellis2-style root:
  ... --extra-root2 /path/Trellis2_like --extra-families crossdie_A crossdie_B \
      [--extra-root1 /path/Trellis1_like]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wasserstein_distance

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strainflow.data.dataset import load_family_inputs  # noqa: E402
from strainflow.data.paths import SCALAR_FIELDS, DataRoot, default_data_root, default_data_root2  # noqa: E402

T1 = ["concave_cr150_wa30"]
V = ["convex_cr100_br5_wa30", "convex_cr100_br10_wa30",
     "rectangular_cr30_br5_wa30", "rectangular_cr30_br10_wa30"]


def parse_family(name: str) -> dict:
    m = re.match(r"^([a-z]+)_cr(\d+)(?:_br(\d+))?_wa(\d+)$", name)
    if not m:
        return {"shape": name, "cr": None, "br": None, "wa": None}
    return {"shape": m.group(1), "cr": int(m.group(2)),
            "br": int(m.group(3)) if m.group(3) else None, "wa": int(m.group(4))}


def sibling_key(name: str) -> str:
    p = parse_family(name)
    if p["cr"] is None:
        return name
    return f"{p['shape']}_cr{p['cr']}_wa{p['wa']}"


# ----------------------------------------------------------------- loading
class Fam:
    def __init__(self, name, root1: DataRoot | None, root2: DataRoot | None):
        self.name = name
        self.slat1 = load_family_inputs(root1, name).latents if root1 else None
        self.slat2 = None
        self.mesh = None
        self.scalars = {}
        if root2 is not None:
            self.slat2 = load_family_inputs(root2, name).latents
            z = np.load(root2.encoding_path(name, SCALAR_FIELDS[0]), allow_pickle=False)
            self.mesh = (z["source_vertices"].astype(np.float64), z["source_faces"].astype(np.int64))
            self.norm_scale = float(z["normalization_scale"])
            for sf in SCALAR_FIELDS:
                zz = np.load(root2.encoding_path(name, sf), allow_pickle=False)
                self.scalars[sf] = zz["scalar"].astype(np.float64)
        self.surf = None

    N_SURF = 300000

    def surface_points(self, n=None, seed=0):
        n = n or Fam.N_SURF
        if seed != 0 or (self.surf is None and self.mesh is not None):
            v, f = self.mesh
            tri = v[f]
            area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(f), size=n, p=area / area.sum())
            r1, r2 = rng.random(n), rng.random(n)
            s = np.sqrt(r1)
            w0, w1, w2 = 1 - s, s * (1 - r2), s * r2
            t = tri[idx]
            pts = w0[:, None] * t[:, 0] + w1[:, None] * t[:, 1] + w2[:, None] * t[:, 2]
            if seed != 0:
                return pts
            self.surf = pts
        return self.surf


# ----------------------------------------------------------------- helpers
def nn_dist(q: torch.Tensor, p: torch.Tensor, chunk=4096) -> torch.Tensor:
    """Exact 1-NN Euclidean distance of each row of q to rows of p."""
    p2 = (p * p).sum(1)
    out = []
    for i in range(0, len(q), chunk):
        qc = q[i:i + chunk]
        d2 = (qc * qc).sum(1, keepdim=True) + p2[None] - 2 * qc @ p.T
        out.append(d2.clamp_min(0).min(1).values.sqrt())
    return torch.cat(out)


def latent_metrics(q: np.ndarray, pool: list[np.ndarray], pool_names: list[str]):
    P = np.concatenate(pool, 0).astype(np.float64)
    mu, sd = P.mean(0), P.std(0) + 1e-8
    Pz = (P - mu) / sd
    qz = (q.astype(np.float64) - mu) / sd
    tq = torch.from_numpy(qz).float()
    tP = torch.from_numpy(Pz).float()
    d = nn_dist(tq, tP).numpy().astype(np.float64)
    # Mahalanobis of the family mean token w.r.t. pool token distribution
    C = np.cov(Pz, rowvar=False)
    C = C + 1e-3 * np.trace(C) / C.shape[0] * np.eye(C.shape[0])
    m = qz.mean(0)  # pool mean is 0 after standardization
    maha = float(np.sqrt(m @ np.linalg.solve(C, m)))
    # symmetric token-set Chamfer to each single pool family
    off = np.cumsum([0] + [len(x) for x in pool])
    ch = {}
    for j, nm in enumerate(pool_names):
        fz = tP[off[j]:off[j + 1]]
        ch[nm] = float(0.5 * (nn_dist(tq, fz).mean() + nn_dist(fz, tq).mean()))
    nn_fam = min(ch, key=ch.get)
    return {"knn": d, "knn_med": float(np.median(d)), "knn_p90": float(np.percentile(d, 90)),
            "knn_mean": float(d.mean()), "maha_mean": maha,
            "lat_chamfer_nn": ch[nn_fam], "lat_nn_family": nn_fam, "lat_chamfer_all": ch}


def chamfer_mm(a: np.ndarray, b: np.ndarray, mm_per_unit: float):
    """(symmetric mean-NN Chamfer, symmetric P95 'robust Hausdorff') in mm."""
    from scipy.spatial import cKDTree
    da = cKDTree(b).query(a, workers=-1)[0] * mm_per_unit
    db = cKDTree(a).query(b, workers=-1)[0] * mm_per_unit
    return float(0.5 * (da.mean() + db.mean())), float(max(np.percentile(da, 95), np.percentile(db, 95)))


def geom_metrics(q: Fam, pool: list[Fam], train_sd: dict):
    out = {}
    if q.mesh is None:
        return out
    # mm at the TRAINING normalization scale (all 18 shipped families share 1/scale = 210 mm);
    # a cross-die tool with a different scale is compared in the normalized frame the encoder sees
    mmpu = 1.0 / float(np.median([f.norm_scale for f in pool]))
    out["norm_scale_ratio_to_pool"] = float(q.norm_scale / (1.0 / mmpu))
    both = {f.name: chamfer_mm(q.surface_points(), f.surface_points(), mmpu) for f in pool}
    ch = {k: v[0] for k, v in both.items()}
    h95 = {k: v[1] for k, v in both.items()}
    nn = min(ch, key=ch.get)
    nnh = min(h95, key=h95.get)
    out.update(chamfer_nn_mm=ch[nn], chamfer_nn_family=nn, chamfer_all=ch,
               haus95_nn_mm=h95[nnh], haus95_nn_family=nnh, haus95_all=h95)
    # one-sided coverage of the query surface by the UNION of pool source surfaces
    from scipy.spatial import cKDTree
    U = np.concatenate([f.surface_points() for f in pool])
    du = cKDTree(U).query(q.surface_points(), workers=-1)[0] * mmpu
    out.update(union_p95_mm=float(np.percentile(du, 95)), union_max_mm=float(du.max()),
               union_frac_gt1mm=float((du > 1.0).mean()), union_frac_gt2mm=float((du > 2.0).mean()))
    w = {}
    for f in pool:
        w[f.name] = float(np.mean([wasserstein_distance(q.scalars[s], f.scalars[s]) / train_sd[s]
                                   for s in SCALAR_FIELDS]))
    nnw = min(w, key=w.get)
    out.update(w1_curv_nn=w[nnw], w1_curv_nn_family=nnw, w1_curv_all=w)
    pooled = {s: np.concatenate([f.scalars[s] for f in pool]) for s in SCALAR_FIELDS}
    per = {s: float(wasserstein_distance(q.scalars[s], pooled[s]) / train_sd[s]) for s in SCALAR_FIELDS}
    out.update(w1_curv_pooled=float(np.mean(list(per.values()))), w1_curv_pooled_per=per)
    return out


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root1", default=None, help="Trellis1-style root (default: dataset)")
    ap.add_argument("--root2", default=None, help="Trellis2-style root (default: dataset)")
    ap.add_argument("--heldout", nargs="*", default=T1 + V,
                    help="families excluded from training (protocol H); also queried")
    ap.add_argument("--extra-root1", default=None)
    ap.add_argument("--extra-root2", default=None)
    ap.add_argument("--extra-families", nargs="*", default=[],
                    help="test families found in the extra roots (e.g. cross-die T2 T3)")
    ap.add_argument("--ref-mode", default="lsgo", choices=["lsgo", "lofo"],
                    help="reference pool for training families: leave sibling group out "
                         "(default) or leave one family out")
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--n-surf", type=int, default=300000, help="surface samples per source mesh")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    Fam.N_SURF = a.n_surf

    r1 = DataRoot(Path(a.root1)) if a.root1 else default_data_root()
    r2 = DataRoot(Path(a.root2), kind="trellis2") if a.root2 else default_data_root2()
    all_fams = r2.families()
    train = [f for f in all_fams if f not in a.heldout]
    held = [f for f in a.heldout if f in all_fams]
    t0 = time.time()
    fams = {f: Fam(f, r1, r2) for f in all_fams}
    e1 = DataRoot(Path(a.extra_root1)) if a.extra_root1 else None
    e2 = DataRoot(Path(a.extra_root2), kind="trellis2") if a.extra_root2 else None
    for f in a.extra_families:
        fams[f] = Fam(f, e1 if (e1 and (e1.input_dir / f).is_dir()) else None,
                      e2 if (e2 and (e2.input_dir / f).is_dir()) else None)
    print(f"loaded {len(fams)} families in {time.time() - t0:.1f}s; train={len(train)}", flush=True)

    # sampling noise floor of the mesh distances: same mesh, two independent samplings
    floor = {f: chamfer_mm(fams[f].surface_points(), fams[f].surface_points(seed=1), 1.0 / fams[f].norm_scale)
             for f in train}
    floor_stats = {"chamfer_mm_median": float(np.median([v[0] for v in floor.values()])),
                   "haus95_mm_median": float(np.median([v[1] for v in floor.values()]))}
    print("mesh sampling floor:", floor_stats, flush=True)
    train_sd = {s: float(np.concatenate([fams[f].scalars[s] for f in train]).std()) for s in SCALAR_FIELDS}

    def pool_for(f):
        if f in train:
            if a.ref_mode == "lofo":
                return [g for g in train if g != f]
            return [g for g in train if sibling_key(g) != sibling_key(f)]
        return train

    rows = {}
    queries = [(f, "train_ref") for f in train] + [(f, "heldout") for f in held] + \
              [(f, "extra_test") for f in a.extra_families]
    for f, role in queries:
        pool = pool_for(f)
        q = fams[f]
        row = {"family": f, "role": role, "params": parse_family(f), "pool_size": len(pool),
               "pool_excluded_siblings": [g for g in train if g not in pool and g != f]}
        for space in ("slat1", "slat2"):
            qa = getattr(q, space)
            if qa is None:
                continue
            m = latent_metrics(qa, [getattr(fams[g], space) for g in pool], pool)
            row[space] = m
        row["geom"] = geom_metrics(q, [fams[g] for g in pool], train_sd)
        rows[f] = row
        s2 = row.get("slat2", {})
        print(f"{role:10s} {f:28s} slat2 knn_med={s2.get('knn_med', float('nan')):.3f} "
              f"maha={s2.get('maha_mean', float('nan')):.3f} "
              f"chamfer={row['geom'].get('chamfer_nn_mm', float('nan')):.3f}mm "
              f"({row['geom'].get('chamfer_nn_family')}) "
              f"w1={row['geom'].get('w1_curv_nn', float('nan')):.3f}  [{time.time() - t0:.0f}s]",
              flush=True)

    # P99 threshold from reference 1-NN distances; frac beyond for every row
    for space in ("slat1", "slat2"):
        refd = [rows[f][space]["knn"] for f in train if space in rows[f]]
        if not refd:
            continue
        thr = float(np.percentile(np.concatenate(refd), 99))
        for r in rows.values():
            if space in r:
                r[space]["p99_thr"] = thr
                r[space]["frac_p99"] = float((r[space]["knn"] > thr).mean())

    # ratios / percentile ranks vs reference
    metric_paths = [("slat1", "knn_med"), ("slat1", "knn_p90"), ("slat1", "frac_p99"),
                    ("slat1", "maha_mean"), ("slat1", "lat_chamfer_nn"),
                    ("slat2", "knn_med"), ("slat2", "knn_p90"), ("slat2", "frac_p99"),
                    ("slat2", "maha_mean"), ("slat2", "lat_chamfer_nn"),
                    ("geom", "chamfer_nn_mm"), ("geom", "haus95_nn_mm"), ("geom", "union_p95_mm"),
                    ("geom", "union_frac_gt1mm"), ("geom", "w1_curv_nn"), ("geom", "w1_curv_pooled")]
    ref_stats = {}
    for sp, k in metric_paths:
        vals = np.array([rows[f][sp][k] for f in train if k in rows[f].get(sp, {})])
        if len(vals) == 0:
            continue
        ref_stats[f"{sp}.{k}"] = {"median": float(np.median(vals)), "max": float(vals.max()),
                                  "min": float(vals.min()), "n": int(len(vals))}
        for r in rows.values():
            if k in r.get(sp, {}):
                v = r[sp][k]
                r.setdefault("rel", {})[f"{sp}.{k}"] = {
                    "ratio_to_ref_median": float(v / np.median(vals)) if np.median(vals) > 0 else None,
                    "pct_rank_in_ref": float((vals < v).mean() * 100)}
    for r in rows.values():
        for sp in ("slat1", "slat2"):
            if sp in r:
                r[sp]["knn"] = None  # drop per-token arrays from json
    out = {"train_families": train, "heldout": held, "extra": a.extra_families,
           "ref_mode": a.ref_mode, "n_surf": a.n_surf, "mesh_sampling_floor": floor_stats,
           "train_curv_sd": train_sd, "ref_stats": ref_stats,
           "rows": rows, "elapsed_s": time.time() - t0}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
