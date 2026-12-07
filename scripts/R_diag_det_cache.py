#!/usr/bin/env python
"""Per-voxel prediction cache of a deterministic model (anchor or baseline)
on an explicit list of sim ids taken from a reference R_phys_flow_eval cache.

Loads the model exactly like scripts/R_eval.py (Ctx, feature_root, make_dataset, det_batch),
restricts the family rows to the sim ids of the reference cache, runs a deterministic forward
(beforeSB) and writes ONE npz with per-sim concatenated voxel arrays:
  sim_id (n_sims,), nvox (n_sims,), y1, y2, p1, p2 (sum nvox,)   [valid voxels only]
Sims are written in the reference cache order, so the analysis can regroup them into the same
batches of 8 as the flow caches.

Usage:
  python scripts/R_diag_det_cache.py --run runs/R_sel_gnot_lr1e-3_st40k_s0 --set T1 \
      --ref-cache runs/R_uq_cache/R_flow_ours_slat2_r10_st4k_s0_T1_sel --out runs/R_diag/det/gnot_T1.npz
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("R_eval", HERE / "R_eval.py")
RE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RE)


def ref_ids(cache_dir: str) -> list[int]:
    ids = []
    for f in sorted(glob.glob(str(Path(cache_dir) / "b*.npz"))):
        ids += [int(x) for x in np.load(f)["sim_id"]]
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="final")
    ap.add_argument("--set", required=True, choices=sorted(RE.SETS))
    ap.add_argument("--ref-cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    device = "cuda"
    run = RE.resolve(a.run)
    cp = run / (a.ckpt if a.ckpt.endswith(".pt") else f"{a.ckpt}.pt")
    ctx = RE.Ctx(cp, None, device)
    assert ctx.kind != "flow", "deterministic models only"
    fams = RE.SETS[a.set]
    roots = []
    if set(fams) <= RE.CROSSDIE:
        roots = RE.crossdie_roots("delivered" if a.set in RE.AS_DELIVERED_SETS else "rebuilt")
    dr = RE.feature_root(ctx.features, roots, ctx.args.get("holdout", ()))
    idx = RE.load_index(dr)
    ids = ref_ids(a.ref_cache)
    rows = idx[idx["family"].isin(fams) & idx["index"].isin(ids)]
    assert len(rows) == len(set(ids)), (len(rows), len(set(ids)))
    order = {s: i for i, s in enumerate(ids)}
    rows = rows.iloc[np.argsort([order[int(s)] for s in rows["index"]])]
    ds = RE.make_dataset(dr, rows, ctx.theta_norm, ctx.features,
                         return_bdist=getattr(ctx.model, "use_bdist", False))
    loader = DataLoader(ds, batch_size=a.batch or ctx.default_batch, shuffle=False,
                        collate_fn=RE.feature_collate(ctx.features), num_workers=a.workers)
    print(f"[det_cache] {cp} kind={ctx.kind} features={ctx.features} root={dr.root} "
          f"set={a.set} n={len(rows)}", flush=True)
    per = {}
    for b in loader:
        b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in b.items()}
        _, keep = RE.det_batch(ctx, b, device)
        p, y, m = keep["mean"].float(), b["targets"].float(), b["mask"]
        for j, sid in enumerate(b["sim_id"].cpu().tolist()):
            mj = m[j]
            per[int(sid)] = (y[j, mj, 0].cpu().numpy(), y[j, mj, 1].cpu().numpy(),
                             p[j, mj, 0].cpu().numpy(), p[j, mj, 1].cpu().numpy())
    seq = [per[s] for s in ids]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, sim_id=np.array(ids), nvox=np.array([len(s[0]) for s in seq]),
             y1=np.concatenate([s[0] for s in seq]), y2=np.concatenate([s[1] for s in seq]),
             p1=np.concatenate([s[2] for s in seq]), p2=np.concatenate([s[3] for s in seq]),
             ckpt=str(cp), set=a.set)
    print(f"wrote {a.out} sims={len(ids)} voxels={sum(len(s[0]) for s in seq)}")


if __name__ == "__main__":
    main()
