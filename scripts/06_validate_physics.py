#!/usr/bin/env python
"""Empirical validation of candidate physics relations on real label data.

Decides which physics mechanisms are grounded enough for the H2 flow head.
Run: python scripts/06_validate_physics.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strainflow.data.paths import default_data_root  # noqa: E402

ROOT = default_data_root().root
E, NU, YIELD = 210e3, 0.3, 400.0  # MPa, DP600

rng = np.random.default_rng(0)
fams = sorted(p.name for p in (ROOT / "input").iterdir() if p.is_dir())
sims = []
for fam in fams:
    df = pd.read_csv(ROOT / "input" / fam / "simulations.csv")
    sims += [(fam, int(i)) for i in rng.choice(df["index"], 3, replace=False)]
print(f"validating on {len(sims)} sims across {len(fams)} families")

sz, sxy_mag = [], []
vm_b, vm_a = [], []
beta_m, beta_j = [], []
d_e1, d_e2 = [], []
tr_eps, tr_sig = [], []
e1_all, e2_all = [], []

for fam, sid in sims:
    f = ROOT / "labels" / str(sid) / f"{sid}_OP10_voxel_labels.npz"
    if not f.exists():
        continue
    d = np.load(f)
    masks = {st: d[f"triangle_count_{st}"] > 0 for st in ("beforeSB", "afterSB")}
    both = masks["beforeSB"] & masks["afterSB"]
    for st in ("beforeSB", "afterSB"):
        m = masks[st]
        s = np.nan_to_num(d[f"stress_tensor_mean_{st}"])[m]
        e = np.nan_to_num(d[f"strain_tensor_mean_{st}"])[m]
        vm = np.nan_to_num(d[f"von_mises_{st}"])[m]
        e1 = np.nan_to_num(d[f"major_strain_{st}"])[m]
        e2 = np.nan_to_num(d[f"minor_strain_{st}"])[m]
        # 1. plane stress
        sz.append(np.abs(s[:, 2]))
        sxy_mag.append(np.sqrt(s[:, 0] ** 2 + s[:, 1] ** 2))
        # 2. yield
        (vm_b if st == "beforeSB" else vm_a).append(vm)
        # 3. flow rule (in-plane principal stresses, vectorized 2x2 eig)
        sig = (e1 > 0.02)
        if sig.sum() > 0:
            sxx, syy, sxy = s[sig, 0], s[sig, 1], s[sig, 3]
            mid = 0.5 * (sxx + syy)
            rad = np.sqrt(0.25 * (sxx - syy) ** 2 + sxy ** 2)
            s1, s2 = mid + rad, mid - rad
            ok = np.abs(s1) > 50  # avoid near-zero stress division
            alpha = s2[ok] / s1[ok]
            bj = (2 * alpha - 1) / (2 - alpha)
            bm = e2[sig][ok] / e1[sig][ok]
            keep = np.isfinite(bj) & np.isfinite(bm) & (np.abs(bj) < 3) & (np.abs(bm) < 3)
            beta_j.append(bj[keep]); beta_m.append(bm[keep])
        # 5. trace
        tr_eps.append(e[:, 0] + e[:, 1] + e[:, 2])
        tr_sig.append(s[:, 0] + s[:, 1] + s[:, 2])
        if st == "afterSB":
            e1_all.append(e1); e2_all.append(e2)
    # 4. springback (voxels valid in both stages)
    if both.sum() > 0:
        d_e1.append(np.nan_to_num(d["major_strain_afterSB"])[both]
                    - np.nan_to_num(d["major_strain_beforeSB"])[both])
        d_e2.append(np.nan_to_num(d["minor_strain_afterSB"])[both]
                    - np.nan_to_num(d["minor_strain_beforeSB"])[both])

cat = np.concatenate
sz, sxy_mag = cat(sz), cat(sxy_mag)
vm_b, vm_a = cat(vm_b), cat(vm_a)
beta_m, beta_j = cat(beta_m), cat(beta_j)
d_e = np.sqrt(cat(d_e1) ** 2 + cat(d_e2) ** 2)
tr_eps, tr_sig = cat(tr_eps), cat(tr_sig)
e1_all, e2_all = cat(e1_all), cat(e2_all)

print("\n1. PLANE STRESS |sigma_zz|:")
print(f"   mean {sz.mean():.1f}  median {np.median(sz):.1f}  p95 {np.percentile(sz,95):.1f} MPa"
      f"   (in-plane mag mean {sxy_mag.mean():.0f} MPa, ratio p95 {np.percentile(sz/np.maximum(sxy_mag,1),95):.3f})")

print("\n2. YIELD / UNLOADING (von Mises):")
print(f"   beforeSB: mean {vm_b.mean():.0f}  p95 {np.percentile(vm_b,95):.0f} MPa, frac>={YIELD:.0f}: {(vm_b>=YIELD).mean():.2%}")
print(f"   afterSB : mean {vm_a.mean():.0f}  p95 {np.percentile(vm_a,95):.0f} MPa, frac>={YIELD:.0f}: {(vm_a>=YIELD).mean():.2%}")
print(f"   unload ratio mean(after)/mean(before) = {vm_a.mean()/vm_b.mean():.3f}")

r = np.corrcoef(beta_m, beta_j)[0, 1]
res = beta_m - beta_j
print(f"\n3. J2 FLOW RULE beta vs (2a-1)/(2-a) on n={len(beta_m)} voxels (|e1|>0.02):")
print(f"   corr {r:.3f}  residual mean {res.mean():+.3f}  RMSE {np.sqrt((res**2).mean()):.3f}  p95|res| {np.percentile(np.abs(res),95):.3f}")

el_scale = 400 / E
print(f"\n4. SPRINGBACK |d(eps1,eps2)| on n={len(d_e)} voxels:")
print(f"   mean {d_e.mean():.5f}  median {np.median(d_e):.5f}  p95 {np.percentile(d_e,95):.5f}"
      f"   (elastic scale sigma_y/E ~ {el_scale:.4f}); frac < 2x elastic: {(d_e < 2*el_scale).mean():.2%}")

pred = (1 - 2 * NU) / E * tr_sig
rz = np.sqrt((tr_eps ** 2).mean())
re = np.sqrt(((tr_eps - pred) ** 2).mean())
print(f"\n5. ELASTIC TRACE tr(eps) vs (1-2nu)/E tr(sigma), n={len(tr_eps)}:")
print(f"   corr {np.corrcoef(tr_eps, pred)[0,1]:.3f}  RMSE(exact) {re:.6f}  RMSE(zero) {rz:.6f}  improvement {(1-re/rz):.1%}")

for n_val in (0.14, 0.17, 0.21):
    flc0 = (23.3 + 14.13 * 1.0) * n_val / 0.21 / 100
    # Keeler-Brazier left branch: FLC0 + |e2| scaling; right: FLC0 + 0.6*e2 approx
    flc = np.where(e2_all < 0, flc0 - e2_all, flc0 + 0.6 * e2_all)
    frac = (e1_all > flc).mean()
    print(f"\n6. FLC (Keeler-Brazier, n={n_val}): FLC0={flc0:.3f}, afterSB voxels above FLC: {frac:.3%}"
          f"  (max e1 {e1_all.max():.3f})")
