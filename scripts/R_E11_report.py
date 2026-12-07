#!/usr/bin/env python
"""E11: collect runs/R_E11_*/results.json into markdown tables (stdout) + E11_summary.json.

Main table: *_val runs (train 710 / val 79 / test 100), test metrics of the final
weights and of the val-best checkpoint (val every 1k steps). Second table: the
earlier full-train runs (789 train, final weights only).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ORDER = ["transolver_mesh", "ours_mesh",
         "transolver_mesh_slat2", "transolver_mesh_slat2_std", "ours_mesh_slat2", "ours_mesh_slat2_std",
         "transolver_mesh_slat1", "transolver_mesh_slat1_std", "ours_mesh_slat1", "ours_mesh_slat1_std",
         "ours_zero1_tok", "ours_slat1_tok", "ours_slat1_tok_std",
         "ours_zero2_tok", "ours_slat2_tok", "ours_slat2_tok_std",
         "ours_zero1_vtx", "ours_slat1_vtx", "ours_slat1_vtx_std",
         "ours_zero2_vtx", "ours_slat2_vtx", "ours_slat2_vtx_std"]
KEYS = ("surf_rel_l2_mean", "surf_rel_l2_all_mean", "cd_rel_err_mean", "cd_spearman")


def fmt(d):
    return " | ".join(f"{d[k]:.4f}" for k in KEYS)


def main(runs_dir):
    runs = Path(runs_dir)
    out = {}
    print("### Validation-protocol runs (train 710 / val 79 / test 100)\n")
    print("| run | val@final | FINAL: surf rel-L2 car | surf rel-L2 all | Cd rel err | Cd rho | VAL-BEST step | val@best | "
          "VAL-BEST: surf rel-L2 car | surf rel-L2 all | Cd rel err | Cd rho | source |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name in ORDER:
        f = runs / f"R_E11_{name}_val" / "results.json"
        if not f.exists():
            print(f"| {name} | pending | | | | | | | | | | | {f} |")
            continue
        r = json.load(open(f))
        vb = r["val_best"]
        out[name + "_val"] = {"final": {k: r[k] for k in KEYS}, "val_best": {k: vb[k] for k in KEYS},
                              "val_best_step": vb["step"], "val_curve": r["val_curve"],
                              "join_rel_l2_mean": r["join_rel_l2_mean"], "params_M": r["params_M"],
                              "train_seconds": r["train_seconds"], "source": str(f)}
        vfin = r["val_curve"][-1]["val_surf_rel_l2"]
        out[name + "_val"]["val_final"] = vfin
        print(f"| {name} | {vfin:.4f} | {fmt(r)} | {vb['step']} | {vb['val_surf_rel_l2']:.4f} | {fmt(vb)} | {f} |")
    print("\n### Full-train runs (789 train, final weights)\n")
    print("| run | surf rel-L2 car | surf rel-L2 all | Cd rel err | Cd rho | join GT round-trip car / all | params M | source |")
    print("|---|---|---|---|---|---|---|---|")
    for name in ORDER + ["transolver_official"]:
        f = runs / f"R_E11_{name}" / "results.json"
        if not f.exists():
            continue
        r = json.load(open(f))
        out[name] = {k: r.get(k) for k in KEYS + ("join_rel_l2_mean", "join_rel_l2_all_mean", "params_M",
                                                   "train_seconds", "vol_rel_l2_mean")}
        out[name]["source"] = str(f)
        j = (f"{r['join_rel_l2_mean']:.4f} / {r['join_rel_l2_all_mean']:.4f}"
             if r.get("features", "") in ("slat1", "slat2", "zero1", "zero2") else "n/a")
        print(f"| {name} | {fmt(r)} | {j} | {r['params_M']:.1f} | {f} |")
    json.dump(out, open(runs / "E11_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs")
