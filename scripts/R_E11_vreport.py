#!/usr/bin/env python
"""E11 voxel-field task: report one pre-registered block (all rows or nothing).

Block V1 (full data), V2 (low data), M (mesh+SLAT-2a reruns). Prints a markdown
table with, per row: val (val-best score), test rel-L2 at the val-best
checkpoint (headline), test rel-L2 of the final weights, token MAE, and the
raw/std selection made on val. Refuses to print a block with missing rows.

Usage: python R_E11_vreport.py <runs_dir> V1|V2|M
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BLOCKS = {
    "V1": [f"R_E11_V_{m}_{f}" for m in ("ours", "transolver")
           for f in ("vzero", "vraw", "vslat2", "vslat2_std", "vslat1", "vslat1_std")],
    "V2": [f"R_E11_V_{m}_{f}_n{n}" for m in ("ours", "transolver") for f in ("vraw", "vslat2sel")
           for n in (100, 300)],
    "M": [f"R_E11_{m}_mesh_slat2a{s}_val" for m in ("ours", "transolver") for s in ("", "_std")],
}


def main(runs, block):
    runs = Path(runs)
    rows = BLOCKS[block]
    missing = [r for r in rows if not (runs / r / "results.json").exists()]
    if missing:
        print(f"block {block} incomplete, missing: {missing}")
        return 1
    out = {}
    if block == "M":
        print("| row | val (val-best) | test car rel-L2 val-best | final | test all val-best | Cd rel err | Cd rho | source |")
        print("|---|---|---|---|---|---|---|---|")
    else:
        print("| row | n_train | val (val-best) | test tok rel-L2 @val-best | @final | tok MAE (Pa) @val-best | val-best step | source |")
        print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        f = runs / r / "results.json"
        d = json.load(open(f))
        vb = d["val_best"]
        if block == "M":
            out[r] = {"val": vb["val_surf_rel_l2"], "test_vb": vb["surf_rel_l2_mean"], "test_final": d["surf_rel_l2_mean"]}
            print(f"| {r} | {vb['val_surf_rel_l2']:.4f} | {vb['surf_rel_l2_mean']:.4f} | {d['surf_rel_l2_mean']:.4f} | "
                  f"{vb['surf_rel_l2_all_mean']:.4f} | {vb['cd_rel_err_mean']:.4f} | {vb['cd_spearman']:.4f} | {f} |")
        else:
            out[r] = {"n_train": d["n_train"], "val": vb["val_surf_rel_l2"], "test_vb": vb["tok_rel_l2_mean"],
                      "test_final": d["tok_rel_l2_mean"], "mae_vb": vb["tok_mae_mean"], "step": vb["step"],
                      "std_latents": d.get("std_latents")}
            print(f"| {r} | {d['n_train']} | {vb['val_surf_rel_l2']:.4f} | {vb['tok_rel_l2_mean']:.4f} | "
                  f"{d['tok_rel_l2_mean']:.4f} | {vb['tok_mae_mean']:.2f} | {vb['step']} | {f} |")
    if block in ("V1", "M"):
        print("\nval-selected latent preprocessing (raw vs std, by val-best score):")
        pairs = ([(m, f) for m in ("ours", "transolver") for f in ("vslat2", "vslat1")] if block == "V1"
                 else [(m, "mesh_slat2a") for m in ("ours", "transolver")])
        for m, f in pairs:
            a = (f"R_E11_V_{m}_{f}", f"R_E11_V_{m}_{f}_std") if block == "V1" else \
                (f"R_E11_{m}_{f}_val", f"R_E11_{m}_{f}_std_val")
            pick = a[1] if out[a[1]]["val"] < out[a[0]]["val"] else a[0]
            print(f"  {m} {f}: {pick} (val {out[a[0]]['val']:.4f} raw vs {out[a[1]]['val']:.4f} std); "
                  f"test @val-best {out[pick]['test_vb']:.4f}")
    json.dump(out, open(runs / f"E11_block_{block}.json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
