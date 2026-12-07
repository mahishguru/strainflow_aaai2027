"""E7: render results/distances.md from distances.json (R_dist_compute.py).

Usage (from the repo root):
  python scripts/R_dist_report.py --json results/distances.json \
      --out results/distances.md [--mm results/moment_match.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

LAT_COLS = [("knn_med", "kNN med"), ("knn_p90", "kNN P90"), ("frac_p99", ">P99 frac"),
            ("maha_mean", "Maha(mean)"), ("lat_chamfer_nn", "set-Chamfer NN")]
GEO_COLS = [("chamfer_nn_mm", "Chamfer NN [mm]"), ("haus95_nn_mm", "Haus95 NN [mm]"),
            ("union_frac_gt1mm", "surf >1mm from all train"), ("w1_curv_nn", "W1 curv NN"),
            ("w1_curv_pooled", "W1 curv pooled")]


def fmt(v, k):
    if v is None:
        return "-"
    if "frac" in k:
        return f"{100 * v:.1f}%"
    return f"{v:.2f}"


def role_label(r):
    return {"train_ref": "train (LSGO ref)", "heldout": "held-out", "extra_test": "test (cross-die)"}[r["role"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mm-diag", default=None, help="optional moment-matching diagnostic JSON (not part of this release)")
    a = ap.parse_args()
    d = json.loads(Path(a.json).read_text())
    rows = d["rows"]
    train = d["train_families"]
    q = [f for f in rows if rows[f]["role"] != "train_ref"]
    src = Path(a.json).name
    L = []
    L.append("# E7: how far out of distribution are the held-out geometries?\n")
    L.append(f"Source: `results/{src}` (script `strainflow/scripts/R_dist_compute.py`, "
             f"rendered by `R_dist_report.py`). Training families = {len(train)} (all not in protocol H). "
             f"Reference rows: each training family vs the other training families with its br-sibling group "
             f"removed (ref mode `{d['ref_mode']}`), i.e. the distance a family would have if it were held out "
             "the way V is. In-distribution test sims share their geometry with a training family (distance 0).\n")
    L.append("Latent: tokens standardized per channel with pool statistics; kNN = exact 1-NN Euclidean distance "
             "of each token to all pooled pool tokens; '>P99 frac' = fraction of tokens beyond the P99 of all "
             "reference-row token kNN distances; Maha(mean) = Mahalanobis distance of the family mean token under "
             "the pool token covariance; set-Chamfer NN = symmetric mean-NN token-set distance to the nearest single "
             "pool family. Encoder-free: Chamfer/Haus95 between area-uniform samples "
             f"({d['n_surf']} pts) of the source surface meshes (the geometry given to the encoder; tool meshes are not part of the released data), nearest pool family, in mm (sampling floor: Chamfer "
             f"{d['mesh_sampling_floor']['chamfer_mm_median']:.2f} mm, Haus95 "
             f"{d['mesh_sampling_floor']['haus95_mm_median']:.2f} mm); 'surf >1mm' = fraction of the query source "
             "surface farther than 1 mm from every training source surface; W1 curv = mean over (mean curv, gaussian "
             "curv, shape index) of the Wasserstein-1 between per-voxel descriptor distributions / pooled training std.\n")

    L.append("## Reading (hand-written; numbers are in the tables below)\n")
    L.append("1. The held-out families are new geometries (in-distribution test sims share their geometry with a "
             "training family, distance 0), and they sit as far from the training set as a typical training family "
             "sits from the rest: on every metric they stay at or below the maximum of the leave-sibling-group-out distances of the training "
             "families, not beyond it. They are honest family-level shifts (new (cr, wa) combinations within a shape "
             "class), not extreme extrapolation. T1 has the largest source-mesh Chamfer and Haus95 of the held-out "
             "families.")
    L.append("2. The encoder does not put held-out tokens off-manifold: the fraction of tokens beyond the training "
             "P99 kNN radius and the Mahalanobis distance of the family-mean token stay within the training "
             "reference range in both SLAT-1 and SLAT-2. The OOD error is therefore not explained by off-manifold "
             "encoder outputs; it is operator extrapolation over new combinations of familiar local geometry.")
    L.append("3. Test-time moment matching (mean, per-channel, CORAL) does not move held-out tokens closer to the "
             "training tokens (see table): the family-level shift of token statistics reflects real geometry, not "
             "an encoder artefact.")
    L.append("4. Caveat: the reference has 13 rows (two are a near-duplicate sibling pair, concave_cr50_br5/br10_wa30), "
             "so percentile ranks move in steps of ~8 points.\n")
    xt = [f for f, r in rows.items() if r.get("role") == "extra_test"]
    if xt:
        sc = sorted({round(rows[f]["geom"].get("norm_scale_ratio_to_pool", 1.0), 3) for f in xt})
        L.append("5. Cross-die stress test (protocol, grouped by die corner radius: T2 = cr8 die = "
                 "cross_cr8_wa0 + cross_rect_cr8_wa0, T3 = cr12 die = cross_cr12_wa0 + cross_rect_cr12_wa0) lies "
                 "at or beyond the edge of the training range on every metric (p92-p100; see summary and takeaways): an extreme, "
                 "genuine geometry shift, unlike T1/V. Within each test set the two blank shapes (cross, cross_rect) "
                 "share the identical die surface and identical SLAT-2 tokens (the blank outline is not a model "
                 "input), so their rows coincide and each row pair IS the T2 (cr8) or T3 (cr12) distance (rows computed on "
                 "the REBUILT input surface); SLAT-1 "
                 "tokens differ only by encoder render noise. The cross-die "
                 f"part is also normalized into the unit cube at a different scale (normalization_scale ratio to the "
                 f"training families {sc}, i.e. a ~1.6x larger part); distances are computed in the normalized frame the "
                 "encoder sees, expressed at the training families' mm/unit. The Spearman rows below now include the 4 "
                 "cross-die rows (2 duplicated pairs), which inflates rho.\n")
        if "cross_scaled_nonuniform_cr9.6_wa0" in xt:
            L.append("6. T4 = cross_scaled_nonuniform_cr9.6_wa0 (the training-scale cross die, 210 mm/unit like "
                     "the training families; rebuilt input; protocol T4) is its own test geometry, reported "
                     "next to T2 and T3 and never pooled with them.\n")

    # summary table: held-out vs ref
    L.append("## Summary: held-out families relative to the in-distribution reference\n")
    L.append("Ratio = value / median over the 13 reference rows; pct = percentile rank among reference rows "
             "(100 = farther than every training family).\n")
    keys = [("slat1", "knn_med"), ("slat1", "frac_p99"), ("slat2", "knn_med"), ("slat2", "frac_p99"),
            ("slat2", "maha_mean"), ("geom", "chamfer_nn_mm"), ("geom", "haus95_nn_mm"), ("geom", "w1_curv_nn")]
    L.append("| family | " + " | ".join(f"{sp}.{k}" for sp, k in keys) + " |")
    L.append("|---|" + "---|" * len(keys))
    for f in q:
        cells = []
        for sp, k in keys:
            rel = rows[f].get("rel", {}).get(f"{sp}.{k}")
            if rel is None:
                cells.append("-")
            else:
                cells.append(f"{rel['ratio_to_ref_median']:.2f}x (p{rel['pct_rank_in_ref']:.0f})")
        L.append(f"| {f} ({role_label(rows[f])}) | " + " | ".join(cells) + " |")
    L.append("")
    L.append("Reference scale (13 rows): " + "; ".join(
        f"{sp}.{k} median {d['ref_stats'][f'{sp}.{k}']['median']:.3g} [min {d['ref_stats'][f'{sp}.{k}']['min']:.3g}, "
        f"max {d['ref_stats'][f'{sp}.{k}']['max']:.3g}]" for sp, k in keys if f"{sp}.{k}" in d["ref_stats"]) + "\n")

    for sp, title in (("slat1", "SLAT-1 (TRELLIS-1, 24 ch)"), ("slat2", "SLAT-2 (TRELLIS-2, 128 ch)")):
        L.append(f"## Latent distances, {title}\n")
        L.append("| family | role | " + " | ".join(c for _, c in LAT_COLS) + " | nearest family (latent) |")
        L.append("|---|---|" + "---|" * (len(LAT_COLS) + 1))
        for f in list(train) + q:
            r = rows[f]
            if sp not in r:
                continue
            L.append(f"| {f} | {role_label(r)} | " + " | ".join(fmt(r[sp].get(k), k) for k, _ in LAT_COLS)
                     + f" | {r[sp]['lat_nn_family']} |")
        L.append("")

    L.append("## Encoder-free geometric distances (source surface mesh + per-voxel curvature descriptors)\n")
    L.append("| family | role | " + " | ".join(c for _, c in GEO_COLS) + " | nearest (Chamfer) | nearest (W1 curv) |")
    L.append("|---|---|" + "---|" * (len(GEO_COLS) + 2))
    for f in list(train) + q:
        g = rows[f]["geom"]
        if not g:
            continue
        L.append(f"| {f} | {role_label(rows[f])} | " + " | ".join(fmt(g.get(k), k) for k, _ in GEO_COLS)
                 + f" | {g['chamfer_nn_family']} | {g['w1_curv_nn_family']} |")
    L.append("")
    # does the encoder's latent distance track geometric distance? (all rows)
    from scipy.stats import spearmanr
    L.append("## Encoder faithfulness: latent vs geometric distance across all families\n")
    L.append("| latent metric | geometric metric | n | Spearman rho (p) |")
    L.append("|---|---|---|---|")
    allf = list(train) + q
    for sp in ("slat1", "slat2"):
        for lk in ("knn_med", "lat_chamfer_nn"):
            for gk in ("chamfer_nn_mm", "haus95_nn_mm", "w1_curv_nn"):
                fs = [f for f in allf if sp in rows[f] and gk in rows[f]["geom"]]
                x = [rows[f][sp][lk] for f in fs]
                y = [rows[f]["geom"][gk] for f in fs]
                r = spearmanr(x, y)
                L.append(f"| {sp}.{lk} | {gk} | {len(fs)} | {r.statistic:.2f} ({r.pvalue:.2g}) |")
    L.append("")

    if a.mm_diag and Path(a.mm_diag).exists():
        md = json.loads(Path(a.mm_diag).read_text())
        L.append("## Test-time moment matching: does it move held-out tokens onto the training manifold?\n")
        L.append(f"Source: `results/{Path(a.mm_diag).name}`. Median token 1-NN distance to the training "
                 "pool (pool-standardized) before ('none') and after matching the family's token moments to "
                 "training statistics ('mean' = shift only, 'diag' = per-channel mean+std, 'coral' = full covariance).\n")
        modes = None
        for f, r in md["rows"].items():
            for sp, res in r.items():
                if modes is None:
                    modes = list(res)
                    L.append("| family | space | " + " | ".join(f"kNN med ({m})" for m in modes) + " |")
                    L.append("|---|---|" + "---|" * len(modes))
                L.append(f"| {f} | {sp} | " + " | ".join(f"{res[m]['knn_med']:.2f}" for m in modes) + " |")
        L.append("")

    # parameter-space novelty, from family names
    L.append("## Parameter-space novelty (from family names; cr, wa, br as encoded in the family names)\n")
    tp = {f: rows[f]["params"] for f in train}
    for f in q:
        p = rows[f]["params"]
        if p["cr"] is None:
            L.append(f"- **{f}**: not a parametric family of the shipped dataset (new die); see geometric distances.")
            continue
        same = sorted(g for g in train if tp[g]["shape"] == p["shape"])
        crs = sorted({tp[g]["cr"] for g in same})
        was = sorted({tp[g]["wa"] for g in same})
        combo = [g for g in same if tp[g]["cr"] == p["cr"] and tp[g]["wa"] == p["wa"]]
        other_cls = sorted(g for g in train if tp[g]["cr"] == p["cr"] and tp[g]["wa"] == p["wa"]
                           and tp[g]["shape"] != p["shape"])
        def where(v, vals):
            if v in vals:
                return "seen"
            if vals and min(vals) < v < max(vals):
                return "interpolated"
            return "extrapolated"
        L.append(f"- **{f}**: training {p['shape']} families {same}; cr{p['cr']} {where(p['cr'], crs)} "
                 f"(train {p['shape']} cr {crs}), wa{p['wa']} {where(p['wa'], was)} (train wa {was}); "
                 f"(cr, wa) combination in {p['shape']}: {'seen in ' + str(combo) if combo else 'NEW'}"
                 f"{'; same (cr, wa) in other shape classes: ' + str(other_cls) if other_cls else ''}.")
    L.append("")

    # auto takeaways (numbers straight from the json)
    L.append("## Takeaways (auto-generated from the json)\n")
    rs = d["ref_stats"]
    for f in q:
        r = rows[f]
        g = r["geom"]
        bits = []
        if g:
            bits.append(f"source-mesh Chamfer to nearest training family ({g['chamfer_nn_family']}) "
                        f"{g['chamfer_nn_mm']:.2f} mm = {r['rel']['geom.chamfer_nn_mm']['ratio_to_ref_median']:.2f}x "
                        f"the median leave-sibling-group-out distance among training families "
                        f"({rs['geom.chamfer_nn_mm']['median']:.2f} mm; range {rs['geom.chamfer_nn_mm']['min']:.2f}-"
                        f"{rs['geom.chamfer_nn_mm']['max']:.2f}); Haus95 {g['haus95_nn_mm']:.2f} mm "
                        f"({r['rel']['geom.haus95_nn_mm']['ratio_to_ref_median']:.2f}x)")
        for sp in ("slat1", "slat2"):
            if sp in r:
                bits.append(f"{sp} median token kNN {r[sp]['knn_med']:.2f} "
                            f"({r['rel'][f'{sp}.knn_med']['ratio_to_ref_median']:.2f}x ref median, "
                            f"p{r['rel'][f'{sp}.knn_med']['pct_rank_in_ref']:.0f}), "
                            f"{100 * r[sp]['frac_p99']:.1f}% tokens beyond the training P99 "
                            f"(ref median {100 * rs[f'{sp}.frac_p99']['median']:.1f}%, max {100 * rs[f'{sp}.frac_p99']['max']:.1f}%)")
        L.append(f"- **{f}**: " + "; ".join(bits) + ".")
    L.append("")
    Path(a.out).write_text("\n".join(L) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
