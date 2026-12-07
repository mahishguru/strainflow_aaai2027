#!/usr/bin/env python3
"""Build results/ood_table.md (+ ood_table.json), the geometry-shift table,
from the selected configs.  Run scripts/R_select.py first.

Rows: every model at its protocol-selected config (anchors + baselines from
runs/R_sel_*; flows from runs/R_flow_*). Columns: V, T1, T2, T3 (+ per-blank T2/T3,
secondary).  Metrics: hotspot IoU, eps1 MAE, P95 |eps1
err|, FLC-margin MAE; flows also Cov@90, W@90, CRPS (eps1).
V value = mean over the two sibling pairs (each pair sim-weighted), i.e. the
selection score's definition applied to every metric.  T1 = all 5,346 sims.
mean +- std (sample std, ddof=1) over the seeds available; n seeds shown.
Flow evals: V at S=16, T1 at S=32, 25 Euler steps, selected sampler.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import argparse

RES = Path("results")      # set in main()
MIRROR = Path("runs")      # run directories with eval_*.json
OURS = {"ours_slat": "SLAT-1", "ours_slat2": "SLAT-2"}
NAMES = {"unet3d": "UNet3D", "fno3d": "FNO3D", "gino": "GINO", "mgn": "MeshGraphNets",
         "pito": "PITO", "pito_pi": "PITO-PI", "gnot": "GNOT", "transolver": "Transolver",
         "transolver_plus": "Transolver++", "transolver_plus_nogumbel": "Transolver++ (no Gumbel)"}
DET = ["hotspot_iou", "mae_eps1", "p95_abs_err_eps1", "flc_margin_mae"]
FLOW = DET + ["coverage90_eps1", "width90_eps1", "crps_eps1"]
HDR = {"hotspot_iou": "IoU", "mae_eps1": "MAE e1", "p95_abs_err_eps1": "P95",
       "flc_margin_mae": "FLC-MAE", "coverage90_eps1": "Cov@90",
       "width90_eps1": "W@90", "crps_eps1": "CRPS"}


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def v_metrics(ev):
    if not ev or "pairs" not in ev:
        return None
    ps = list(ev["pairs"].values())
    return {k: float(np.mean([p[k] for p in ps])) for k in ps[0]}


def t_metrics(et):
    if not et or not et.get("complete", True):
        return None
    return et["overall"]


CROSS = {"T2": ["cross_cr8_wa0", "cross_rect_cr8_wa0"],
         "T3": ["cross_cr12_wa0", "cross_rect_cr12_wa0"]}  # grouped by die corner radius


def fam_metrics(et, fam):
    """per-family (half) metrics of a complete T2/T3 eval (secondary rows)."""
    if not et or not et.get("complete", True):
        return None
    return et.get("per_family", {}).get(fam)


def agg(vals, metrics):
    vals = [v for v in vals if v]
    if not vals:
        return None
    out = {"n_seeds": len(vals)}
    for k in metrics:
        xs = [v[k] for v in vals if k in v]
        if xs:
            out[k] = (float(np.mean(xs)), float(np.std(xs, ddof=1)) if len(xs) > 1 else None)
    return out


def fmt(cell, k):
    if not cell or k not in cell:
        return "-"
    m, s = cell[k]
    f = "{:.4f}" if k in ("hotspot_iou", "coverage90_eps1") else "{:.2e}"
    return f.format(m) + ("" if s is None else " ± " + f.format(s))


def main():
    global RES, MIRROR
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs", help="directory with R_sel_* / R_flow_* runs")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    RES, MIRROR = Path(a.out), Path(a.runs)
    sel = json.loads((RES / "selection.json").read_text())
    rows = []
    for model, s in sel.items():
        if not s["selected"]:
            continue
        cfg, base = s["selected_cfg"], s["selected"][:-3]  # strip _s0
        name = (f"Anchor {OURS[model]}" if model in OURS else NAMES.get(model, model))
        runs = [base + f"_s{sd}" for sd in (0, 1, 2)]
        V = agg([v_metrics(load(MIRROR / r / "eval_V.json")) for r in runs], DET)
        T1 = agg([t_metrics(load(MIRROR / r / "eval_T1.json")) for r in runs], DET)
        row = {"row": name, "model": model, "cfg": cfg,
               "provisional": not s["complete"], "V": V, "T1": T1,
               "metrics": DET, "src": [f"runs/{r}/eval_{{V,T1,T2,T3}}.json" for r in runs]}
        for t, fams in CROSS.items():
            ets = [load(MIRROR / r / f"eval_{t}.json") for r in runs]
            row[t] = agg([t_metrics(e) for e in ets], DET)
            for f in fams:
                row[f] = agg([fam_metrics(e, f) for e in ets], DET)
            row[t + "a"] = agg([t_metrics(load(MIRROR / r / f"eval_{t}a.json")) for r in runs], DET)
        row["T4"] = agg([t_metrics(load(MIRROR / r / "eval_T4.json")) for r in runs], DET)
        rows.append(row)
        if model in OURS:
            fb = f"R_flow_{model}_{cfg}"
            ss = load(MIRROR / f"{fb}_s0" / "sampler_selection.json")
            vs = []
            if ss:
                vs.append(v_metrics(load(MIRROR / f"{fb}_s0" /
                                         f"eval_V_tau{ss['tau']}_eta{ss['eta']}_S16.json")))
            vs += [v_metrics(load(MIRROR / f"{fb}_s{sd}" / "eval_V_sel_S16.json")) for sd in (1, 2)]
            ts = [t_metrics(load(MIRROR / f"{fb}_s{sd}" / "eval_T1_sel_S32.json")) for sd in (0, 1, 2)]
            frow = {"row": f"StrainFlow {OURS[model]}", "model": model + "_flow",
                    "cfg": cfg + (f" tau{ss['tau']} eta{ss['eta']}" if ss else " (sampler pending)"),
                    "provisional": not s["complete"], "V": agg(vs, FLOW),
                    "T1": agg(ts, FLOW), "metrics": FLOW,
                    "src": [f"runs/{fb}_s{{0,1,2}}/eval_V_*S16.json, eval_{{T1,T2,T3}}_sel_S32.json"]}
            for t, fams in CROSS.items():
                ets = [load(MIRROR / f"{fb}_s{sd}" / f"eval_{t}_sel_S32.json") for sd in (0, 1, 2)]
                frow[t] = agg([t_metrics(e) for e in ets], FLOW)
                for f in fams:
                    frow[f] = agg([fam_metrics(e, f) for e in ets], FLOW)
                frow[t + "a"] = agg([t_metrics(load(MIRROR / f"{fb}_s{sd}" / f"eval_{t}a_sel_S32.json"))
                                     for sd in (0, 1, 2)], FLOW)
            frow["T4"] = agg([t_metrics(load(MIRROR / f"{fb}_s{sd}" / "eval_T4_sel_S32.json"))
                              for sd in (0, 1, 2)], FLOW)
            rows.append(frow)
    rows.sort(key=lambda r: (r["model"].startswith("ours"), r["row"]))
    (RES / "ood_table.json").write_text(json.dumps(rows, indent=2))

    L = ["# Geometry-shift table (generated by scripts/R_collect.py)", "",
         "Protocol: docs/protocol.md. Each row = protocol-selected config (selected on V only; "
         "see selection.md). V = mean over the 2 sibling pairs; T1 = concave_cr150_wa30, n=5,346. "
         "Flows: V S=16, T1 S=32, 25 Euler steps, sampler chosen on V. mean ± std over seeds (n in col). "
         "(prov.) = selection not yet complete. Cross-die stress test (extreme OOD): T2 = die corner radius 8 "
         "(cross_cr8_wa0 + cross_rect_cr8_wa0, n=500), T3 = die corner radius 12 (cross_cr12_wa0 + "
         "cross_rect_cr12_wa0, n=500), each pooled over cross / rectangular blank, on the REBUILT input surface "
         "(die mid-surface clipped at the punch stroke + punch face); flows S=32. "
         "T4 = training-scale cross die (cross_scaled_nonuniform_cr9.6_wa0, n=500, rebuilt input), its own geometry, never pooled with T2/T3. "
         "Secondary: per-blank rows, and T2a/T3a = same sims on the as-delivered (die-only) input. "
         "Source JSONs: runs/R_sel_*, runs/R_flow_*.", ""]
    for split in ("V", "T1", "T2", "T3", "T4", *CROSS["T2"], *CROSS["T3"], "T2a", "T3a"):
        if split == "T2a":
            L += ["## Secondary: as-delivered cross-die input (die-only surface, no top face)", ""]
        if split in CROSS["T2"] + CROSS["T3"] and split == CROSS["T2"][0]:
            L += ["## Secondary: T2/T3 per blank shape (cross vs cross_rect)", ""]
        L += [f"{'###' if split.startswith('cross') or split.endswith('a') else '##'} {split}", "", "| model | cfg | seeds | " + " | ".join(HDR[k] for k in FLOW) + " |",
              "|---" * (3 + len(FLOW)) + "|"]
        for r in rows:
            c = r.get(split)
            L.append(f"| {r['row']}{' (prov.)' if r['provisional'] else ''} | {r['cfg']} | "
                     f"{c['n_seeds'] if c else 0} | "
                     + " | ".join(fmt(c, k) if k in r["metrics"] else "n/a" for k in FLOW) + " |")
        L.append("")
    (RES / "ood_table.md").write_text("\n".join(L) + "\n")
    print(f"wrote {RES / 'ood_table.md'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
