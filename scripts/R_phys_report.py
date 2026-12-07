#!/usr/bin/env python
"""Write results/phys.md from R_phys_eval JSONs (only files that exist)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "runs/R_phys_eval"
OUT = ROOT / "results/phys.md"


def ld(p):
    p = EV / p
    return (json.load(open(p)), p) if p.exists() else (None, p)


def f(x, d=4):
    return "n/a" if x is None else (f"{x:.{d}f}" if abs(x) >= 1e-2 else f"{x:.2e}")


def row(name, m, pre, thick_pre):
    g = lambda k: m.get(pre + k)  # noqa: E731
    t = lambda k: m.get(thick_pre + k)  # noqa: E731
    return (f"| {name} | {f(g('hotspot_iou'))} | {f(g('mae_eps1'))} | {f(g('mae_eps2'))} | "
            f"{f(m.get('flow/trace_abs_mean')) if pre == 'flow/' and thick_pre.startswith('flow/ch3') else '0 (by constr.)'} | "
            f"{f(t('_mae_vs_eps_t'))} | {f(t('_top5_mae_vs_eps_t'))} | {f(t('_top5_bias_vs_eps_t'))} | "
            f"{f(t('_mae_vs_global_zz'))} |")


HDR = ("| Row | IoU | MAE e1 | MAE e2 | trace res. (per sample) | eps_zz MAE vs FE eps_t | "
       "top-5% abs(eps_t) MAE | top-5% bias | eps_zz MAE vs global zz |\n|---|---|---|---|---|---|---|---|---|")


def block(title, flow, files):
    lines = [f"### {title}", "", HDR]
    srcs = []
    m0 = None
    for eta, fn in files:
        d, p = ld(fn)
        if d is None:
            lines.append(f"| eta={eta} | (pending: {p.name}) |||||||| ")
            continue
        srcs.append(str(p.relative_to(ROOT)))
        m = d["metrics"]
        if eta == 0:
            m0 = m
            lines.append(row("anchor (ezz=-(e1+e2))", m, "anchor/", "anchor/proj"))
        lines.append(row(f"flow eta={eta} (ch3 as eps_zz)", m, "flow/", "flow/ch3"))
        if eta == 0:
            lines.append(row("flow eta=0 + projection eps_zz:=-(e1+e2)", m, "flow/", "flow/proj"))
    if m0 is not None:
        lines.append("")
        lines.append(f"FE reference: mean abs(tr E_FE) = {f(m0.get('flow/fe_trace_abs'))}; "
                     f"mean abs(e1+e2+zz_global) of the FE labels = {f(m0.get('flow/fe_label_trace_global_abs'))}; "
                     f"trace of the sample mean (eta=0) = {f(m0.get('flow/trace_of_mean_abs'))}.")
    lines.append("")
    lines.append("Sources: " + ", ".join(srcs))
    return "\n".join(lines)


def main():
    parts = ["# Physics results (Appendix D)", "",
             "eps_t = FE through-thickness strain tr(E) - e1 - e2 (frame invariant). global zz = "
             "strain_tensor_mean[:,2], the label the paper flows were trained on. Trace residual = mean over "
             "samples and valid voxels of abs(e1+e2+ch3), as in the paper. Projection row: e1/e2 from the "
             "eta=0 sample mean, eps_zz := -(e1+e2) (trace 0 by construction). Top-5%: voxels in the top 5% "
             "of abs(eps_t) per part (thinning-critical); bias = mean(pred - eps_t) there, positive = "
             "thinning under-predicted where eps_t < 0. Metrics are means of per-batch means (batch 8, "
             "shuffle seed 0, per-batch sampling seed 1000+i), S=32, 25 Euler steps.", ""]
    for flow, lab in (("h2p_flow_v2", "SLAT-1 paper flow (global-zz channel)"),
                      ("h2p_slat2_v2", "SLAT-2 paper flow (global-zz channel)"),
                      ("R_phys_flowT20k_lr2e-4_slat1", "SLAT-1 eps_t flow, 20k, lr 2e-4"),
                      ("R_phys_flowT20k_lr2e-4_slat2", "SLAT-2 eps_t flow, 20k, lr 2e-4"),
                      ):
        if flow.startswith("h2p"):
            files = [(0, f"{flow}_test_eta0_b100_merged.json")] + \
                    [(e, f"{flow}_test_eta{e}_b100.json") for e in (0.05, 0.1, 0.3)]
            parts.append(block(f"{lab}: first 100 test batches (800 sims)", flow, files))
            files = [(0, f"{flow}_test_eta0_full_merged.json")]
            parts.append(block(f"{lab}: full test (3,247 sims), eta=0", flow, files))
        else:
            files = [(e, f"{flow}_test_eta{e}_b100.json") for e in (0, 0.05, 0.1, 0.3)]
            parts.append(block(f"{lab}: first 100 test batches (800 sims)", flow, files))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n\n".join(parts) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
