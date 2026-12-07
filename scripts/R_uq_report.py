#!/usr/bin/env python
"""Write results/{calib,uq,profile}.md from R_uq_analyze outputs (only what exists)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AN = ROOT / "runs/R_uq_analysis"
EV = ROOT / "runs/R_phys_eval"
RES = ROOT / "results"
FLOWS = (("h2p_flow_v2", "SLAT-1", "s1_v1"), ("h2p_slat2_v2", "SLAT-2", "v1_slat2"))


def ld(p):
    return json.load(open(p)) if Path(p).exists() else None


def e(x):
    return "n/a" if x is None else (f"{x:.3f}" if abs(x) >= 0.1 else f"{x:.2e}")


def rel(p):
    return str(Path(p).relative_to(ROOT))


SCORE = """Definitions (all on the major strain e1; calibration set = first 100 validation batches = 800 validation
simulations; evaluation = full test split, 3,247 simulations; S = 32 flow samples):
- Raw: the central sample-quantile interval of the flow samples at the nominal level.
- CQR-add (the paper's method, scripts/11_conformal.py): per nominal level l, the score is the per-voxel signed distance
  outside the raw interval, s = max(lo - y, y - hi). Scores are pooled over all valid voxels of the validation parts;
  qhat = empirical quantile at ceil((n+1) l)/n; the interval is widened by qhat on both sides.
- NORM: per-voxel normalized residual s = abs(y - mean)/sd (sd = sample std), pooled over validation voxels; the interval is
  mean +- qhat sd.
- Coverage of the pooled-voxel methods is VOXEL-MARGINAL: the fraction of all test voxels inside their interval. Voxels of
  one part are dependent, so the split-conformal finite-sample guarantee does not formally apply to the voxel pool.
  These numbers are empirical.
- PART (E13a): one score per simulation, s_p = 90th percentile over the part's voxels of the NORM score;
  qhat_p = ceil((n_p+1) 0.9)/n_p quantile over the 800 validation simulations. Simulations are exchangeable (random split),
  so split conformal guarantees P(test part has >= 90% of its voxels covered) >= 0.9 in finite samples. Reported: the
  fraction of test parts with s_p <= qhat_p ("part-level coverage"), the voxel coverage that interval achieves, and the
  mean width.
"""


def calib():
    out = ["# Calibration (Appendix E)", "", SCORE]
    for flow, lab, anc in FLOWS:
        p = AN / f"calib_{flow}.json"
        d = ld(p)
        if d is None:
            out.append(f"## {lab}: pending ({p.name})")
            continue
        f = d["flow_S32"]
        out += [f"## {lab} flow ({flow}, best.pt), S=32", "", f"Source: {rel(p)}", "",
                "| nominal | raw cov | raw width | CQR-add cov | CQR-add width | NORM cov | NORM width |",
                "|---|---|---|---|---|---|---|"]
        for l, v in f["levels"].items():
            out.append(f"| {l} | {v['raw_cov']:.3f} | {e(v['raw_width'])} | {v['cqr_cov']:.3f} | {e(v['cqr_width'])} | "
                       f"{v['norm_cov']:.3f} | {e(v['norm_width'])} |")
        pp = f["part90"]
        out += ["", f"Part-level conformal (90%): part coverage {pp['part_cov']:.3f} over {pp['n_test_parts']} test parts "
                f"(target >= 0.9), voxel coverage {pp['voxel_cov']:.3f}, mean width {e(pp['width'])} "
                f"(qhat {pp['qhat']:.2f} sd; calibrated on {pp['n_val_parts']} validation parts).", ""]
        a = d.get(f"anchor_{anc}")
        if a:
            pa = a["part90_abs"]
            out += [f"Anchor {anc} (deterministic, ABS score abs(y - a)): voxel conformal 90% coverage "
                    f"{a['levels']['0.9']['abs_cov']:.3f}, width {e(a['levels']['0.9']['abs_width'])}; part-level 90%: "
                    f"part coverage {pa['part_cov']:.3f}, voxel coverage {pa['voxel_cov']:.3f}, width {e(pa['width'])}.", ""]
    (RES / "calib.md").write_text("\n".join(out) + "\n")


def uq():
    out = ["# Uncertainty baselines at matched nominal coverage (Appendix E)", "",
           "In-distribution test split (3,247 sims); conformal calibration on the first 100 validation batches (800 sims), "
           "nominal 90%, eps1. Point metrics (IoU, MAE) on the full test split. CRPS is per voxel, averaged over voxels: "
           "for the anchor, the predictive is anchor + validation residual pool (exact CRPS); for the ensemble, Gaussian "
           "with member std (raw) or conformally scaled std; for the flow, the S=32 samples (raw). Latency per part: see "
           "profile.md.", "",
           "| Method | IoU | MAE e1 | raw Cov@90 | raw W@90 | conformal Cov@90 | conformal W@90 | part-level cov (90%) | CRPS |",
           "|---|---|---|---|---|---|---|---|---|"]
    srcs = []
    for flow, lab, anc in FLOWS:
        d = ld(AN / f"calib_{flow}.json")
        if d is None:
            continue
        srcs.append(rel(AN / f"calib_{flow}.json"))
        a = d[f"anchor_{anc}"]
        out.append(f"| {lab} anchor + conformal (ABS) | {a['point']['hotspot_iou']:.4f} | {e(a['point']['mae_eps1'])} | n/a | n/a | "
                   f"{a['levels']['0.9']['abs_cov']:.3f} | {e(a['levels']['0.9']['abs_width'])} | {a['part90_abs']['part_cov']:.3f} | "
                   f"{e(a['crps_abs_pool'])} |")
        if lab == "SLAT-2":
            en = ld(AN / "ensemble_slat2.json")
            if en:
                srcs.append(rel(AN / "ensemble_slat2.json"))
                x = en["ensemble"]
                out.append(f"| SLAT-2 3-anchor ensemble + conformal (NORM) | {x['point']['hotspot_iou']:.4f} | "
                           f"{e(x['point']['mae_eps1'])} | {x['raw_gauss_cov90']:.3f} | {e(x['raw_gauss_width90'])} | "
                           f"{x['levels']['0.9']['norm_cov']:.3f} | {e(x['levels']['0.9']['norm_width'])} | "
                           f"{x['part90_norm']['part_cov']:.3f} | {e(x['crps_gauss_conformal'])} (raw {e(x['crps_gauss_raw'])}) |")
                out.append(f"| SLAT-2 3-anchor ensemble + conformal (ABS on mean) | same | same | | | "
                           f"{x['levels']['0.9']['abs_cov']:.3f} | {e(x['levels']['0.9']['abs_width'])} | "
                           f"{x['part90_abs']['part_cov']:.3f} | {e(x['crps_abs_pool'])} |")
        f = d["flow_S32"]; v = f["levels"]["0.9"]; fp = d["flow_point"]
        out.append(f"| {lab} StrainFlow + conformal (CQR-add) | {fp['hotspot_iou']:.4f} | {e(fp['mae_eps1'])} | {v['raw_cov']:.3f} | "
                   f"{e(v['raw_width'])} | {v['cqr_cov']:.3f} | {e(v['cqr_width'])} | {f['part90']['part_cov']:.3f} | "
                   f"{e(f['crps_raw'])} (raw) |")
        out.append(f"| {lab} StrainFlow + conformal (NORM) | same | same | | | {v['norm_cov']:.3f} | {e(v['norm_width'])} | | |")
    out += ["", "Sources: " + ", ".join(srcs)]
    (RES / "uq.md").write_text("\n".join(out) + "\n")


def profile():
    out = ["# Accuracy / latency / calibration profile (Appendix K)", "",
           "S = number of flow samples (first S of the same 32 cached samples per part; S=0 = anchor only). IoU/MAE "
           "from the full-test GPU eval (per-batch means). Calibration: CQR-add conformal at 90%, calibrated on the "
           "800-sim validation subset with the same S. For S=1, ABS conformal around the single sample.", ""]
    for flow, lab, anc in FLOWS:
        g = ld(EV / f"{flow}_test_eta0_full_merged.json")
        pr = ld(AN / f"profile_{flow}.json")
        an = ld(EV / f"anchor_{anc}_test.json")
        cal = ld(AN / f"calib_{flow}.json")
        tm = ld(EV / f"timing_{flow}_idle.json")
        if g is None:
            continue
        m = g["metrics"]
        out += [f"## {lab} ({flow})", "", "| S | IoU | MAE e1 | raw W@90 | raw Cov@90 | conformal Cov@90 | conformal W@90 | "
                "s/part batch 1 | s/part batch 8 |", "|---|---|---|---|---|---|---|---|---|"]

        def t(S, b):
            if not tm:
                return "pending"
            r = [x for x in tm["rows"] if x["S"] == S and x["batch"] == b and x["sampler"] in ("vec", "none")]
            return f"{r[0]['s_per_part_median']:.3f}" if r else "n/a"
        if an:
            c0 = cal[f"anchor_{anc}"]["levels"]["0.9"] if cal else None
            out.append(f"| 0 (anchor) | {an['metrics']['hotspot_iou']:.4f} | {e(an['metrics']['mae_eps1'])} | n/a | n/a | "
                       f"{c0['abs_cov']:.3f} | {e(c0['abs_width'])} | {t(0,1)} | {t(0,8)} |" if c0 else
                       f"| 0 (anchor) | {an['metrics']['hotspot_iou']:.4f} | {e(an['metrics']['mae_eps1'])} | n/a | n/a | pending | pending | {t(0,1)} | {t(0,8)} |")
        for S in (1, 4, 8, 16, 32):
            p = (pr or {}).get("by_S", {}).get(str(S))
            if S == 1:
                cc = (f"{p['abs_conformal']['cov90']:.3f} | {e(p['abs_conformal']['width90'])}" if p else "pending | pending")
                out.append(f"| 1 | {m['S1/hotspot_iou']:.4f} | {e(m['S1/mae_eps1'])} | n/a | n/a | {cc} | {t(1,1)} | {t(1,8)} |")
            else:
                cc = (f"{p['cqr_cov90']:.3f} | {e(p['cqr_width90'])}" if p else "pending | pending")
                out.append(f"| {S} | {m[f'S{S}/hotspot_iou']:.4f} | {e(m[f'S{S}/mae_eps1'])} | {e(m[f'S{S}/width90_eps1'])} | "
                           f"{m[f'S{S}/coverage90_eps1']:.3f} | {cc} | {t(S,1)} | {t(S,8)} |")
        srcs = [rel(EV / f"{flow}_test_eta0_full_merged.json")] + [rel(x) for x in (AN / f"profile_{flow}.json",
                EV / f"timing_{flow}_idle.json") if x.exists()]
        out += ["", "Sources: " + ", ".join(srcs), ""]
        if tm:
            out += [f"Timing conditions: {tm['gpu']}; GPU state before: {'; '.join(tm['smi_before'])}. "
                    "Vectorized, length-grouped sampler (25 Euler steps), includes host-to-device copy, excludes data loading. "
                    "Paper-style sequential sampler at batch 1: " + ", ".join(
                        f"S={x['S']}: {x['s_per_part_median']:.2f} s" for x in tm["rows"] if x["sampler"] == "loop"), ""]
    out += ["## Latency conditions", "",
            "Measured on one NVIDIA H200 NVL with no other process on that GPU (idle before the run). Median over "
            "24 parts after 2 warm-up calls (batch 1) or 3 calls of 8 parts (batch 8).", ""]
    (RES / "profile.md").write_text("\n".join(out) + "\n")


OOD_RUN = "R_flow_ours_slat2_r10_st4k_s0"


def ood():
    """Conformal coverage under geometry shift. Files runs/R_uq_analysis/calib_ood_<cal>_<test>.json."""
    files = sorted(AN.glob(f"calib_ood_{OOD_RUN}_*.json"))
    if not files:
        return
    out = ["# OOD calibration: conformal under geometry shift", "",
           f"Model: main-protocol SLAT-2 flow {OOD_RUN} (final.pt, V-selected sampler tau 1.0, eta 0.1, S=32). "
           "Every set is the first 100 shuffled batches (800 sims) of that set. Calibration sets: in-distribution "
           "validation (shipped val split of the training families) or V (held-out validation families, never used "
           "for T1). Scores and definitions as in calib.md (CQR-add = paper method, NORM, PART = part-level "
           "split conformal).", "",
           "| calibration -> test | raw Cov@90 | raw W@90 | CQR-add Cov@90 | CQR-add W@90 | NORM Cov@90 | NORM W@90 | "
           "part-level cov (90%) | part-level voxel cov | IoU | MAE e1 |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for f in files:
        d = json.load(open(f)); x = d["flow_S32"]; v = x["levels"]["0.9"]; pp = x["part90"]; fp = d["flow_point"]
        out.append(f"| {d['cal_tag'].replace('_sel','')} -> {d['test_tag'].replace('_sel','')} | {v['raw_cov']:.3f} | {e(v['raw_width'])} | "
                   f"{v['cqr_cov']:.3f} | {e(v['cqr_width'])} | {v['norm_cov']:.3f} | {e(v['norm_width'])} | "
                   f"{pp['part_cov']:.3f} | {pp['voxel_cov']:.3f} | {fp['hotspot_iou']:.4f} | {e(fp['mae_eps1'])} |")
    out += ["", "All levels (0.5-0.95) per row are in the JSONs. Sources: " + ", ".join(rel(f) for f in files)]
    notes = AN / "calib_ood_reading.md"
    if notes.exists():
        out.append(notes.read_text())
    (RES / "calib_ood.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    RES.mkdir(parents=True, exist_ok=True)
    calib(); uq(); profile(); ood()
    print("written")
