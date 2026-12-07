#!/usr/bin/env python
"""CPU analysis of the uncertainty / physics prediction caches (Appendices E, K).

Caches (one npz per loader batch, valid voxels only):
  flow:   runs/R_uq_cache/<flow>_{test,val}_eta0/b#####.npz
          keys sim_id, nvox, y1, y2, eps_t, ezz, a1, a2, r1 (S,V f16), r2, ch3, coords
  anchor: runs/R_uq_cache/anchor_<run>_{test,val}/b#####.npz  keys sim_id nvox y1 y2 a1 a2
Batches come from the same loader (batch 8, shuffle seed 0), so file b##### of a
flow cache and an anchor cache with the same feature set hold the same sims.

Conformal definitions (all on eps1, the major strain):
  CQR-add (paper, scripts/11_conformal.py): per level l, raw interval = sample
     quantiles [(1-l)/2, (1+l)/2]; score s = max(lo - y, y - hi) per VOXEL pooled
     over validation parts; qhat = quantile(s, ceil((n+1)l)/n); interval widened by qhat.
  NORM: s = |y - mean| / sd per voxel, sd = sample std (flow) or member std + gamma
     (ensemble, gamma = median val member std); interval mean +- qhat sd.
  ABS: s = |y - point| (deterministic anchor), interval point +- qhat.
  PART: one score per simulation = q90 over the part's voxels of the NORM (or ABS)
     score; qhat_part = quantile over validation parts at ceil((n_p+1)0.9)/n_p.
Voxel-pooled conformal gives marginal coverage over voxels only under voxel
exchangeability, which does not hold (voxels within a part are dependent); the
part-level construction uses exchangeable simulations, so P(test part has >= 90%
of its voxels covered) >= 0.9 holds in finite samples (split conformal).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LEVELS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
FLC0 = 0.34358


# ----------------------------------------------------------------------------- io
def load_cache(d, max_files=None, keep_samples=True):
    files = sorted(Path(d).glob("b*.npz"))
    if max_files:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(d)
    parts = {}
    bidx, pidx = [], []
    for f in files:
        z = np.load(f)
        nv = z["nvox"]
        b = int(f.stem[1:])
        bidx.append(np.full(nv.sum(), b, np.int32))
        pidx.append(np.repeat(z["sim_id"], nv))
        for k in z.files:
            if k in ("sim_id", "nvox"):
                continue
            if k in ("r1", "r2") and not keep_samples:
                continue
            parts.setdefault(k, []).append(z[k])
        parts.setdefault("_sim", []).append(z["sim_id"])
        parts.setdefault("_nvox", []).append(nv)
        parts.setdefault("_batch_of_part", []).append(np.full(len(nv), b))
    out = {}
    for k, v in parts.items():
        out[k] = np.concatenate(v, axis=1 if k in ("r1", "r2") else 0)
    out["batch"] = np.concatenate(bidx)
    out["part"] = np.concatenate(pidx)
    out["files"] = [f.name for f in files]
    return out


def part_slices(c):
    ends = np.cumsum(c["_nvox"])
    return [slice(e - n, e) for e, n in zip(ends, c["_nvox"])]


def quantile_sorted(xs, q):
    """Linear-interpolated quantile along axis 0 of pre-sorted xs (torch.quantile)."""
    S = xs.shape[0]
    pos = q * (S - 1)
    lo = int(math.floor(pos)); hi = min(lo + 1, S - 1); w = pos - lo
    return xs[lo] * (1 - w) + xs[hi] * w


def cq(scores, level):
    n = len(scores)
    return float(np.quantile(scores, min(1.0, math.ceil((n + 1) * level) / n)))


# ------------------------------------------------------------------ point metrics
def flc(e2):
    return np.where(e2 <= 0, FLC0 - e2, FLC0 + 0.13 * (1 - np.exp(-6 * e2)))


def point_metrics(c, p1, p2):
    """Replicates strainflow.eval.metrics.evaluate_batch, mean of per-batch means."""
    rows = []
    sl = part_slices(c)
    bop = c["_batch_of_part"]
    for b in np.unique(bop):
        ps = [sl[i] for i in np.where(bop == b)[0]]
        idx = np.r_[tuple(ps)] if ps else np.array([], int)
        y1, y2 = c["y1"][idx], c["y2"][idx]
        q1, q2 = p1[idx], p2[idx]
        ious = []
        for s in ps:
            if s.stop - s.start < 20:
                continue
            a, t = p1[s], c["y1"][s]
            hp = a >= np.quantile(a, 0.95); ht = t >= np.quantile(t, 0.95)
            u = (hp | ht).sum()
            if u:
                ious.append((hp & ht).sum() / u)
        mp, mt = flc(q2) - q1, flc(y2) - y1
        rows.append({"hotspot_iou": np.mean(ious) if ious else np.nan,
                     "mae_eps1": np.abs(q1 - y1).mean(), "mae_eps2": np.abs(q2 - y2).mean(),
                     "p95_abs_err_eps1": np.quantile(np.abs(q1 - y1), 0.95),
                     "flc_margin_mae": np.abs(mp - mt).mean(),
                     "flc_sign_err": ((mp < 0) != (mt < 0)).mean()})
    return {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}


# ----------------------------------------------------------------- flow helpers
def flow_samples(c, k=None):
    r = c["r1"] if k is None else c["r1"][:k]
    return c["a1"][None].astype(np.float32) + r.astype(np.float32)


def crps_samples(s, y, chunk=2_000_000):
    """Sample CRPS E|X-y| - 0.5 E|X-X'| per voxel, mean (exact for the sample set)."""
    S = s.shape[0]
    tot = 0.0
    for i in range(0, s.shape[1], chunk):
        x = np.sort(s[:, i:i + chunk], axis=0)
        yy = y[i:i + chunk]
        e_xy = np.abs(x - yy[None]).mean(0)
        # E|X-X'| for sorted samples: (2/S^2) sum_i (2i - S + 1) x_(i)
        w = (2 * np.arange(S) - S + 1)[:, None]
        e_xx = 2.0 * (w * x).sum(0) / (S * S)
        tot += (e_xy - 0.5 * e_xx).sum()
    return tot / s.shape[1]


def crps_gauss(mu, sd, y):
    from scipy.stats import norm
    z = (y - mu) / sd
    return float(np.mean(sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))))


def crps_pool(point, y, pool, n_sub=200_000, seed=0):
    """CRPS of predictive point + R, R ~ empirical residual pool (exact)."""
    rng = np.random.default_rng(seed)
    R = np.sort(pool if len(pool) <= n_sub else rng.choice(pool, n_sub, replace=False))
    n = len(R)
    cs = np.concatenate([[0.0], np.cumsum(R)])
    z = (y - point)
    k = np.searchsorted(R, z)
    e_xy = (z * k - cs[k] + (cs[n] - cs[k]) - z * (n - k)) / n
    w = 2 * np.arange(n) - n + 1
    e_xx = 2.0 * (w * R).sum() / (n * n)
    return float(np.mean(e_xy - 0.5 * e_xx))


def part_scores(c, vox_scores, q=0.9):
    return np.array([np.quantile(vox_scores[s], q) for s in part_slices(c)])


# ------------------------------------------------------------------ analyses
def calib_flow(cv, ct, k=None):
    """E6 table + NORM + PART for flow caches (val -> test)."""
    sv, st = flow_samples(cv, k), flow_samples(ct, k)
    sv.sort(axis=0); st.sort(axis=0)
    yv, yt = cv["y1"], ct["y1"]
    out = {"levels": {}, "n_val_parts": len(cv["_sim"]), "n_test_parts": len(ct["_sim"]),
           "n_val_vox": int(len(yv)), "n_test_vox": int(len(yt)), "S": int(sv.shape[0])}
    for l in LEVELS:
        q = (1 - l) / 2
        lov, hiv = quantile_sorted(sv, q), quantile_sorted(sv, 1 - q)
        lot, hit = quantile_sorted(st, q), quantile_sorted(st, 1 - q)
        qh = cq(np.maximum(lov - yv, yv - hiv), l)
        out["levels"][str(l)] = {
            "raw_cov": float(((yt >= lot) & (yt <= hit)).mean()),
            "raw_width": float((hit - lot).mean()),
            "cqr_qhat": qh,
            "cqr_cov": float(((yt >= lot - qh) & (yt <= hit + qh)).mean()),
            "cqr_width": float((hit - lot).mean() + 2 * qh)}
    # NORM
    mv, mt = sv.mean(0), st.mean(0)
    sdv, sdt = sv.std(0, ddof=1) + 1e-8, st.std(0, ddof=1) + 1e-8
    nv, nt = np.abs(yv - mv) / sdv, np.abs(yt - mt) / sdt
    for l in LEVELS:
        qh = cq(nv, l)
        d = out["levels"][str(l)]
        d["norm_qhat"] = qh
        d["norm_cov"] = float((nt <= qh).mean())
        d["norm_width"] = float((2 * qh * sdt).mean())
    # PART (90%)
    pv, pt = part_scores(cv, nv), part_scores(ct, nt)
    qp = cq(pv, 0.9)
    out["part90"] = {"qhat": qp, "part_cov": float((pt <= qp).mean()),
                     "voxel_cov": float((nt <= qp).mean()), "width": float((2 * qp * sdt).mean()),
                     "n_val_parts": int(len(pv)), "n_test_parts": int(len(pt))}
    out["crps_raw"] = float(crps_samples(st, yt))
    return out


def calib_point(cv, ct, pv_pt, sd=None, gamma=None):
    """Deterministic point predictor (anchor or ensemble mean)."""
    (p_v, p_t) = pv_pt
    yv, yt = cv["y1"], ct["y1"]
    out = {"levels": {}}
    rv = yv - p_v
    for l in LEVELS:
        qh = cq(np.abs(rv), l)
        out["levels"][str(l)] = {"abs_qhat": qh,
                                 "abs_cov": float((np.abs(yt - p_t) <= qh).mean()),
                                 "abs_width": 2 * qh}
    out["crps_abs_pool"] = crps_pool(p_t, yt, rv)
    pv = part_scores(cv, np.abs(rv)); pt = part_scores(ct, np.abs(yt - p_t))
    qp = cq(pv, 0.9)
    out["part90_abs"] = {"qhat": qp, "part_cov": float((pt <= qp).mean()),
                         "voxel_cov": float((np.abs(yt - p_t) <= qp).mean()), "width": 2 * qp}
    if sd is not None:
        sdv, sdt = sd
        out["gamma"] = gamma
        out["raw_gauss_cov90"] = float((np.abs(yt - p_t) <= 1.6449 * sdt).mean())
        out["raw_gauss_width90"] = float((2 * 1.6449 * sdt).mean())
        out["crps_gauss_raw"] = crps_gauss(p_t, np.maximum(sdt, 1e-8), yt)
        nv = np.abs(rv) / (sdv + gamma); nt = np.abs(yt - p_t) / (sdt + gamma)
        for l in LEVELS:
            qh = cq(nv, l)
            d = out["levels"][str(l)]
            d["norm_qhat"] = qh; d["norm_cov"] = float((nt <= qh).mean())
            d["norm_width"] = float((2 * qh * (sdt + gamma)).mean())
        q90 = out["levels"]["0.9"]["norm_qhat"]
        out["crps_gauss_conformal"] = crps_gauss(p_t, (sdt + gamma) * q90 / 1.6449, yt)
        pv = part_scores(cv, nv); pt = part_scores(ct, nt); qp = cq(pv, 0.9)
        out["part90_norm"] = {"qhat": qp, "part_cov": float((pt <= qp).mean()),
                              "voxel_cov": float((nt <= qp).mean()),
                              "width": float((2 * qp * (sdt + gamma)).mean())}
    return out


def check_aligned(a, b):
    assert len(a["_sim"]) == len(b["_sim"]) and (a["_sim"] == b["_sim"]).all(), "cache misaligned"
    assert np.allclose(a["y1"], b["y1"]), "targets differ"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calib", "uq", "strata", "profile"])
    ap.add_argument("--flow", required=False)
    ap.add_argument("--anchors", nargs="*", default=[])
    ap.add_argument("--cache-root", default=str(ROOT / "runs/R_uq_cache"))
    ap.add_argument("--val-files", type=int, default=100)
    ap.add_argument("--profile", type=int, nargs="*", default=[1, 4, 8, 16, 32])
    ap.add_argument("--cal-tag", default="val_eta0", help="cache dir suffix for calibration")
    ap.add_argument("--test-tag", default="test_eta0", help="cache dir suffix for evaluation")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cr = Path(args.cache_root)
    res = {"cmd": args.cmd, "flow": args.flow, "anchors": args.anchors,
           "cal_tag": args.cal_tag, "test_tag": args.test_tag}
    if args.cmd in ("calib", "profile", "strata"):
        ct = load_cache(cr / f"{args.flow}_{args.test_tag}")
        res["test_files"] = len(ct["files"])
    if args.cmd in ("calib", "profile"):
        cv = load_cache(cr / f"{args.flow}_{args.cal_tag}", max_files=args.val_files)
        res["val_files"] = len(cv["files"])
    if args.cmd == "calib":
        res["flow_S32"] = calib_flow(cv, ct)
        res["flow_point"] = point_metrics(ct, flow_samples(ct).mean(0),
                                          ct["a2"] + ct["r2"].astype(np.float32).mean(0))
        for a in args.anchors:
            av = load_cache(cr / f"anchor_{a}_val", max_files=args.val_files)
            at = load_cache(cr / f"anchor_{a}_test")
            check_aligned(av, cv); check_aligned(at, ct)
            res[f"anchor_{a}"] = calib_point(av, at, (av["a1"], at["a1"]))
            res[f"anchor_{a}"]["point"] = point_metrics(at, at["a1"], at["a2"])
    elif args.cmd == "uq":
        # ensemble of anchors (args.anchors), aligned on same split ordering
        Av = [load_cache(cr / f"anchor_{a}_val", max_files=args.val_files) for a in args.anchors]
        At = [load_cache(cr / f"anchor_{a}_test") for a in args.anchors]
        for x in Av[1:]:
            check_aligned(Av[0], x)
        for x in At[1:]:
            check_aligned(At[0], x)
        cv, ct = Av[0], At[0]
        res["val_parts_used"] = int(len(cv["_sim"]))
        m1v = np.mean([x["a1"] for x in Av], 0); m1t = np.mean([x["a1"] for x in At], 0)
        s1v = np.std([x["a1"] for x in Av], 0, ddof=1); s1t = np.std([x["a1"] for x in At], 0, ddof=1)
        gamma = float(np.median(s1v))
        res["ensemble"] = calib_point(cv, ct, (m1v, m1t), sd=(s1v, s1t), gamma=gamma)
        res["ensemble"]["point"] = point_metrics(ct, m1t, np.mean([x["a2"] for x in At], 0))
        for a, x, y in zip(args.anchors, Av, At):
            res[f"member_{a}"] = {"point": point_metrics(y, y["a1"], y["a2"])}
    elif args.cmd == "profile":
        res["by_S"] = {}
        for k in args.profile:
            if k == 1:
                sv, st = flow_samples(cv, 1)[0], flow_samples(ct, 1)[0]
                d = calib_point(cv, ct, (sv, st))
                res["by_S"]["1"] = {"abs_conformal": {"cov90": d["levels"]["0.9"]["abs_cov"],
                                                      "width90": d["levels"]["0.9"]["abs_width"]}}
            else:
                d = calib_flow(cv, ct, k)
                res["by_S"][str(k)] = {"raw_cov90": d["levels"]["0.9"]["raw_cov"],
                                       "raw_width90": d["levels"]["0.9"]["raw_width"],
                                       "cqr_cov90": d["levels"]["0.9"]["cqr_cov"],
                                       "cqr_width90": d["levels"]["0.9"]["cqr_width"],
                                       "norm_cov90": d["levels"]["0.9"]["norm_cov"],
                                       "norm_width90": d["levels"]["0.9"]["norm_width"],
                                       "part90": d["part90"], "crps_raw": d["crps_raw"]}
    elif args.cmd == "strata":
        res.update(strata(ct))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps(res, indent=1, default=float)[:6000])


def strata(ct):
    from strainflow.data.dataset import THETA_COLS, load_index
    from strainflow.data.paths import default_data_root
    idx = load_index(default_data_root()).set_index("index")
    p1 = flow_samples(ct).mean(0)
    p2 = ct["a2"] + ct["r2"].astype(np.float32).mean(0)
    y1, y2 = ct["y1"], ct["y2"]
    err = np.abs(p1 - y1)
    aerr = np.abs(ct["a1"] - y1)
    margin = flc(y2) - y1
    sl = part_slices(ct)
    # hotspot FN per voxel: in true top-5% of its part but not in predicted top-5%
    hot_t = np.zeros(len(y1), bool); fn = np.zeros(len(y1), bool); fn_a = np.zeros(len(y1), bool)
    per_part = []
    for s, sid in zip(sl, ct["_sim"]):
        t = y1[s]; p = p1[s]; a = ct["a1"][s]
        ht = t >= np.quantile(t, 0.95); hp = p >= np.quantile(p, 0.95); ha = a >= np.quantile(a, 0.95)
        hot_t[s] = ht; fn[s] = ht & ~hp; fn_a[s] = ht & ~ha
        u = (ht | hp).sum()
        per_part.append({"sim": int(sid), "mae": float(err[s].mean()), "max_err": float(err[s].max()),
                         "anchor_mae": float(aerr[s].mean()),
                         "iou": float((ht & hp).sum() / u) if u else np.nan,
                         "hot_fn_rate": float((ht & ~hp).sum() / max(ht.sum(), 1)),
                         "min_margin_true": float(margin[s].min())})
    pp = pd.DataFrame(per_part)
    pp["family"] = idx.loc[pp["sim"], "family"].values
    # process-grid boundary: any theta at the min/max level within its family grid (params with >1 level)
    th = idx.loc[pp["sim"], list(THETA_COLS)]
    bnd = np.zeros(len(pp), bool)
    for fam, g in idx.groupby("family"):
        rowsel = (pp["family"] == fam).values
        for col in THETA_COLS:
            lv = np.unique(g[col].round(9))
            if len(lv) < 3:
                continue
            v = th[col].values[rowsel].round(9)
            bnd[rowsel] |= (v == lv.min()) | (v == lv.max())
    pp["grid_boundary"] = bnd
    out = {"n_parts": len(pp)}
    bins = [-np.inf, 0.0, 0.05, 0.1, 0.2, np.inf]
    lab = ["<0 (beyond FLC)", "0-0.05", "0.05-0.1", "0.1-0.2", ">0.2"]
    cut = pd.cut(margin, bins, labels=lab)
    out["by_flc_margin"] = {str(k): {"n_vox": int((cut == k).sum()),
                                     "mae_eps1": float(err[cut == k].mean()) if (cut == k).any() else None,
                                     "anchor_mae_eps1": float(aerr[cut == k].mean()) if (cut == k).any() else None,
                                     "frac_hot": float(hot_t[cut == k].mean()) if (cut == k).any() else None,
                                     "hot_fn_rate": float(fn[(cut == k) & hot_t].sum() / max(((cut == k) & hot_t).sum(), 1)),
                                     "anchor_hot_fn_rate": float(fn_a[(cut == k) & hot_t].sum() / max(((cut == k) & hot_t).sum(), 1))}
                           for k in lab}
    out["by_family"] = pp.groupby("family").agg(n=("sim", "size"), mae=("mae", "mean"), iou=("iou", "mean"),
                                                hot_fn=("hot_fn_rate", "mean"), worst_part_mae=("mae", "max"),
                                                anchor_mae=("anchor_mae", "mean")).round(6).to_dict("index")
    out["by_grid_position"] = pp.groupby("grid_boundary").agg(n=("sim", "size"), mae=("mae", "mean"),
                                                              iou=("iou", "mean"), hot_fn=("hot_fn_rate", "mean"),
                                                              anchor_mae=("anchor_mae", "mean")).round(6).to_dict("index")
    out["by_grid_position"] = {("boundary" if k else "interior"): v for k, v in out["by_grid_position"].items()}
    out["parts"] = {"mae_mean": float(pp.mae.mean()), "mae_p99": float(pp.mae.quantile(0.99)),
                    "mae_max": float(pp.mae.max()), "worst_sim": int(pp.loc[pp.mae.idxmax(), "sim"]),
                    "worst_family": pp.loc[pp.mae.idxmax(), "family"],
                    "iou_min": float(pp.iou.min()), "iou_p1": float(pp.iou.quantile(0.01)),
                    "iou_mean_parts": float(pp.iou.mean()),
                    "max_voxel_err": float(pp.max_err.max()), "max_err_p99_parts": float(pp.max_err.quantile(0.99)),
                    "hot_fn_rate_mean": float(pp.hot_fn_rate.mean())}
    out["worst10"] = pp.sort_values("mae", ascending=False).head(10).to_dict("records")
    return out


if __name__ == "__main__":
    main()
