#!/usr/bin/env python
"""Data for the geometry-shift figure (camera-ready Fig. 5).

Protocol SLAT-2 anchor, seed 0 (runs/R_sel_ours_slat2_r10_st4k_s0, the model of
the geometry-shift table). For one training family (simulations of the shipped
test split, unseen in training), the held-out concave family and the two cross
dies: predict 32 evenly spaced simulations and keep the one whose hotspot IoU
is the median of the 32, so the shown part is representative, not picked.

Usage: python scripts/26_fig_shift_data.py rectangular_cr40_wa30
Writes figs/fig_shift/parts.npz and figs/fig_shift/parts.json.
"""
import json, sys
from pathlib import Path
import numpy as np, torch

S = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(S), str(S / "scripts")]
import R_eval
from strainflow.data.dataset import load_index, collate_varlen
from strainflow.eval.metrics import hotspot_iou

RUN = "R_sel_ours_slat2_r10_st4k_s0"
TRAIN_FAM = sys.argv[1] if len(sys.argv) > 1 else None
OUT = S / "figs/fig_shift"; OUT.mkdir(parents=True, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
ctx = R_eval.Ctx(S / f"runs/{RUN}/final.pt", None, dev)  # step 4000, the checkpoint the protocol evaluated
ctx.model.to(dev).eval()
print("kind", ctx.kind, "features", ctx.features, "step", ctx.step, "holdout", ctx.args.get("holdout"))

@torch.no_grad()
def predict(b):
    with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
        pn = ctx.model(b["latents"], b["centers"], b["theta"], b["stage"], b["pad_mask"],
                       **R_eval._fwd_kwargs(ctx.model, b))
    return ctx.tnorm.denorm(pn.float())

idx0 = load_index(R_eval.feature_root(ctx.features, [], ctx.args.get("holdout", ())))
print("index columns", list(idx0.columns)); print(idx0.family.value_counts().to_string())
held = set(R_eval.T1 + R_eval.V)
if TRAIN_FAM is None:
    TRAIN_FAM = "rectangular_cr30_wa30" if "rectangular_cr30_wa30" in set(idx0.family) else sorted(set(idx0.family) - held)[0]
assert TRAIN_FAM not in held
FAMS = [("train", TRAIN_FAM), ("concave", "concave_cr150_wa30"), ("cross8", "cross_cr8_wa0"), ("cross12", "cross_cr12_wa0")]
out, meta = {}, {}
for tag, fam in FAMS:
    roots = R_eval.crossdie_roots() if fam in R_eval.CROSSDIE else []
    dr = R_eval.feature_root(ctx.features, roots, ctx.args.get("holdout", ()))
    idx = load_index(dr); rows = idx[idx.family == fam]
    if tag == "train" and "split" in rows.columns:
        rows = rows[rows.split == "test"]
    n_all = len(rows)
    rows = rows.iloc[np.linspace(0, len(rows) - 1, 32).astype(int)]
    ds = R_eval.make_dataset(dr, rows, ctx.theta_norm, ctx.features)
    ious, parts = [], []
    for s in range(0, len(ds), 8):
        b = collate_varlen([ds[i] for i in range(s, min(s + 8, len(ds)))])
        b = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in b.items()}
        p = predict(b); t, m = b["targets"], b["mask"]
        for j in range(p.shape[0]):
            iou = hotspot_iou(p[j:j + 1], t[j:j + 1], m[j:j + 1]).mean().item()
            mj = m[j].cpu().numpy()
            ious.append(iou)
            parts.append((b["centers"][j].cpu().numpy()[mj], t[j].cpu().numpy()[mj], p[j].cpu().numpy()[mj]))
    ious = np.array(ious); k = int(np.argsort(ious)[len(ious) // 2])
    c, t, p = parts[k]
    out[f"{tag}_centers"], out[f"{tag}_gt"], out[f"{tag}_pred"] = c, t, p
    meta[tag] = {"family": fam, "sim": str(rows["index"].tolist()[k]) if "index" in rows.columns else str(rows.index[k]),
                 "iou": float(ious[k]), "iou_mean32": float(ious.mean()), "n_family": int(n_all), "n_vox": int(len(c)),
                 "mae_e1": float(np.abs(p[:, 0] - t[:, 0]).mean()), "e1_p99": float(np.percentile(t[:, 0], 99)),
                 "extent": [float(v) for v in (c.max(0) - c.min(0))]}
    print(tag, meta[tag], flush=True)
np.savez_compressed(OUT / "parts.npz", **out)
(OUT / "parts.json").write_text(json.dumps({"run": RUN, "parts": meta}, indent=1))
print("wrote", OUT)
