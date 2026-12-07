#!/usr/bin/env python
"""Split-conformal calibration for flow checkpoints + reliability figure.

Fits additive conformal offsets (CQR-style) per nominal level on the VAL
split of the active regime, applies them on the eval split, and reports
pre/post empirical coverage (Appendix E) and the calibration reliability
diagram.

Usage:
  python scripts/11_conformal.py --ckpt runs/h2p_flow/best.pt \
      --out runs/h2p_flow/conformal.json
  python scripts/11_conformal.py --ckpt runs/s2_h2p_concave/best.pt \
      --regime family_holdout --holdout concave_cr100_wa20 \
      --out runs/s2_h2p_concave/conformal_ood.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strainflow.data.dataset import (
    StrainFieldDataset,
    ThetaNormalizer,
    collate_varlen,
    load_index,
    select_split,
)
from strainflow.data.paths import FEATURE_CHANNELS, data_root_for
from strainflow.models.h2_flow import StrainFlowTransformer, sample_flow
from strainflow.train.trainer_det import TargetNormalizer
from strainflow.train.trainer_flow import make_anchor

LEVELS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


@torch.no_grad()
def collect(model, loader, tnorm, fm, anchor_model, anchor_tnorm, *,
            device, n_samples, n_steps, max_batches, seed=0):
    """Per-voxel eps1 quantile intervals per level + targets."""
    gen = torch.Generator(device=device).manual_seed(seed)
    los = {l: [] for l in LEVELS}
    his = {l: [] for l in LEVELS}
    ys = []
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        batch = {k: v.to(device) if torch.is_tensor(v) else v
                 for k, v in batch.items()}
        anchor_in, a3 = None, None
        if anchor_model is not None:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=(device == "cuda")):
                a3 = make_anchor(anchor_model, anchor_tnorm, batch).float()
            anchor_in = tnorm.norm(a3)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=(device == "cuda")):
            xs = sample_flow(model, batch, n_steps=n_steps,
                             n_samples=n_samples, generator=gen,
                             anchor=anchor_in)
        samples = fm.denorm(xs.float())
        if a3 is not None:
            samples = samples + a3.unsqueeze(0)
        mask = batch["mask"]
        s1 = samples[..., 0][:, mask]            # (S, V)
        y1 = batch["targets"][..., 0][mask]      # (V,)
        for l in LEVELS:
            q = (1 - l) / 2
            los[l].append(torch.quantile(s1, q, dim=0).cpu())
            his[l].append(torch.quantile(s1, 1 - q, dim=0).cpu())
        ys.append(y1.cpu())
    return ({l: torch.cat(v).numpy() for l, v in los.items()},
            {l: torch.cat(v).numpy() for l, v in his.items()},
            torch.cat(ys).numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/h2p_flow/best.pt")
    ap.add_argument("--regime", default="shipped",
                    choices=["shipped", "family_holdout"])
    ap.add_argument("--holdout", nargs="*", default=[])
    ap.add_argument("--eval-split", default="test")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--cal-batches", type=int, default=40)
    ap.add_argument("--eval-batches", type=int, default=40)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ca = ck["args"]
    features = ca.get("features", "slat")
    anchored = "rnorm" in ck
    model = StrainFlowTransformer(
        in_channels=FEATURE_CHANNELS[features], dim=ca["dim"],
        depth=ca["depth"], n_heads=ca["dim"] // 64,
        anchor_channels=3 if anchored else 0)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    tnorm = TargetNormalizer(mean=ck["tnorm"]["mean"], std=ck["tnorm"]["std"])
    theta_norm = ThetaNormalizer(mean=ck["theta_mean"], std=ck["theta_std"])
    anchor_model, anchor_tnorm, fm = None, None, tnorm
    if anchored:
        from strainflow.models.h1_det import StrainFieldTransformer

        ak = torch.load(ck["anchor_ckpt"], map_location="cpu",
                        weights_only=False)
        aa = ak["args"]
        anchor_model = StrainFieldTransformer(
            in_channels=FEATURE_CHANNELS[aa.get("features", "slat")],
            dim=aa["dim"], depth=aa["depth"], n_heads=aa["dim"] // 64)
        anchor_model.load_state_dict(ak["model"])
        anchor_model.to(device).eval()
        anchor_tnorm = TargetNormalizer(mean=ak["tnorm"]["mean"],
                                        std=ak["tnorm"]["std"])
        fm = TargetNormalizer(mean=ck["rnorm"]["mean"], std=ck["rnorm"]["std"])
    print(f"ckpt={args.ckpt} step={ck['step']} features={features} "
          f"anchored={anchored} regime={args.regime} holdout={args.holdout}")

    dr = data_root_for(features, ca.get("holdout") or ())
    idx = load_index(dr)

    def make_loader(split):
        rows = select_split(idx, split, regime=args.regime,
                            holdout_families=tuple(args.holdout))
        ds = StrainFieldDataset(dr, rows, theta_norm,
                                stages=("beforeSB",),
                                return_ezz=True)
        coll = collate_varlen
        if features == "raw":
            def coll(items):
                b = collate_varlen(items)
                b["latents"] = torch.zeros_like(b["latents"])
                return b
        return DataLoader(ds, batch_size=args.batch, shuffle=True,
                          collate_fn=coll, num_workers=2,
                          generator=torch.Generator().manual_seed(0))

    kw = dict(device=device, n_samples=args.samples, n_steps=args.steps)
    print("collecting calibration split (val)...")
    lo_c, hi_c, y_c = collect(model, make_loader("val"), tnorm, fm,
                              anchor_model, anchor_tnorm,
                              max_batches=args.cal_batches, **kw)
    print(f"  {len(y_c):,} voxels")
    print(f"collecting eval split ({args.eval_split})...")
    lo_e, hi_e, y_e = collect(model, make_loader(args.eval_split), tnorm, fm,
                              anchor_model, anchor_tnorm,
                              max_batches=args.eval_batches, **kw)
    print(f"  {len(y_e):,} voxels")

    res = {"ckpt": args.ckpt, "step": ck["step"], "regime": args.regime,
           "holdout": args.holdout, "samples": args.samples,
           "cal_voxels": len(y_c), "eval_voxels": len(y_e), "levels": {}}
    n = len(y_c)
    for l in LEVELS:
        # CQR nonconformity: signed distance outside the interval
        s = np.maximum(lo_c[l] - y_c, y_c - hi_c[l])
        qhat = float(np.quantile(s, min(1.0, l * (n + 1) / n)))
        pre = float(((y_e >= lo_e[l]) & (y_e <= hi_e[l])).mean())
        post = float(((y_e >= lo_e[l] - qhat) & (y_e <= hi_e[l] + qhat)).mean())
        w_pre = float((hi_e[l] - lo_e[l]).mean())
        res["levels"][str(l)] = {
            "qhat": qhat, "cov_pre": pre, "cov_post": post,
            "width_pre": w_pre, "width_post": w_pre + 2 * qhat}
        print(f"  level {l:.2f}: qhat={qhat:.5f}  cov {pre:.3f} -> {post:.3f}"
              f"  width {w_pre:.5f} -> {w_pre + 2 * qhat:.5f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))

    # reliability diagram
    lv = np.array(LEVELS)
    pre = np.array([res["levels"][str(l)]["cov_pre"] for l in LEVELS])
    post = np.array([res["levels"][str(l)]["cov_post"] for l in LEVELS])
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="ideal")
    ax.plot(lv, pre, "o-", color="#c44", label="raw samples")
    ax.plot(lv, post, "s-", color="#274", label="+ conformal")
    ax.set_xlabel("nominal coverage")
    ax.set_ylabel("empirical coverage (eps1)")
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    tag = out.stem
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=220)
    plt.close(fig)
    print(f"wrote {out} + {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
