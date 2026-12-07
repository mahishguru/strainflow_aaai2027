#!/usr/bin/env python
"""Clean train-time volume-constancy arm (Appendix D).

Recipe = s1_v1 (02_train_s1.py defaults: SLAT-1, dim 384, depth 12, batch 8,
lr 3e-4, warmup 1000, 30k steps, seed 0, random PE sigma 10 / 32 freq), with
NO boundary-distance input (the old runs/s1_v2 arm mixed bdist + lambda), and
the extra loss:

    lam * Huber_beta1( -(e1_hat + e2_hat)/zz_scale , ezz_label/zz_scale ),
    zz_scale = sum of target stds, masked mean over valid voxels.

--zz-label selects the label:
    thickness  FE through-thickness strain eps_t = tr(E) - e1 - e2 (correct)
    global     strain_tensor_mean[:,2] = global zz (what s1_v2 used; wrong on walls)
Sensors (diagnostics only) are skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strainflow.data.dataset import (StrainFieldDataset, ThetaNormalizer,  # noqa: E402
                                     collate_varlen, load_index, select_split)
from strainflow.data.paths import FEATURE_CHANNELS, data_root_for  # noqa: E402
from strainflow.models.h1_det import StrainFieldTransformer  # noqa: E402
from strainflow.train.trainer_det import TargetNormalizer, evaluate, train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--lam-zz", type=float, required=True)
    ap.add_argument("--zz-label", choices=["thickness", "global"], default="thickness")
    ap.add_argument("--features", default="slat")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--ckpt-every", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--regime", default="shipped")
    ap.add_argument("--holdout", nargs="*", default=[])
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda"
    run_dir = Path(args.run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    dr = data_root_for(args.features)
    idx = load_index(dr)
    hold = tuple(args.holdout)
    tr_rows = select_split(idx, "train", regime=args.regime, holdout_families=hold)
    va_rows = select_split(idx, "val", regime=args.regime, holdout_families=hold)
    theta_norm = ThetaNormalizer.fit(tr_rows)
    st = ("beforeSB",)
    tr_ds = StrainFieldDataset(dr, tr_rows, theta_norm, stages=st, return_ezz=True,
                               ezz_kind=args.zz_label)
    va_ds = StrainFieldDataset(dr, va_rows, theta_norm, stages=st)
    tnorm = TargetNormalizer.fit(tr_ds)
    print(f"train {len(tr_rows)} / val {len(va_rows)}; tnorm mean={tnorm.mean.tolist()} "
          f"std={tnorm.std.tolist()}; lam={args.lam_zz} label={args.zz_label}", flush=True)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch, shuffle=True,
                           collate_fn=collate_varlen, num_workers=args.workers,
                           pin_memory=True, drop_last=True, persistent_workers=True)
    va_loader = DataLoader(va_ds, batch_size=args.batch, shuffle=True,
                           collate_fn=collate_varlen, num_workers=2, persistent_workers=True)
    model = StrainFieldTransformer(in_channels=FEATURE_CHANNELS[args.features],
                                   dim=args.dim, depth=args.depth, n_heads=args.dim // 64)
    zz_scale = float(tnorm.std.sum())

    def extra_loss(pred_n, batch, tn):
        pred = tn.denorm(pred_n)
        ezz_hat = -(pred[..., 0] + pred[..., 1])
        per = F.smooth_l1_loss(ezz_hat / zz_scale, batch["ezz"] / zz_scale,
                               reduction="none", beta=1.0)
        m = batch["mask"].float()
        return args.lam_zz * (per * m).sum() / m.sum().clamp(min=1)

    log_f = open(run_dir / "train_log.jsonl", "a")
    best = {"hotspot_iou": -1.0}

    def save(step, name, val=None):
        torch.save({"step": step, "model": model.state_dict(), "tnorm": tnorm.state_dict(),
                    "theta_mean": theta_norm.mean, "theta_std": theta_norm.std,
                    "args": vars(args), "val": val}, run_dir / name)

    def on_log(rec):
        log_f.write(json.dumps(rec) + "\n"); log_f.flush()
        if "val" in rec and rec["val"].get("hotspot_iou", -1) > best["hotspot_iou"]:
            best["hotspot_iou"] = rec["val"]["hotspot_iou"]
            save(rec["step"], "best.pt", val=rec["val"])

    def callback(step, model_):
        if step % args.ckpt_every == 0:
            save(step, "last.pt")

    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    train(model, tr_loader, tnorm, steps=args.steps, lr=args.lr, warmup=args.warmup,
          device=device, val_loader=va_loader, val_every=args.val_every,
          callback=callback, callback_every=args.ckpt_every, on_log=on_log,
          extra_loss=extra_loss, state_path=str(run_dir / "train_state.pt"),
          resume=args.resume)
    save(args.steps, "final.pt")
    m = evaluate(model, va_loader, tnorm, device=device, max_batches=200)
    on_log({"step": args.steps, "final_val": m})
    print(m, flush=True)


if __name__ == "__main__":
    main()
