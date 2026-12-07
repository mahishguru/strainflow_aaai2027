#!/usr/bin/env python
"""E4/E10/E13c flow evaluation with physics columns + per-voxel prediction cache.

One pass over a split (batch 8, shuffle seed 0, exactly the 08/09b loader), one
eta. Per batch (metrics = mean of per-batch means, as in Table 2):
  - flow sample-mean metrics (evaluate_batch), raw Cov90/W90/CRPS on eps1
  - trace residual: per-sample mean |e1+e2+ch3| (the paper's quantity) and of
    the sample mean
  - thickness: flow ch3 (trained on GLOBAL zz label) and the projection
    -(e1+e2) of the sample mean, each vs the FE thickness strain eps_t and vs
    global zz; plus MAE in the top-5% |eps_t| voxels of each part
  - anchor row (deterministic) with the same columns
  - optional S-profile: metrics on the first k samples, k in --profile
Cache (--cache-dir): one npz per batch with valid-voxel arrays: truth (f32),
anchor (f32), flow sample residuals w.r.t. anchor for eps1/eps2 (f16, S x V),
ch3 sample mean (f32). Residual storage keeps fp16 precision ~1e-6.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from R_uq_common import ThickDataset, collate_thick, load_flow, sample_flow_vec  # noqa: E402
from strainflow.data.dataset import load_index, select_split  # noqa: E402
from strainflow.data.paths import data_root_for  # noqa: E402
from strainflow.eval.metrics import evaluate_batch  # noqa: E402
from strainflow.train.trainer_flow import make_anchor  # noqa: E402


TRACE = False


def unc_metrics(s1, t1):
    lo = torch.quantile(s1, 0.05, dim=0); hi = torch.quantile(s1, 0.95, dim=0)
    e_xy = (s1 - t1[None]).abs().mean().item()
    e_xx = (s1[:, None] - s1[None]).abs().mean().item()
    return {"coverage90_eps1": ((t1 >= lo) & (t1 <= hi)).float().mean().item(),
            "width90_eps1": (hi - lo).mean().item(), "crps_eps1": e_xy - 0.5 * e_xx}


def thick_metrics(prefix, zz_hat, batch, top_q=0.95):
    """zz_hat (B,N) predicted thickness strain. MAE vs eps_t and vs global zz,
    plus MAE on top-5% |eps_t| voxels per part (pooled per batch)."""
    m = batch["mask"]
    et, eg = batch["eps_t"], batch["ezz"]
    out = {f"{prefix}_mae_vs_eps_t": (zz_hat - et).abs()[m].mean().item(),
           f"{prefix}_mae_vs_global_zz": (zz_hat - eg).abs()[m].mean().item(),
           f"{prefix}_mae_vs_eps_t_eig": (zz_hat - batch["eps_t_eig"]).abs()[m].mean().item()}
    errs, sgn = [], []
    for b in range(m.shape[0]):
        mb = m[b]
        if mb.sum() < 20:
            continue
        a = et[b, mb].abs()
        sel = a >= torch.quantile(a, top_q)
        e = (zz_hat[b, mb] - et[b, mb])[sel]
        errs.append(e.abs().mean())
        sgn.append(e.mean())  # signed bias: >0 means predicted thinning too small
    if errs:
        out[f"{prefix}_top5_mae_vs_eps_t"] = torch.stack(errs).mean().item()
        out[f"{prefix}_top5_bias_vs_eps_t"] = torch.stack(sgn).mean().item()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--eta", type=float, default=0.0)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--tau-eta-json", default=None,
                    help="read tau/eta from a sampler_selection.json (overrides --tau/--eta)")
    ap.add_argument("--families", nargs="*", default=None,
                    help="evaluate ALL sims of these families (family_holdout test), ignores --split")
    ap.add_argument("--data-root", default=None,
                    help="override dataset root of the same layout kind (e.g. data/crossdie_rebuilt/Trellis2_dataset)")
    ap.add_argument("--exclude-families", nargs="*", default=[],
                    help="with --split: drop these families (e.g. protocol holdouts)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=8, help="samples per forward")
    ap.add_argument("--max-batches", type=int, default=None)
    ap.add_argument("--profile", type=int, nargs="*", default=[])
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--skip-cached", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--shard", type=int, nargs=2, default=[0, 1], metavar=("K", "N"),
                    help="process batches with index %% N == K (merge per-batch lists)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda"
    F = load_flow(args.ckpt, device)
    model, tnorm, rnorm = F["model"], F["tnorm"], F["rnorm"]
    global TRACE
    TRACE = F["ezz_target"] == "trace"
    print(f"ezz_target={F['ezz_target']} (trace-channel mode: {TRACE})", flush=True)
    print(f"flow {args.ckpt} step {F['step']} anchor {F['anchor_path']} "
          f"(step {F['anchor_step']}) features {F['features']}", flush=True)
    dr = data_root_for(F["features"])
    if args.data_root:
        from dataclasses import replace
        dr = replace(dr, root=Path(args.data_root))
        print(f"data root override: {dr.root}", flush=True)
    if args.tau_eta_json:
        sel = json.load(open(args.tau_eta_json))
        args.tau, args.eta = float(sel["tau"]), float(sel["eta"])
        print(f"sampler from {args.tau_eta_json}: tau={args.tau} eta={args.eta}", flush=True)
    if args.families:
        rows = select_split(load_index(dr), "test", regime="family_holdout",
                            holdout_families=tuple(args.families))
        args.split = "families:" + ",".join(args.families)
    else:
        rows = select_split(load_index(dr), args.split, regime="shipped",
                            holdout_families=tuple(args.exclude_families))
    ds = ThickDataset(dr, rows, F["theta_norm"], stages=("beforeSB",))
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True,
                        collate_fn=collate_thick, num_workers=args.workers,
                        generator=torch.Generator().manual_seed(0))
    nb = len(loader) if args.max_batches is None else min(len(loader), args.max_batches)
    print(f"split {args.split}: {len(rows)} sims, {nb} batches, S={args.samples} "
          f"eta={args.eta}", flush=True)
    if args.cache_dir:
        Path(args.cache_dir).mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device=device).manual_seed(0)
    agg: dict[str, list[float]] = {}

    def put(d, prefix=""):
        for k, v in d.items():
            agg.setdefault(prefix + k, []).append(v)

    t0 = time.time()
    for i, batch in enumerate(loader):
        if i >= nb:
            break
        if i % args.shard[1] != args.shard[0]:
            continue
        if args.cache_dir and (Path(args.cache_dir) / f"b{i:05d}.npz").exists() and args.skip_cached:
            continue
        put({"batch_index": i})
        gen.manual_seed(1000 + i)  # per-batch seed: results independent of sharding
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        m = batch["mask"]
        y = batch["targets"]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            a3 = make_anchor(F["anchor"], F["anchor_tnorm"], batch).float()
        if TRACE:  # tr(E)-channel variant: trace-free anchor (a1, a2, 0)
            a3 = torch.cat([a3[..., :2], torch.zeros_like(a3[..., 2:])], dim=-1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            xs = sample_flow_vec(model, batch, n_steps=args.steps, n_samples=args.samples,
                                 anchor_in=tnorm.norm(a3), rmean=rnorm.mean, rstd=rnorm.std,
                                 guidance_eta=args.eta, generator=gen, chunk=args.chunk, tau=args.tau,
                                 trace_mode="ch3" if TRACE else "sum")
        res = rnorm.denorm(xs.float())                  # (S,B,N,3) physical residual
        samples = res + a3.unsqueeze(0)
        mean = samples.mean(0)
        # --- flow
        put(evaluate_batch(mean[..., :2], y, m), "flow/")
        if m.any():
            put(unc_metrics(samples[..., 0][:, m], y[..., 0][m]), "flow/")
            tr_s = samples[..., 2] if TRACE else samples.sum(-1)
            tr_m = mean[..., 2] if TRACE else mean.sum(-1)
            put({"trace_abs_mean": tr_s[:, m].abs().mean().item(),
                 "trace_of_mean_abs": tr_m[m].abs().mean().item(),
                 "order_violation": (samples[..., 0] < samples[..., 1])[:, m].float().mean().item(),
                 "fe_trace_abs": batch["trfe"][m].abs().mean().item(),
                 "fe_label_trace_global_abs": (y.sum(-1) + batch["ezz"])[m].abs().mean().item()},
                "flow/")
            ch3_thick = (mean[..., 2] - mean[..., 0] - mean[..., 1]) if TRACE else mean[..., 2]
            put(thick_metrics("ch3", ch3_thick, batch), "flow/")
            proj = -(mean[..., 0] + mean[..., 1])
            put(thick_metrics("proj", proj, batch), "flow/")
            # --- anchor (deterministic; identical across eta)
            put(evaluate_batch(a3[..., :2], y, m), "anchor/")
            put(thick_metrics("proj", -(a3[..., 0] + a3[..., 1]), batch), "anchor/")
        # --- S profile (first k samples)
        for k in args.profile:
            if k > args.samples:
                continue
            mk = samples[:k].mean(0)
            put(evaluate_batch(mk[..., :2], y, m), f"S{k}/")
            if k >= 2 and m.any():
                put(unc_metrics(samples[:k, ..., 0][:, m], y[..., 0][m]), f"S{k}/")
        # --- cache
        if args.cache_dir:
            nvox = m.sum(1).cpu().numpy().astype(np.int32)
            np.savez(Path(args.cache_dir) / f"b{i:05d}.npz",
                     sim_id=batch["sim_id"].cpu().numpy(), nvox=nvox,
                     y1=y[..., 0][m].cpu().numpy(), y2=y[..., 1][m].cpu().numpy(),
                     eps_t=batch["eps_t"][m].cpu().numpy(), ezz=batch["ezz"][m].cpu().numpy(),
                     a1=a3[..., 0][m].cpu().numpy(), a2=a3[..., 1][m].cpu().numpy(),
                     r1=res[..., 0][:, m].half().cpu().numpy(),
                     r2=res[..., 1][:, m].half().cpu().numpy(),
                     ch3=mean[..., 2][m].cpu().numpy(),
                     coords=batch["coords"][m].cpu().numpy().astype(np.int8))
        if len(agg["batch_index"]) % 10 == 0:
            el = time.time() - t0
            print(f"  batch {i+1}/{nb} done {len(agg['batch_index'])} {el/60:.1f} min "
                  f"iou={np.nanmean(agg['flow/hotspot_iou']):.4f}", flush=True)
    out = {"ckpt": args.ckpt, "step": F["step"], "anchor_ckpt": F["anchor_path"],
           "split": args.split, "n_sims": len(rows), "n_batches": nb, "tau": args.tau,
           "exclude_families": args.exclude_families, "data_root": str(dr.root),
           "samples": args.samples, "steps": args.steps, "eta": args.eta,
           "batch": args.batch, "seed": 0, "sampler": "vectorized Euler (R_uq_common)",
           "wall_s": time.time() - t0, "gpu": torch.cuda.get_device_name(0),
           "shard": args.shard,
           "metrics": {k: float(np.nanmean(v)) for k, v in agg.items() if k != "batch_index"},
           "per_batch": agg}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, args.out)
    print(json.dumps(out["metrics"], indent=1), flush=True)


if __name__ == "__main__":
    main()
