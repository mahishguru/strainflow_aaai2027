#!/usr/bin/env python
"""E8: train + evaluate 2D height-field baselines.

Models
  unet2d     FiLM UNet2D: [H, Km, Kg, |n_z|, inside] + theta -> (eps1, eps2)
             image; Huber loss on the voxel targets after bilinear sampling
             at the projected voxel xy (identical supervision to the 3D models).
  Meyer & Mohr (2025) reimplementation, 64x64:
  mm_cnn       deterministic CNN (Table 1 #4): 11-dim parameter vector (shape
               one-hot, cr, wa, br, has_br, BHF, thickness, material scaling,
               friction; Eq. 5 normalization) -> 2-channel 64x64 image;
               image-space MAE on the pooled LS-splat targets.
  mm_ddpm_vec  literal DDPM: same vector -> image; linear beta 1e-4..0.02,
               T=1000, MMUNet (attention-gated, multiplicative x-embedding,
               additive step embedding), 10% input-component masking.
  mm_ddpm_img  our extension: geometry images (64x64 pooled H, Km, Kg, |n_z|,
               inside) as extra U-Net input channels; vector = process only.

All predictions are scored on the original voxels (bilinear sampling of the
predicted image at the projected voxel xy) with strainflow.eval.metrics,
aggregated exactly like scripts/05_eval_test.py (per family, batches of 8
sims in csv order, per-batch metrics nan-averaged, families weighted by n).
DDPM point estimate = mean of S samples; Cov@90 / W@90 / CRPS as in
strainflow/train/trainer_flow.py.

Usage
  python scripts/R_2d_train.py --model unet2d --regime ood --lr 3e-4 \
      --steps 16000 --batch 2 --run-dir runs/R_2d_ood_unet2d_lr3e-4_s16k
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strainflow.eval.metrics import evaluate_batch  # noqa: E402
from strainflow.twod.data import (LOW, RES, V_PAIRS, GPUFold, fold_rows,  # noqa: E402
                                  load_family, mm_raw_vectors, sample_at_voxels)
from strainflow.twod.models import LinearDDPM, MMUNet, MMVecCNN, UNet2D  # noqa: E402

DETERMINISTIC = ("unet2d", "mm_cnn")
DIFFUSION = ("mm_ddpm_vec", "mm_ddpm_img")
VECTOR_MODELS = ("mm_cnn", "mm_ddpm_vec")   # need the parametric geometry vector


def res_of(model_name):
    return RES if model_name == "unet2d" else LOW


def build(model_name: str, nd: int = 128):
    if model_name == "unet2d":
        return UNet2D(in_ch=5, out_ch=2, cond_dim=4)
    if model_name == "mm_cnn":
        return MMVecCNN(cond_dim=11)
    if model_name == "mm_ddpm_vec":
        return MMUNet(in_ch=2, out_ch=2, cond_dim=11, nd=nd)
    if model_name == "mm_ddpm_img":
        return MMUNet(in_ch=2 + 5, out_ch=2, cond_dim=4, nd=nd)
    raise ValueError(model_name)


def cond_of(model_name, b):
    if model_name in VECTOR_MODELS:
        return b["mm"]
    if model_name == "mm_ddpm_img":
        return b["mm"][:, 7:]            # process block only (Eq. 5 normalized)
    return b["theta"]


def cosine_lr(step, total, warmup, base):
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(total - warmup, 1)
    return base * 0.5 * (1 + math.cos(math.pi * t))


def predict_voxels(model, model_name, b, tn_mean, tn_std, diff=None, S=16, ddim_steps=50,
                   gen=None, eta=0.0):
    """Returns samples (S, B, N, 2) in physical units (S=1 for det)."""
    B = b["theta"].shape[0]
    cond = cond_of(model_name, b)
    if model_name in DETERMINISTIC:
        x = b["geo"] if model_name == "unet2d" else None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            img = model(x, cond).float()
        out = sample_at_voxels(img, b["samp_idx"], b["samp_w"])[None]
    else:
        condS = cond.repeat(S, 1)
        ctx = b["geo"].repeat(S, 1, 1, 1) if model_name == "mm_ddpm_img" else None
        img = diff.sample(model, (S * B, 2) + tuple(b["geo"].shape[-2:]), condS, ctx=ctx,
                          steps=ddim_steps, eta=eta, generator=gen)
        out = sample_at_voxels(img, b["samp_idx"].repeat(S, 1, 1),
                               b["samp_w"].repeat(S, 1, 1)).reshape(S, B, -1, 2)
    return out * tn_std + tn_mean


@torch.no_grad()
def evaluate_role(model, model_name, fams, parts, theta_mean, theta_std, tn, device,
                  diff=None, S=16, ddim_steps=50, eval_batch=8, max_sims=0, seed=0,
                  save_preds=None, eta=0.0, subsample=1, mm_minmax=None):
    model.eval()
    tn_mean = torch.as_tensor(tn[0], device=device)
    tn_std = torch.as_tensor(tn[1], device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    per_family, counts = {}, {}
    preds_out = {}
    t0 = time.time()
    na = []
    for name, rows in parts:
        if model_name in VECTOR_MODELS and fams[name].desc is None:
            # the parameter vector cannot describe this geometry (outside the
            # parametric family space): cell is N/A by construction
            na.append(name)
            print(f"  {name:<28s} N/A (outside the parametric family space)", flush=True)
            continue
        if subsample > 1:
            rows = rows[::subsample]
        if max_sims:
            rows = rows[:max_sims]
        fold = GPUFold(fams, [(name, rows)], theta_mean, theta_std, device,
                       res=res_of(model_name), mm_minmax=mm_minmax)
        agg: dict[str, list] = {}
        fam_preds = []
        for s in range(0, len(fold), eval_batch):
            ix = torch.arange(s, min(s + eval_batch, len(fold)), device=device)
            b = fold.batch(ix)
            smp = predict_voxels(model, model_name, b, tn_mean, tn_std, diff, S,
                                 ddim_steps, gen, eta)
            mean = smp.mean(0)
            for k, v in evaluate_batch(mean, b["y"], b["m"]).items():
                agg.setdefault(k, []).append(v)
            if smp.shape[0] > 1:
                mask = b["m"]
                s1 = smp[..., 0][:, mask]
                t1 = b["y"][..., 0][mask]
                if s1.shape[1]:
                    lo = torch.quantile(s1, 0.05, dim=0)
                    hi = torch.quantile(s1, 0.95, dim=0)
                    agg.setdefault("coverage90_eps1", []).append(
                        ((t1 >= lo) & (t1 <= hi)).float().mean().item())
                    agg.setdefault("width90_eps1", []).append((hi - lo).mean().item())
                    e_xy = (s1 - t1[None]).abs().mean().item()
                    e_xx = (s1[:, None] - s1[None]).abs().mean().item()
                    agg.setdefault("crps_eps1", []).append(e_xy - 0.5 * e_xx)
            if save_preds is not None:
                fam_preds.append(mean[:, :fams[name].N].half().cpu().numpy())
        per_family[name] = {k: float(np.nanmean(v)) for k, v in agg.items()}
        counts[name] = len(fold)
        if save_preds is not None:
            preds_out[name] = np.concatenate(fam_preds)
        m = per_family[name]
        print(f"  {name:<28s} n={len(fold):>5d} iou={m['hotspot_iou']:.4f} "
              f"mae_e1={m['mae_eps1']:.3e} p95={m['p95_abs_err_eps1']:.3e} "
              f"flc={m['flc_margin_mae']:.3e} ({time.time() - t0:.0f}s)", flush=True)
    if not counts:
        return {"overall": None, "na_families": na}
    total = sum(counts.values())
    keys = next(iter(per_family.values())).keys()
    overall = {k: float(sum(per_family[f][k] * counts[f] for f in counts) / total) for k in keys}
    res = {"overall": overall, "per_family": per_family, "counts": counts, "na_families": na}
    if all(f in per_family for pair in V_PAIRS for f in pair):
        pair_iou = []
        for pair in V_PAIRS:
            n = sum(counts[f] for f in pair)
            pair_iou.append(sum(per_family[f]["hotspot_iou"] * counts[f] for f in pair) / n)
            res.setdefault("pair_iou", []).append(pair_iou[-1])
        res["select_score_iou"] = float(np.mean(pair_iou))
        pair_mae = [sum(per_family[f]["mae_eps1"] * counts[f] for f in pair)
                    / sum(counts[f] for f in pair) for pair in V_PAIRS]
        res["select_tiebreak_mae"] = float(np.mean(pair_mae))
    if save_preds is not None:
        np.savez_compressed(save_preds, **preds_out)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=DETERMINISTIC + DIFFUSION)
    ap.add_argument("--regime", required=True, choices=("indist", "ood"))
    ap.add_argument("--data", default="runs/R_2d_data")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--ema", type=float, default=0.0, help="diffusion only; 0 = off (M&M use none)")
    ap.add_argument("--nd", type=int, default=128, help="MMUNet hidden size")
    ap.add_argument("--mask-p", type=float, default=0.1, help="M&M input masking prob")
    ap.add_argument("--val-every", type=int, default=0,
                    help=">0: keep best.pt by shipped-val hotspot IoU (det models)")
    ap.add_argument("--ckpt", choices=("final", "best"), default="final")
    ap.add_argument("--eval-roles", nargs="*", default=None)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--S", type=int, default=16)
    ap.add_argument("--ddim-steps", type=int, default=50,
                    help="sampler steps (strided ancestral DDPM when eta=1)")
    ap.add_argument("--eta", type=float, default=1.0,
                    help="1 = DDPM posterior variance (ancestral), 0 = DDIM")
    ap.add_argument("--eval-max-sims", type=int, default=0, help="per family; smoke only")
    ap.add_argument("--eval-tag", default="")
    ap.add_argument("--eval-subsample", nargs="*", default=[],
                    help="role=k: evaluate every k-th sim of each family of that role")
    ap.add_argument("--save-preds", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--families", nargs="*", default=None, help="debug subset")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda"
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    root = Path(args.data)
    names = args.families or sorted(p.name for p in root.iterdir()
                                    if (p / "img.npy").exists())
    fams = {n: load_family(root, n) for n in names}
    parts = fold_rows(fams, args.regime)
    print({k: (len(v), int(sum(len(r) for _, r in v))) for k, v in parts.items()}, flush=True)

    # normalizers from the training rows only
    th = np.concatenate([fams[n].theta_raw[r] for n, r in parts["train"]])
    theta_mean, theta_std = th.mean(0), th.std(0) + 1e-12
    yy = np.concatenate([fams[n].y[r][fams[n].m[r]] for n, r in parts["train"]])
    tn = (yy.mean(0).astype(np.float32), yy.std(0).astype(np.float32))
    del yy
    mmv = np.concatenate([mm_raw_vectors(fams[n], r) for n, r in parts["train"]])
    mm_minmax = (mmv.min(0), mmv.max(0))      # M&M Eq. 5, training rows only
    res = res_of(args.model)
    is_diff = args.model in DIFFUSION
    model = build(args.model, args.nd).to(device)
    print(f"model={args.model} params={sum(p.numel() for p in model.parameters()) / 1e6:.1f}M",
          flush=True)
    diff = LinearDDPM(device=device) if is_diff else None

    def save(name, step, extra=None):
        torch.save({"step": step, "model": model.state_dict(), "args": vars(args),
                    "theta_mean": theta_mean, "theta_std": theta_std, "tnorm": tn,
                    "mm_minmax": mm_minmax,
                    **(extra or {})}, run / name)

    if not args.eval_only:
        with open(run / "config.json", "w") as f:
            json.dump(vars(args), f, indent=2)
        tr = GPUFold(fams, parts["train"], theta_mean, theta_std, device,
                     with_images=args.model != "unet2d", tnorm=tn, res=res,
                     mm_minmax=mm_minmax)
        print(f"train fold on GPU: {len(tr)} sims; "
              f"{torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)
        tn_mean = torch.as_tensor(tn[0], device=device)
        tn_std = torch.as_tensor(tn[1], device=device)
        if args.model == "unet2d":
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        else:
            opt = torch.optim.Adam(model.parameters(), lr=args.lr)   # M&M: Adam
        ema = ({k: v.detach().clone().float() for k, v in model.state_dict().items()}
               if is_diff and args.ema > 0 else None)
        warm = min(args.warmup, max(args.steps // 10, 1))
        best = -1.0
        log = open(run / "train_log.jsonl", "a")
        g = torch.Generator(device=device).manual_seed(args.seed)
        t0, run_loss, run_n = time.time(), 0.0, 0
        model.train()
        for step in range(args.steps):
            for pg in opt.param_groups:
                pg["lr"] = cosine_lr(step, args.steps, warm, args.lr)
            ix = torch.randint(0, len(tr), (args.batch,), device=device, generator=g)
            b = tr.batch(ix)
            cond = cond_of(args.model, b)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if is_diff:
                    ctx = b["geo"] if args.model == "mm_ddpm_img" else None
                    if args.mask_p > 0:   # M&M: zero each input component w.p. 10%
                        keep = torch.rand(cond.shape, device=device, generator=g) >= args.mask_p
                        cond = cond * keep
                    loss = diff.loss(model, b["img"], cond, ctx)
                elif args.model == "mm_cnn":
                    img = model(None, cond).float()
                    loss = (img - b["img"]).abs().mean()     # image-space MAE
                else:
                    img = model(b["geo"], cond).float()
                    pv = sample_at_voxels(img, b["samp_idx"], b["samp_w"])
                    tgt = (b["y"] - tn_mean) / tn_std
                    per = F.smooth_l1_loss(pv, tgt, reduction="none", beta=1.0)
                    mk = b["m"].unsqueeze(-1).float()
                    loss = (per * mk).sum() / mk.sum().clamp(min=1) / 2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if ema is not None:
                d = min(args.ema, (1 + step) / (10 + step))
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.dtype.is_floating_point:
                            ema[k].mul_(d).add_(v.float(), alpha=1 - d)
                        else:
                            ema[k].copy_(v)
            run_loss += loss.item(); run_n += 1
            if (step + 1) % 200 == 0 or step + 1 == args.steps:
                rec = {"step": step + 1, "loss": run_loss / run_n,
                       "lr": opt.param_groups[0]["lr"], "sec": time.time() - t0}
                print(f"  step {step + 1:>6d} loss {rec['loss']:.5f} lr {rec['lr']:.2e} "
                      f"{rec['sec']:.0f}s", flush=True)
                log.write(json.dumps(rec) + "\n"); log.flush()
                run_loss, run_n = 0.0, 0
            if (args.val_every and not is_diff and (step + 1) % args.val_every == 0):
                # shipped-val subset (first 50 batches of 8 over val families),
                # mirroring trainer_det's in-loop validation for best.pt
                vparts = [(n, r[:max(1, 400 // len(parts["val"]))]) for n, r in parts["val"]]
                vm = evaluate_role(model, args.model, fams, vparts, theta_mean, theta_std,
                                   tn, device, mm_minmax=mm_minmax)
                log.write(json.dumps({"step": step + 1, "val": vm["overall"]}) + "\n")
                if vm["overall"]["hotspot_iou"] > best:
                    best = vm["overall"]["hotspot_iou"]
                    save("best.pt", step + 1, {"val": vm["overall"]})
                model.train()
        if ema is not None:
            model.load_state_dict({k: v.to(model.state_dict()[k].dtype) for k, v in ema.items()})
        save("final.pt", args.steps)
        log.close()
        del tr
        torch.cuda.empty_cache()

    ck = torch.load(run / f"{args.ckpt}.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    roles = args.eval_roles or (["test"] if args.regime == "indist" else ["select", "test"])
    for role in roles:
        if not parts.get(role):
            continue
        tag = f"_{args.eval_tag}" if args.eval_tag else ""
        out = run / f"eval_{role}_{args.ckpt}{tag}.json"
        print(f"\n=== eval {role} ({args.ckpt}.pt step {ck['step']}) S={args.S} ===", flush=True)
        t0 = time.time()
        sub = dict(x.split("=") for x in args.eval_subsample).get(role, "1")
        res = evaluate_role(model, args.model, fams, parts[role], ck["theta_mean"],
                            ck["theta_std"], ck["tnorm"], device, diff=diff, S=args.S,
                            ddim_steps=args.ddim_steps, max_sims=args.eval_max_sims,
                            seed=args.seed, eta=args.eta, subsample=int(sub),
                            mm_minmax=ck.get("mm_minmax"),
                            save_preds=(run / f"preds_{role}{tag}.npz") if args.save_preds else None)
        res.update({"ckpt": str(run / f"{args.ckpt}.pt"), "step": int(ck["step"]),
                    "S": args.S if is_diff else 1, "ddim_steps": args.ddim_steps if is_diff else 0,
                    "eval_max_sims": args.eval_max_sims, "eval_subsample": int(sub),
                    "eta": args.eta if is_diff else None, "sec": time.time() - t0,
                    "model": args.model, "regime": args.regime, "role": role})
        o = res["overall"]
        if o is None:
            out.write_text(json.dumps(res, indent=2))
            continue
        print(f"  OVERALL n={sum(res['counts'].values())} iou={o['hotspot_iou']:.4f} "
              f"mae_e1={o['mae_eps1']:.3e} p95={o['p95_abs_err_eps1']:.3e} "
              f"flc={o['flc_margin_mae']:.3e}"
              + (f" select_iou={res['select_score_iou']:.4f}" if "select_score_iou" in res else ""),
              flush=True)
        out.write_text(json.dumps(res, indent=2))
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
