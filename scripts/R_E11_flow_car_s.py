#!/usr/bin/env python
"""E11 block T stage 2: anchored residual rectified flow (StrainFlow) on the
ShapeNet-Car voxel-field task, recipe of scripts/09_train_h2p.py:
  - frozen anchor = the val-best deterministic checkpoint of the selected config
    (<anchor-run>/best.pt, same feature preparation, rebuilt deterministically);
  - target r = y_n - anchor_n in normalized space (y_n = (p - mu) / sd), residual
    normalizer fitted on the train cars' valid tokens with std floor 0.1 (= 0.1 x
    target std in normalized space);
  - flow v(x_t, t | latents, centers, anchor) = StrainFlowTransformer
    (anchor_channels=1), rectified flow, lognormal t, masked MSE on velocity,
    EMA 0.999, AdamW, warmup + cosine;
  - when the anchor config used latent dropout, the same per-sample channel mask
    is applied to the latents seen by the anchor and by the flow (as 09_train_h2p);
  - prediction = anchor + mean of S residual samples (Euler, n_steps), no trace
    guidance (scalar pressure field);
  - val (S samples) every --val-every steps on the 79 val cars, EMA weights;
    the val-best EMA checkpoint is evaluated once on the 100 test cars.
Usage: same feature/split flags as the anchor run (+ --anchor-run DIR), e.g.
  python R_E11_flow_car.py <anchor flags> --anchor-run runs/R_E11_T_ours_p0_d64 --run-dir runs/R_E11_T_ours_flow
"""
from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from R_E11_train_car_s import build_parser, prepare, build_model, collate, SplitLinear  # noqa: E402
from strainflow.models.h2_flow import StrainFlowTransformer  # noqa: E402


def main():
    ap = build_parser()
    ap.add_argument("--anchor-run", required=True)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--S", type=int, default=8)
    ap.add_argument("--n-steps", type=int, default=25)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = "cuda"
    run = Path(a.run_dir)
    cache, recs, tr, va, te, task, C, mu, sd, _ = prepare(a, run)
    assert task == "voxel"

    # ---- frozen anchor ----
    ck = torch.load(Path(a.anchor_run) / "best.pt", map_location="cpu", weights_only=False)
    assert abs(ck["mu"] - mu) < 1e-6 and abs(ck["sd"] - sd) < 1e-6, "anchor normalizer mismatch"
    anchor = build_model(a, C)
    anchor.load_state_dict(ck["model"])
    anchor = anchor.to(dev).eval()
    for p_ in anchor.parameters():
        p_.requires_grad_(False)

    def anchor_fwd(lat, cen, pad):
        B = lat.shape[0]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return anchor(lat, cen, torch.zeros(B, 4, device=dev), torch.zeros(B, dtype=torch.long, device=dev),
                          pad)[..., 0].float()

    # residual normalizer on train valid tokens
    rs = []
    for i in tr:
        bt = collate(recs, [i], dev)
        an = anchor_fwd(bt[0], bt[1], bt[3])[0]
        v = bt[4][0]
        rs.append(((bt[2][0] - mu) / sd - an)[v].cpu().numpy())
    rs = np.concatenate(rs)
    rmean, rstd = float(rs.mean()), float(max(rs.std(), 0.1))
    print(f"anchor {a.anchor_run} step {ck['step']}; residual mean {rmean:.4f} std {rs.std():.4f} (floored {rstd:.4f})",
          flush=True)

    flow = StrainFlowTransformer(in_channels=C, out_channels=1, dim=a.dim, depth=a.depth, n_heads=a.dim // 64,
                                 anchor_channels=1, pe_sigma=a.pe_sigma, pe_nfreq=a.pe_nfreq, pe_type=a.pe_type)
    if a.split_proj:
        flow.in_proj = SplitLinear(a.pca_from, C, a.dim)
    flow = flow.to(dev)
    ema = copy.deepcopy(flow).eval()
    opt = torch.optim.AdamW(flow.parameters(), lr=a.lr, weight_decay=0.01)

    def vfield(m, x, t, lat, cen, pad, an):
        B = lat.shape[0]
        return m(x, t, lat, cen, torch.zeros(B, 4, device=dev), torch.zeros(B, dtype=torch.long, device=dev),
                 pad, anchor=an)

    @torch.no_grad()
    def evaluate(idxs, m):
        per = []
        for i in idxs:
            r = recs[i]
            bt = collate(recs, [i], dev)
            lat, cen, pad = bt[0], bt[1], bt[3]
            an = anchor_fwd(lat, cen, pad)                       # (1, N)
            S = a.S
            latS, cenS, padS, anS = lat.expand(S, -1, -1), cen.expand(S, -1, -1), pad.expand(S, -1), an.expand(S, -1)
            x = torch.randn(S, lat.shape[1], 1, device=dev,
                            generator=torch.Generator(device=dev).manual_seed(1000 + i))
            for k in range(a.n_steps):
                t = torch.full((S,), k / a.n_steps, device=dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    v = vfield(m, x, t, latS, cenS, padS, anS[..., None]).float()
                x = x + v / a.n_steps
            res = (x[..., 0] * rstd + rmean).mean(0)                # mean residual over S samples
            pred = ((an[0] + res) * sd + mu).cpu().numpy()
            panc = (an[0] * sd + mu).cpu().numpy()
            vm = r["valid"]
            y = r["tgt"][vm].astype(np.float64)
            per.append({"name": r["name"],
                        "rel_l2": float(np.linalg.norm(pred[vm] - y) / np.linalg.norm(y)),
                        "rel_l2_anchor": float(np.linalg.norm(panc[vm] - y) / np.linalg.norm(y)),
                        "mae": float(np.abs(pred[vm] - y).mean())})
        return {"tok_rel_l2_mean": float(np.mean([p["rel_l2"] for p in per])),
                "anchor_tok_rel_l2_mean": float(np.mean([p["rel_l2_anchor"] for p in per])),
                "tok_mae_mean": float(np.mean([p["mae"] for p in per])), "per_car": per}

    log = open(run / "train_log.jsonl", "w")
    best = {"val": float("inf"), "step": None, "state": None}
    curve = []
    t0 = time.time()
    perm, pi = rng.permutation(tr), 0
    for step in range(a.steps):
        lr = a.lr * (step + 1) / a.warmup if step < a.warmup else \
            a.lr * 0.5 * (1 + math.cos(math.pi * (step - a.warmup) / max(a.steps - a.warmup, 1)))
        for g in opt.param_groups:
            g["lr"] = lr
        if pi + a.batch > len(perm):
            perm, pi = rng.permutation(tr), 0
        idx = list(perm[pi:pi + a.batch]); pi += a.batch
        bt = collate(recs, idx, dev)
        lat, cen, tgt, pad, vm = bt[:5]
        if a.latent_dropout > 0:  # same mask for anchor and flow conditioning (09_train_h2p)
            c = a.pca_from
            keep = (torch.rand(lat.shape[0], 1, lat.shape[2] - c, device=dev) >= a.latent_dropout).float()
            lat = torch.cat([lat[..., :c], lat[..., c:] * keep / (1 - a.latent_dropout)], -1)
        an = anchor_fwd(lat, cen, pad)
        x1 = (((tgt - mu) / sd - an) - rmean) / rstd
        x0 = torch.randn_like(x1)
        t = torch.sigmoid(torch.randn(lat.shape[0], device=dev))  # lognormal t
        xt = (1 - t[:, None]) * x0 + t[:, None] * x1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = vfield(flow, xt[..., None], t, lat, cen, pad, an[..., None])[..., 0].float()
        m = vm.float()
        loss = (((v - (x1 - x0)) ** 2) * m).sum() / m.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(flow.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pf in zip(ema.parameters(), flow.parameters()):
                pe.mul_(a.ema).add_(pf.detach(), alpha=1 - a.ema)
        if (step + 1) % a.log_every == 0 or step == 0:
            rec = {"step": step + 1, "loss": float(loss), "lr": lr, "elapsed_s": time.time() - t0}
            log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)
        if (step + 1) % a.val_every == 0 or step + 1 == a.steps:
            ev = evaluate(va, ema)
            curve.append({"step": step + 1, "val": ev["tok_rel_l2_mean"], "val_anchor": ev["anchor_tok_rel_l2_mean"]})
            print({"val": curve[-1]}, flush=True)
            log.write(json.dumps({"val": curve[-1]}) + "\n"); log.flush()
            if ev["tok_rel_l2_mean"] < best["val"]:
                best = {"val": ev["tok_rel_l2_mean"], "step": step + 1,
                        "state": {k: t_.detach().cpu().clone() for k, t_ in ema.state_dict().items()}}
    train_s = time.time() - t0
    torch.save({"model": best["state"], "step": best["step"], "rmean": rmean, "rstd": rstd, "args": vars(a)},
               run / "best_flow.pt")
    ema.load_state_dict(best["state"])
    ev_t = evaluate(te, ema)
    res = {"task": task, "method": "StrainFlow anchored residual flow", "anchor_run": a.anchor_run,
           "anchor_step": ck["step"], "S": a.S, "n_steps": a.n_steps, "n_train": len(tr), "n_val": len(va),
           "val_curve": curve, "val_best": {"step": best["step"], "val_tok_rel_l2": best["val"]},
           "test": {k: v for k, v in ev_t.items() if k != "per_car"}, "test_per_car": ev_t["per_car"],
           "train_seconds": train_s, "args": vars(a)}
    with open(run / "results.json", "w") as f:
        json.dump(res, f, indent=1)
    print({"val_best": res["val_best"], "test": res["test"]}, flush=True)


if __name__ == "__main__":
    main()
