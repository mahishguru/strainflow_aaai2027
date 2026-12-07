#!/usr/bin/env python
"""E11 row 2a: reproduction check of our Transolver port
(strainflow/baselines/transolver.py) under the OFFICIAL Car-Design recipe
(thuml/Transolver Car-Design-ShapeNetCar main.py + train.py + main_evaluation.py):
  input  = all volume + surface points, x = [pos, sdf, normal] (7), standardized
           with train mean/std (coef_norm, as dataset.get_datalist)
  output = [velocity(3), pressure], standardized likewise
  config = n_hidden 256, 8 layers, 8 heads, slice 32, mlp_ratio 2
  train  = Adam lr 1e-3, OneCycleLR(total=(789//1+1)*200, final_div 1000),
           200 epochs, batch 1, loss = MSE(velocity, all points) + 0.5 MSE(surface pressure)
  eval   = per-car rel-L2 of surface pressure and volume velocity (denormalized),
           mean over the 100 param0 cars; Cd via drag formula.
Port mapping: latents := [sdf, normal] (4 ch), centers := pos, constant zero
condition columns (theta/stage) -> same 7 informative inputs as space_dim=7.

Usage: python R_E11_transolver_official.py --full <cars_full_dir> --cars <cars_dir> --run-dir <dir> [--epochs 200]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strainflow.baselines.transolver import Transolver  # noqa: E402

NU, RHO = 72 / 3.6, 0.3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True)
    ap.add_argument("--cars", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-train", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    run = Path(a.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.full).glob("param*__*.npz"))
    tr = [f for f in files if not f.stem.startswith("param0__")]
    te = [f for f in files if f.stem.startswith("param0__")]
    if a.limit_train:
        tr = tr[: a.limit_train]
    load = lambda f: {k: v for k, v in np.load(f).items()}
    D_tr = [load(f) for f in tr]
    D_te = [load(f) for f in te]
    X = np.concatenate([d["x"] for d in D_tr]).astype(np.float64)
    Y = np.concatenate([d["y"] for d in D_tr]).astype(np.float64)
    mx, sx, my, sy = X.mean(0), X.std(0), Y.mean(0), Y.std(0)
    print(f"train {len(D_tr)} test {len(D_te)} points/car ~{len(D_tr[0]['x'])}", flush=True)
    dev = "cuda"
    to_t = lambda arr: torch.from_numpy(arr.astype(np.float32)).to(dev)
    prep = lambda d: (to_t((d["x"] - mx) / (sx + 1e-8)), to_t((d["y"] - my) / (sy + 1e-8)),
                      torch.from_numpy(d["surf"]).to(dev))
    T_tr = [prep(d) for d in D_tr]
    T_te = [prep(d) for d in D_te]

    model = Transolver(in_ch=4 + 1 + 5, out_dim=4).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=(len(T_tr) // 1 + 1) * a.epochs,
                                                final_div_factor=1000.)

    def fwd(x):
        lat = x[None, :, 3:]
        cen = x[None, :, :3]
        theta = torch.zeros(1, 4, device=dev)
        stage = torch.zeros(1, dtype=torch.long, device=dev)
        return model(lat, cen, theta, stage, None)[0]

    log = open(run / "train_log.jsonl", "w")
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        lp, lv = [], []
        for i in rng.permutation(len(T_tr)):
            x, y, s = T_tr[i]
            out = fwd(x)
            loss_p = F.mse_loss(out[s, -1], y[s, -1])
            loss_v = F.mse_loss(out[:, :-1], y[:, :-1], reduction="none").mean(0).mean()
            loss = loss_v + a.weight * loss_p
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            lp.append(loss_p.item()); lv.append(loss_v.item())
        rec = {"epoch": ep + 1, "loss_press": float(np.mean(lp)), "loss_velo": float(np.mean(lv)),
               "elapsed_s": time.time() - t0}
        log.write(json.dumps(rec) + "\n"); log.flush()
        if ep % 10 == 0 or ep == a.epochs - 1:
            print(rec, flush=True)
    train_s = time.time() - t0
    torch.save({"model": model.state_dict(), "args": vars(a)}, run / "final.pt")

    from scipy.stats import spearmanr
    model.eval()
    per = []
    with torch.no_grad():
        for f, (x, y, s) in zip(te, T_te):
            out = fwd(x).cpu().numpy().astype(np.float64) * (sy + 1e-8) + my
            gt = y.cpu().numpy().astype(np.float64) * (sy + 1e-8) + my
            sm = s.cpu().numpy()
            pp, pg = out[sm, -1], gt[sm, -1]
            vp, vg = out[~sm, :-1], gt[~sm, :-1]
            c = np.load(Path(a.cars) / f.name)
            # surface points in the full file are the quadpress points in order
            assert np.allclose(pg, c["press"], atol=1e-3)
            q = c["drag_quads"]
            cd = lambda p: float(2 / (NU ** 2 * c["frontal_A"] * RHO)
                                 * np.sum(-np.dot(p[q].mean(1) * c["cell_area"], c["cell_nz"]) + c["shear_term"]))
            cdp, cdg = cd(pp), float(c["cd_gt"])
            u = c["used"]
            per.append({"name": f.stem, "rel_l2": float(np.linalg.norm(pp[u] - pg[u]) / np.linalg.norm(pg[u])),
                        "rel_l2_all": float(np.linalg.norm(pp - pg) / np.linalg.norm(pg)),
                        "vol_rel_l2": float(np.linalg.norm(vp - vg) / np.linalg.norm(vg)),
                        "cd_pred": cdp, "cd_gt": cdg, "cd_rel_err": abs(cdp - cdg) / abs(cdg)})
    res = {"model": "transolver_port_official_recipe", "n_test": len(per), "n_train": len(T_tr),
           "surf_rel_l2_mean": float(np.mean([p["rel_l2"] for p in per])),
           "surf_rel_l2_all_mean": float(np.mean([p["rel_l2_all"] for p in per])),
           "vol_rel_l2_mean": float(np.mean([p["vol_rel_l2"] for p in per])),
           "cd_rel_err_mean": float(np.mean([p["cd_rel_err"] for p in per])),
           "cd_spearman": float(spearmanr([p["cd_gt"] for p in per], [p["cd_pred"] for p in per])[0]),
           "params_M": nparam / 1e6, "train_seconds": train_s, "args": vars(a), "per_car": per}
    with open(run / "results.json", "w") as f:
        json.dump(res, f, indent=1)
    print({k: v for k, v in res.items() if k not in ("per_car", "args")}, flush=True)


if __name__ == "__main__":
    main()
