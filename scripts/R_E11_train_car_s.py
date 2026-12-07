#!/usr/bin/env python
"""E11 ShapeNet-Car surface pressure: train + evaluate one row.

Same trainer for every row (the deep-drawing protocol of scripts/02/03):
AdamW (wd 0.01), linear warmup + cosine LR, grad-clip 1.0, bf16 autocast,
Huber loss on the standardized target, fixed number of steps, no model
selection (the final weights are evaluated once on the 100 test cars).
No process parameters exist here: theta = zeros(4), stage = 0 for our
backbone; the Transolver port gets the same constant condition columns.

Metric (Transolver main_evaluation.py): per test car,
  ||p_pred - p_gt||_2 / ||p_gt||_2 over the surface points; reported over the
  3586 car-surface vertices (surf_rel_l2_mean, primary) and over all 3682
  points of quadpress_smpl.vtk as Transolver does (surf_rel_l2_all_mean),
averaged over the 100 cars; token predictions are mapped to vertices by the
nearest active token (v2t). Drag: Cd from predicted vertex pressure with
utils/drag_coefficient.py's formula (quad-averaged pressure, GT shear term),
mean |Cd_pred - Cd_gt| / Cd_gt and Spearman rho over the test cars.

Copy of R_E11_train_car.py with additional SLAT-2 flags:
--raw-keep, --lat-slice, --init-from (zero-init SplitLinear.lat), --pca-whiten, --wd, --lat-noise.
Every default reproduces R_E11_train_car.py.

Usage: python R_E11_train_car_s.py --cache <dir> --features slat1 --model ours --run-dir runs/R_E11_ours_slat1
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strainflow.models.h1_det import StrainFieldTransformer  # noqa: E402
from strainflow.baselines.transolver import Transolver  # noqa: E402

NU, RHO = 72 / 3.6, 0.3


def cd_of(p_vertex, drag):
    q = drag["drag_quads"]
    p_cell = p_vertex[q].mean(1)
    return float(2 / (NU ** 2 * drag["frontal_A"] * RHO)
                 * np.sum(-np.dot(p_cell * drag["cell_area"], drag["cell_nz"]) + drag["shear_term"]))


def collate(recs, idxs, device, max_tokens=None, rng=None, vertex_all=True):
    n = max(len(recs[i]["centers"]) for i in idxs)
    if max_tokens:
        n = min(n, max_tokens)
    C = recs[idxs[0]]["lat"].shape[1]
    B = len(idxs)
    lat = torch.zeros(B, n, C)
    cen = torch.zeros(B, n, 3)
    tgt = torch.zeros(B, n)
    pad = torch.zeros(B, n, dtype=torch.bool)
    for j, i in enumerate(idxs):
        r = recs[i]
        k = len(r["centers"])
        sel = np.arange(k)
        if max_tokens and k > max_tokens:
            sel = rng.choice(k, max_tokens, replace=False)
        m = len(sel)
        lat[j, :m] = torch.from_numpy(r["lat"][sel].astype(np.float32))
        cen[j, :m] = torch.from_numpy(r["centers"][sel])
        tgt[j, :m] = torch.from_numpy(r["tgt"][sel])
        pad[j, :m] = True
    out = [lat.to(device), cen.to(device), tgt.to(device), pad.to(device)]
    if "valid" in recs[idxs[0]]:  # voxel-field task: loss/metric mask = token has a target
        vmask = torch.zeros(B, n, dtype=torch.bool)
        for j, i in enumerate(idxs):
            k = len(recs[i]["centers"])
            vmask[j, :k] = torch.from_numpy(recs[i]["valid"])
        out.append((vmask & pad).to(device))
        return out
    if "vpos" in recs[idxs[0]]:
        V = max(len(recs[i]["vpos"]) for i in idxs)
        vpos = torch.zeros(B, V, 3); vnor = torch.zeros(B, V, 3)
        v2t = torch.zeros(B, V, dtype=torch.long); vt = torch.zeros(B, V); vm = torch.zeros(B, V, dtype=torch.bool)
        for j, i in enumerate(idxs):
            r = recs[i]
            k = len(r["vpos"])
            vpos[j, :k] = torch.from_numpy(r["vpos"]); vnor[j, :k] = torch.from_numpy(r["vnormal"].astype(np.float32))
            v2t[j, :k] = torch.from_numpy(r["v2t"].astype(np.int64)); vt[j, :k] = torch.from_numpy(r["press"])
            vm[j, :k] = True if vertex_all else torch.from_numpy(r["used"])
        out += [vpos.to(device), vnor.to(device), v2t.to(device), vt.to(device), vm.to(device)]
    return out


class VertexHead(torch.nn.Module):
    """Per-vertex readout: feature of the vertex's token + Fourier code of the
    vertex offset from the token centre (in voxel pitches) + vertex normal."""

    def __init__(self, hid: int, width: int = 256, nf: int = 6):
        super().__init__()
        self.register_buffer("freqs", math.pi * 2.0 ** torch.arange(nf, dtype=torch.float32) / 2)
        self.mlp = torch.nn.Sequential(torch.nn.Linear(hid + 6 * nf + 3, width), torch.nn.GELU(),
                                       torch.nn.Linear(width, width), torch.nn.GELU(),
                                       torch.nn.Linear(width, 1))

    def forward(self, h, cen, vpos, vnor, v2t):
        H = h.shape[-1]
        g = h.gather(1, v2t[..., None].expand(-1, -1, H))
        c = cen.gather(1, v2t[..., None].expand(-1, -1, 3))
        off = (vpos - c) * 64.0
        x = off[..., None] * self.freqs
        pe = torch.cat([x.sin(), x.cos()], -1).flatten(-2)
        return self.mlp(torch.cat([g, pe, vnor], -1))[..., 0]


class SplitLinear(torch.nn.Module):
    """Separate linear projections of raw channels [:c] and latent channels [c:], summed."""

    def __init__(self, c, C, dim):
        super().__init__()
        self.c = c
        self.raw = torch.nn.Linear(c, dim)
        self.lat = torch.nn.Linear(C - c, dim, bias=False)

    def forward(self, x):
        return self.raw(x[..., : self.c]) + self.lat(x[..., self.c:])


def build_model(a, C):
    oc = 1 if a.head == "token" else a.head_hid
    if a.model == "ours":
        model = StrainFieldTransformer(in_channels=C, out_channels=oc, dim=a.dim, depth=a.depth,
                                       n_heads=a.dim // 64, pe_sigma=a.pe_sigma, pe_nfreq=a.pe_nfreq,
                                       pe_type=a.pe_type)
    elif a.model == "transolver":
        model = Transolver(in_ch=C + 1 + 5, out_dim=oc)
    else:  # further raw-geometry baselines, same interface and recipe
        import importlib
        mod, fn = {"transolver_plus_nogumbel": ("transolver_plus", "build_transolver_plus_nogumbel"),
                   "gnot": ("gnot", "build_gnot"), "unet3d": ("unet3d", "build_unet3d"),
                   "fno3d": ("fno3d", "build_fno3d")}[a.model]
        build = getattr(importlib.import_module(f"strainflow.baselines.{mod}"), fn)
        if a.model == "fno3d":
            from strainflow.baselines.fno3d import FNO3d
            from strainflow.baselines.grid import GridModelWrapper
            model = GridModelWrapper(FNO3d(in_ch=C + 1 + 5))
        else:
            model = build(in_ch=C + 1 + 5)
    if a.split_proj and a.model == "ours":
        model.in_proj = SplitLinear(a.pca_from, C, a.dim)
    if a.head == "vertex":
        if a.model == "ours":  # zero-init output layer would block the head: use default init
            torch.nn.init.xavier_uniform_(model.head.weight)
        model.vhead = VertexHead(oc)
    return model


def prepare(a, run):
    """Data loading + split + block-T feature preparation (shared with R_E11_flow_car.py)."""
    run.mkdir(parents=True, exist_ok=True)
    with open(Path(a.cache) / f"{a.features}.pkl", "rb") as f:
        cache = pickle.load(f)
    recs = cache["records"]
    if a.raw_keep > 0:  # keep only the first raw_keep channels of the --features cache
        for r in recs:
            r["lat"] = r["lat"][:, : a.raw_keep]
        print(f"raw-keep: {a.features} channels [0,{a.raw_keep}) kept", flush=True)
    if a.lat_slice and not a.concat_cache:
        for r in recs:
            r["lat"] = r["lat"][:, a.lat_slice[0]: a.lat_slice[1]]
    tr = [i for i, r in enumerate(recs) if r["split"] == "train"]
    te = [i for i, r in enumerate(recs) if r["split"] == "test"]
    va = []
    if a.val_frac > 0:
        names_tr = sorted(recs[i]["name"] for i in tr)
        vrng = np.random.default_rng(a.val_seed)
        vnames = set(vrng.choice(names_tr, int(round(a.val_frac * len(names_tr))), replace=False).tolist())
        va = [i for i in tr if recs[i]["name"] in vnames]
        tr = [i for i in tr if recs[i]["name"] not in vnames]
        with open(run / "val_cars.txt", "w") as f:
            f.write("\n".join(sorted(vnames)) + "\n")
    task = cache.get("task", "surface")
    if a.n_train:
        names = sorted(recs[i]["name"] for i in tr)
        keep = set(np.random.default_rng(a.subset_seed).permutation(names)[: a.n_train].tolist())
        tr = [i for i in tr if recs[i]["name"] in keep]
        with open(run / "train_cars.txt", "w") as f:
            f.write("\n".join(sorted(keep)) + "\n")
    if a.concat_cache:
        with open(Path(a.cache) / f"{a.concat_cache}.pkl", "rb") as f:
            rec2 = pickle.load(f)["records"]
        assert len(rec2) == len(recs)
        for r, r2 in zip(recs, rec2):
            assert r["name"] == r2["name"] and len(r["centers"]) == len(r2["centers"])
            x2 = r2["lat"] if not a.lat_slice else r2["lat"][:, a.lat_slice[0]: a.lat_slice[1]]
            r["lat"] = np.concatenate([r["lat"].astype(np.float32), x2.astype(np.float32)], 1)
        del rec2
        if a.lat_slice:
            print(f"lat-slice: {a.concat_cache} channels [{a.lat_slice[0]},{a.lat_slice[1]}) appended", flush=True)
    if a.std_range:
        lo, hi = a.std_range
        L = np.concatenate([recs[i]["lat"][:, lo:hi].astype(np.float64) for i in tr])
        m_, s_ = L.mean(0), np.where(L.std(0) > 1e-12, L.std(0), 1.0)
        for r in recs:
            x = r["lat"].astype(np.float32)
            x[:, lo:hi] = (x[:, lo:hi] - m_) / s_
            r["lat"] = x
        print(f"std-range [{lo},{hi}) standardized with train-car stats", flush=True)
    if a.pca_from >= 0 and a.pca_dim > 0:
        c = a.pca_from
        n_tok, s1, s2 = 0, 0.0, 0.0
        for i in tr:
            x = recs[i]["lat"][:, c:].astype(np.float64)
            n_tok += len(x); s1 = s1 + x.sum(0); s2 = s2 + x.T @ x
        mean = s1 / n_tok
        cov = s2 / n_tok - np.outer(mean, mean)
        w, V = np.linalg.eigh(cov)
        basis = V[:, ::-1][:, : a.pca_dim]
        if a.pca_whiten:  # unit variance per PCA axis (train-car tokens)
            basis = basis / np.sqrt(np.maximum(w[::-1][: a.pca_dim], 1e-12))
        expl = float(w[::-1][: a.pca_dim].sum() / w.sum())
        for r in recs:
            x = r["lat"].astype(np.float64)
            r["lat"] = np.concatenate([x[:, :c], (x[:, c:] - mean) @ basis], 1).astype(np.float32)
        print(f"PCA latent block [{c}:] -> {a.pca_dim} dims (train-car tokens, explained var {expl:.3f})", flush=True)
    C = recs[0]["lat"].shape[1]
    std_stats = None
    if a.std_latents:
        c0 = a.std_first_ch if a.std_first_ch >= 0 else (3 if a.features.startswith("mesh") else 0)
        L = np.concatenate([recs[i]["lat"][:, c0:].astype(np.float64) for i in tr])
        m, sdv = L.mean(0), L.std(0)
        sdv = np.where(sdv > 1e-8, sdv, 1.0)
        del L
        for r in recs:
            x = r["lat"].astype(np.float32)
            x[:, c0:] = (x[:, c0:] - m) / sdv
            r["lat"] = x.astype(np.float16)
        std_stats = {"first_channel": c0, "mean": m.tolist(), "std": sdv.tolist()}
        print(f"std-latents: channels {c0}..{C-1} standardized with train-car stats", flush=True)
    allt = np.concatenate([recs[i]["tgt"][recs[i]["valid"]] for i in tr]) if task == "voxel" else \
        np.concatenate([recs[i]["tgt"] for i in tr]) if a.head == "token" else \
        np.concatenate([recs[i]["press"] for i in tr])
    mu, sd = float(allt.mean()), float(allt.std())
    print(f"features={a.features} model={a.model} C={C} train {len(tr)} val {len(va)} test {len(te)} "
          f"target mean {mu:.3f} std {sd:.3f} missing {len(cache['missing'])}", flush=True)
    return cache, recs, tr, va, te, task, C, mu, sd, std_stats


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--model", default="ours", choices=["ours", "transolver", "transolver_plus_nogumbel", "gnot", "unet3d", "fno3d"])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--pe-sigma", type=float, default=10.0)
    ap.add_argument("--pe-nfreq", type=int, default=32)
    ap.add_argument("--pe-type", default="random", choices=["random", "axis"])
    ap.add_argument("--loss", default="huber", choices=["huber", "mse"])
    ap.add_argument("--head", default="token", choices=["token", "vertex"],
                    help="token: predict per token, evaluate via the join (v2t); "
                         "vertex: per-vertex readout head trained on the pressure of all 3682 surface "
                         "points (incl. the 96 off-car points, as Transolver's surface loss)")
    ap.add_argument("--head-hid", type=int, default=128)
    ap.add_argument("--micro", type=int, default=0,
                    help="micro-batch size (gradient accumulation to --batch); 1 avoids padding "
                         "masks so SDPA can use the flash kernel")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.0,
                    help="hold out this fraction of the 789 training cars (fixed seed, identical for "
                         "every row since the car list is sorted) for validation")
    ap.add_argument("--val-seed", type=int, default=0)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--n-train", type=int, default=0,
                    help="low-data regime: keep the first N cars of a seeded permutation of the "
                         "non-val training cars (nested: N=100 is a subset of N=300)")
    ap.add_argument("--subset-seed", type=int, default=0)
    ap.add_argument("--std-first-ch", type=int, default=-1,
                    help="first channel standardized by --std-latents (-1: 3 for mesh_*, else 0)")
    ap.add_argument("--std-latents", action="store_true",
                    help="variant 'std': per-channel standardization of the SLAT latent channels with "
                         "mean/std over the tokens of the training cars only (after the val split); "
                         "for mesh_* features the 3 normal channels are left unchanged")
    # ---- block T (tuning) options ----
    ap.add_argument("--concat-cache", default=None,
                    help="append the lat channels of this second cache (same cars, same tokens)")
    ap.add_argument("--std-range", type=int, nargs=2, default=None,
                    help="standardize channels [a, b) with train-car token statistics")
    ap.add_argument("--pca-from", type=int, default=-1,
                    help="latent block = channels [c:]; centered + projected on top --pca-dim axes "
                         "fitted on the train cars' tokens")
    ap.add_argument("--pca-dim", type=int, default=0)
    ap.add_argument("--latent-dropout", type=float, default=0.0,
                    help="training-only channel dropout on the latent block [--pca-from:]")
    ap.add_argument("--split-proj", action="store_true",
                    help="ours: separate linear projections for channels [:pca-from] and [pca-from:]")
    # ---- SLAT-2 options; defaults = behaviour of R_E11_train_car.py ----
    ap.add_argument("--raw-keep", type=int, default=0,
                    help="keep only channels [0, k) of the --features cache (e.g. 3 = vraw normals); 0 = all")
    ap.add_argument("--lat-slice", type=int, nargs=2, default=None,
                    help="keep channels [a, b) of the --concat-cache latents (of --features if no concat)")
    ap.add_argument("--init-from", default=None,
                    help="warm start: load this checkpoint (strict); a plain in_proj is copied into "
                         "SplitLinear.raw and SplitLinear.lat is zero-initialised; val is also evaluated at step 0")
    ap.add_argument("--pca-whiten", action="store_true",
                    help="divide each PCA axis by sqrt(eigenvalue) (unit train-token variance)")
    ap.add_argument("--wd", type=float, default=0.01, help="AdamW weight decay")
    ap.add_argument("--lat-noise", type=float, default=0.0,
                    help="training-only Gaussian noise on the latent block [--pca-from:], std = this x the "
                         "per-channel train-token std of the block (after PCA)")
    ap.add_argument("--no-test", action="store_true", help="skip test evaluation (grid rows)")
    ap.add_argument("--eval-only", action="store_true",
                    help="load <run-dir>/best.pt, evaluate val and test, write results_test.json")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--smoke", action="store_true")
    return ap


def main():
    a = build_parser().parse_args()
    if a.smoke:
        a.steps, a.warmup, a.log_every = 100, 10, 20

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = "cuda"
    run = Path(a.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    cache, recs, tr, va, te, task, C, mu, sd, std_stats = prepare(a, run)

    oc = 1 if a.head == "token" else a.head_hid
    model = build_model(a, C)
    if a.init_from:
        ck0 = torch.load(a.init_from, map_location="cpu", weights_only=False)
        sd0 = dict(ck0["model"])
        if isinstance(getattr(model, "in_proj", None), SplitLinear) and "in_proj.weight" in sd0:
            sd0["in_proj.raw.weight"] = sd0.pop("in_proj.weight")
            sd0["in_proj.raw.bias"] = sd0.pop("in_proj.bias")
            sd0["in_proj.lat.weight"] = torch.zeros_like(model.in_proj.lat.weight)
        model.load_state_dict(sd0, strict=True)
        assert abs(ck0["mu"] - mu) < 1e-4 and abs(ck0["sd"] - sd) < 1e-4, "init-from target normalizer mismatch"
        print(f"init-from {a.init_from} (step {ck0.get('step')}); SplitLinear.lat zero-initialised", flush=True)
        del ck0, sd0
    model = model.to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"params {nparam/1e6:.2f}M", flush=True)

    def fwd(lat, cen, pad, *vert):
        B = lat.shape[0]
        theta = torch.zeros(B, 4, device=dev)
        stage = torch.zeros(B, dtype=torch.long, device=dev)
        h = model(lat, cen, theta, stage, pad)
        if a.head == "token":
            return h[..., 0]
        vpos, vnor, v2t = vert[:3]
        return model.vhead(h.float(), cen, vpos, vnor, v2t)

    from scipy.stats import spearmanr

    def evaluate_voxel(idxs):
        model.eval()
        per_car = []
        with torch.no_grad():
            for i in idxs:
                r = recs[i]
                bt = collate(recs, [i], dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = fwd(*bt[:2], bt[3])[0].float().cpu().numpy() * sd + mu
                v = r["valid"]
                y = r["tgt"][v].astype(np.float64)
                e = out[v].astype(np.float64) - y
                per_car.append({"name": r["name"], "rel_l2": float(np.linalg.norm(e) / np.linalg.norm(y)),
                                "mae": float(np.abs(e).mean()), "n_valid": int(v.sum())})
        model.train()
        rels = np.array([c["rel_l2"] for c in per_car])
        return {"n": len(per_car), "sel": float(rels.mean()),
                "tok_rel_l2_mean": float(rels.mean()), "tok_rel_l2_median": float(np.median(rels)),
                "tok_mae_mean": float(np.mean([c["mae"] for c in per_car])), "per_car": per_car}

    def evaluate(idxs):
        if task == "voxel":
            return evaluate_voxel(idxs)
        model.eval()
        per_car = []
        with torch.no_grad():
            for i in idxs:
                r = recs[i]
                bt = collate(recs, [i], dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = fwd(*bt[:2], bt[3], *bt[4:7])[0].float().cpu().numpy() * sd + mu
                p_v = (out[r["v2t"]] if a.head == "token" else out[: len(r["press"])]).astype(np.float64)
                gt = r["press"].astype(np.float64)
                u = r["used"]
                rel_all = float(np.linalg.norm(p_v - gt) / np.linalg.norm(gt))
                rel = float(np.linalg.norm(p_v[u] - gt[u]) / np.linalg.norm(gt[u]))
                cd_p, cd_g = cd_of(p_v, r["drag"]), float(r["drag"]["cd_gt"])
                per_car.append({"name": r["name"], "rel_l2": rel, "rel_l2_all": rel_all,
                                "join_rel_l2": float(r["join_rel_l2"]), "join_rel_l2_all": float(r["join_rel_l2_all"]),
                                "cd_pred": cd_p, "cd_gt": cd_g, "cd_rel_err": abs(cd_p - cd_g) / abs(cd_g)})
        model.train()
        rels = np.array([c["rel_l2"] for c in per_car])
        return {
            "n": len(per_car),
            "surf_rel_l2_mean": float(rels.mean()), "surf_rel_l2_median": float(np.median(rels)),
            "surf_rel_l2_all_mean": float(np.mean([c["rel_l2_all"] for c in per_car])),
            "join_rel_l2_mean": float(np.mean([c["join_rel_l2"] for c in per_car])),
            "join_rel_l2_all_mean": float(np.mean([c["join_rel_l2_all"] for c in per_car])),
            "cd_rel_err_mean": float(np.mean([c["cd_rel_err"] for c in per_car])),
            "cd_spearman": float(spearmanr([c["cd_gt"] for c in per_car], [c["cd_pred"] for c in per_car])[0]),
            "per_car": per_car, "sel": float(rels.mean()),
        }

    if a.eval_only:
        ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        assert abs(ck["mu"] - mu) < 1e-6 and abs(ck["sd"] - sd) < 1e-6, "target normalizer mismatch"
        ev_v, ev_t = evaluate(va), evaluate(te)
        out = {"task": task, "features": a.features, "model": a.model, "step": ck["step"],
               "val": {k: v for k, v in ev_v.items() if k != "per_car"},
               "test": {k: v for k, v in ev_t.items() if k != "per_car"},
               "test_per_car": ev_t["per_car"], "args": vars(a)}
        with open(run / "results_test.json", "w") as f:
            json.dump(out, f, indent=1)
        print({"val": out["val"], "test": out["test"]}, flush=True)
        return

    best = {"val": float("inf"), "step": None, "state": None}
    val_curve = []
    if a.init_from and va:  # step-0 val: val-best selection can then only match or improve the init
        v = evaluate(va)
        val_curve.append({"step": 0, "val_sel": v["sel"], "val_surf_rel_l2": v.get("surf_rel_l2_mean", v["sel"]),
                          "val_surf_rel_l2_all": v.get("surf_rel_l2_all_mean", v["sel"])})
        print({"val": val_curve[-1]}, flush=True)
        best = {"val": v["sel"], "step": 0,
                "state": {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}}
    lat_sd = None
    if a.lat_noise > 0:
        c = a.pca_from
        Lb = np.concatenate([recs[i]["lat"][:, c:].astype(np.float64) for i in tr])
        lat_sd = torch.tensor(Lb.std(0), dtype=torch.float32, device=dev)
        del Lb
        print(f"lat-noise {a.lat_noise} x per-channel std (block std range {lat_sd.min():.3f}..{lat_sd.max():.3f})", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    log = open(run / "train_log.jsonl", "w")
    t0 = time.time()
    model.train()
    perm, pi = rng.permutation(tr), 0
    for step in range(a.steps):
        lr = a.lr * (step + 1) / a.warmup if step < a.warmup else \
            a.lr * 0.5 * (1 + math.cos(math.pi * (step - a.warmup) / max(a.steps - a.warmup, 1)))
        for g in opt.param_groups:
            g["lr"] = lr
        if pi + a.batch > len(perm):
            perm, pi = rng.permutation(tr), 0
        idx = list(perm[pi:pi + a.batch])
        pi += a.batch
        mb = a.micro or a.batch
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for m0 in range(0, len(idx), mb):
            bt = collate(recs, idx[m0:m0 + mb], dev)
            lat, cen, tgt, pad = bt[:4]
            if lat_sd is not None:
                c = a.pca_from
                lat = torch.cat([lat[..., :c], lat[..., c:] + torch.randn_like(lat[..., c:]) * (a.lat_noise * lat_sd)], -1)
            if a.latent_dropout > 0:
                c = a.pca_from
                keep = (torch.rand(lat.shape[0], 1, lat.shape[2] - c, device=dev) >= a.latent_dropout).float()
                lat = torch.cat([lat[..., :c], lat[..., c:] * keep / (1 - a.latent_dropout)], -1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = fwd(lat, cen, pad, *bt[4:7])
            if a.head == "vertex":
                tgt, pad = bt[7], bt[8]
            if task == "voxel":
                pad = bt[4]
            tn = (tgt - mu) / sd
            per = F.smooth_l1_loss(pred.float(), tn, reduction="none", beta=1.0) if a.loss == "huber" \
                else (pred.float() - tn) ** 2
            loss = (per * pad).sum() / pad.sum() * (len(idx[m0:m0 + mb]) / len(idx))
            loss.backward()
            loss_acc += float(loss)
        loss = torch.tensor(loss_acc)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % a.log_every == 0 or step == 0:
            rec = {"step": step + 1, "loss": float(loss), "lr": lr, "elapsed_s": time.time() - t0}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(rec, flush=True)
        if va and ((step + 1) % a.val_every == 0 or step + 1 == a.steps):
            v = evaluate(va)
            val_curve.append({"step": step + 1, "val_sel": v["sel"],
                              "val_surf_rel_l2": v.get("surf_rel_l2_mean", v["sel"]),
                              "val_surf_rel_l2_all": v.get("surf_rel_l2_all_mean", v["sel"])})
            print({"val": val_curve[-1]}, flush=True)
            log.write(json.dumps({"val": val_curve[-1]}) + "\n"); log.flush()
            if v["sel"] < best["val"]:
                best = {"val": v["sel"], "step": step + 1,
                        "state": {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}}
    train_s = time.time() - t0
    torch.save({"model": model.state_dict(), "args": vars(a), "mu": mu, "sd": sd}, run / "final.pt")

    # ---- evaluation on the 100 test cars: final weights (+ val-best weights) ----
    if va:
        torch.save({"model": best["state"], "args": vars(a), "mu": mu, "sd": sd, "step": best["step"]},
                   run / "best.pt")
    if a.no_test:  # block-T grid rows: test is touched only for the val-selected config
        res = {"task": task, "features": a.features, "model": a.model, "n_train": len(tr), "n_val": len(va),
               "params_M": nparam / 1e6, "train_seconds": train_s, "args": vars(a), "val_curve": val_curve,
               "val_best": {"step": best["step"], "val_surf_rel_l2": best["val"]}, "test": "not evaluated"}
        with open(run / "results.json", "w") as f:
            json.dump(res, f, indent=1)
        print({"val_best": res["val_best"]}, flush=True)
        return
    ev = evaluate(te)
    per_car = ev.pop("per_car")
    res = {"task": task, "features": a.features, "model": a.model, "head": a.head, "n_test": ev.pop("n"),
           "n_train": len(tr), "n_val": len(va), **ev, "std_latents": bool(a.std_latents), "std_stats": std_stats,
           "params_M": nparam / 1e6, "train_seconds": train_s, "args": vars(a), "per_car": per_car}
    if va:
        res["val_curve"] = val_curve
        model.load_state_dict(best["state"])
        eb = evaluate(te)
        eb["per_car"] = eb.pop("per_car")
        res["val_best"] = {"step": best["step"], "val_surf_rel_l2": best["val"],
                           **{k: v for k, v in eb.items() if k != "n"}}
    with open(run / "results.json", "w") as f:
        json.dump(res, f, indent=1)
    print({k: v for k, v in res.items() if k not in ("per_car", "args", "val_best")}, flush=True)
    if "val_best" in res:
        print({"val_best": {k: v for k, v in res["val_best"].items() if k != "per_car"}}, flush=True)


if __name__ == "__main__":
    main()
