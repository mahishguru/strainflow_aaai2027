#!/usr/bin/env python
"""Geometry-shift evaluator: one run dir on a list of whole families.

Handles the three checkpoint kinds produced by the training scripts:
  anchor   scripts/02_train_s1.py   (StrainFieldTransformer; args have dim/depth)
  baseline scripts/03_train_baseline.py (args have "model")
  flow     scripts/09_train_h2p.py  (ckpt has "rnorm"; anchor from ckpt["anchor_ckpt"])

Every architectural / data choice (features, pe_type/pe_sigma/pe_nfreq,
latent_gate, model name, eval batch size) is read from the checkpoint's stored
args, so new --features variants work without edits as long as
strainflow.data.paths.FEATURE_CHANNELS / data_root_for know them.

Conventions reproduced exactly from the paper-era scripts:
  * deterministic (anchor, baseline) = scripts/05_eval_test.py: one loader per
    family, shuffle=False, batch = training batch (ours 8, baselines 2),
    beforeSB stage only, metrics = nanmean over per-batch metric values
    (strainflow.eval.metrics.evaluate_batch), overall = per-family metrics
    weighted by the number of sims.
  * flow = scripts/08_eval_h2.py: batch 8, shuffled loader with
    torch.Generator().manual_seed(0), sample mean -> evaluate_batch, plus
    coverage90/width90/CRPS on eps1 and trace/order diagnostics, nanmean over
    batches.  With --rng legacy one CUDA generator (seed 0) is consumed
    sequentially per family, exactly like 08 (bitwise-comparable on a prefix).
    The default --rng perbatch reseeds per (family, batch), so results do not
    depend on sharding or resume.
  Families are always evaluated in full (every sim of the family; family
  definition = family_holdout "test" split of select_split).

Output JSON: {overall, per_family, counts, n, pairs, score_V, ...}; metric
names identical to the existing JSONs (hotspot_iou, mae_eps1, p95_abs_err_eps1,
flc_margin_mae, ..., coverage90_eps1, width90_eps1, crps_eps1 for flows).

Sharding (flows): --shard k/n evaluates a contiguous 1/n of each family's
batches and writes <out>.shard{k}of{n}.json; --merge <out> n combines.

Usage:
  python scripts/R_eval.py --run runs/R_sel_x --set V  --out runs/R_sel_x/eval_V.json
  python scripts/R_eval.py --run runs/R_sel_x --set T1 --out runs/R_sel_x/eval_T1.json
  python scripts/R_eval.py --run runs/R_flow --set T1 --samples 32 --tau 1.0 --eta 0.0 ...
  python scripts/R_eval.py --merge runs/R_flow/eval_T1.json --nshards 4
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from strainflow.data import dataset as dsmod  # noqa: E402
from strainflow.data import paths as pathsmod  # noqa: E402
from strainflow.data.dataset import (  # noqa: E402
    StrainFieldDataset,
    ThetaNormalizer,
    collate_varlen,
    load_index,
)
from strainflow.eval.metrics import evaluate_batch  # noqa: E402
from strainflow.train.trainer_det import TargetNormalizer, _fwd_kwargs  # noqa: E402

# --------------------------------------------------------------------------- #
# family sets of the pre-registered protocol (docs/protocol.md)
T1 = ["concave_cr150_wa30"]
V = ["convex_cr100_br5_wa30", "convex_cr100_br10_wa30",
     "rectangular_cr30_br5_wa30", "rectangular_cr30_br10_wa30"]
PAIRS = {"convex_cr100_br": ["convex_cr100_br5_wa30", "convex_cr100_br10_wa30"],
         "rectangular_cr30_br": ["rectangular_cr30_br5_wa30",
                                 "rectangular_cr30_br10_wa30"]}
# cross-die test geometries (protocol T2/T3):
# grouped by DIE corner radius, T2 = cr8 die, T3 = cr12 die, each pooled over
# the two blank shapes. PRIMARY = rebuilt input surface (addendum "cross-die
# input surface rebuilt to the training definition"; root data/crossdie_rebuilt,
# $R_CROSSDIE_REBUILT_ROOT); SECONDARY T2a/T3a = as delivered (not released,
# $R_CROSSDIE_ROOT). Labels differ too (mapped onto each input surface).
# Neither root is ever in the training dataset dir.
T2 = ["cross_cr8_wa0", "cross_rect_cr8_wa0"]
T3 = ["cross_cr12_wa0", "cross_rect_cr12_wa0"]
# T4 (protocol "T4 scaled cross die"): the
# training-scale cross die, rebuilt input surface, root data/crossdie_scaled
# ($R_CROSSDIE_SCALED_ROOT). One family, all 500 sims.
T4 = ["cross_scaled_nonuniform_cr9.6_wa0"]
# frozen-recipe extra held-out geometries (F-folds; not reported in the paper)
F1 = ["concave_cr100_wa20"]
F2 = ["convex_cr150_wa10", "convex_cr150_br5_wa10"]
F3 = ["concave_cr50_br5_wa30", "concave_cr50_br10_wa30"]
SETS = {"T1": T1, "V": V, "H": T1 + V, "T2": T2, "T3": T3, "X": T2 + T3,
        "T2a": T2, "T3a": T3, "Xa": T2 + T3, "F1": F1, "F2": F2, "F3": F3}
CROSSDIE = set(T2 + T3)
SETS["T4"] = T4
AS_DELIVERED_SETS = {"T2a", "T3a", "Xa"}


def crossdie_roots(version: str = "rebuilt") -> list[str]:
    from strainflow.data.paths import data_dir
    if version == "scaled":
        base = Path(os.environ.get("R_CROSSDIE_SCALED_ROOT", data_dir() / "crossdie_scaled"))
    elif version == "rebuilt":
        base = Path(os.environ.get("R_CROSSDIE_REBUILT_ROOT", data_dir() / "crossdie_rebuilt"))
    else:  # as-delivered input surface (secondary rows; not in the data archive)
        base = Path(os.environ.get("R_CROSSDIE_ROOT", data_dir() / "crossdie_asdelivered"))
    roots = [base / "Trellis1_dataset", base / "Trellis2_dataset"]
    if not all((r / "input").is_dir() for r in roots):
        raise SystemExit(f"cross-die root not found: {base}")
    return [str(r) for r in roots]

BASELINE_BUILDERS = {
    "unet3d": ("strainflow.baselines.unet3d", "build_unet3d"),
    "fno3d": ("strainflow.baselines.fno3d", "build_fno3d"),
    "gino": ("strainflow.baselines.gino", "build_gino"),
    "mgn": ("strainflow.baselines.mgn", "build_mgn"),
    "pito": ("strainflow.baselines.pito", "build_pito"),
    "pito_pi": ("strainflow.baselines.pito", "build_pito"),
    "transolver": ("strainflow.baselines.transolver", "build_transolver"),
    "transolver_plus": ("strainflow.baselines.transolver_plus",
                        "build_transolver_plus"),
    "transolver_plus_nogumbel": ("strainflow.baselines.transolver_plus",
                                 "build_transolver_plus_nogumbel"),
    "gnot": ("strainflow.baselines.gnot", "build_gnot"),
}
DEFAULT_LATENT_CH = {"slat", "raw"}  # baselines built with their default in_ch


def resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


# --------------------------------------------------------------------------- #
# feature plumbing (generic so E3's new --features variants work automatically)
def feature_collate(features: str):
    """Eval collate for a feature set.  If the data package exposes a
    `collate_for(features)` / `eval_collate(features)` helper we use it;
    otherwise mirror the training scripts: raw -> zeroed latents, else plain."""
    for mod in (dsmod, pathsmod):
        for fn in ("eval_collate", "collate_for"):
            if hasattr(mod, fn):
                return getattr(mod, fn)(features)
    if features == "raw":
        def collate_raw(items):
            b = collate_varlen(items)
            b["latents"] = torch.zeros_like(b["latents"])
            return b
        return collate_raw
    return collate_varlen


def detect_kind(root: Path) -> str:
    fam = next(d for d in (root / "input").iterdir() if d.is_dir())
    return "trellis2" if any(fam.glob("*_trellis2_encoding.npz")) else "slat"


def feature_root(features: str, overrides: list[str], holdout=()):
    """DataRoot for a feature set; --data-root overrides pick the one whose
    layout kind matches what data_root_for(features) would use.  The run's
    holdout is forwarded when data_root_for accepts it (E3 ladder variants
    with fitted transforms select their training-only fit by holdout)."""
    if "holdout" in inspect.signature(pathsmod.data_root_for).parameters:
        default = pathsmod.data_root_for(features, holdout=tuple(holdout or ()))
    else:
        default = pathsmod.data_root_for(features)
    if not overrides:
        return default
    import dataclasses
    for o in overrides:
        r = Path(o)
        if detect_kind(r) == default.kind:
            return dataclasses.replace(default, root=r)
    raise SystemExit(f"no --data-root of kind {default.kind} for features="
                     f"{features} among {overrides}")


def make_dataset(dr, rows, theta_norm, features, ezz_kind="global", **kw):
    sig = inspect.signature(StrainFieldDataset.__init__).parameters
    if "features" in sig:
        kw["features"] = features
    if ezz_kind != "global":
        if "ezz_kind" not in sig:
            raise SystemExit("dataset has no ezz_kind option; sync dataset.py")
        kw["ezz_kind"] = ezz_kind
    return StrainFieldDataset(dr, rows, theta_norm, stages=("beforeSB",), **kw)


# --------------------------------------------------------------------------- #
# model construction from checkpoints
def build_det(ck: dict) -> torch.nn.Module:
    a = ck["args"]
    if "model" in a and a["model"]:
        mod, fn = BASELINE_BUILDERS[a["model"]]
        builder = getattr(importlib.import_module(mod), fn)
        f = a.get("features", "slat")
        if f in DEFAULT_LATENT_CH:
            return builder()
        return builder(in_ch=pathsmod.FEATURE_CHANNELS[f] + 1 + 5)
    from strainflow.models.h1_det import StrainFieldTransformer

    use_bdist = any(k.startswith("bdist") or ".bdist" in k for k in ck["model"])
    return StrainFieldTransformer(
        in_channels=pathsmod.FEATURE_CHANNELS[a.get("features", "slat")],
        dim=a["dim"], depth=a["depth"], n_heads=a["dim"] // 64,
        use_bdist=use_bdist,
        pe_sigma=a.get("pe_sigma", 10.0), pe_nfreq=a.get("pe_nfreq", 32),
        pe_type=a.get("pe_type", "random"),
        latent_gate=a.get("latent_gate", False))


def load_ckpt(p: Path) -> dict:
    return torch.load(p, map_location="cpu", weights_only=False)


class Ctx:
    """Everything needed to run one checkpoint."""

    def __init__(self, ckpt_path: Path, anchor_override: str | None, device):
        self.path = ckpt_path
        ck = load_ckpt(ckpt_path)
        self.ck = ck
        self.args = ck["args"]
        self.features = self.args.get("features", "slat")
        self.step = int(ck["step"])
        self.theta_norm = ThetaNormalizer(mean=ck["theta_mean"], std=ck["theta_std"])
        self.tnorm = TargetNormalizer(mean=ck["tnorm"]["mean"], std=ck["tnorm"]["std"])
        self.anchor_path = None
        self.anchor = self.anchor_tnorm = self.rnorm = None
        if "rnorm" in ck or str(ck.get("kind", "")).startswith("h2"):
            self.kind = "flow"
            from strainflow.models.h2_flow import StrainFlowTransformer

            a = self.args
            anchored = "rnorm" in ck
            self.model = StrainFlowTransformer(
                in_channels=pathsmod.FEATURE_CHANNELS[self.features],
                dim=a["dim"], depth=a["depth"], n_heads=a["dim"] // 64,
                anchor_channels=3 if anchored else 0,
                pe_sigma=a.get("pe_sigma", 10.0), pe_nfreq=a.get("pe_nfreq", 32),
                pe_type=a.get("pe_type", "random"),
                latent_gate=a.get("latent_gate", False))
            if anchored:
                self.anchor_path = resolve(anchor_override or ck["anchor_ckpt"])
                ak = load_ckpt(self.anchor_path)
                self.anchor_step = int(ak["step"])
                self.anchor = build_det(ak)
                self.anchor.load_state_dict(ak["model"])
                self.anchor.to(device).eval()
                self.anchor_tnorm = TargetNormalizer(mean=ak["tnorm"]["mean"],
                                                     std=ak["tnorm"]["std"])
                self.rnorm = TargetNormalizer(mean=ck["rnorm"]["mean"],
                                              std=ck["rnorm"]["std"])
        else:
            self.kind = "baseline" if self.args.get("model") else "anchor"
            self.model = build_det(ck)
        self.model.load_state_dict(ck["model"])
        self.model.to(device).eval()
        self.default_batch = 8 if self.kind == "flow" else int(self.args.get("batch", 8))


# --------------------------------------------------------------------------- #
def save_pred(pred_dir: Path, sim_ids, n_valid, arrays: dict):
    """One float16 compressed npz per sim; arrays values are (B, N, C) cpu."""
    for j, sid in enumerate(sim_ids):
        n = int(n_valid[j])
        np.savez_compressed(
            pred_dir / f"{int(sid)}.npz",
            **{k: v[j, :n].numpy().astype(np.float16) for k, v in arrays.items()})


PER_SIM_KEYS = ("hotspot_iou", "mae_eps1", "p95_abs_err_eps1", "flc_margin_mae")


@torch.no_grad()
def per_sim_metrics(pred, target, mask, sim_ids, samples=None) -> dict:
    """--per-sim (for paired per-sim tests): the same metric
    functions applied to each sim of the batch alone. Does not touch the
    per-batch aggregates (overall numbers are unchanged). pred/target (B,N,2),
    samples (S,B,N,>=1) for flows -> + coverage90/width90/CRPS on eps1."""
    out = {}
    for j, sid in enumerate(sim_ids):
        m = mask[j:j + 1]
        if not bool(m.any()):
            continue
        d = evaluate_batch(pred[j:j + 1], target[j:j + 1], m)
        r = {k: d[k] for k in PER_SIM_KEYS}
        if samples is not None:
            s1 = samples[:, j, :, 0][:, mask[j]].float()
            t1 = target[j, :, 0][mask[j]].float()
            lo = torch.quantile(s1, 0.05, dim=0)
            hi = torch.quantile(s1, 0.95, dim=0)
            r["coverage90_eps1"] = ((t1 >= lo) & (t1 <= hi)).float().mean().item()
            r["width90_eps1"] = (hi - lo).mean().item()
            r["crps_eps1"] = ((s1 - t1[None]).abs().mean().item()
                              - 0.5 * (s1[:, None] - s1[None]).abs().mean().item())
        out[str(int(sid))] = r
    return out


@torch.no_grad()
def det_batch(ctx: Ctx, batch, device):
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                        enabled=(device == "cuda")):
        pred_n = ctx.model(batch["latents"], batch["centers"], batch["theta"],
                           batch["stage"], batch["pad_mask"],
                           **_fwd_kwargs(ctx.model, batch))
    pred = ctx.tnorm.denorm(pred_n.float())
    m = evaluate_batch(pred, batch["targets"], batch["mask"])
    return m, {"mean": pred}


@torch.no_grad()
def flow_batch(ctx: Ctx, batch, device, gen, a):
    from strainflow.models.h2_flow import sample_flow
    from strainflow.train.trainer_flow import make_anchor, targets3

    anchor_in, a3, fm = None, None, ctx.tnorm
    if ctx.anchor is not None:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=(device == "cuda")):
            a3 = make_anchor(ctx.anchor, ctx.anchor_tnorm, batch).float()
        anchor_in = ctx.tnorm.norm(a3)
        fm = ctx.rnorm
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                        enabled=(device == "cuda")):
        xs = sample_flow(ctx.model, batch, n_steps=a.steps, n_samples=a.samples,
                         guidance_eta=a.eta, tnorm_mean=fm.mean, tnorm_std=fm.std,
                         generator=gen, anchor=anchor_in, tau=a.tau)
    samples = fm.denorm(xs.float())
    if a3 is not None:
        samples = samples + a3.unsqueeze(0)
    mask = batch["mask"]
    truth3 = targets3(batch)
    mean_pred = samples.mean(0)
    out = dict(evaluate_batch(mean_pred[..., :2], truth3[..., :2], mask))
    s1 = samples[..., 0][:, mask]
    t1 = truth3[..., 0][mask]
    keep = {"mean": mean_pred}
    if getattr(a, "per_sim", False):
        keep["_per_sim"] = per_sim_metrics(
            mean_pred[..., :2], truth3[..., :2], mask,
            batch["sim_id"].cpu().tolist(), samples=samples[..., :1])
    if a.save_preds:
        q = torch.quantile(samples[..., :2].float(),
                           torch.tensor([0.05, 0.5, 0.95], device=samples.device),
                           dim=0)
        keep.update({"q05": q[0], "q50": q[1], "q95": q[2]})
    if s1.shape[1] == 0:
        return out, keep
    lo = torch.quantile(s1, 0.05, dim=0)
    hi = torch.quantile(s1, 0.95, dim=0)
    out["coverage90_eps1"] = ((t1 >= lo) & (t1 <= hi)).float().mean().item()
    out["width90_eps1"] = (hi - lo).mean().item()
    e_xy = (s1 - t1[None]).abs().mean().item()
    e_xx = (s1[:, None] - s1[None]).abs().mean().item()
    out["crps_eps1"] = e_xy - 0.5 * e_xx
    tr = samples.sum(-1)[:, mask]
    out["trace_abs_mean"] = tr.abs().mean().item()
    order = (samples[..., 0] < samples[..., 1])[:, mask]
    out["order_violation"] = order.float().mean().item()
    return out, keep


def run_family(ctx: Ctx, dr, rows, fam_idx: int, a, device, pred_dir, partial):
    """Returns per-batch metric lists for one family (resumable)."""
    is_flow = ctx.kind == "flow"
    # flows trained on the thickness-strain 3rd channel (R_phys_train_flow.py
    # --ezz-target thickness) get the matching label; metrics use e1/e2 only
    ezz_kind = ctx.args.get("ezz_target", "global") if is_flow else "global"
    ds = make_dataset(dr, rows, ctx.theta_norm, ctx.features, ezz_kind=ezz_kind,
                      return_ezz=is_flow,
                      return_bdist=getattr(ctx.model, "use_bdist", False))
    coll = feature_collate(ctx.features)
    batch = a.batch or ctx.default_batch
    if is_flow:  # 08 convention: shuffled with a fixed-seed generator
        loader = DataLoader(ds, batch_size=batch, shuffle=True, collate_fn=coll,
                            num_workers=a.workers,
                            generator=torch.Generator().manual_seed(0))
    else:        # 05 convention
        loader = DataLoader(ds, batch_size=batch, shuffle=False, collate_fn=coll,
                            num_workers=a.workers)
    nb = len(loader)
    lo, hi = 0, nb
    if a.shard:
        k, n = map(int, a.shard.split("/"))
        ch = (nb + n - 1) // n
        lo, hi = min(k * ch, nb), min((k + 1) * ch, nb)
    if a.max_batches is not None:
        hi = min(hi, lo + a.max_batches)
    agg = partial.get("agg", {}) if partial else {}
    per_sim = partial.setdefault("per_sim", {}) if a.per_sim else {}
    start = partial.get("n_done", lo) if partial else lo
    gen = None
    if is_flow and a.rng == "legacy":
        gen = torch.Generator(device=device).manual_seed(a.seed)
    t0 = time.time()
    for i, b in enumerate(loader):
        if i >= hi:
            break
        if i < start:
            # legacy rng: must still consume the generator identically
            if gen is not None and i >= lo:
                raise SystemExit("--rng legacy does not support resume")
            continue
        b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in b.items()}
        if is_flow:
            g = gen
            if g is None:
                g = torch.Generator(device=device).manual_seed(
                    a.seed * 1_000_003 + fam_idx * 100_003 + i)
            m, keep = flow_batch(ctx, b, device, g, a)
        else:
            m, keep = det_batch(ctx, b, device)
            if a.per_sim:
                keep["_per_sim"] = per_sim_metrics(
                    keep["mean"], b["targets"], b["mask"], b["sim_id"].cpu().tolist())
        if "_per_sim" in keep:
            per_sim.update(keep.pop("_per_sim"))
        for k_, v_ in m.items():
            agg.setdefault(k_, []).append(v_)
        if pred_dir is not None:
            save_pred(pred_dir, b["sim_id"].cpu().tolist(),
                      b["pad_mask"].sum(1).cpu().tolist(),
                      {k_: v_.float().cpu() for k_, v_ in keep.items()})
        if a.partial_every and is_flow:
            partial.update({"n_done": i + 1, "agg": agg})
            a._save_partial()
        done = i + 1 - start
        if is_flow or done % 200 == 0:
            el = time.time() - t0
            print(f"    batch {i + 1}/{hi}  {el / 60:.1f}min  "
                  f"eta {el / done * (hi - i - 1) / 60:.1f}min", flush=True)
    return agg, len(ds), (lo, hi, nb)


def summarize(per_family_agg: dict, counts: dict) -> dict:
    per_family = {f: {k: float(np.nanmean(v)) for k, v in agg.items()}
                  for f, agg in per_family_agg.items()}
    fams = list(per_family)
    keys = list(next(iter(per_family.values())))

    def wmean(fs):
        tot = sum(counts[f] for f in fs)
        return {k: float(sum(per_family[f][k] * counts[f] for f in fs) / tot)
                for k in keys if all(k in per_family[f] for f in fs)}

    res = {"overall": wmean(fams), "per_family": per_family, "counts": counts,
           "n": int(sum(counts.values()))}
    pairs = {p: wmean(fs) for p, fs in PAIRS.items() if all(f in per_family for f in fs)}
    if pairs:
        res["pairs"] = pairs
        if len(pairs) == len(PAIRS):
            res["score_V"] = {
                "hotspot_iou": float(np.mean([v["hotspot_iou"] for v in pairs.values()])),
                "mae_eps1": float(np.mean([v["mae_eps1"] for v in pairs.values()])),
                "rule": "unweighted mean over the 2 sibling pairs of the "
                        "sim-weighted pair metric"}
    return res


def merge(out: str, nshards: int):
    parts = [json.load(open(f"{out}.shard{k}of{nshards}.json")) for k in range(nshards)]
    meta = {k: v for k, v in parts[0].items()
            if k not in ("agg", "ranges", "elapsed_sec", "per_sim")}
    per_family_agg, counts, complete = {}, {}, True
    for fam in parts[0]["families"]:
        agg = {}
        covered = 0
        for p in parts:
            for k, v in p["agg"][fam].items():
                agg.setdefault(k, []).extend(v)
            lo, hi, nb = p["ranges"][fam]
            covered += hi - lo
        complete &= covered == parts[0]["ranges"][fam][2]
        per_family_agg[fam] = agg
        counts[fam] = parts[0]["counts"][fam]
    res = {**meta, **summarize(per_family_agg, counts), "complete": complete,
           "elapsed_sec": sum(p.get("elapsed_sec", 0) for p in parts),
           "shards": nshards}
    if all("per_sim" in p for p in parts):
        res["per_sim"] = {f: {k: v for p in parts for k, v in p["per_sim"][f].items()}
                          for f in parts[0]["families"]}
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"merged {nshards} shards -> {out} complete={complete}")
    print_summary(res)


def print_summary(res):
    o = res["overall"]
    print(f"OVERALL n={res['n']} iou={o['hotspot_iou']:.4f} "
          f"mae_e1={o['mae_eps1']:.6f} p95={o['p95_abs_err_eps1']:.5f} "
          f"flc={o['flc_margin_mae']:.5f}"
          + (f" cov90={o['coverage90_eps1']:.3f} w90={o['width90_eps1']:.5f} "
             f"crps={o['crps_eps1']:.6f}" if "crps_eps1" in o else ""))
    if "score_V" in res:
        print(f"score_V iou={res['score_V']['hotspot_iou']:.4f} "
              f"mae_e1={res['score_V']['mae_eps1']:.6f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="run dir (relative to strainflow/ or absolute)")
    ap.add_argument("--ckpt", default="final", help="final|best|<file>.pt")
    ap.add_argument("--set", choices=sorted(SETS), help="protocol family set")
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--data-root", nargs="*", default=[],
                    help="override dataset root(s) (Trellis1- and/or "
                         "Trellis2-style); matched to the ckpt's features")
    ap.add_argument("--anchor-ckpt", default=None, help="override flow anchor")
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch", type=int, default=None,
                    help="default: training batch (det) / 8 (flow)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--eta", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rng", choices=["perbatch", "legacy"], default="perbatch")
    ap.add_argument("--max-batches", type=int, default=None,
                    help="per family (smoke / prefix checks only)")
    ap.add_argument("--shard", default=None, help="k/n (contiguous batch ranges)")
    ap.add_argument("--save-preds", action="store_true")
    ap.add_argument("--per-sim", action="store_true",
                    help="also store per-sim metrics under 'per_sim' "
                         "(paired tests; overall numbers unchanged)")
    ap.add_argument("--partial-every", type=int, default=1,
                    help="flows: checkpoint per-batch metrics (resume)")
    ap.add_argument("--merge", default=None, help="merge shards of this --out")
    ap.add_argument("--nshards", type=int, default=None)
    a = ap.parse_args()
    if a.merge:
        merge(a.merge, a.nshards)
        return

    fams = a.families or SETS[a.set]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = resolve(a.run)
    cp = run / (a.ckpt if a.ckpt.endswith(".pt") else f"{a.ckpt}.pt")
    ctx = Ctx(cp, a.anchor_ckpt, device)
    out = a.out or str(run / f"eval_{a.set or 'custom'}.json")
    final_out = out
    if a.shard:
        k, n = a.shard.split("/")
        out = f"{out}.shard{k}of{n}.json"
    if not a.data_root and fams and set(fams) <= set(T4):
        a.data_root = crossdie_roots("scaled")
    if not a.data_root and fams and set(fams) <= CROSSDIE:
        a.data_root = crossdie_roots("delivered" if a.set in AS_DELIVERED_SETS else "rebuilt")
    dr = feature_root(ctx.features, a.data_root, ctx.args.get("holdout", ()))
    idx = load_index(dr)
    missing = [f for f in fams if f not in set(idx["family"])]
    if missing:
        raise SystemExit(f"families not in {dr.root}: {missing}")
    sampler = ({"samples": a.samples, "steps": a.steps, "tau": a.tau,
                "eta": a.eta, "seed": a.seed, "rng": a.rng}
               if ctx.kind == "flow" else None)
    print(f"[R_eval] {cp} kind={ctx.kind} step={ctx.step} features={ctx.features} "
          f"root={dr.root} families={fams} sampler={sampler}"
          + (f" anchor={ctx.anchor_path}" if ctx.anchor_path else ""), flush=True)

    pred_dir = None
    if a.save_preds:
        tag = Path(final_out).stem + (
            f"_S{a.samples}_tau{a.tau}_eta{a.eta}" if ctx.kind == "flow" else "")
        pred_dir = run / "preds" / tag
        pred_dir.mkdir(parents=True, exist_ok=True)

    # resumable partial state (flows)
    ppath = out + ".partial.json"
    state = {}
    if os.path.exists(ppath):
        state = json.load(open(ppath))
        if state.get("sampler") != sampler or state.get("ckpt") != str(cp):
            print("  partial state belongs to another config; ignoring")
            state = {}
    state.setdefault("ckpt", str(cp))
    state.setdefault("sampler", sampler)
    state.setdefault("fam", {})

    def _save():
        tmp = ppath + ".tmp"
        with open(tmp, "w") as f:
            json.dump(state, f)
        os.replace(tmp, ppath)
    a._save_partial = _save

    t_start = time.time()
    per_family_agg, counts, ranges = {}, {}, {}
    for fi, fam in enumerate(fams):
        rows = idx[idx["family"] == fam]
        fstate = state["fam"].setdefault(fam, {})
        if fstate.get("done"):
            per_family_agg[fam] = fstate["agg"]
            counts[fam], ranges[fam] = fstate["count"], fstate["range"]
            print(f"  {fam}: done in partial state, skipping")
            continue
        t0 = time.time()
        agg, cnt, rng = run_family(ctx, dr, rows, fi, a, device, pred_dir, fstate)
        per_family_agg[fam], counts[fam], ranges[fam] = agg, cnt, rng
        fstate.update({"done": True, "agg": agg, "count": cnt, "range": rng})
        if ctx.kind == "flow":
            _save()
        pm = {k: float(np.nanmean(v)) for k, v in agg.items()}
        print(f"  {fam:<28s} n={cnt:>5d} batches[{rng[0]},{rng[1]})/{rng[2]} "
              f"iou={pm['hotspot_iou']:.4f} mae_e1={pm['mae_eps1']:.6f} "
              f"p95={pm['p95_abs_err_eps1']:.5f}  {time.time() - t0:.0f}s",
              flush=True)

    meta = {"run": str(a.run), "ckpt": str(cp), "step": ctx.step,
            "kind": ctx.kind, "features": ctx.features,
            "anchor_ckpt": str(ctx.anchor_path) if ctx.anchor_path else None,
            "data_root": str(dr.root), "families": fams, "sampler": sampler,
            "max_batches": a.max_batches,
            "complete": all(r[0] == 0 and r[1] == r[2] for r in ranges.values()),
            "elapsed_sec": round(time.time() - t_start, 1),
            "batch": a.batch or ctx.default_batch}
    if a.shard:
        res = {**meta, "agg": per_family_agg, "counts": counts, "ranges": ranges}
    else:
        res = {**meta, **summarize(per_family_agg, counts)}
    if a.per_sim:
        res["per_sim"] = {f: state["fam"][f].get("per_sim", {}) for f in fams}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    if os.path.exists(ppath):
        os.remove(ppath)
    print(f"wrote {out}  ({meta['elapsed_sec']:.0f}s)")
    if not a.shard:
        print_summary(res)


if __name__ == "__main__":
    main()
