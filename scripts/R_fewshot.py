#!/usr/bin/env python
"""E12 few-shot adaptation (docs/protocol.md, "Few-shot adaptation").

One call = one (checkpoint, family, k, seed, mode) cell:
  * family split, fixed once per family: the family's sims sorted by sim id;
    EVAL = 1,000 sims drawn with np.random.default_rng(1234); POOL = the rest.
    Shots are drawn ONLY from POOL, so every shot draw is disjoint from EVAL.
    The split (sim ids + sha1) is written to --split-dir/<family>.json on first
    use and verified on every later use (any mismatch aborts).
  * shots: k sims = first k of np.random.default_rng(seed).permutation(POOL)
    (uniform without replacement; draws for different k are nested prefixes).
  * fine-tune: 300 steps, AdamW lr 1e-4 (constant, weight decay 0.01 and grad
    clip 1.0 as in trainer_det.train), batch = the checkpoint's training batch,
    bf16 autocast, loss = trainer_det.masked_loss (Huber, normalized targets,
    checkpoint's own TargetNormalizer) + the volume term for pito_pi (lam_vol
    from ckpt args), exactly the training loss of 02/03.  No augmentation.
    mode "full": all parameters; mode "input": only the input embedding
    (INPUT_LAYERS below, per architecture; the trainable count is logged).
  * k = 0: no fine-tuning, plain evaluation of the checkpoint on EVAL.
  * evaluation on EVAL with the R_eval.py deterministic convention
    (shuffle=False in sim-id order, batch = training batch, beforeSB, metrics =
    nanmean over per-batch evaluate_batch values).

Model kind / hyperparameters / features are read from the checkpoint args via
R_eval.Ctx (anchor = 02_train_s1.py, baseline = 03_train_baseline.py).

Usage:
  python scripts/R_fewshot.py --run runs/X --family concave_cr150_wa30 \
      --k 64 --seed 0 --mode input --out runs/R_fewshot/X/concave_cr150_wa30/k64_s0_input.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import R_eval  # noqa: E402
from strainflow.data import paths as pathsmod  # noqa: E402
from strainflow.data.dataset import load_index  # noqa: E402
from strainflow.train.trainer_det import _fwd_kwargs, masked_loss  # noqa: E402

N_EVAL, EVAL_SEED = 1000, 1234
STEPS, LR, WD, CLIP = 300, 1e-4, 0.01, 1.0

# "input embedding" per architecture: parameter-name prefixes of the module(s)
# that consume the raw inputs.  Ours: the token embedding = latent/feature
# projection (in_proj, + lat_gate if present) and the projection of the
# positional features (pe.proj), whose sum is the input token.  Baselines: the
# first parameterised layer of each raw-input stream.
INPUT_LAYERS = {
    "anchor": ["in_proj.", "lat_gate", "pe.proj."],
    "transolver": ["preprocess.0."],
    "transolver_plus": ["preprocess.0."],
    "transolver_plus_nogumbel": ["preprocess.0."],
    "gnot": ["trunk_mlp.linear_pre.", "branch_mlps.0.linear_pre."],
    "unet3d": ["dense_model.enc1.0."],
    "fno3d": ["dense_model.lift."],
    "pito": ["dense_model.embed."],
    "pito_pi": ["dense_model.embed."],
    "gino": ["net.in_proj."],
    "mgn": ["net.node_enc.0."],
}


def arch_of(ctx) -> str:
    return "anchor" if ctx.kind == "anchor" else ctx.args["model"]


def family_split(sim_ids: np.ndarray, family: str, split_dir: Path, n_eval: int):
    ids = np.sort(sim_ids.astype(np.int64))
    if len(ids) < n_eval + 256:
        raise SystemExit(f"{family}: {len(ids)} sims < {n_eval} eval + 256 shots")
    pick = np.random.default_rng(EVAL_SEED).choice(len(ids), n_eval, replace=False)
    ev = np.sort(ids[pick])
    pool = np.setdiff1d(ids, ev)
    sha = hashlib.sha1(ev.tobytes()).hexdigest()
    rec = {"family": family, "n_family": int(len(ids)), "n_eval": n_eval,
           "eval_seed": EVAL_SEED, "eval_sha1": sha, "eval_ids": ev.tolist(),
           "pool_ids": pool.tolist()}
    split_dir.mkdir(parents=True, exist_ok=True)
    p = split_dir / f"{family}.json"
    if p.exists():
        old = json.load(open(p))
        if old["eval_sha1"] != sha or old["pool_ids"] != rec["pool_ids"]:
            raise SystemExit(f"split mismatch for {family} vs {p}")
    else:
        tmp = p.with_suffix(".tmp")
        json.dump(rec, open(tmp, "w"))
        tmp.replace(p)
    return ev, pool, sha


def shots(pool: np.ndarray, k: int, seed: int) -> np.ndarray:
    return np.sort(np.random.default_rng(seed).permutation(pool)[:k])


def set_trainable(model, arch: str, mode: str):
    if mode == "full":
        for p in model.parameters():
            p.requires_grad_(True)
        names = [n for n, _ in model.named_parameters()]
    else:
        pref = INPUT_LAYERS[arch]
        names = []
        for n, p in model.named_parameters():
            on = any(n.startswith(x) for x in pref)
            p.requires_grad_(on)
            if on:
                names.append(n)
        if not names:
            raise SystemExit(f"no input-layer params matched {pref} for {arch}")
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    return names, n_tr, n_all


def vol_loss(lam):
    def extra(pred_n, batch, tnorm):
        pred = tnorm.denorm(pred_n)
        m = batch["mask"]
        resid = (pred[..., 0] + pred[..., 1] + batch["ezz"]).abs()
        return lam * (resid * m).sum() / m.sum().clamp(min=1)
    return extra


def to_dev(b, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in b.items()}


def finetune(ctx, dr, rows, arch, mode, seed, batch, workers, device, steps):
    model = ctx.model
    names, n_tr, n_all = set_trainable(model, arch, mode)
    print(f"  mode={mode}: trainable {n_tr:,} / {n_all:,} params "
          f"({len(names)} tensors: {names if mode == 'input' else '...'})", flush=True)
    need_ezz = ctx.args.get("model") == "pito_pi"
    extra = vol_loss(float(ctx.args.get("lam_vol", 0.1))) if need_ezz else None
    ds = R_eval.make_dataset(dr, rows, ctx.theta_norm, ctx.features,
                             return_ezz=need_ezz,
                             return_bdist=getattr(model, "use_bdist", False))
    loader = DataLoader(ds, batch_size=batch, shuffle=True,
                        collate_fn=R_eval.feature_collate(ctx.features),
                        num_workers=workers, drop_last=len(ds) >= batch,
                        generator=torch.Generator().manual_seed(seed),
                        persistent_workers=workers > 0)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    torch.manual_seed(seed)
    model.train()
    hist, run, n, step, t0 = [], 0.0, 0, 0, time.time()
    it = iter(loader)
    while step < steps:
        try:
            b = next(it)
        except StopIteration:
            it = iter(loader)
            b = next(it)
        b = to_dev(b, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=(device == "cuda")):
            pred_n = model(b["latents"], b["centers"], b["theta"], b["stage"],
                           b["pad_mask"], **_fwd_kwargs(model, b))
            loss = masked_loss(pred_n, ctx.tnorm.norm(b["targets"]), b["mask"])
            if extra is not None:
                loss = loss + extra(pred_n, b, ctx.tnorm)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, CLIP)
        opt.step()
        run += loss.item(); n += 1; step += 1
        if step % 50 == 0 or step == steps:
            hist.append({"step": step, "loss": run / n, "sec": round(time.time() - t0, 1)})
            print(f"  step {step:>4d} loss {run / n:.5f} {time.time() - t0:.0f}s", flush=True)
            run, n = 0.0, 0
    model.eval()
    return {"trainable_params": n_tr, "total_params": n_all,
            "trainable_tensors": names if mode == "input" else len(names),
            "loss_history": hist, "ft_sec": round(time.time() - t0, 1)}


@torch.no_grad()
def evaluate(ctx, dr, rows, batch, workers, device, max_batches=None):
    ds = R_eval.make_dataset(dr, rows, ctx.theta_norm, ctx.features,
                             return_bdist=getattr(ctx.model, "use_bdist", False))
    loader = DataLoader(ds, batch_size=batch, shuffle=False,
                        collate_fn=R_eval.feature_collate(ctx.features),
                        num_workers=workers)
    agg = {}
    for i, b in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        m, _ = R_eval.det_batch(ctx, to_dev(b, device), device)
        for k, v in m.items():
            agg.setdefault(k, []).append(v)
    return {k: float(np.nanmean(v)) for k, v in agg.items()}, len(ds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="final")
    ap.add_argument("--family", required=True, nargs="+",
                    help="one family, or several pooled into one test set (cross-die "
                         "T2/T3: give both halves and --split-name T2|T3 --n-eval 244)")
    ap.add_argument("--split-name", default=None,
                    help="split file / result tag (default: the single family name)")
    ap.add_argument("--n-eval", type=int, default=N_EVAL,
                    help="fixed eval sims (pre-registered 1,000; cross-die 500-sim sets: "
                         "244 = all sims outside the 256-sim shot pool)")
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=["input", "full"], default="input")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", nargs="*", default=[])
    ap.add_argument("--split-dir", default=str(ROOT / "data" / "protocol" / "crossdie_splits"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--steps", type=int, default=STEPS,
                    help="pre-registered 300; change only for smoke tests")
    ap.add_argument("--max-eval-batches", type=int, default=None, help="smoke only")
    a = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device visible (check CUDA_VISIBLE_DEVICES)")
    device = "cuda"
    run = R_eval.resolve(a.run)
    cp = run / (a.ckpt if a.ckpt.endswith(".pt") else f"{a.ckpt}.pt")
    ctx = R_eval.Ctx(cp, None, device)
    if ctx.kind == "flow":
        raise SystemExit("few-shot is defined for deterministic checkpoints only")
    arch = arch_of(ctx)
    fams = list(a.family)
    if len(fams) > 1 and not a.split_name:
        raise SystemExit("pooled --family needs --split-name")
    tag = a.split_name or fams[0]
    if not a.data_root and set(fams) <= set(getattr(R_eval, "T4", [])):
        a.data_root = R_eval.crossdie_roots("scaled")  # T4 scaled cross die
    if not a.data_root and set(fams) <= R_eval.CROSSDIE:
        a.data_root = R_eval.crossdie_roots()  # separate data root
    if a.data_root:
        dr = R_eval.feature_root(ctx.features, a.data_root)
    elif ctx.features in pathsmod.LADDER_BASE:
        dr = pathsmod.data_root_for(ctx.features, ctx.args.get("holdout", []))
    else:
        dr = pathsmod.data_root_for(ctx.features)
    idx = load_index(dr)
    missing = [f for f in fams if f not in set(idx["family"])]
    if missing:
        raise SystemExit(f"families {missing} not in {dr.root}")
    fam_rows = idx[idx["family"].isin(fams)]
    ev, pool, sha = family_split(fam_rows["index"].to_numpy(), tag,
                                 Path(a.split_dir), a.n_eval)
    by_id = fam_rows.set_index("index", drop=False)
    ev_rows = by_id.loc[ev].reset_index(drop=True)
    batch = ctx.default_batch
    print(f"[R_fewshot] {cp} kind={ctx.kind} arch={arch} features={ctx.features} "
          f"family={tag}{fams if len(fams) > 1 else ''} n={len(fam_rows)} eval={len(ev)} pool={len(pool)} "
          f"k={a.k} seed={a.seed} mode={a.mode} batch={batch}", flush=True)

    res = {"run": str(a.run), "ckpt": str(cp), "ckpt_step": ctx.step,
           "kind": ctx.kind, "arch": arch, "features": ctx.features,
           "data_root": str(dr.root), "family": tag, "families": fams, "k": a.k,
           "seed": a.seed, "mode": a.mode if a.k > 0 else "none",
           "eval_n": int(len(ev)), "eval_seed": EVAL_SEED, "eval_sha1": sha,
           "pool_n": int(len(pool)),
           "ft": {"steps": a.steps, "lr": LR, "weight_decay": WD, "grad_clip": CLIP,
                  "batch": batch, "schedule": "constant", "optimizer": "AdamW"}}
    if a.k > 0:
        sh = shots(pool, a.k, a.seed)
        assert not set(sh.tolist()) & set(ev.tolist())
        res["shot_ids"] = sh.tolist()
        sh_rows = by_id.loc[sh].reset_index(drop=True)
        res["ft"].update(finetune(ctx, dr, sh_rows, arch, a.mode, a.seed, batch,
                                  min(a.workers, 4), device, a.steps))
    t0 = time.time()
    m, n = evaluate(ctx, dr, ev_rows, batch, a.workers, device, a.max_eval_batches)
    res.update({"metrics": m, "n_eval_items": n, "eval_sec": round(time.time() - t0, 1),
                "max_eval_batches": a.max_eval_batches,
                "complete": a.max_eval_batches is None and a.steps == STEPS
                and (a.n_eval == N_EVAL or tag in ("T2", "T3", "T4"))})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=2)
    Path(tmp).replace(a.out)
    print(f"wrote {a.out}: iou={m['hotspot_iou']:.4f} mae_e1={m['mae_eps1']:.6f} "
          f"p95={m['p95_abs_err_eps1']:.5f} flc={m['flc_margin_mae']:.5f}", flush=True)


if __name__ == "__main__":
    main()
