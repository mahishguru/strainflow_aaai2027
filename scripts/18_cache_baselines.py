#!/usr/bin/env python
"""Cache deterministic baseline predictions for every sim already in
runs/h2p_flow/pred_cache (S=32 keys), so appendix comparison figures can
join ours vs prior methods part-for-part. Reuses CkptCtx from 16_.

Usage:
  python scripts/18_cache_baselines.py \
      --ckpts runs/raw_unet3d/best.pt runs/baseline_pito_pi/best.pt
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

_spec = importlib.util.spec_from_file_location(
    "perturb", HERE / "16_perturbation.py")
perturb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(perturb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-run", default="runs/h2p_flow")
    ap.add_argument("--ref-samples", type=int, default=32)
    ap.add_argument("--ckpts", nargs="+",
                    default=["runs/raw_unet3d/best.pt",
                             "runs/baseline_pito_pi/best.pt"])
    ap.add_argument("--stage", default="beforeSB")
    ap.add_argument("--samples", type=int, default=0,
                    help="flow samples for flow ckpts (0 = deterministic)")
    ap.add_argument("--steps", type=int, default=25,
                    help="Euler steps for flow ckpts")
    ap.add_argument("--regime", default="shipped",
                    choices=["shipped", "family_holdout"],
                    help="family_holdout for LOFO/OOD checkpoints")
    args = ap.parse_args()

    ref = Path(args.ref_run) / "pred_cache"
    sims = sorted({int(f.name.split("_")[0])
                   for f in ref.glob(f"*_{args.stage}_S{args.ref_samples}_*.npz")
                   if f.name.split("_")[0].isdigit()})
    print(f"reference sims: {len(sims)} from {ref}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    for cp in args.ckpts:
        try:
            ctx = perturb.CkptCtx(cp, device, args.stage,
                                  samples=args.samples, steps=args.steps,
                                  regime=args.regime)
        except Exception as e:
            print(f"[skip] {cp}: {type(e).__name__}: {e}")
            continue
        todo = [s for s in sims
                if s in ctx.rows.index and not ctx.cache_file(s).exists()]
        print(f"{ctx.name}: {len(todo)} to cache "
              f"(have {len(ctx.cached_sims())})")
        try:
            for i, sim in enumerate(todo):
                ctx.run_part(ctx.rows.loc[sim])
                if (i + 1) % 20 == 0:
                    print(f"  {ctx.name} {i + 1}/{len(todo)}")
        except Exception as e:
            print(f"[skip] {ctx.name}: {type(e).__name__}: {e}")
            continue
        print(f"{ctx.name}: done, cache={len(ctx.cached_sims())}")


if __name__ == "__main__":
    main()
