#!/usr/bin/env python
"""E13c latency: wall-clock per part for anchor-only (S=0) and anchor+flow
(S in 1,4,8,16,32, 25 Euler steps), batch 1 and batch 8, on test parts.
Two samplers: 'vec' (R_uq_common, samples batched, length-grouped, flash SDPA)
and 'loop' (strainflow.models.h2_flow.sample_flow, as used for the paper).
Records a GPU utilization/memory snapshot before and after.
Includes host->device copy; excludes data loading.
"""
from __future__ import annotations

import argparse
import json
import subprocess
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
from strainflow.models.h2_flow import sample_flow  # noqa: E402
from strainflow.train.trainer_flow import make_anchor  # noqa: E402


def smi():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=uuid,utilization.gpu,memory.used",
                               "--format=csv,noheader"], capture_output=True, text=True,
                              timeout=20).stdout.strip().splitlines()
    except Exception as e:  # noqa: BLE001
        return [str(e)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--samples", type=int, nargs="+", default=[0, 1, 4, 8, 16, 32])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--samplers", nargs="+", default=["vec", "loop"])
    ap.add_argument("--nparts", type=int, default=24)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev = "cuda"
    F = load_flow(args.ckpt, dev)
    dr = data_root_for(F["features"])
    rows = select_split(load_index(dr), "test", regime="shipped")
    ds = ThickDataset(dr, rows, F["theta_norm"])
    res = {"ckpt": args.ckpt, "gpu": torch.cuda.get_device_name(0),
           "visible": str(torch.cuda.current_device()), "smi_before": smi(), "rows": []}
    for bs in args.batches:
        loader = DataLoader(ds, batch_size=bs, shuffle=True, collate_fn=collate_thick,
                            num_workers=2, generator=torch.Generator().manual_seed(0))
        cpu_batches = []
        for i, b in enumerate(loader):
            if len(cpu_batches) * bs >= args.nparts + args.warmup * bs:
                break
            cpu_batches.append(b)
        for S in args.samples:
            smp = [x for x in args.samplers if not (x == "loop" and bs > 1)]  # loop: batch 1 only
            for sampler in (["none"] if S == 0 else smp):
                times = []
                for j, b in enumerate(cpu_batches):
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    bb = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in b.items()}
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        a3 = make_anchor(F["anchor"], F["anchor_tnorm"], bb).float()
                        if S > 0:
                            ai = F["tnorm"].norm(a3)
                            if sampler == "vec":
                                xs = sample_flow_vec(F["model"], bb, n_steps=25, n_samples=S,
                                                     anchor_in=ai, rmean=F["rnorm"].mean,
                                                     rstd=F["rnorm"].std, chunk=min(S, 16))
                            else:
                                xs = sample_flow(F["model"], bb, n_steps=25, n_samples=S,
                                                 tnorm_mean=F["rnorm"].mean,
                                                 tnorm_std=F["rnorm"].std, anchor=ai)
                            _ = (F["rnorm"].denorm(xs.float()) + a3).mean(0).cpu()
                        else:
                            _ = a3.cpu()
                    torch.cuda.synchronize()
                    if j >= args.warmup:
                        times.append(time.perf_counter() - t0)
                per_part = np.array(times) / bs
                row = {"batch": bs, "S": S, "sampler": sampler, "n_calls": len(times),
                       "s_per_part_mean": float(per_part.mean()),
                       "s_per_part_median": float(np.median(per_part)),
                       "s_per_part_std": float(per_part.std())}
                res["rows"].append(row)
                print(row, flush=True)
    res["smi_after"] = smi()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
