#!/usr/bin/env python3
"""Sampler selection for a protocol flow run (docs/protocol.md).

The flow trained on a selected anchor is evaluated on the validation families
V at S=16 for every sampler candidate (tau in {1.0, 0.7} x eta in {0, 0.1}):

    python scripts/R_eval.py --run runs/R_flow_X_s0 --ckpt final --set V \
        --samples 16 --tau 1.0 --eta 0.0 --out runs/R_flow_X_s0/eval_V_tau1.0_eta0.0_S16.json

This script picks the sampler with the highest V score hotspot IoU (rounded
to 4 decimals), ties broken by the lower eps1 MAE, and writes
<run>/sampler_selection.json. The test sets are then evaluated once with the
selected sampler (S=32).

Usage: python scripts/R_select_sampler.py runs/R_flow_X_s0
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

RX = re.compile(r"eval_V_tau(?P<tau>[0-9.]+)_eta(?P<eta>[0-9.]+)_S16\.json$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="flow run directory")
    run = Path(ap.parse_args().run)
    cands = {}
    for f in sorted(run.glob("eval_V_tau*_eta*_S16.json")):
        m = RX.search(f.name)
        ev = json.loads(f.read_text())
        if not m or "score_V" not in ev:
            continue
        cands[str(f)] = {"tau": float(m["tau"]), "eta": float(m["eta"]),
                         "iou": ev["score_V"]["hotspot_iou"],
                         "mae": ev["score_V"]["mae_eps1"]}
    if not cands:
        raise SystemExit(f"no eval_V_tau*_eta*_S16.json with score_V in {run}")
    best = sorted(cands.values(), key=lambda c: (-round(c["iou"], 4), c["mae"]))[0]
    out = {"tau": best["tau"], "eta": best["eta"],
           "rule": "max score_V hotspot_iou (4 dp), tie -> min score_V mae_eps1",
           "candidates": {k: {"iou": v["iou"], "mae": v["mae"]} for k, v in cands.items()}}
    (run / "sampler_selection.json").write_text(json.dumps(out, indent=2))
    print(f"{run}: tau={best['tau']} eta={best['eta']} (V IoU {best['iou']:.4f})")


if __name__ == "__main__":
    main()
