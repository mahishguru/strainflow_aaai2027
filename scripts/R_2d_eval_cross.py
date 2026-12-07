#!/usr/bin/env python
"""E8 cross-die: evaluate 2D height-field models on T2/T3.

Protocol T2/T3 (grouped by die corner radius):
T2 = cross_cr8_wa0 + cross_rect_cr8_wa0, T3 = cross_cr12_wa0 +
cross_rect_cr12_wa0, all sims, pooled; per-blank numbers in per_family.  2D data for these
families lives in runs/R_2d_data_crossdie (built with
`R_2d_build.py --root data/crossdie_rebuilt/Trellis2_dataset --out runs/R_2d_data_crossdie`),
NOT in runs/R_2d_data (the OOD grid would otherwise put unknown families in its
training fold).

Modes
  --roundtrip            CPU: ground truth -> LS image -> bilinear sample at the
                         voxels (information loss of the encoding), 256 and
                         64 px (64 px = 4x4 average pool of the 256 image; a
                         lower bound on the 64 px loss, see stats_rt64*.json)
                         -> runs/R_2d_data_crossdie/stats_roundtrip.json
  --run R --ckpt final   evaluate one trained 2D run (evaluate_role of
                         R_2d_train.py, same conventions; vector models are
                         N/A by construction) -> R/eval_{T2,T3}_<ckpt>.json
  --select               print the protocol-selected OOD run per model
                         (same rule as R_2d_collect.py) if its grid is complete

Usage (from the repo root):
  python scripts/R_2d_eval_cross.py --roundtrip
  python scripts/R_2d_eval_cross.py --run runs/R_2d_ood_unet2d_lr1e-4_s40k
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from strainflow.eval.metrics import evaluate_batch  # noqa: E402
from strainflow.twod.data import load_family  # noqa: E402

DATA = Path("runs/R_2d_data_crossdie_rebuilt")      # primary: rebuilt input surface
DATA_A = Path("runs/R_2d_data_crossdie")             # secondary: as delivered (T2a/T3a)
DATA_T4 = Path("runs/R_2d_data_crossdie_scaled")     # T4 scaled cross die (own geometry)
SETS_T4 = {"T4": ["cross_scaled_nonuniform_cr9.6_wa0"]}
T4_MODELS = ("unet2d", "mm_ddpm_img")                # parameter-vector models: N/A
SETS = {"T2": ["cross_cr8_wa0", "cross_rect_cr8_wa0"],      # die cr8
        "T3": ["cross_cr12_wa0", "cross_rect_cr12_wa0"]}    # die cr12
GRID_SIZE = {"unet2d": 9, "mm_cnn": 9, "mm_ddpm_vec": 9, "mm_ddpm_img": 9}


def pooled(per_family, counts):
    tot = sum(counts.values())
    keys = next(iter(per_family.values())).keys()
    return {k: float(sum(per_family[f][k] * counts[f] for f in counts) / tot) for k in keys}


def roundtrip(DATA=DATA):
    out = {}
    for t, fams in SETS.items():
        for res in (256, 64):
            per_family, counts = {}, {}
            for name in fams:
                f = load_family(DATA, name)
                img = np.load(f.img_path, mmap_mode="r")
                agg = {}
                for s in range(0, len(f.sim_id), 8):
                    r = np.arange(s, min(s + 8, len(f.sim_id)))
                    I = np.asarray(img[r]).astype(np.float32)
                    if res == 64:
                        I = I.reshape(len(r), 2, 64, 4, 64, 4).mean((3, 5))
                        si, sw = f.samp_idx64, f.samp_w64
                    else:
                        si, sw = f.samp_idx, f.samp_w
                    I = I.reshape(len(r), 2, -1)
                    pred = (I[:, :, si] * sw[None, None]).sum(-1).transpose(0, 2, 1)
                    for k, v in evaluate_batch(torch.from_numpy(pred), torch.from_numpy(f.y[r]),
                                               torch.from_numpy(f.m[r])).items():
                        agg.setdefault(k, []).append(v)
                per_family[name] = {k: float(np.nanmean(v)) for k, v in agg.items()}
                counts[name] = int(len(f.sim_id))
            out[f"{t}_{res}px"] = {"overall": pooled(per_family, counts),
                                   "per_family": per_family, "counts": counts}
            o = out[f"{t}_{res}px"]["overall"]
            print(f"{t} {res}px iou={o['hotspot_iou']:.4f} mae_e1={o['mae_eps1']:.3e}")
    g = {n: dict(np.load(DATA / n / "geom.npz", allow_pickle=True)) for n in sum(SETS.values(), [])}
    out["geometry"] = {n: {"n_overlap_px": int(v["n_overlap"]), "n_dropped": int(v["n_dropped"]),
                           "frac_vox_nz_lt_0.5": float((v["nz_vox"] < 0.5).mean())}
                       for n, v in g.items()}
    out["note"] = ("64px = 4x4 average pool of the 256px LS image (lower bound on the 64px loss); "
                   "n_overlap_px > 0 means the tool mesh is not a strict height field")
    (DATA / "stats_roundtrip.json").write_text(json.dumps(out, indent=2))
    print(f"wrote {DATA / 'stats_roundtrip.json'}")


def select():
    sel = {}
    for model, n in GRID_SIZE.items():
        runs = sorted(Path("runs").glob(f"R_2d_ood_{model}_lr*"))
        done = [(r, json.loads((r / "eval_select_final.json").read_text())) for r in runs
                if (r / "eval_select_final.json").exists()]
        if len(done) < n:
            sel[model] = None
            continue
        best = sorted(done, key=lambda x: (-x[1]["select_score_iou"],
                                           x[1]["select_tiebreak_mae"]))[0]
        sel[model] = str(best[0])
    print(json.dumps(sel))
    return sel


def evaluate(run: Path, ckpt: str, S: int):
    _evaluate(run, ckpt, S, DATA, "")
    _evaluate(run, ckpt, S, DATA_A, "a")


def _evaluate(run: Path, ckpt: str, S: int, DATA: Path, suffix: str, sets=None):
    import R_2d_train as T

    ck = torch.load(run / f"{ckpt}.pt", map_location="cpu", weights_only=False)
    a = ck["args"]
    model_name = a["model"]
    device = "cuda"
    model = T.build(model_name, a.get("nd", 128)).to(device)
    model.load_state_dict(ck["model"])
    diff = T.LinearDDPM(device=device) if model_name in T.DIFFUSION else None
    for t, fams in (sets or SETS).items():
        out = run / f"eval_{t}{suffix}_{ckpt}.json"
        if out.exists():
            print(f"exists: {out}")
            continue
        fd = {n: load_family(DATA, n) for n in fams}
        parts = [(n, np.arange(len(fd[n].sim_id))) for n in fams]
        res = T.evaluate_role(model, model_name, fd, parts, ck["theta_mean"], ck["theta_std"],
                              ck["tnorm"], device, diff=diff, S=S,
                              ddim_steps=a.get("ddim_steps", 50), seed=a.get("seed", 0),
                              eta=a.get("eta", 1.0), mm_minmax=ck.get("mm_minmax"))
        res.update({"ckpt": str(run / f"{ckpt}.pt"), "step": int(ck["step"]), "set": t,
                    "families": fams, "data": str(DATA), "model": model_name,
                    "S": S if diff is not None else 1})
        out.write_text(json.dumps(res, indent=2))
        o = res["overall"]
        print(f"wrote {out}: " + ("N/A" if o is None else
                                  f"iou={o['hotspot_iou']:.4f} mae_e1={o['mae_eps1']:.3e}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roundtrip", action="store_true")
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--run", default=None)
    ap.add_argument("--ckpt", default="final")
    ap.add_argument("--S", type=int, default=16)
    ap.add_argument("--t4-only", action="store_true", help="evaluate only T4 (scaled cross die)")
    a = ap.parse_args()
    if a.roundtrip:
        roundtrip(DATA)
        roundtrip(DATA_A)
    if a.select:
        select()
    if a.run and a.t4_only:
        _evaluate(Path(a.run), a.ckpt, a.S, DATA_T4, "", sets=SETS_T4)
    elif a.run:
        evaluate(Path(a.run), a.ckpt, a.S)


if __name__ == "__main__":
    main()
