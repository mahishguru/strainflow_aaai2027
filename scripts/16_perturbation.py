#!/usr/bin/env python
"""A6 perturbation-stability study -> Fig 4 (validates Proposition 1).

Three inference-only measurements (zero new FE):
  1. Real theta-pairs: nearest-neighbor pairs in normalized theta space,
     drawn from TEST cells only (same family -> identical geometry latents,
     so delta-cond = ||delta theta||). Measures model delta-out vs the FE
     ground-truth delta-out on the shared voxel set.
  2. Synthetic latent sweep: SLAT tokens perturbed by eps * rms(latents)
     along random unit directions, common flow noise (fixed generator) ->
     delta-out vs eps. This is the geometry-latent axis of Prop 1.
  3. Measured Lipschitz constants of the velocity field (finite
     differences): L_y (state), L_c (latents / theta), plus the anchor
     model's sensitivity -> Gronwall slope L_anchor + sigma_r L_c e^{L_y}
     (T=1) drawn as the bound line.

Results cached to runs/<run>/perturbation.json; --plot-only re-plots.

Usage:
  python scripts/16_perturbation.py                 # measure + plot
  python scripts/16_perturbation.py --plot-only     # re-plot from JSON
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from strainflow.data.dataset import (
    THETA_COLS,
    StrainFieldDataset,
    ThetaNormalizer,
    collate_varlen,
    load_index,
    select_split,
)
from strainflow.data.paths import data_root_for

_spec = importlib.util.spec_from_file_location(
    "makefigs", HERE / "10_make_figures.py")
makefigs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(makefigs)

GRID = 64


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))


def trms(x: torch.Tensor) -> float:
    return float(x.double().pow(2).mean().sqrt())


# --------------------------------------------------------------------- #
# Per-checkpoint context: model, data, cache-compatible inference
# --------------------------------------------------------------------- #
class CkptCtx:
    def __init__(self, ckpt_path: str, device: str, stage: str,
                 samples: int, steps: int, regime: str = "shipped"):
        self.ckpt_path = ckpt_path
        self.device = device
        self.stage = stage
        self.steps = steps
        self.ck = torch.load(ckpt_path, map_location="cpu",
                             weights_only=False)
        self.is_flow = makefigs.ck_is_flow(self.ck)
        self.samples = samples if self.is_flow else 0
        self.features = makefigs.ck_features(self.ck)
        self.dr = data_root_for(self.features)
        idx = load_index(self.dr)
        holdout = tuple(self.ck["args"].get("holdout", []) or [])
        self.regime = regime
        self.rows = select_split(idx, "test", regime=regime,
                                 holdout_families=holdout)
        self.theta_norm = ThetaNormalizer(mean=self.ck["theta_mean"],
                                          std=self.ck["theta_std"])
        self.cache_dir = Path(ckpt_path).parent / "pred_cache"
        self.cache_dir.mkdir(exist_ok=True)
        self._predict = None
        self.name = Path(ckpt_path).parent.name

    @property
    def predict(self):
        if self._predict is None:
            self._predict = makefigs.load_models(
                self.ck, self.ckpt_path, self.device)
        return self._predict

    def cache_file(self, sim: int) -> Path:
        return self.cache_dir / (f"{sim}_{self.stage}_S{self.samples}"
                                 f"_step{self.ck['step']}.npz")

    def cached_sims(self) -> set:
        out = set()
        for f in self.cache_dir.glob(
                f"*_{self.stage}_S{self.samples}_step{self.ck['step']}.npz"):
            sim = f.name.split("_")[0]
            if sim.isdigit():
                out.add(int(sim))
        return out

    def batch_for(self, row):
        ds = StrainFieldDataset(self.dr, self.rows.loc[[row.name]],
                                self.theta_norm, stages=(self.stage,),
                                return_ezz=True)
        s = ds[0]
        batch = collate_varlen([s])
        if self.features == "raw":
            batch["latents"] = torch.zeros_like(batch["latents"])
        batch = {k: v.to(self.device) if torch.is_tensor(v) else v
                 for k, v in batch.items()}
        return s, batch

    def infer(self, batch, n_samples=None):
        """pred (N,2) physical, unmasked."""
        if self.is_flow:
            out = self.predict(batch, n_samples=n_samples or self.samples,
                               n_steps=self.steps)
        else:
            out = self.predict(batch)
        return out["pred"].float().cpu().numpy()[:, :2]

    def run_part(self, row):
        """(centers, gt, pred) masked, NPZ-cached (same key as figures)."""
        cf = self.cache_file(row.name)
        if cf.exists():
            d = np.load(cf, allow_pickle=False)
            return d["centers"], d["gt"][:, :2], d["pred"][:, :2]
        s, batch = self.batch_for(row)
        pred = self.infer(batch)
        mask = s["mask"].numpy()
        pred, gt = pred[mask], s["targets"].numpy()[mask]
        centers = s["centers"].numpy()[mask]
        np.savez_compressed(
            cf, centers=centers, gt=gt, pred=pred, sigma=np.float32(0),
            t_mm=float(row.get("sheet_metal_thickness", 1.0)),
            family=str(row["family"]), split="test", regime=self.regime,
            stage=self.stage, samples=self.samples, ckpt=self.ckpt_path,
            step=self.ck["step"])
        return centers, gt, pred


# --------------------------------------------------------------------- #
# 1) real theta-pairs from test cells
# --------------------------------------------------------------------- #
def select_pairs(ctx: CkptCtx, per_family: int, seed: int = 0):
    """Nearest-neighbor pairs in normalized theta, same family (identical
    geometry latents). Pairs with both members already in the pred cache
    are preferred (the figure script cached an even slice of the test
    split, not theta-dependent, so this does not bias delta-cond)."""
    cached = ctx.cached_sims()
    pairs = []
    for fam, grp in ctx.rows.groupby("family"):
        thn = np.stack([ctx.theta_norm(r) for _, r in grp.iterrows()])
        names = list(grp.index)
        d = np.linalg.norm(thn[:, None] - thn[None], axis=-1)
        np.fill_diagonal(d, np.inf)
        cand = sorted(
            ((d[i, j], names[i], names[j])
             for i in range(len(names)) for j in range(i + 1, len(names))),
            key=lambda t: t[0])
        chosen, used = [], set()
        for prefer_cached in (True, False):
            for dist, a, b in cand:
                if len(chosen) >= per_family:
                    break
                if a in used or b in used:
                    continue
                if prefer_cached and not (a in cached and b in cached):
                    continue
                chosen.append((dist, a, b))
                used.update((a, b))
        pairs += [(fam, dist, a, b) for dist, a, b in chosen]
    return pairs


def voxel_join(centers_a, centers_b):
    """Index arrays of the shared lattice voxels of two masked parts."""
    key = lambda c: [tuple(v) for v in
                     np.round((c + 0.5) * GRID - 0.5).astype(np.int64)]
    ka, kb = key(centers_a), key(centers_b)
    pos = {k: i for i, k in enumerate(ka)}
    ia, ib = [], []
    for j, k in enumerate(kb):
        i = pos.get(k)
        if i is not None:
            ia.append(i)
            ib.append(j)
    return np.array(ia), np.array(ib)


def measure_theta_pairs(ctx: CkptCtx, pairs):
    out = []
    for n, (fam, dist, a, b) in enumerate(pairs):
        ra, rb = ctx.rows.loc[a], ctx.rows.loc[b]
        ca, gta, pda = ctx.run_part(ra)
        cb, gtb, pdb = ctx.run_part(rb)
        ia, ib = voxel_join(ca, cb)
        if len(ia) < 100:
            continue
        out.append({
            "family": fam, "sim_a": int(a), "sim_b": int(b),
            "dcond": float(dist),
            "dtheta_raw": [float(ra[c] - rb[c]) for c in THETA_COLS],
            "overlap": float(len(ia) / max(len(ca), len(cb))),
            "dout_model": rms(pda[ia] - pdb[ib]),
            "dout_gt": rms(gta[ia] - gtb[ib]),
        })
        if (n + 1) % 10 == 0:
            print(f"  pairs {n + 1}/{len(pairs)}")
    return out


# --------------------------------------------------------------------- #
# 2) synthetic latent sweep (geometry-latent axis of Prop 1)
# --------------------------------------------------------------------- #
def measure_latent_sweep(ctx: CkptCtx, eps_list, n_dirs, n_parts,
                         sweep_samples):
    fams = sorted(ctx.rows["family"].unique())
    step = max(1, len(fams) // n_parts)
    rows = [ctx.rows[ctx.rows["family"] == f].iloc[0]
            for f in fams[::step][:n_parts]]
    # SLAT models: perturb latent tokens. Raw models: latents are
    # zeroed and unused; geometry enters through token positions, so
    # the analogous input perturbation acts on the point coordinates.
    key = "centers" if ctx.features == "raw" else "latents"
    recs = []
    for row in rows:
        s, batch = ctx.batch_for(row)
        x0 = batch[key].clone()
        x_rms = trms(x0)
        base = ctx.infer(batch, n_samples=sweep_samples)
        for k in range(n_dirs):
            g = torch.Generator(device="cpu").manual_seed(1000 + k)
            u = torch.randn(x0.shape, generator=g).to(x0)
            u = u / trms(u)
            for eps in eps_list:
                batch[key] = x0 + eps * x_rms * u
                pred = ctx.infer(batch, n_samples=sweep_samples)
                recs.append({"family": str(row["family"]),
                             "sim": int(row.name), "dir": k,
                             "eps": float(eps),
                             "dout": rms(pred - base)})
        batch[key] = x0
        print(f"  sweep {row['family']} sim {row.name} done")
    return recs


# --------------------------------------------------------------------- #
# 3) measured Lipschitz constants -> Gronwall slope (flow ckpt only)
# --------------------------------------------------------------------- #
def measure_lipschitz(ctx: CkptCtx, n_probes: int = 4, fd_eps: float = 1e-2):
    """Finite-difference Lipschitz estimates of the velocity field
    v(x_t, t | latents, theta, ...) in normalized residual space, plus
    the anchor net's physical sensitivity. All per-unit RMS."""
    from strainflow.train.trainer_flow import make_anchor

    pred = ctx.predict                     # exposes model handles
    model, dev = pred.model, ctx.device
    row = ctx.rows.iloc[0]
    _, batch = ctx.batch_for(row)
    lat0, th0 = batch["latents"], batch["theta"]
    lat_rms = trms(lat0)
    a3 = make_anchor(pred.anchor_model, pred.anchor_tnorm, batch).float()
    anchor_in = pred.tnorm.norm(a3)
    B, N, C = 1, lat0.shape[1], model.out_channels

    def v(x, t, lat, th):
        return model(x, torch.full((B,), t, device=dev), lat,
                     batch["centers"], th, batch["stage"],
                     batch["pad_mask"], anchor=anchor_in)

    L_y = L_cl = L_ct = 0.0
    gen = torch.Generator(device="cpu").manual_seed(0)
    with torch.no_grad():
        for t in np.linspace(0.1, 0.9, 5):
            for _ in range(n_probes):
                x = torch.randn((B, N, C), generator=gen).to(dev)
                v0 = v(x, t, lat0, th0)
                dx = torch.randn((B, N, C), generator=gen).to(dev)
                dx = fd_eps * dx / trms(dx)
                L_y = max(L_y, trms(v(x + dx, t, lat0, th0) - v0) / fd_eps)
                dl = torch.randn(lat0.shape, generator=gen).to(dev)
                dl = fd_eps * lat_rms * dl / trms(dl)
                L_cl = max(L_cl, trms(v(x, t, lat0 + dl, th0) - v0) / fd_eps)
                dt = torch.randn(th0.shape, generator=gen).to(dev)
                dt = fd_eps * dt / torch.linalg.norm(dt)
                L_ct = max(L_ct, trms(v(x, t, lat0, th0 + dt) - v0) / fd_eps)

        # anchor net sensitivity (physical strain units, eps1/eps2)
        def anchor_out(lat, th):
            b = dict(batch)
            b["latents"], b["theta"] = lat, th
            return make_anchor(pred.anchor_model, pred.anchor_tnorm,
                               b).float()[..., :2]

        a0 = anchor_out(lat0, th0)
        L_al = L_at = 0.0
        for k in range(n_probes):
            dl = torch.randn(lat0.shape, generator=gen).to(dev)
            dl = fd_eps * lat_rms * dl / trms(dl)
            L_al = max(L_al, trms(anchor_out(lat0 + dl, th0) - a0) / fd_eps)
            dt = torch.randn(th0.shape, generator=gen).to(dev)
            dt = fd_eps * dt / torch.linalg.norm(dt)
            L_at = max(L_at, trms(anchor_out(lat0, th0 + dt) - a0) / fd_eps)

    sig_r = float(np.mean(np.asarray(pred.fm.std, dtype=np.float64)[:2]))
    # Prop 1 (T=1): ||delta x(1)|| <= L_c e^{L_y} ||delta c||  (residual,
    # normalized) -> physical slope adds the anchor path.
    return {
        "L_y": L_y, "L_c_latent": L_cl, "L_c_theta": L_ct,
        "L_anchor_latent": L_al, "L_anchor_theta": L_at,
        "sigma_r": sig_r, "fd_eps": fd_eps,
        "bound_slope_latent": L_al + sig_r * L_cl * float(np.exp(L_y)),
        "bound_slope_theta": L_at + sig_r * L_ct * float(np.exp(L_y)),
        "probe_sim": int(row.name), "probe_family": str(row["family"]),
    }


# --------------------------------------------------------------------- #
# Fig 4
# --------------------------------------------------------------------- #
def _fit_slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float((x * y).sum() / max((x * x).sum(), 1e-30))


PRETTY = {
    "h2p_flow": "StrainFlow SLAT-1 (ours)",
    "h2p_slat2": "StrainFlow SLAT-2 (ours)",
    "raw_gnot": "GNOT",
    "raw_pito": "PITO",
    "raw_transolver": "Transolver",
    "s1_v1": "anchor (det.) SLAT-1",
}

MODEL_STYLE = {
    "h2p_slat2": dict(color="tab:red", marker="D"),
    "raw_gnot": dict(color="tab:orange", marker="s"),
    "raw_pito": dict(color="tab:green", marker="^"),
    "raw_transolver": dict(color="tab:purple", marker="v"),
    "s1_v1": dict(color="0.45", marker="P"),
}


def plot_fig4(res: dict, out_base: Path, hide: tuple = ("s1_v1",)):
    """Single panel: output perturbation vs relative perturbation of
    each model's geometry representation (SLAT tokens for ours, input
    point coordinates for raw-geometry baselines), with the Gronwall
    bound of Proposition 1 for the anchored flow."""
    lip = res["lipschitz"]
    baselines = {k: v for k, v in res.get("baselines", {}).items()
                 if k not in hide and v.get("latent_sweep")}
    fig, ax = plt.subplots(figsize=(7.6, 6.9))

    def med_band(sweep):
        eps = sorted({r["eps"] for r in sweep})
        by = lambda f: [f([r["dout"] for r in sweep if r["eps"] == e])
                        for e in eps]
        return eps, by(np.median), by(np.min), by(np.max)

    eps, med, lo, hi = med_band(res["latent_sweep"])
    ax.fill_between(eps, lo, hi, color="tab:blue", alpha=0.18, lw=0)
    ax.plot(eps, med, "o-", ms=9, lw=3.6, color="tab:blue", zorder=6,
            label="StrainFlow SLAT-1 (ours)")
    for name, bl in baselines.items():
        beps, bmed, blo, bhi = med_band(bl["latent_sweep"])
        st = MODEL_STYLE.get(name, dict(color="tab:gray", marker="s"))
        ax.plot(beps, bmed, "--", marker=st["marker"], ms=8, lw=2.6,
                mfc="none", color=st["color"], zorder=5,
                label=PRETTY.get(name, name))
    eg = np.array(eps)
    ax.plot(eg, lip["bound_slope_latent"] * eg, "k--", lw=3.0, zorder=4,
            label="Gronwall bound")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylabel(r"RMS $\|\delta(\varepsilon_1,\varepsilon_2)\|$",
                  fontsize=20)
    ax.tick_params(labelsize=14)
    ax.tick_params(axis="y", labelsize=16)
    ax.legend(fontsize=16, loc="lower center", ncol=2,
              bbox_to_anchor=(0.5, 1.01), frameon=False,
              handlelength=1.8, columnspacing=1.6,
              labelspacing=0.5, borderaxespad=0)
    ax.grid(alpha=0.25, which="both")
    ax.text(0.97, 0.03,
            f"measured $L_y$={lip['L_y']:.2f}, "
            f"$L_c^{{lat}}$={lip['L_c_latent']:.2f}",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=16, color="0.35")
    fig.tight_layout()
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=300)
    fig.savefig(out_base.with_suffix(".pdf"))
    plt.close(fig)
    print(f"Fig 4 -> {out_base.with_suffix('.png')} / .pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/h2p_flow/best.pt")
    ap.add_argument("--baselines", nargs="*",
                    default=["runs/s1_v1/best.pt"])
    ap.add_argument("--stage", default="beforeSB",
                    choices=["beforeSB", "afterSB"])
    ap.add_argument("--samples", type=int, default=32,
                    help="flow samples for theta-pairs (matches pred cache)")
    ap.add_argument("--sweep-samples", type=int, default=8,
                    help="flow samples for the latent sweep (common noise)")
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--pairs-per-family", type=int, default=4)
    ap.add_argument("--sweep-parts", type=int, default=4)
    ap.add_argument("--dirs", type=int, default=3)
    ap.add_argument("--eps", type=float, nargs="*",
                    default=[0.01, 0.03, 0.1, 0.3, 1.0])
    ap.add_argument("--out", default=None,
                    help="JSON path (default runs/<run>/perturbation.json)")
    ap.add_argument("--fig", default="figs/fig4/fig4")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--add-baselines", action="store_true",
                    help="load existing JSON, only compute baselines "
                         "missing from it, re-plot")
    args = ap.parse_args()

    out_json = Path(args.out or
                    Path(args.ckpt).parent / "perturbation.json")
    if args.plot_only:
        plot_fig4(json.loads(out_json.read_text()), Path(args.fig))
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ctx = CkptCtx(args.ckpt, device, args.stage, args.samples, args.steps)
    print(f"ours: {ctx.name} step={ctx.ck['step']} flow={ctx.is_flow} "
          f"test rows={len(ctx.rows)} cached={len(ctx.cached_sims())}")

    if args.add_baselines:
        res = json.loads(out_json.read_text())
        pairs = [(p["family"], p["dcond"], p["sim_a"], p["sim_b"])
                 for p in res["theta_pairs"]]
    else:
        pairs = select_pairs(ctx, args.pairs_per_family)
        print(f"theta-pairs: {len(pairs)} "
              f"(dcond {min(p[1] for p in pairs):.3f}.."
              f"{max(p[1] for p in pairs):.3f})")
        res = {
            "config": vars(args), "ckpt_step": int(ctx.ck["step"]),
            "theta_pairs": measure_theta_pairs(ctx, pairs),
            "lipschitz": measure_lipschitz(ctx),
            "latent_sweep": measure_latent_sweep(
                ctx, args.eps, args.dirs, args.sweep_parts,
                args.sweep_samples),
            "baselines": {},
        }
        if out_json.exists():   # keep baselines from earlier runs
            try:
                res["baselines"].update(
                    json.loads(out_json.read_text()).get("baselines", {}))
                print(f"kept existing baselines: "
                      f"{sorted(res['baselines'])}")
            except Exception:
                pass
        print(f"lipschitz: {res['lipschitz']}")

    for bp in args.baselines:
        bctx = CkptCtx(bp, device, args.stage, args.samples, args.steps)
        if bctx.name in res["baselines"]:
            print(f"baseline {bctx.name}: already in JSON, skipping")
            continue
        bpairs = [(f, d, a, b) for f, d, a, b in pairs
                  if a in bctx.rows.index and b in bctx.rows.index]
        print(f"baseline {bctx.name}: flow={bctx.is_flow} "
              f"features={bctx.features} pairs={len(bpairs)}")
        sweep = measure_latent_sweep(
            bctx, args.eps, args.dirs, args.sweep_parts,
            args.sweep_samples)
        res["baselines"][bctx.name] = {
            "theta_pairs": measure_theta_pairs(bctx, bpairs),
            "latent_sweep": sweep,
        }

    out_json.write_text(json.dumps(res, indent=1))
    print(f"results -> {out_json}")
    plot_fig4(res, Path(args.fig))


if __name__ == "__main__":
    main()
