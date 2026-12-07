"""Architecture-innovation sensors (I1-I6).

Each sensor tests one falsifiable hypothesis about where the architecture
can be improved. Run periodically during training on fixed probe data;
results appended to sensors.jsonl. Every sensor is exception-guarded so a
sensor bug can never kill a training run.

  I1 locality        attention distance/entropy  -> windowed/multiscale attn
  I2 depth usage     AdaLN-Zero gate norms       -> prune/reallocate depth
  I3 spectral bias   error FFT band fractions    -> hybrid spectral branch
  I4 conditioning    d(output)/d(theta_i), stage -> theta cross-attn tokens
  I5 vol constancy   corr(e1+e2, -ezz), residual -> hard trace-free output
  I6 boundary error  |err| vs dist to mask edge  -> boundary-dist embedding
"""

from __future__ import annotations

import json
import math
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

GRID = 64


def _to(batch: dict, device: str) -> dict:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def _fwd_kwargs(model, batch) -> dict:
    if getattr(model, "use_bdist", False):
        return {"bdist": batch["bdist"]}
    return {}


class SensorSuite:
    """probe_batch: one fixed collated batch (with 'ezz'). Reused every call
    so sensor curves are comparable across training steps."""

    def __init__(self, probe_batch: dict, tnorm, out_path: str | Path,
                 device: str = "cuda", attn_queries: int = 256,
                 probe_blocks: tuple[int, ...] | None = None):
        self.batch = _to(probe_batch, device)
        self.tnorm = tnorm
        self.out_path = Path(out_path)
        self.device = device
        self.attn_queries = attn_queries
        self.probe_blocks = probe_blocks
        # precompute boundary distances (I6) for sample 0
        m = self.batch["mask"][0].cpu().numpy()
        pv = self.batch["pad_mask"][0].cpu().numpy()
        coords = self.batch["coords"][0].cpu().numpy()
        invalid = coords[(~m) & pv]
        valid = coords[m & pv]
        if len(invalid) > 0 and len(valid) > 0:
            self._bnd_dist = cKDTree(invalid).query(valid)[0]
        else:
            self._bnd_dist = None

    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def _forward_instrumented(self, model):
        """One probe forward pass capturing gate norms (I2) and q/k (I1)."""
        blocks = list(model.blocks)
        picks = self.probe_blocks or (0, len(blocks) // 2, len(blocks) - 1)
        gates, qk = {}, {}
        hooks = []

        def gate_hook(i):
            def fn(_mod, _inp, out):
                g = out.chunk(6, dim=-1)
                gates[i] = (g[2].abs().mean().item(), g[5].abs().mean().item())
            return fn

        def qkv_hook(i, n_heads):
            def fn(_mod, _inp, out):
                B, N, D3 = out.shape
                D = D3 // 3
                q, k, _ = out.reshape(B, N, 3, n_heads, D // n_heads).permute(2, 0, 3, 1, 4)
                qk[i] = (q[:1].float(), k[:1].float())  # sample 0 only
            return fn

        for i, blk in enumerate(blocks):
            hooks.append(blk.ada.register_forward_hook(gate_hook(i)))
            if i in picks:
                hooks.append(blk.qkv.register_forward_hook(qkv_hook(i, blk.n_heads)))
        try:
            with torch.autocast("cuda", torch.bfloat16, enabled=self.device == "cuda"):
                pred_n = model(self.batch["latents"], self.batch["centers"],
                               self.batch["theta"], self.batch["stage"],
                               self.batch["pad_mask"], **_fwd_kwargs(model, self.batch))
        finally:
            for h in hooks:
                h.remove()
        return pred_n.float(), gates, qk

    def _i1_attention(self, qk) -> dict:
        centers = self.batch["centers"][0]
        pv = self.batch["pad_mask"][0]
        c = centers[pv]
        n = c.shape[0]
        idx = torch.randperm(n, device=c.device)[: self.attn_queries]
        out = {}
        for blk_i, (q, k) in qk.items():
            q, k = q[0][:, pv], k[0][:, pv]  # (H, n, d)
            d = q.shape[-1]
            att = torch.softmax(q[:, idx] @ k.transpose(1, 2) / math.sqrt(d), dim=-1)  # (H, Q, n)
            dist = torch.cdist(c[idx], c)  # (Q, n)
            mean_dist = (att * dist.unsqueeze(0)).sum(-1).mean().item()
            ent = (-(att.clamp_min(1e-12) * att.clamp_min(1e-12).log()).sum(-1)
                   / math.log(n)).mean().item()
            out[f"blk{blk_i}"] = {"mean_dist": mean_dist, "entropy_norm": ent}
        return out

    def _i3_spectral(self, pred, target) -> dict:
        coords = self.batch["coords"][0].cpu().numpy()
        m = (self.batch["mask"][0]).cpu().numpy()
        err = (pred[0, :, 0] - target[0, :, 0]).cpu().numpy() * m
        tgt = (target[0, :, 0]).cpu().numpy() * m

        def band_fracs(vals):
            g = np.zeros((GRID, GRID, GRID), dtype=np.float32)
            g[coords[:, 0], coords[:, 1], coords[:, 2]] = vals
            P = np.abs(np.fft.rfftn(g)) ** 2
            fx, fy = np.fft.fftfreq(GRID), np.fft.rfftfreq(GRID)
            r = np.sqrt(fx[:, None, None] ** 2 + fx[None, :, None] ** 2
                        + fy[None, None, :] ** 2)
            tot = P.sum() + 1e-12
            return [float(P[(r >= lo) & (r < hi)].sum() / tot)
                    for lo, hi in ((0, 1 / 6), (1 / 6, 1 / 3), (1 / 3, 1.0))]

        e, t = band_fracs(err), band_fracs(tgt)
        return {"err_low": e[0], "err_mid": e[1], "err_high": e[2],
                "tgt_low": t[0], "tgt_mid": t[1], "tgt_high": t[2]}

    @torch.no_grad()
    def _i4_theta_sensitivity(self, model, base_pred) -> dict:
        names = ["bhf", "thickness", "msf", "friction"]
        out = {}
        m = self.batch["mask"].unsqueeze(-1).float()
        for i, name in enumerate(names):
            th = self.batch["theta"].clone()
            th[:, i] += 0.5  # +0.5 sigma in normalized units
            with torch.autocast("cuda", torch.bfloat16, enabled=self.device == "cuda"):
                p = model(self.batch["latents"], self.batch["centers"], th,
                          self.batch["stage"], self.batch["pad_mask"],
                          **_fwd_kwargs(model, self.batch)).float()
            delta = ((self.tnorm.denorm(p) - self.tnorm.denorm(base_pred)).abs() * m
                     ).sum() / m.sum()
            out[name] = delta.item()
        # stage flip
        with torch.autocast("cuda", torch.bfloat16, enabled=self.device == "cuda"):
            p = model(self.batch["latents"], self.batch["centers"],
                      self.batch["theta"], 1 - self.batch["stage"],
                      self.batch["pad_mask"], **_fwd_kwargs(model, self.batch)).float()
        out["stage_flip"] = (((self.tnorm.denorm(p) - self.tnorm.denorm(base_pred)).abs()
                              * m).sum() / m.sum()).item()
        return out

    def _i5_volume(self, pred) -> dict:
        e12 = (pred[..., 0] + pred[..., 1])[self.batch["mask"]]
        ezz = self.batch["ezz"][self.batch["mask"]]
        resid = (e12 + ezz).abs()
        corr = torch.corrcoef(torch.stack([e12, -ezz]))[0, 1]
        return {"corr_e12_negezz": corr.item(),
                "trace_resid_mae": resid.mean().item(),
                "trace_resid_p95": torch.quantile(resid.float(), 0.95).item()}

    def _i6_boundary(self, pred, target) -> dict:
        if self._bnd_dist is None:
            return {}
        m = self.batch["mask"][0]
        err = (pred[0, :, 0] - target[0, :, 0]).abs()[m].cpu().numpy()
        d = self._bnd_dist
        out = {}
        for lo, hi, name in ((0, 1.5, "d1"), (1.5, 2.5, "d2"), (2.5, 3.5, "d3"),
                             (3.5, np.inf, "d4plus")):
            sel = (d >= lo) & (d < hi)
            if sel.sum() > 10:
                out[name] = float(err[sel].mean())
        return out

    # ------------------------------------------------------------------ #

    def run(self, step: int, model) -> dict:
        model.eval()
        rec: dict = {"step": step}
        try:
            pred_n, gates, qk = self._forward_instrumented(model)
            pred = self.tnorm.denorm(pred_n)
            target = self.batch["targets"]
            rec["i2_gates"] = {f"blk{i}": {"attn": round(a, 5), "mlp": round(b, 5)}
                               for i, (a, b) in sorted(gates.items())}
            for name, fn, args in (
                ("i1_attention", self._i1_attention, (qk,)),
                ("i3_spectral", self._i3_spectral, (pred, target)),
                ("i4_theta_sens", self._i4_theta_sensitivity, (model, pred_n)),
                ("i5_volume", self._i5_volume, (pred,)),
                ("i6_boundary", self._i6_boundary, (pred, target)),
            ):
                try:
                    rec[name] = fn(*args)
                except Exception as e:  # sensor must never kill training
                    rec[name] = {"error": f"{type(e).__name__}: {e}"}
        except Exception:
            rec["fatal"] = traceback.format_exc()

        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.out_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        # compact console summary
        try:
            i5 = rec.get("i5_volume", {})
            i4 = rec.get("i4_theta_sens", {})
            print(f"  [sensors @{step}] vol_corr={i5.get('corr_e12_negezz', float('nan')):.4f} "
                  f"bhf_sens={i4.get('bhf', float('nan')):.5f} "
                  f"stage_sens={i4.get('stage_flip', float('nan')):.5f}", flush=True)
        except Exception:
            pass
        return rec
