"""Shared helpers for the physics / uncertainty scripts (R_phys_*.py, R_uq_*.py).

Key fact: the dataset key
"ezz" = strain_tensor_mean[:, 2] is the GLOBAL-frame zz component of the FE
strain tensor, not the through-thickness strain. It equals the thickness
strain only where the sheet is horizontal. The FE through-thickness strain is
the principal strain of the 3D tensor that is not the major/minor in-plane
strain. We recover it per voxel by matching the three eigenvalues of the
tensor to (eps1, eps2) with the best permutation; the remaining eigenvalue is
eps_t. tr(E) is frame invariant.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strainflow.data.dataset import STAGES, StrainFieldDataset, collate_varlen  # noqa: E402
from strainflow.data.join import load_npz_arrays  # noqa: E402

_PERMS = list(itertools.permutations(range(3)))


def thickness_strain(st6: np.ndarray, e1: np.ndarray, e2: np.ndarray):
    """st6: (N,6) xx,yy,zz,xy,yz,zx (tensor shear). Returns eps_t (N,), trace (N,).
    Non-finite rows -> 0."""
    st = np.nan_to_num(st6.astype(np.float64))
    xx, yy, zz, xy, yz, zx = (st[:, i] for i in range(6))
    E = np.stack([np.stack([xx, xy, zx], -1), np.stack([xy, yy, yz], -1),
                  np.stack([zx, yz, zz], -1)], -2)
    w = np.linalg.eigvalsh(E)  # (N,3) ascending
    a = np.nan_to_num(e1.astype(np.float64)); b = np.nan_to_num(e2.astype(np.float64))
    best, cost = None, None
    for p in _PERMS:  # p = (idx for e1, idx for e2, idx for thickness)
        c = np.abs(w[:, p[0]] - a) + np.abs(w[:, p[1]] - b)
        if best is None:
            best, cost = np.full(len(a), 0), c
            sel = w[:, p[2]].copy()
        else:
            better = c < cost
            cost = np.where(better, c, cost)
            sel = np.where(better, w[:, p[2]], sel)
    tr = xx + yy + zz
    return sel.astype(np.float32), tr.astype(np.float32)


class ThickDataset(StrainFieldDataset):
    """StrainFieldDataset + 'ezz' (global zz, as before), 'eps_t' (FE thickness
    strain tr(E)-e1-e2), 'eps_t_eig' (unmatched principal value), 'trfe'
    (FE tensor trace). Single npz load per item."""

    def __getitem__(self, i: int):
        row = self.rows.iloc[i // len(self.stages)]
        stage = self.stages[i % len(self.stages)]
        fam = self._family(row["family"])
        arrs = load_npz_arrays(self.dr.label_npz(int(row["index"])))
        major = arrs[f"major_strain_{stage}"].astype(np.float32)
        minor = arrs[f"minor_strain_{stage}"].astype(np.float32)
        targets = np.stack([major, minor], axis=1)
        mask = np.isfinite(targets).all(axis=1)
        st6 = arrs[f"strain_tensor_mean_{stage}"]
        mask = mask & np.isfinite(st6).all(axis=1)
        targets = np.nan_to_num(targets, nan=0.0)
        if len(targets) != len(fam.latents):
            raise ValueError(f"sim {row['index']}: identity join broken")
        eps_eig, tr = thickness_strain(st6, major, minor)
        # primary definition : eps_t = tr(E) - e1 - e2
        eps_t = np.nan_to_num(tr - major - minor).astype(np.float32)
        ezz = np.nan_to_num(st6[:, 2].astype(np.float32), nan=0.0)
        for a in (eps_t, eps_eig, tr, ezz):
            a[~mask] = 0.0
        return {
            "latents": torch.from_numpy(fam.latents),
            "coords": torch.from_numpy(fam.coords),
            "centers": torch.from_numpy(fam.centers),
            "theta": torch.from_numpy(self.theta_norm(row)),
            "stage": torch.tensor(STAGES.index(stage), dtype=torch.int64),
            "targets": torch.from_numpy(targets),
            "mask": torch.from_numpy(mask),
            "sim_id": int(row["index"]),
            "ezz": torch.from_numpy(ezz),
            "eps_t": torch.from_numpy(eps_t),
            "trfe": torch.from_numpy(tr),
            "eps_t_eig": torch.from_numpy(eps_eig),
        }


def collate_thick(items):
    b = collate_varlen(items)  # pads ezz too
    n_max = b["pad_mask"].shape[1]
    for key in ("eps_t", "trfe", "eps_t_eig"):
        buf = torch.zeros(len(items), n_max, dtype=torch.float32)
        for j, it in enumerate(items):
            buf[j, : it[key].shape[0]] = it[key]
        b[key] = buf
    return b


def load_flow(ckpt_path, device, anchor_override=None):
    """Flow + anchor, robust to pe/axis checkpoints (fixes 09b/09c/11 crash)."""
    from strainflow.data.paths import FEATURE_CHANNELS
    from strainflow.data.dataset import ThetaNormalizer
    from strainflow.models.h2_flow import StrainFlowTransformer
    from strainflow.train.trainer_det import TargetNormalizer
    from strainflow.train.trainer_flow import build_anchor_from_ckpt

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ca = ck["args"]
    model = StrainFlowTransformer(
        in_channels=FEATURE_CHANNELS[ca.get("features", "slat")],
        dim=ca["dim"], depth=ca["depth"], n_heads=ca["dim"] // 64,
        anchor_channels=3, pe_sigma=ca.get("pe_sigma", 10.0),
        pe_nfreq=ca.get("pe_nfreq", 32), pe_type=ca.get("pe_type", "random"),
        latent_gate=ca.get("latent_gate", False))
    model.load_state_dict(ck["model"]); model.to(device).eval()
    tnorm = TargetNormalizer(mean=ck["tnorm"]["mean"], std=ck["tnorm"]["std"])
    rnorm = TargetNormalizer(mean=ck["rnorm"]["mean"], std=ck["rnorm"]["std"])
    theta_norm = ThetaNormalizer(mean=ck["theta_mean"], std=ck["theta_std"])
    apath = anchor_override or ck["anchor_ckpt"]
    ak = torch.load(apath, map_location="cpu", weights_only=False)
    anchor = build_anchor_from_ckpt(ak)
    anchor.load_state_dict(ak["model"]); anchor.to(device).eval()
    atn = TargetNormalizer(mean=ak["tnorm"]["mean"], std=ak["tnorm"]["std"])
    return dict(model=model, tnorm=tnorm, rnorm=rnorm, theta_norm=theta_norm,
                anchor=anchor, anchor_tnorm=atn, anchor_path=str(apath),
                anchor_step=ak["step"], step=ck["step"],
                features=ca.get("features", "slat"), ezz_target=ca.get("ezz_target", "global"))


def load_anchor(ckpt_path, device):
    from strainflow.data.dataset import ThetaNormalizer
    from strainflow.train.trainer_det import TargetNormalizer
    from strainflow.train.trainer_flow import build_anchor_from_ckpt

    ak = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = build_anchor_from_ckpt(ak)
    m.load_state_dict(ak["model"]); m.to(device).eval()
    return dict(anchor=m, anchor_tnorm=TargetNormalizer(mean=ak["tnorm"]["mean"], std=ak["tnorm"]["std"]),
                theta_norm=ThetaNormalizer(mean=ak["theta_mean"], std=ak["theta_std"]),
                step=ak["step"], features=ak["args"].get("features", "slat"), args=ak["args"])


@torch.no_grad()
def sample_flow_vec(model, batch, *, n_steps, n_samples, anchor_in, rmean, rstd,
                    guidance_eta=0.0, generator=None, chunk=8, tau=1.0, trace_mode="sum"):
    """Groups parts by token count and trims padding so every forward has an
    all-valid pad mask (flash SDPA path). Parts are independent sequences, so
    results equal the padded computation up to kernel numerics. Noise is drawn
    per group (so RNG streams differ from the padded version)."""
    B, N = batch["pad_mask"].shape
    lens = batch["pad_mask"].sum(1)
    if bool(batch["pad_mask"].all()):
        return _sample_flow_vec(model, batch, n_steps=n_steps, n_samples=n_samples,
                                anchor_in=anchor_in, rmean=rmean, rstd=rstd,
                                guidance_eta=guidance_eta, generator=generator,
                                chunk=chunk, tau=tau, trace_mode=trace_mode)
    out = None
    for L in torch.unique(lens).tolist():
        idx = (lens == L).nonzero().squeeze(1)
        sub = {k: (v[idx][:, :L] if (torch.is_tensor(v) and v.dim() >= 2 and v.shape[1] == N)
                   else (v[idx] if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == B else v))
               for k, v in batch.items()}
        assert bool(sub["pad_mask"].all()), "padding not contiguous at the end"
        xs = _sample_flow_vec(model, sub, n_steps=n_steps, n_samples=n_samples,
                              anchor_in=anchor_in[idx][:, :L], rmean=rmean, rstd=rstd,
                              guidance_eta=guidance_eta, generator=generator,
                              chunk=chunk, tau=tau, trace_mode=trace_mode)
        if out is None:
            out = torch.zeros(n_samples, B, N, xs.shape[-1], device=xs.device, dtype=xs.dtype)
        out[:, idx, :L] = xs
    return out


@torch.no_grad()
def _sample_flow_vec(model, batch, *, n_steps, n_samples, anchor_in, rmean, rstd,
                     guidance_eta=0.0, generator=None, chunk=8, tau=1.0, trace_mode="sum"):
    """Same Euler sampler + trace guidance as strainflow.models.h2_flow.sample_flow,
    vectorized over samples (chunk samples x B parts per forward).
    Returns (S, B, N, C) in residual-normalized space."""
    device = batch["latents"].device
    B, N = batch["pad_mask"].shape
    C = model.out_channels
    std = rstd.to(device); mean = rmean.to(device)
    out = []
    done = 0
    while done < n_samples:
        k = min(chunk, n_samples - done)
        rep = lambda t: t.repeat(k, *([1] * (t.dim() - 1)))  # noqa: E731
        lat, cen, th, stg, pm = (rep(batch[x]) for x in
                                 ("latents", "centers", "theta", "stage", "pad_mask"))
        anc = rep(anchor_in)
        x = tau * torch.randn(k * B, N, C, device=device, generator=generator)
        for i in range(n_steps):
            t = torch.full((k * B,), i / n_steps, device=device)
            v = model(x, t, lat, cen, th, stg, pm, anchor=anc)
            if guidance_eta > 0:
                rem = 1.0 - i / n_steps
                x1_hat = x + rem * v
                if trace_mode == "ch3":  # tr(E)-channel variant: physical trace = channel 3
                    trace = x1_hat[..., 2:3] * std[2] + mean[2]
                    g = torch.zeros_like(std); g[2] = std[2]
                    v = v - guidance_eta * trace * g / (std[2].pow(2) * max(rem, 1e-3))
                else:  # paper: trace = sum of the 3 physical channels
                    trace = (x1_hat * std + mean).sum(-1, keepdim=True)
                    v = v - guidance_eta * trace * std / (std.pow(2).sum() * max(rem, 1e-3))
            x = x + v / n_steps
        out.append(x.view(k, B, N, C))
        done += k
    return torch.cat(out, 0)
