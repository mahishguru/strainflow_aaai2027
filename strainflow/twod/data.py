"""E8 2D dataset: folds, normalizers and GPU-resident tensors.

Reads the cache written by scripts/R_2d_build.py (runs/R_2d_data/<family>/).
All tensors live on the GPU; a batch is a set of (family, sim) pairs.

Two image resolutions:
  256: native (UNet2D). Bilinear sampling op stored at build time.
  64 : Meyer-Mohr literal resolution ("down-sampled to a regular grid of
       size 64 x 64", M&M p. 7). Target images = LS splat solved on the 64
       grid (img64.npy, scripts/R_2d_build64.py; falls back to 4x4 average
       pooling of the 256 images if absent); geometry channels 4x4 pooled;
       bilinear sampling op at 64 px from the same projected xy u.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .geometry import RES, SHAPES, descriptor_vector, sample_weights

# docs/protocol.md (frozen): validation families and test family T1
V_FAMILIES = ("convex_cr100_br5_wa30", "convex_cr100_br10_wa30",
              "rectangular_cr30_br5_wa30", "rectangular_cr30_br10_wa30")
V_PAIRS = (("convex_cr100_br5_wa30", "convex_cr100_br10_wa30"),
           ("rectangular_cr30_br5_wa30", "rectangular_cr30_br10_wa30"))
T1 = "concave_cr150_wa30"

# fixed a-priori scalings of the static geometry channels
H_SCALE = 0.0714   # max |z| of the tools in the normalized frame
KM_SCALE = 10.0
KG_SCALE = 100.0
LOW = 64


def pool(a: np.ndarray, f: int) -> np.ndarray:
    """Average-pool the last two axes by f."""
    s = a.shape
    return a.reshape(*s[:-2], s[-2] // f, f, s[-1] // f, f).mean((-3, -1))


@dataclass
class Family:
    name: str
    geom_img: np.ndarray       # (5, R, R) f32: H, Km, Kg, |n_z|, inside
    samp_idx: np.ndarray       # (N, 4) int64
    samp_w: np.ndarray         # (N, 4) f32
    samp_idx64: np.ndarray
    samp_w64: np.ndarray
    nz_vox: np.ndarray         # (N,)
    sim_id: np.ndarray         # (n,)
    split: np.ndarray          # (n,) str
    theta_raw: np.ndarray      # (n, 4) THETA_COLS order
    y: np.ndarray              # (n, N, 2)
    m: np.ndarray              # (n, N) bool
    img_path: Path
    desc: np.ndarray | None = None   # raw MM geometry block (None if outside space)
    extra: dict = field(default_factory=dict)

    @property
    def N(self) -> int:
        return len(self.samp_idx)

    def images(self, rows: np.ndarray, res: int = RES) -> np.ndarray:
        p64 = self.img_path.with_name("img64.npy")
        if res == LOW and p64.exists():
            # direct LS splat on the 64 grid (scripts/R_2d_build64.py)
            return np.asarray(np.load(p64, mmap_mode="r")[rows], dtype=np.float32)
        img = np.load(self.img_path, mmap_mode="r")
        out = []
        for s in range(0, len(rows), 512):
            a = np.asarray(img[rows[s:s + 512]]).astype(np.float32)
            out.append(pool(a, RES // res) if res != RES else a)
        return np.concatenate(out)

    def geo(self, res: int = RES) -> np.ndarray:
        return self.geom_img if res == RES else pool(self.geom_img, RES // res)

    def samp(self, res: int = RES):
        return (self.samp_idx, self.samp_w) if res == RES else (self.samp_idx64, self.samp_w64)


def load_family(root: Path, fam: str) -> Family:
    d = Path(root) / fam
    g = np.load(d / "geom.npz")
    s = np.load(d / "sims.npz")
    geom = np.stack([
        g["H"] / H_SCALE,
        np.arcsinh(g["Km"] / KM_SCALE),
        np.arcsinh(g["Kg"] / KG_SCALE),
        g["nz_img"],
        g["inside"].astype(np.float32),
    ]).astype(np.float32)
    try:
        desc = descriptor_vector(fam)
    except KeyError:
        desc = None
    i64, w64 = sample_weights(g["u"].astype(np.float64), LOW)
    return Family(name=fam, geom_img=geom, samp_idx=g["samp_idx"].astype(np.int64),
                  samp_w=g["samp_w"], samp_idx64=i64, samp_w64=w64.astype(np.float32),
                  nz_vox=g["nz_vox"], sim_id=s["sim_id"],
                  split=s["split"], theta_raw=s["theta_raw"], y=s["y"], m=s["m"],
                  img_path=d / "img.npy", desc=desc)


def mm_raw_vectors(f: Family, rows: np.ndarray) -> np.ndarray:
    """Raw MM input vector per sim: geometry block (7) + process (4)."""
    g = f.desc if f.desc is not None else np.full(7, np.nan, np.float32)
    return np.concatenate([np.repeat(g[None], len(rows), 0), f.theta_raw[rows]], 1)


def fold_rows(fams: dict[str, Family], regime: str) -> dict[str, list[tuple[str, np.ndarray]]]:
    """Per role, a list of (family, row indices) in csv order.

    indist: train/val/test = shipped split over all families.
    ood   : docs/protocol.md; train/val = shipped train/val of families not in
            V or T1; select = all sims of V; test = all sims of T1.
    """
    out: dict[str, list] = {"train": [], "val": [], "select": [], "test": []}
    for name, f in sorted(fams.items()):
        if regime == "indist":
            for role in ("train", "val", "test"):
                r = np.nonzero(f.split == role)[0]
                if len(r):
                    out[role].append((name, r))
        elif regime == "ood":
            allr = np.arange(len(f.sim_id))
            if name in V_FAMILIES:
                out["select"].append((name, allr))
            elif name == T1:
                out["test"].append((name, allr))
            else:
                for role in ("train", "val"):
                    r = np.nonzero(f.split == role)[0]
                    if len(r):
                        out[role].append((name, r))
        else:
            raise ValueError(regime)
    return out


class GPUFold:
    """GPU-resident set: per-sim theta (z-scored), MM vector (M&M Eq. 5
    normalized), voxel targets/masks, optional target images; per-family
    static inputs and sample ops at resolution `res`."""

    def __init__(self, fams: dict[str, Family], parts: list[tuple[str, np.ndarray]],
                 theta_mean, theta_std, device, with_images: bool = False,
                 tnorm=None, res: int = RES, mm_minmax=None):
        self.device = device
        self.res = res
        self.fam_names = [p[0] for p in parts]
        Nmax = max(fams[n].N for n in self.fam_names)
        self.Nmax = Nmax
        geo, sidx, sw = [], [], []
        fam_of, theta, Y, M, mm = [], [], [], [], []
        imgs = []
        for fi, (name, rows) in enumerate(parts):
            f = fams[name]
            geo.append(f.geo(res))
            si, sww = f.samp(res)
            pad = Nmax - f.N
            sidx.append(np.pad(si, ((0, pad), (0, 0))))
            sw.append(np.pad(sww, ((0, pad), (0, 0))))
            fam_of.append(np.full(len(rows), fi))
            theta.append((f.theta_raw[rows] - theta_mean) / theta_std)
            mm.append(mm_raw_vectors(f, rows))
            Y.append(np.pad(f.y[rows], ((0, 0), (0, pad), (0, 0))))
            M.append(np.pad(f.m[rows], ((0, 0), (0, pad))))
            if with_images:
                im = f.images(rows, res)
                if tnorm is not None:
                    im = (im - tnorm[0][None, :, None, None]) / tnorm[1][None, :, None, None]
                imgs.append(torch.from_numpy(im).to(torch.bfloat16))
        mm = np.concatenate(mm)
        if mm_minmax is not None:
            lo, hi = mm_minmax
            mm = (mm - lo) / (np.abs(hi - lo) + 1.0)          # M&M Eq. 5
        t = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=device)  # noqa: E731
        self.geo = t(np.stack(geo))
        self.samp_idx = t(np.stack(sidx), torch.int64)
        self.samp_w = t(np.stack(sw))
        self.fam_of = t(np.concatenate(fam_of), torch.int64)
        self.theta = t(np.concatenate(theta).astype(np.float32))
        self.mm = t(mm.astype(np.float32))
        self.y = t(np.concatenate(Y))
        self.m = t(np.concatenate(M), torch.bool)
        self.img = torch.cat(imgs).to(device) if with_images else None

    def __len__(self):
        return len(self.fam_of)

    def batch(self, ix: torch.Tensor) -> dict:
        fi = self.fam_of[ix]
        b = {"geo": self.geo[fi], "samp_idx": self.samp_idx[fi], "samp_w": self.samp_w[fi],
             "theta": self.theta[ix], "mm": self.mm[ix], "y": self.y[ix], "m": self.m[ix]}
        if self.img is not None:
            b["img"] = self.img[ix].float()
        return b


def sample_at_voxels(img: torch.Tensor, samp_idx: torch.Tensor, samp_w: torch.Tensor):
    """img (B, C, R, R) -> (B, N, C) bilinear samples at the projected voxel xy."""
    B, C = img.shape[:2]
    flat = img.reshape(B, C, -1)
    N = samp_idx.shape[1]
    g = torch.gather(flat, 2, samp_idx.reshape(B, 1, N * 4).expand(B, C, N * 4))
    g = g.reshape(B, C, N, 4)
    return (g * samp_w.unsqueeze(1)).sum(-1).transpose(1, 2)


__all__ = ["RES", "LOW", "SHAPES", "V_FAMILIES", "V_PAIRS", "T1", "Family", "load_family",
           "fold_rows", "GPUFold", "sample_at_voxels", "mm_raw_vectors", "pool"]
