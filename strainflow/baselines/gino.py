"""GINO baseline (Li et al., NeurIPS 2023: Geometry-Informed Neural Operator).

Architecture: input GNO (point cloud -> regular latent grid) -> FNO core ->
output GNO (latent grid -> query points). Our voxel centers are the point
cloud; queries are the same points (we predict on the input geometry).

GNO layers do kernel integration over ball neighborhoods:
  v(y) = (1/|N(y)|) sum_{x in N(y), |x-y|<r} MLP(y - x) * f(x)   (out: film-style)
implemented with cached neighbor lists (cKDTree ball query, geometry static
per family) and index_add aggregation - no external dependencies.

Deviation noted for the paper: GINO's SDF input degenerates here (all our
points lie ON the midsurface), so the latent grid receives occupancy +
aggregated SLAT features instead of SDF samples.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

from .fno3d import FNO3d


def make_latent_grid(res: int) -> np.ndarray:
    """Regular res^3 grid of centers in [-0.5, 0.5] (TRELLIS frame)."""
    ax = (np.arange(res) + 0.5) / res - 0.5
    g = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), axis=-1)
    return g.reshape(-1, 3).astype(np.float32)


def ball_edges(src_pts: np.ndarray, dst_pts: np.ndarray, radius: float) -> np.ndarray:
    """Edges (E, 2) [src_idx, dst_idx] for all pairs within radius."""
    tree = cKDTree(src_pts)
    pairs = tree.query_ball_point(dst_pts, r=radius)
    src = np.concatenate([np.asarray(p, dtype=np.int64) for p in pairs])
    dst = np.repeat(np.arange(len(dst_pts), dtype=np.int64),
                    [len(p) for p in pairs])
    return np.stack([src, dst], axis=1)


class GNOLayer(nn.Module):
    """Kernel-integral transform src points -> dst points."""

    def __init__(self, cin: int, cout: int, hidden: int = 64):
        super().__init__()
        self.kernel = nn.Sequential(
            nn.Linear(3, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, cin * cout),
        )
        self.cin, self.cout = cin, cout

    def forward(self, feats, src_xyz, dst_xyz, edges, n_dst):
        src, dst = edges[:, 0], edges[:, 1]
        k = self.kernel(dst_xyz[dst] - src_xyz[src]).view(-1, self.cout, self.cin)
        msg = torch.einsum("eoi,ei->eo", k, feats[src])
        out = feats.new_zeros(n_dst, self.cout).index_add_(0, dst, msg)
        cnt = feats.new_zeros(n_dst).index_add_(0, dst, torch.ones_like(dst, dtype=feats.dtype))
        return out / cnt.clamp(min=1).unsqueeze(-1)


class GINO(nn.Module):
    def __init__(self, in_ch: int = 29, latent_res: int = 32, gno_ch: int = 32,
                 fno_modes: int = 8, fno_width: int = 32, radius: float = 2.5):
        super().__init__()
        self.latent_res = latent_res
        self.radius = radius / latent_res
        self.in_proj = nn.Linear(in_ch, gno_ch)
        self.gno_in = GNOLayer(gno_ch, fno_width)
        self.fno = FNO3d(in_ch=fno_width + 3, out_ch=fno_width,
                         modes=fno_modes, width=fno_width)
        self.gno_out = GNOLayer(fno_width, fno_width)
        self.head = nn.Sequential(nn.Linear(fno_width, 128), nn.GELU(),
                                  nn.Linear(128, 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        grid = make_latent_grid(latent_res)
        self.register_buffer("grid_xyz", torch.from_numpy(grid), persistent=False)
        self._edge_cache: dict[tuple, tuple] = {}

    def _edges(self, centers: torch.Tensor):
        c = centers.cpu().numpy()
        key = (len(c), round(float(c[0, 0]), 6), round(float(c[-1, 2]), 6))
        if key not in self._edge_cache:
            g = self.grid_xyz.cpu().numpy()
            e_in = torch.from_numpy(ball_edges(c, g, self.radius))
            e_out = torch.from_numpy(ball_edges(g, c, self.radius))
            self._edge_cache[key] = (e_in, e_out)
        e_in, e_out = self._edge_cache[key]
        return e_in.to(centers.device), e_out.to(centers.device)

    def forward_single(self, feats, centers):
        R = self.latent_res
        e_in, e_out = self._edges(centers)
        g = self.grid_xyz.to(feats.dtype)
        h = self.in_proj(feats)
        z = self.gno_in(h, centers.to(feats.dtype), g, e_in, R ** 3)  # (R^3, w)
        z = torch.cat([z, g], dim=-1)  # append grid coords (geometry channel)
        z = z.T.reshape(1, -1, R, R, R)
        z = self.fno(z)
        z = z.reshape(z.shape[1], -1).T  # (R^3, w)
        u = self.gno_out(z, g, centers.to(feats.dtype), e_out, len(centers))
        return self.head(u)


class GINOWrapper(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.net = GINO(**kw)

    def forward(self, latents, centers, theta, stage, pad_mask):
        B, N, _ = latents.shape
        out = latents.new_zeros(B, N, 2)
        for b in range(B):
            v = pad_mask[b]
            cond = torch.cat([theta[b], stage[b].float().unsqueeze(0)])
            feats = torch.cat(
                [latents[b, v], cond.unsqueeze(0).expand(int(v.sum()), -1)], dim=-1
            )
            out[b, v] = self.net.forward_single(feats, centers[b, v]).to(out.dtype)
        return out


def build_gino(**kw) -> GINOWrapper:
    return GINOWrapper(**kw)
