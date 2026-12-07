"""MeshGraphNets baseline (Pfaff et al., ICLR 2021, arXiv:2010.03409).

Encode-process-decode GNN adapted to our steady-state operator task:
  nodes = valid voxels; node feats = 24 SLAT ch + 4 theta + stage
  edges = k-NN (k=8) over voxel centers; edge feats = (dx, |dx|)
  processor = L message-passing blocks (edge MLP + node MLP, residual, LN)
Deviations from the paper (noted in baselines section): single edge set
(no mesh/world split - one point cloud), no autoregressive rollout (our
target is a steady strain field, not dynamics).

Message passing uses pure-torch index_add (no torch_geometric dependency).
The k-NN graph is precomputed per family (geometry is static per family).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree


def build_knn_edges(centers: np.ndarray, k: int = 8) -> np.ndarray:
    """centers (N, 3) -> edges (E, 2) int64 [src, dst], excludes self."""
    tree = cKDTree(centers)
    _, nbrs = tree.query(centers, k=k + 1)  # first neighbor is self
    src = nbrs[:, 1:].reshape(-1)
    dst = np.repeat(np.arange(len(centers)), k)
    return np.stack([src, dst], axis=1).astype(np.int64)


def mlp(cin: int, cout: int, hidden: int, layers: int = 2, ln: bool = True):
    mods, c = [], cin
    for _ in range(layers):
        mods += [nn.Linear(c, hidden), nn.ReLU(inplace=True)]
        c = hidden
    mods.append(nn.Linear(c, cout))
    if ln:
        mods.append(nn.LayerNorm(cout))
    return nn.Sequential(*mods)


class MPBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.edge_mlp = mlp(3 * dim, dim, dim)
        self.node_mlp = mlp(2 * dim, dim, dim)

    def forward(self, h, e, src, dst):
        e_new = e + self.edge_mlp(torch.cat([h[src], h[dst], e], dim=-1))
        agg = torch.zeros_like(h).index_add_(0, dst, e_new)
        h_new = h + self.node_mlp(torch.cat([h, agg], dim=-1))
        return h_new, e_new


class MeshGraphNet(nn.Module):
    """Processes one graph (one sample) at a time; the wrapper below loops
    over the batch. At ~5.6k nodes / 45k edges per part this is fast."""

    def __init__(self, node_in: int = 29, dim: int = 128, layers: int = 10,
                 out_ch: int = 2):
        super().__init__()
        self.node_enc = mlp(node_in, dim, dim)
        self.edge_enc = mlp(4, dim, dim)  # (dx, |dx|)
        self.blocks = nn.ModuleList([MPBlock(dim) for _ in range(layers)])
        self.dec = mlp(dim, out_ch, dim, ln=False)
        nn.init.zeros_(self.dec[-1].weight)
        nn.init.zeros_(self.dec[-1].bias)

    def forward(self, node_feats, edge_index, edge_feats):
        h = self.node_enc(node_feats)
        e = self.edge_enc(edge_feats)
        src, dst = edge_index[:, 0], edge_index[:, 1]
        for blk in self.blocks:
            h, e = blk(h, e, src, dst)
        return self.dec(h)


class MGNWrapper(nn.Module):
    """Shared interface. Caches the k-NN graph per unique geometry
    (keyed by N; all sims of a family share bitwise-identical centers)."""

    def __init__(self, dim: int = 128, layers: int = 10, k: int = 8):
        super().__init__()
        self.net = MeshGraphNet(dim=dim, layers=layers)
        self.k = k
        self._edge_cache: dict[tuple, tuple] = {}

    def _edges(self, centers: torch.Tensor):
        c = centers.cpu().numpy()
        key = (len(c), round(float(c[0, 0]), 6), round(float(c[-1, 2]), 6))
        if key not in self._edge_cache:
            ei = torch.from_numpy(build_knn_edges(c, self.k))
            self._edge_cache[key] = ei
        ei = self._edge_cache[key].to(centers.device)
        dx = centers[ei[:, 0]] - centers[ei[:, 1]]
        ef = torch.cat([dx, dx.norm(dim=-1, keepdim=True)], dim=-1)
        return ei, ef

    def forward(self, latents, centers, theta, stage, pad_mask):
        B, N, _ = latents.shape
        out = latents.new_zeros(B, N, 2)
        for b in range(B):
            v = pad_mask[b]
            cond = torch.cat([theta[b], stage[b].float().unsqueeze(0)])
            nf = torch.cat(
                [latents[b, v], cond.unsqueeze(0).expand(int(v.sum()), -1)], dim=-1
            )
            ei, ef = self._edges(centers[b, v])
            out[b, v] = self.net(nf, ei, ef).to(out.dtype)
        return out


def build_mgn(dim: int = 128, layers: int = 10) -> MGNWrapper:
    return MGNWrapper(dim=dim, layers=layers)
