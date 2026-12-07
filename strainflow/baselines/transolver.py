"""Transolver baseline (Wu et al., ICML 2024: Transolver: A Fast Transformer
Solver for PDEs on General Geometries; github thuml/Transolver).

Faithful port of the official Physics-Attention for irregular meshes
(Car-Design-ShapeNetCar / PDE-Solving-StandardBenchmark model files):
  (1) Slice : pointwise projection -> softmax over M slice logits (learned
      temperature) -> weighted aggregation of point features into M
      physics-aware slice tokens per head.
  (2) Attend: standard scaled dot-product attention among the M tokens.
  (3) Deslice: broadcast attended tokens back to points via slice weights.
Complexity O(N M C + M^2 C), linear in point count N.

Config = the official Shape-Net Car (3D unstructured point cloud) setup:
n_hidden=256, n_layers=8, n_head=8, slice_num=32, mlp_ratio=2, gelu.

Adaptations for our shared sparse-token interface (documented for paper):
- inputs: voxel centers as spatial coords (space_dim=3); per-point features
  (SLAT channels, zeroed under --features raw) + broadcast theta/stage
  conditioning as the function input fx (mirrors their fun_dim usage).
- variable-length batches: slice weights of padded points are zeroed before
  aggregation so padding never pollutes the slice tokens (official code
  assumes fixed N per batch; equivalent for a real batch of size 1).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PhysicsAttentionIrregularMesh(nn.Module):
    """Official Physics_Attention_Irregular_Mesh + optional padding mask."""

    def __init__(self, dim: int, heads: int = 8, dim_head: int = 32,
                 dropout: float = 0.0, slice_num: int = 32):
        super().__init__()
        inner_dim = dim_head * heads
        self.dim_head = dim_head
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.temperature = nn.Parameter(torch.ones([1, heads, 1, 1]) * 0.5)

        self.in_project_x = nn.Linear(dim, inner_dim)
        self.in_project_fx = nn.Linear(dim, inner_dim)
        self.in_project_slice = nn.Linear(dim_head, slice_num)
        torch.nn.init.orthogonal_(self.in_project_slice.weight)
        self.to_q = nn.Linear(dim_head, dim_head, bias=False)
        self.to_k = nn.Linear(dim_head, dim_head, bias=False)
        self.to_v = nn.Linear(dim_head, dim_head, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim),
                                    nn.Dropout(dropout))

    def forward(self, x: torch.Tensor,
                pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, N, _ = x.shape
        H, D = self.heads, self.dim_head

        # (1) Slice
        fx_mid = self.in_project_fx(x).reshape(B, N, H, D).permute(0, 2, 1, 3)
        x_mid = self.in_project_x(x).reshape(B, N, H, D).permute(0, 2, 1, 3)
        slice_weights = self.softmax(
            self.in_project_slice(x_mid) / self.temperature)  # (B, H, N, M)
        if pad_mask is not None:
            slice_weights = slice_weights * pad_mask[:, None, :, None]
        slice_norm = slice_weights.sum(2)  # (B, H, M)
        slice_token = torch.einsum("bhnc,bhng->bhgc", fx_mid, slice_weights)
        slice_token = slice_token / (slice_norm + 1e-5)[..., None]

        # (2) Attention among slice tokens
        q = self.to_q(slice_token)
        k = self.to_k(slice_token)
        v = self.to_v(slice_token)
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.dropout(self.softmax(dots))
        out_token = torch.matmul(attn, v)  # (B, H, M, D)

        # (3) Deslice
        out_x = torch.einsum("bhgc,bhng->bhnc", out_token, slice_weights)
        out_x = out_x.permute(0, 2, 1, 3).reshape(B, N, H * D)
        return self.to_out(out_x)


class TransolverBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.0,
                 mlp_ratio: int = 2, slice_num: int = 32,
                 last_layer: bool = False, out_dim: int = 2):
        super().__init__()
        self.last_layer = last_layer
        self.ln_1 = nn.LayerNorm(hidden_dim)
        self.attn = PhysicsAttentionIrregularMesh(
            hidden_dim, heads=num_heads, dim_head=hidden_dim // num_heads,
            dropout=dropout, slice_num=slice_num)
        self.ln_2 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * mlp_ratio), nn.GELU(),
            nn.Linear(hidden_dim * mlp_ratio, hidden_dim))
        if last_layer:
            self.ln_3 = nn.LayerNorm(hidden_dim)
            self.mlp2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, fx, pad_mask=None):
        fx = self.attn(self.ln_1(fx), pad_mask) + fx
        fx = self.mlp(self.ln_2(fx)) + fx
        if self.last_layer:
            return self.mlp2(self.ln_3(fx))
        return fx


class Transolver(nn.Module):
    """Shared sparse-token interface: (latents, centers, theta, stage,
    pad_mask) -> (B, N, 2) normalized (e1, e2)."""

    def __init__(self, in_ch: int = 24 + 1 + 5, space_dim: int = 3,
                 n_hidden: int = 256, n_layers: int = 8, n_head: int = 8,
                 slice_num: int = 32, mlp_ratio: int = 2,
                 dropout: float = 0.0, out_dim: int = 2):
        super().__init__()
        # in_ch follows the dense-grid convention (latents + occupancy + 5
        # cond); point models have no occupancy channel, so fun = in_ch - 1.
        fun_dim = in_ch - 1
        self.preprocess = nn.Sequential(
            nn.Linear(fun_dim + space_dim, n_hidden * 2), nn.GELU(),
            nn.Linear(n_hidden * 2, n_hidden))
        self.placeholder = nn.Parameter(
            (1 / n_hidden) * torch.rand(n_hidden, dtype=torch.float))
        self.blocks = nn.ModuleList([
            TransolverBlock(n_hidden, n_head, dropout=dropout,
                            mlp_ratio=mlp_ratio, slice_num=slice_num,
                            last_layer=(i == n_layers - 1), out_dim=out_dim)
            for i in range(n_layers)])
        self.initialize_weights()

    def initialize_weights(self):
        self.apply(self._init_weights)
        for blk in self.blocks:  # re-apply principled slice init after trunc
            torch.nn.init.orthogonal_(blk.attn.in_project_slice.weight)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, latents, centers, theta, stage, pad_mask):
        B, N, _ = latents.shape
        cond = torch.cat([theta, stage.float().unsqueeze(-1)], dim=-1)  # (B,5)
        fx = torch.cat([centers, latents,
                        cond[:, None, :].expand(-1, N, -1)], dim=-1)
        fx = self.preprocess(fx) + self.placeholder[None, None, :]
        for blk in self.blocks:
            fx = blk(fx, pad_mask)
        return fx


def build_transolver(in_ch: int | None = None, **kw) -> Transolver:
    if in_ch is not None:
        kw["in_ch"] = in_ch
    return Transolver(**kw)
