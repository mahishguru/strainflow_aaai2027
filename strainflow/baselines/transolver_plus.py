"""Transolver++ baseline (Luo, Wu et al., 2025: Transolver++: An Accurate Neural
Solver for PDEs on Million-Scale Geometries; github thuml/Transolver_plus).

Faithful port of the official ``Physics_Attention_1D_Eidetic`` block, which
upgrades the original Transolver Physics-Attention with the two ideas that give
Transolver++ its accuracy gain (its other contribution, a multi-GPU parallelism
framework for million-scale meshes, is irrelevant here: our deep-drawing meshes
fit comfortably on one H200, so the ``all_reduce`` calls are dropped):

  (1) Eidetic states via *adaptive temperature*: instead of one learned scalar
      temperature per head, a small per-point MLP (``proj_temperature``) predicts
      a temperature for every point, letting the model sharpen or soften slice
      assignment locally.
  (2) Gumbel-softmax slice assignment: slice logits are perturbed with Gumbel
      noise and normalized at the adaptive temperature, encouraging decisive
      ("eidetic") point-to-slice routing and avoiding the slice-collapse of a
      plain softmax. Noise is used only in training; eval uses a deterministic
      softmax at the same adaptive temperature so evaluation is reproducible.

Everything else (deslice, attention among slice tokens, block/MLP structure,
outer sparse-token interface) matches our Transolver port so the *only* change
under test is the eidetic attention. Backbone hyper-parameters are kept
identical to the Transolver baseline (n_hidden=256, n_layers=8, n_head=8,
slice_num=32, mlp_ratio=2) for a controlled architecture comparison.

Shared sparse-token interface (identical to transolver.py):
  forward(latents, centers, theta, stage, pad_mask) -> (B, N, out_dim).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gumbel_softmax(logits: torch.Tensor, tau: torch.Tensor,
                    training: bool, use_gumbel: bool = True) -> torch.Tensor:
    """Softmax over the last (slice) dim at a per-point temperature ``tau``.
    In training, add Gumbel noise (eidetic routing) unless ``use_gumbel`` is
    False (ablation); in eval, deterministic."""
    if training and use_gumbel:
        u = torch.rand_like(logits)
        logits = logits - torch.log(-torch.log(u + 1e-8) + 1e-8)
    return F.softmax(logits / tau, dim=-1)


class PhysicsAttentionEidetic(nn.Module):
    """Official Physics_Attention_1D_Eidetic + optional padding mask.

    Single-GPU: the distributed all_reduce over slice statistics in the
    reference is a no-op for world_size 1 and is omitted."""

    def __init__(self, dim: int, heads: int = 8, dim_head: int = 32,
                 dropout: float = 0.0, slice_num: int = 32,
                 use_gumbel: bool = True):
        super().__init__()
        inner_dim = dim_head * heads
        self.dim_head = dim_head
        self.heads = heads
        self.use_gumbel = use_gumbel
        self.scale = dim_head ** -0.5
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        # per-head additive bias on the adaptive temperature (init 0.5)
        self.bias = nn.Parameter(torch.ones([1, heads, 1, 1]) * 0.5)
        # per-point adaptive temperature head
        self.proj_temperature = nn.Sequential(
            nn.Linear(dim_head, slice_num), nn.GELU(),
            nn.Linear(slice_num, 1), nn.GELU())

        self.in_project_x = nn.Linear(dim, inner_dim)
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

        # (1) Slice with adaptive temperature + eidetic (Gumbel) routing
        x_mid = self.in_project_x(x).reshape(B, N, H, D).permute(0, 2, 1, 3)
        temperature = self.proj_temperature(x_mid) + self.bias       # (B,H,N,1)
        temperature = torch.clamp(temperature, min=0.01)
        slice_weights = _gumbel_softmax(
            self.in_project_slice(x_mid), temperature, self.training,
            self.use_gumbel)  # (B,H,N,M)
        if pad_mask is not None:
            slice_weights = slice_weights * pad_mask[:, None, :, None]
        slice_norm = slice_weights.sum(2)                             # (B,H,M)
        slice_token = torch.einsum("bhnc,bhng->bhgc", x_mid, slice_weights)
        slice_token = slice_token / (slice_norm + 1e-5)[..., None]

        # (2) Attention among slice tokens
        q = self.to_q(slice_token)
        k = self.to_k(slice_token)
        v = self.to_v(slice_token)
        out_token = F.scaled_dot_product_attention(q, k, v)          # (B,H,M,D)

        # (3) Deslice back to points
        out_x = torch.einsum("bhgc,bhng->bhnc", out_token, slice_weights)
        out_x = out_x.permute(0, 2, 1, 3).reshape(B, N, H * D)
        return self.to_out(out_x)


class TransolverPlusBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.0,
                 mlp_ratio: int = 2, slice_num: int = 32,
                 last_layer: bool = False, out_dim: int = 2,
                 use_gumbel: bool = True):
        super().__init__()
        self.last_layer = last_layer
        self.ln_1 = nn.LayerNorm(hidden_dim)
        self.attn = PhysicsAttentionEidetic(
            hidden_dim, heads=num_heads, dim_head=hidden_dim // num_heads,
            dropout=dropout, slice_num=slice_num, use_gumbel=use_gumbel)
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


class TransolverPlus(nn.Module):
    """Shared sparse-token interface: (latents, centers, theta, stage,
    pad_mask) -> (B, N, 2) normalized (e1, e2)."""

    def __init__(self, in_ch: int = 24 + 1 + 5, space_dim: int = 3,
                 n_hidden: int = 256, n_layers: int = 8, n_head: int = 8,
                 slice_num: int = 32, mlp_ratio: int = 2,
                 dropout: float = 0.0, out_dim: int = 2,
                 use_gumbel: bool = True):
        super().__init__()
        fun_dim = in_ch - 1  # no occupancy channel for point models
        self.preprocess = nn.Sequential(
            nn.Linear(fun_dim + space_dim, n_hidden * 2), nn.GELU(),
            nn.Linear(n_hidden * 2, n_hidden))
        self.placeholder = nn.Parameter(
            (1 / n_hidden) * torch.rand(n_hidden, dtype=torch.float))
        self.blocks = nn.ModuleList([
            TransolverPlusBlock(n_hidden, n_head, dropout=dropout,
                                mlp_ratio=mlp_ratio, slice_num=slice_num,
                                last_layer=(i == n_layers - 1), out_dim=out_dim,
                                use_gumbel=use_gumbel)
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


def build_transolver_plus(in_ch: int | None = None, **kw) -> TransolverPlus:
    if in_ch is not None:
        kw["in_ch"] = in_ch
    return TransolverPlus(**kw)


def build_transolver_plus_nogumbel(in_ch: int | None = None, **kw) -> TransolverPlus:
    """Ablation: Transolver++ with Gumbel routing disabled (pure adaptive-
    temperature softmax), isolating the stochastic eidetic routing from the
    adaptive temperature. Identical params to build_transolver_plus."""
    kw["use_gumbel"] = False
    return build_transolver_plus(in_ch, **kw)
