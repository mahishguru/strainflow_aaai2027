"""H1: deterministic strain-field operator.

A DiT-style transformer over sparse SLAT voxel tokens:
  tokens  = proj(latents_24ch) + FourierPE(centers)
  cond    = MLP(theta_4) + stage_embedding      -> AdaLN-Zero per block
  blocks  = pre-LN self-attention + MLP, both modulated (shift/scale/gate)
  head    = AdaLN final layer -> (major_strain, minor_strain) per voxel

At ~5.6k tokens/part, dense scaled-dot-product attention with a key-padding
mask is efficient (PyTorch SDPA / flash attention); no sparse kernels needed.
Mirrors TRELLIS SLatFlowModel conventions (AdaLN-Zero, zero-init out layer)
so the trunk can be reused for the H2 flow head.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class FourierPE(nn.Module):
    """Positional features of continuous voxel centers in [-0.5, 0.5].

    pe_type="random" (default, v1): isotropic random Gaussian Fourier features
      with scale `sigma`. At the shipped sigma=10 this is ~10 oscillations
      across the part, i.e. effectively a spatial hash: nearby voxels get
      near-orthogonal codes. Excellent in distribution, but it memorises the
      training families' occupancy patterns and transfers poorly to an unseen
      tool family.
    pe_type="axis": NeRF-style axis-aligned log-spaced bands
      sigma * 2^0 .. sigma * 2^(n_freq-1) applied per coordinate. Covers the
      whole scale range at once (global part shape through to the voxel pitch),
      which matches the strong anisotropy of these tools (x, y span the full
      grid while z spans only ~0.14) and is smooth by construction.
      n_freq=6 puts the top band at 32 cycles, exactly the Nyquist limit of the
      1/64 voxel pitch.
    """

    def __init__(self, dim: int, n_freq: int = 32, sigma: float = 10.0,
                 pe_type: str = "random"):
        super().__init__()
        self.pe_type = pe_type
        if pe_type == "axis":
            bands = sigma * 2.0 ** torch.arange(n_freq, dtype=torch.float32)
            B = torch.zeros(3, 3 * n_freq)
            for ax in range(3):
                B[ax, ax * n_freq:(ax + 1) * n_freq] = bands
        elif pe_type == "random":
            B = torch.randn(3, n_freq) * sigma
        else:
            raise ValueError(f"unknown pe_type {pe_type!r}")
        self.register_buffer("B", B)
        self.proj = nn.Linear(2 * B.shape[1], dim)

    def forward(self, centers: torch.Tensor) -> torch.Tensor:
        x = 2 * math.pi * centers @ self.B
        return self.proj(torch.cat([x.sin(), x.cos()], dim=-1))


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class AdaLNBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.n_heads = n_heads
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attn_out = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        # AdaLN-Zero: 6 modulation params, zero-init so blocks start as identity
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, pad_mask: torch.Tensor):
        """x: (B, N, D); cond: (B, D); pad_mask: (B, N) True = valid."""
        B, N, D = x.shape
        s1, sc1, g1, s2, sc2, g2 = self.ada(cond).chunk(6, dim=-1)

        h = modulate(self.norm1(x), s1, sc1)
        qkv = self.qkv(h).reshape(B, N, 3, self.n_heads, D // self.n_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # (B, H, N, d)
        # An all-valid pad_mask is a no-op, but passing it forces SDPA off the
        # flash backend (which rejects arbitrary masks) onto a ~3.4x slower one.
        # Every SLAT part in this databank has an identical token count, so the
        # mask is almost always redundant; drop it when it is.
        if bool(pad_mask.all()):
            attn_mask = None
        else:
            attn_mask = pad_mask[:, None, None, :]  # broadcast over heads & queries
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        h = h.transpose(1, 2).reshape(B, N, D)
        x = x + g1.unsqueeze(1) * self.attn_out(h)

        h = modulate(self.norm2(x), s2, sc2)
        x = x + g2.unsqueeze(1) * self.mlp(h)
        return x


class StrainFieldTransformer(nn.Module):
    def __init__(
        self,
        in_channels: int = 24,
        out_channels: int = 2,
        dim: int = 384,
        depth: int = 12,
        n_heads: int = 6,
        theta_dim: int = 4,
        n_stages: int = 2,
        mlp_ratio: float = 4.0,
        use_bdist: bool = False,
        pe_sigma: float = 10.0,
        pe_nfreq: int = 32,
        pe_type: str = "random",
        latent_gate: bool = False,
    ):
        super().__init__()
        self.use_bdist = use_bdist
        self.in_proj = nn.Linear(in_channels, dim)
        self.pe = FourierPE(dim, n_freq=pe_nfreq, sigma=pe_sigma,
                            pe_type=pe_type)
        # Zero-init scalar gate on the latent pathway: the operator starts as a
        # pure geometry model and only opens the latent channel to the extent
        # that it pays off, so the latent branch cannot drag the model below
        # its geometry-only behaviour.
        self.lat_gate = nn.Parameter(torch.zeros(1)) if latent_gate else None
        if use_bdist:
            # v2 innovation B (sensor I6): boundary-distance embedding — errors
            # concentrate 1.4-1.8x at contact-mask boundaries in v1
            self.bdist_mlp = nn.Sequential(
                nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, dim)
            )
        self.theta_mlp = nn.Sequential(
            nn.Linear(theta_dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.stage_emb = nn.Embedding(n_stages, dim)
        self.blocks = nn.ModuleList(
            [AdaLNBlock(dim, n_heads, mlp_ratio) for _ in range(depth)]
        )
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.head = nn.Linear(dim, out_channels)
        nn.init.zeros_(self.final_ada[1].weight)
        nn.init.zeros_(self.final_ada[1].bias)
        nn.init.zeros_(self.head.weight)  # zero-init output (TRELLIS convention)
        nn.init.zeros_(self.head.bias)

    def forward(
        self,
        latents: torch.Tensor,  # (B, N, 24)
        centers: torch.Tensor,  # (B, N, 3)
        theta: torch.Tensor,    # (B, 4)
        stage: torch.Tensor,    # (B,)
        pad_mask: torch.Tensor,  # (B, N) True = valid token
        bdist: torch.Tensor | None = None,  # (B, N) boundary distance in [0, 1]
    ) -> torch.Tensor:
        lat = self.in_proj(latents)
        if self.lat_gate is not None:
            lat = lat * self.lat_gate
        x = lat + self.pe(centers)
        if self.use_bdist:
            if bdist is None:
                raise ValueError("model built with use_bdist=True but no bdist given")
            x = x + self.bdist_mlp(bdist.unsqueeze(-1))
        cond = self.theta_mlp(theta) + self.stage_emb(stage)
        for blk in self.blocks:
            x = blk(x, cond, pad_mask)
        shift, scale = self.final_ada(cond).chunk(2, dim=-1)
        x = modulate(self.final_norm(x), shift, scale)
        return self.head(x)  # (B, N, out_channels)
