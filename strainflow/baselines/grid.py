"""Sparse voxel <-> dense 64^3 grid adapter for grid-based baselines.

Our parts occupy ~5.6k of 64^3 = 262k voxels (~2% fill). Grid baselines
(3D U-Net, FNO, PITO/ViT) operate on the dense volume:

  input : 24 SLAT channels scattered at voxel coords
          + 1 occupancy channel
          + 5 broadcast conditioning channels (4 theta + stage)
          => (B, 30, 64, 64, 64)
  output: gathered back at voxel coords => (B, N, 2)

Voxel coords are recovered exactly from centers (TRELLIS frame,
c = (i + 0.5)/64 - 0.5, verified bitwise in tests/test_join.py).
"""

from __future__ import annotations

import torch

GRID = 64
COND_CH = 5  # 4 theta + 1 stage
DENSE_IN_CH = 24 + 1 + COND_CH  # 30


def centers_to_coords(centers: torch.Tensor) -> torch.Tensor:
    """(B, N, 3) float centers in [-0.5, 0.5] -> (B, N, 3) int64 grid indices."""
    return torch.round((centers + 0.5) * GRID - 0.5).long().clamp_(0, GRID - 1)


def sparse_to_dense(
    latents: torch.Tensor,   # (B, N, 24)
    centers: torch.Tensor,   # (B, N, 3)
    theta: torch.Tensor,     # (B, 4)
    stage: torch.Tensor,     # (B,)
    pad_mask: torch.Tensor,  # (B, N) True = valid
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (dense (B, 30, G, G, G), coords (B, N, 3))."""
    B, N, C = latents.shape
    coords = centers_to_coords(centers)
    flat = (coords[..., 0] * GRID + coords[..., 1]) * GRID + coords[..., 2]  # (B, N)
    dense = latents.new_zeros(B, GRID * GRID * GRID, C + 1)
    src = torch.cat([latents, torch.ones_like(latents[..., :1])], dim=-1)
    src = src * pad_mask.unsqueeze(-1)  # zero out padding before scatter
    dense.scatter_(1, flat.unsqueeze(-1).expand(-1, -1, C + 1), src)
    dense = dense.permute(0, 2, 1).reshape(B, C + 1, GRID, GRID, GRID)
    cond = torch.cat([theta, stage.float().unsqueeze(-1)], dim=-1)  # (B, 5)
    cond = cond[:, :, None, None, None].expand(-1, -1, GRID, GRID, GRID)
    return torch.cat([dense, cond], dim=1), coords


def dense_to_sparse(grid: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """grid (B, C, G, G, G), coords (B, N, 3) -> (B, N, C)."""
    B, C = grid.shape[:2]
    flat = (coords[..., 0] * GRID + coords[..., 1]) * GRID + coords[..., 2]  # (B, N)
    g = grid.reshape(B, C, -1).permute(0, 2, 1)  # (B, G^3, C)
    return torch.gather(g, 1, flat.unsqueeze(-1).expand(-1, -1, C))


class GridModelWrapper(torch.nn.Module):
    """Wraps a dense-volume model (B,30,G,G,G)->(B,2,G,G,G) into the
    shared sparse-token interface."""

    def __init__(self, dense_model: torch.nn.Module):
        super().__init__()
        self.dense_model = dense_model

    def forward(self, latents, centers, theta, stage, pad_mask):
        dense, coords = sparse_to_dense(latents, centers, theta, stage, pad_mask)
        out = self.dense_model(dense)
        return dense_to_sparse(out, coords)
