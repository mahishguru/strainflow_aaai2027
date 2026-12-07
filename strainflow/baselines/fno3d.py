"""FNO-3D baseline (Li et al., ICLR 2021, arXiv:2010.08895).

Standard Fourier Neural Operator: lifting -> 4 x (SpectralConv3d + pointwise
conv skip, GELU) -> projection. Self-contained torch.fft implementation
matching the reference repo (fourier_neural_operator, SpectralConv3d_fast).

Parameter note: complex weights are 4 * modes^3 * width^2 * 2 floats per
layer; modes=12, width=24 gives 15.9M params (measured).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .grid import DENSE_IN_CH, GridModelWrapper


class SpectralConv3d(nn.Module):
    def __init__(self, cin: int, cout: int, modes: int):
        super().__init__()
        self.cin, self.cout, self.m = cin, cout, modes
        scale = 1.0 / (cin * cout)
        shape = (cin, cout, modes, modes, modes)
        # 4 corner blocks of the (kx, ky) plane x low kz (rfft half-spectrum)
        self.w = nn.ParameterList(
            [nn.Parameter(scale * torch.randn(*shape, dtype=torch.cfloat))
             for _ in range(4)]
        )

    @staticmethod
    def _mul(x, w):  # (B, cin, X, Y, Z) x (cin, cout, X, Y, Z)
        return torch.einsum("bixyz,ioxyz->boxyz", x, w)

    def forward(self, x):
        B, C, X, Y, Z = x.shape
        m = self.m
        xf = torch.fft.rfftn(x.float(), dim=(-3, -2, -1))
        out = torch.zeros(B, self.cout, X, Y, Z // 2 + 1,
                          dtype=torch.cfloat, device=x.device)
        out[:, :, :m, :m, :m] = self._mul(xf[:, :, :m, :m, :m], self.w[0])
        out[:, :, -m:, :m, :m] = self._mul(xf[:, :, -m:, :m, :m], self.w[1])
        out[:, :, :m, -m:, :m] = self._mul(xf[:, :, :m, -m:, :m], self.w[2])
        out[:, :, -m:, -m:, :m] = self._mul(xf[:, :, -m:, -m:, :m], self.w[3])
        return torch.fft.irfftn(out, s=(X, Y, Z), dim=(-3, -2, -1)).to(x.dtype)


class FNO3d(nn.Module):
    def __init__(self, in_ch: int = DENSE_IN_CH, out_ch: int = 2,
                 modes: int = 12, width: int = 24, depth: int = 4):
        super().__init__()
        self.lift = nn.Conv3d(in_ch, width, 1)
        self.spectral = nn.ModuleList(
            [SpectralConv3d(width, width, modes) for _ in range(depth)]
        )
        self.pointwise = nn.ModuleList(
            [nn.Conv3d(width, width, 1) for _ in range(depth)]
        )
        self.act = nn.GELU()
        self.proj = nn.Sequential(
            nn.Conv3d(width, 128, 1), nn.GELU(), nn.Conv3d(128, out_ch, 1)
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, x):
        x = self.lift(x)
        for spec, pw in zip(self.spectral, self.pointwise):
            x = self.act(spec(x) + pw(x))
        return self.proj(x)


def build_fno3d(modes: int = 12, width: int = 24) -> GridModelWrapper:
    return GridModelWrapper(FNO3d(modes=modes, width=width))
