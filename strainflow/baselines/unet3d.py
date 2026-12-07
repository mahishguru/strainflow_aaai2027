"""3D U-Net baseline (Cicek et al., MICCAI 2016, arXiv:1606.06650).

Faithful 4-level encoder-decoder with 3D convs, pooling, transposed-conv
upsampling and skip connections. Deviations from the paper (noted for the
baselines section): BatchNorm -> GroupNorm(8) because we train at batch 2-4
on a single GPU, and input/output channels adapted to our task
(30 -> 2 regression instead of segmentation).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .grid import DENSE_IN_CH, GridModelWrapper


def conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.ReLU(inplace=True),
        nn.Conv3d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.ReLU(inplace=True),
    )


class UNet3D(nn.Module):
    def __init__(self, in_ch: int = DENSE_IN_CH, out_ch: int = 2, base: int = 32):
        super().__init__()
        chs = [base, base * 2, base * 4, base * 8]  # 32-64-128-256
        self.enc1 = conv_block(in_ch, chs[0])
        self.enc2 = conv_block(chs[0], chs[1])
        self.enc3 = conv_block(chs[1], chs[2])
        self.bottom = conv_block(chs[2], chs[3])
        self.pool = nn.MaxPool3d(2)
        self.up3 = nn.ConvTranspose3d(chs[3], chs[2], 2, stride=2)
        self.dec3 = conv_block(chs[2] * 2, chs[2])
        self.up2 = nn.ConvTranspose3d(chs[2], chs[1], 2, stride=2)
        self.dec2 = conv_block(chs[1] * 2, chs[1])
        self.up1 = nn.ConvTranspose3d(chs[1], chs[0], 2, stride=2)
        self.dec1 = conv_block(chs[0] * 2, chs[0])
        self.head = nn.Conv3d(chs[0], out_ch, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        e1 = self.enc1(x)              # 64
        e2 = self.enc2(self.pool(e1))  # 32
        e3 = self.enc3(self.pool(e2))  # 16
        b = self.bottom(self.pool(e3)) # 8
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def build_unet3d(base: int = 32, in_ch: int = DENSE_IN_CH) -> GridModelWrapper:
    return GridModelWrapper(UNet3D(in_ch=in_ch, base=base))
