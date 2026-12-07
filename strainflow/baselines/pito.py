"""PITO baseline (Guo et al., Acta Mech. Sin. 2026: Physics-Informed
Transformer Operator; github Gzh-sustech/PITO).

Architecture: 3D ViT operator - dense volume -> 4^3 patch embedding ->
transformer encoder -> linear unpatch -> dense output.
64^3 / 4^3 = 16^3 = 4096 tokens.

Their physics-informed component embeds the LES equations in the loss; that
residual does not transfer to steady-state forming strains. We therefore run
(a) "pito": their architecture with our data loss, and
(b) "pito_pi": + lambda * |eps1 + eps2 + eps_zz| volume-constancy residual,
    the metal-forming analogue of their physics term (uses label eps_zz).
The pi-loss is applied by the training script (needs ezz from the dataset).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .grid import DENSE_IN_CH, GRID, GridModelWrapper


class ViT3D(nn.Module):
    def __init__(self, in_ch: int = DENSE_IN_CH, out_ch: int = 2,
                 patch: int = 4, dim: int = 256, depth: int = 8, heads: int = 8):
        super().__init__()
        self.patch, self.dim, self.out_ch = patch, dim, out_ch
        n_tok = (GRID // patch) ** 3
        self.embed = nn.Conv3d(in_ch, dim, kernel_size=patch, stride=patch)
        self.pos = nn.Parameter(torch.zeros(1, n_tok, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=4 * dim,
            activation="gelu", batch_first=True, norm_first=True, dropout=0.0,
        )
        self.encoder = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(dim)
        self.unpatch = nn.Linear(dim, out_ch * patch ** 3)
        nn.init.zeros_(self.unpatch.weight)
        nn.init.zeros_(self.unpatch.bias)

    def forward(self, x):
        B = x.shape[0]
        p, g = self.patch, GRID // self.patch
        t = self.embed(x).flatten(2).transpose(1, 2)  # (B, n_tok, dim)
        t = self.encoder(t + self.pos)
        t = self.unpatch(self.norm(t))  # (B, n_tok, out*p^3)
        t = t.view(B, g, g, g, self.out_ch, p, p, p)
        t = t.permute(0, 4, 1, 5, 2, 6, 3, 7)  # (B, out, g, p, g, p, g, p)
        return t.reshape(B, self.out_ch, GRID, GRID, GRID)


def build_pito(dim: int = 256, depth: int = 8,
               in_ch: int = DENSE_IN_CH) -> GridModelWrapper:
    return GridModelWrapper(ViT3D(in_ch=in_ch, dim=dim, depth=depth))
