"""GNOT baseline (Hao et al., ICML 2023: GNOT: A General Neural Operator
Transformer for Operator Learning; github thu-ml/GNOT, models/mmgpt.py).

Faithful port of the official GNOT class (MIOECrossAttentionBlock):
  block = heterogeneous normalized linear cross-attention (query points ->
  per-input keys/values, l1 attn: channel-softmax on q and k, identity skip)
  -> geometric-MoE FFN gated on query coords -> normalized linear
  self-attention -> second geometric-MoE FFN. Linear in point count.
  Note the official residual quirk: MoE outputs pass through LayerNorm
  AFTER the expert average (x = x + ln(moe(x))), and weight init is the
  commented-out default (plain PyTorch init) - both kept as in the repo.

Config = their large-problem column (Inductor2d/Heat/NS2d-c, paper Table 4):
n_hidden=256, n_layers=4, n_head=8, mlp_layers=4, n_experts=4,
n_inner = 4 * n_hidden, gelu.

Mapping to our task (their input-encoding protocol, Sec 3.3):
- trunk (query points) = voxel centers + broadcast theta/stage ("parameter
  vector" input goes into the trunk, as in their get_model: trunk+theta);
- branch 1 (domain-distributed function) = centers + per-point features
  (SLAT channels, zeroed under --features raw -> reduces to their
  "boundary shape" positional encoding);
- gating positions = voxel centers (soft domain decomposition over
  flange/wall/punch-face regions).
Variable-length batches: keys/values of padded points are zeroed after the
channel softmax so they contribute neither to the context sum nor to the
normalization (official code assumes dgl-padded graphs with a final unpad).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GnotMLP(nn.Module):
    """Official models/mlp.py: pre -> residual hidden layers -> post."""

    def __init__(self, n_input: int, n_hidden: int, n_output: int,
                 n_layers: int = 3):
        super().__init__()
        self.linear_pre = nn.Linear(n_input, n_hidden)
        self.linear_post = nn.Linear(n_hidden, n_output)
        self.linears = nn.ModuleList(
            [nn.Linear(n_hidden, n_hidden) for _ in range(n_layers)])

    def forward(self, x):
        x = F.gelu(self.linear_pre(x))
        for lin in self.linears:
            x = F.gelu(lin(x)) + x
        return self.linear_post(x)


def _l1_norm_qk(t: torch.Tensor) -> torch.Tensor:
    return t.softmax(dim=-1)


class LinearSelfAttention(nn.Module):
    """Official LinearAttention, attn_type='l1', with padding mask."""

    def __init__(self, n_embd: int, n_head: int, dropout: float = 0.0):
        super().__init__()
        self.query = nn.Linear(n_embd, n_embd)
        self.key = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(n_embd, n_embd)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(n_embd, n_embd)
        self.n_head = n_head

    def forward(self, x, pad_mask=None):
        B, T, C = x.shape
        H = self.n_head
        q = self.query(x).view(B, T, H, C // H).transpose(1, 2)
        k = self.key(x).view(B, T, H, C // H).transpose(1, 2)
        v = self.value(x).view(B, T, H, C // H).transpose(1, 2)
        q = _l1_norm_qk(q)
        k = _l1_norm_qk(k)
        if pad_mask is not None:
            m = pad_mask[:, None, :, None]
            k = k * m
            v = v * m
        k_cumsum = k.sum(dim=-2, keepdim=True)
        d_inv = 1.0 / (q * k_cumsum).sum(dim=-1, keepdim=True)
        context = k.transpose(-2, -1) @ v
        out = self.attn_drop((q @ context) * d_inv + q)
        out = out.transpose(1, 2).reshape(B, T, C)
        return self.proj(out)


class LinearCrossAttention(nn.Module):
    """Official LinearCrossAttention: query points x multiple inputs."""

    def __init__(self, n_embd: int, n_head: int, n_inputs: int,
                 dropout: float = 0.0):
        super().__init__()
        self.query = nn.Linear(n_embd, n_embd)
        self.keys = nn.ModuleList(
            [nn.Linear(n_embd, n_embd) for _ in range(n_inputs)])
        self.values = nn.ModuleList(
            [nn.Linear(n_embd, n_embd) for _ in range(n_inputs)])
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(n_embd, n_embd)
        self.n_head = n_head
        self.n_inputs = n_inputs

    def forward(self, x, ys, y_masks=None):
        B, T1, C = x.shape
        H = self.n_head
        q = self.query(x).view(B, T1, H, C // H).transpose(1, 2)
        q = _l1_norm_qk(q)
        out = q  # identity skip, as in the official code
        for i in range(self.n_inputs):
            T2 = ys[i].shape[1]
            k = self.keys[i](ys[i]).view(B, T2, H, C // H).transpose(1, 2)
            v = self.values[i](ys[i]).view(B, T2, H, C // H).transpose(1, 2)
            k = _l1_norm_qk(k)
            if y_masks is not None and y_masks[i] is not None:
                m = y_masks[i][:, None, :, None]
                k = k * m
                v = v * m
            k_cumsum = k.sum(dim=-2, keepdim=True)
            d_inv = 1.0 / (q * k_cumsum).sum(dim=-1, keepdim=True)
            out = out + (q @ (k.transpose(-2, -1) @ v)) * d_inv
        out = out.transpose(1, 2).reshape(B, T1, C)
        return self.proj(out)


class MIOECrossAttentionBlock(nn.Module):
    def __init__(self, n_embd: int, n_head: int, n_inputs: int,
                 n_experts: int, n_inner: int, space_dim: int = 3,
                 dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2_branch = nn.ModuleList(
            [nn.LayerNorm(n_embd) for _ in range(n_inputs)])
        self.ln3 = nn.LayerNorm(n_embd)
        self.ln4 = nn.LayerNorm(n_embd)
        self.ln5 = nn.LayerNorm(n_embd)
        self.crossattn = LinearCrossAttention(n_embd, n_head, n_inputs, dropout)
        self.selfattn = LinearSelfAttention(n_embd, n_head, dropout)
        self.resid_drop1 = nn.Dropout(dropout)
        self.resid_drop2 = nn.Dropout(dropout)
        self.n_experts = n_experts

        def expert():
            return nn.Sequential(nn.Linear(n_embd, n_inner), nn.GELU(),
                                 nn.Linear(n_inner, n_embd))

        self.moe_mlp1 = nn.ModuleList([expert() for _ in range(n_experts)])
        self.moe_mlp2 = nn.ModuleList([expert() for _ in range(n_experts)])
        self.gatenet = nn.Sequential(
            nn.Linear(space_dim, n_inner), nn.GELU(),
            nn.Linear(n_inner, n_inner), nn.GELU(),
            nn.Linear(n_inner, n_experts))

    def _moe(self, mlps, x, gate_score):
        x_moe = torch.stack([m(x) for m in mlps], dim=-1)  # B, T, C, E
        return (gate_score * x_moe).sum(dim=-1)

    def forward(self, x, ys, pos, pad_mask=None, y_masks=None):
        gate_score = F.softmax(self.gatenet(pos), dim=-1).unsqueeze(2)
        ys_n = [self.ln2_branch[i](ys[i]) for i in range(len(ys))]
        x = x + self.resid_drop1(self.crossattn(self.ln1(x), ys_n, y_masks))
        x = x + self.ln3(self._moe(self.moe_mlp1, x, gate_score))
        x = x + self.resid_drop2(self.selfattn(self.ln4(x), pad_mask))
        x = x + self.ln5(self._moe(self.moe_mlp2, x, gate_score))
        return x


class GNOT(nn.Module):
    """Shared sparse-token interface: (latents, centers, theta, stage,
    pad_mask) -> (B, N, 2) normalized (e1, e2)."""

    def __init__(self, in_ch: int = 24 + 1 + 5, space_dim: int = 3,
                 n_hidden: int = 256, n_layers: int = 4, n_head: int = 8,
                 n_experts: int = 4, n_inner_mult: int = 4,
                 mlp_layers: int = 4, dropout: float = 0.0,
                 out_dim: int = 2):
        super().__init__()
        # in_ch follows the dense-grid convention (latents + occupancy + 5
        # cond); point models drop occupancy. cond = 4 theta + 1 stage.
        lat_ch = in_ch - 1 - 5
        n_inner = n_inner_mult * n_hidden
        trunk_size = space_dim + 5           # coords + theta/stage (u_p)
        branch_size = space_dim + lat_ch     # domain-distributed function
        self.trunk_mlp = GnotMLP(trunk_size, n_hidden, n_hidden, mlp_layers)
        self.branch_mlps = nn.ModuleList(
            [GnotMLP(branch_size, n_hidden, n_hidden, mlp_layers)])
        self.blocks = nn.ModuleList([
            MIOECrossAttentionBlock(n_hidden, n_head, n_inputs=1,
                                    n_experts=n_experts, n_inner=n_inner,
                                    space_dim=space_dim, dropout=dropout)
            for _ in range(n_layers)])
        self.out_mlp = GnotMLP(n_hidden, n_hidden, out_dim, mlp_layers)

    def forward(self, latents, centers, theta, stage, pad_mask):
        B, N, _ = latents.shape
        pos = centers
        cond = torch.cat([theta, stage.float().unsqueeze(-1)], dim=-1)  # (B,5)
        x = torch.cat([centers, cond[:, None, :].expand(-1, N, -1)], dim=-1)
        x = self.trunk_mlp(x)
        ys = [self.branch_mlps[0](torch.cat([centers, latents], dim=-1))]
        mask_f = pad_mask.to(x.dtype)
        for block in self.blocks:
            x = block(x, ys, pos, pad_mask=mask_f, y_masks=[mask_f])
        return self.out_mlp(x)


def build_gnot(in_ch: int | None = None, **kw) -> GNOT:
    if in_ch is not None:
        kw["in_ch"] = in_ch
    return GNOT(**kw)
