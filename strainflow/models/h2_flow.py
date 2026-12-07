"""H2: conditional rectified-flow head for strain-field distributions.

Same DiT-style sparse-token trunk as H1 (AdaLN-Zero, FourierPE, zero-init
output), extended with:
  - noisy state x_t (per-voxel, C channels) concatenated into the token input
  - sinusoidal time embedding added to the AdaLN conditioning vector

Target space (normalized): x1 = (eps1, eps2, ezz) per voxel. Predicting ezz
jointly makes the volume-constancy relation tr(eps) ~ eps1+eps2+ezz ~ 0 a
well-posed constraint ON the prediction (verified corr(e1+e2, -ezz)=0.9996 on
labels), enabling inference-time trace guidance, and yields the thinning
distribution as a free industrial readout.

Flow matching (rectified flow, linear path):
  x_t = (1-t) x0 + t x1,  x0 ~ N(0, I),  target velocity u = x1 - x0
  loss = masked MSE( v_phi(x_t, t | cond), u )

Physics verdict (memories/repo/physics_h2_verdict.md): NO physics residual in
the training loss; physics enters only via optional inference-time trace
guidance (analytic gradient, eta swept on val calibration) and via sample
diagnostics.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .h1_det import AdaLNBlock, FourierPE, modulate


class TimestepEmbedder(nn.Module):
    """Sinusoidal t in [0,1] -> MLP embedding (DiT convention)."""

    def __init__(self, dim: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:  # t: (B,)
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
        ang = t[:, None].float() * 1000.0 * freqs[None]
        return self.mlp(torch.cat([ang.cos(), ang.sin()], dim=-1))


class StrainFlowTransformer(nn.Module):
    """Velocity field v_phi(x_t, t | latents, centers, theta, stage)."""

    def __init__(
        self,
        in_channels: int = 24,
        out_channels: int = 3,   # (eps1, eps2, ezz) in normalized space
        dim: int = 384,
        depth: int = 12,
        n_heads: int = 6,
        theta_dim: int = 4,
        n_stages: int = 2,
        mlp_ratio: float = 4.0,
        anchor_channels: int = 0,
        pe_sigma: float = 10.0,
        pe_nfreq: int = 32,
        pe_type: str = "random",
        latent_gate: bool = False,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.anchor_channels = anchor_channels
        self.in_proj = nn.Linear(in_channels, dim)
        self.x_proj = nn.Linear(out_channels, dim)
        if anchor_channels > 0:
            # H2.1: per-voxel deterministic anchor field (normalized) as extra
            # token conditioning; the flow then models the residual around it
            self.a_proj = nn.Linear(anchor_channels, dim)
        self.pe = FourierPE(dim, n_freq=pe_nfreq, sigma=pe_sigma,
                            pe_type=pe_type)
        self.lat_gate = nn.Parameter(torch.zeros(1)) if latent_gate else None
        self.theta_mlp = nn.Sequential(
            nn.Linear(theta_dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.stage_emb = nn.Embedding(n_stages, dim)
        self.t_emb = TimestepEmbedder(dim)
        self.blocks = nn.ModuleList(
            [AdaLNBlock(dim, n_heads, mlp_ratio) for _ in range(depth)]
        )
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.head = nn.Linear(dim, out_channels)
        nn.init.zeros_(self.final_ada[1].weight)
        nn.init.zeros_(self.final_ada[1].bias)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(
        self,
        x_t: torch.Tensor,      # (B, N, C) noisy state, normalized target space
        t: torch.Tensor,        # (B,) in [0, 1]
        latents: torch.Tensor,  # (B, N, 24)
        centers: torch.Tensor,  # (B, N, 3)
        theta: torch.Tensor,    # (B, 4)
        stage: torch.Tensor,    # (B,)
        pad_mask: torch.Tensor,  # (B, N) True = valid token
        anchor: torch.Tensor | None = None,  # (B, N, anchor_channels) normalized
    ) -> torch.Tensor:
        lat = self.in_proj(latents)
        if self.lat_gate is not None:
            lat = lat * self.lat_gate
        x = lat + self.pe(centers) + self.x_proj(x_t)
        if self.anchor_channels > 0:
            if anchor is None:
                raise ValueError("model built with anchor_channels>0 but no anchor")
            x = x + self.a_proj(anchor)
        cond = self.theta_mlp(theta) + self.stage_emb(stage) + self.t_emb(t)
        for blk in self.blocks:
            x = blk(x, cond, pad_mask)
        shift, scale = self.final_ada(cond).chunk(2, dim=-1)
        x = modulate(self.final_norm(x), shift, scale)
        return self.head(x)  # (B, N, C) velocity


@torch.no_grad()
def sample_flow(
    model: StrainFlowTransformer,
    batch: dict,
    *,
    n_steps: int = 25,
    n_samples: int = 1,
    guidance_eta: float = 0.0,
    tnorm_mean: torch.Tensor | None = None,
    tnorm_std: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    anchor: torch.Tensor | None = None,
    tau: float = 1.0,
) -> torch.Tensor:
    """Euler integration of the rectified flow from x0 ~ N(0,I) at t=0 to t=1.

    Optional trace guidance (guidance_eta > 0): after each velocity eval,
    form the denoised estimate x1_hat = x_t + (1-t) v and nudge it toward
    tr(eps) = 0. Because channels are (eps1, eps2, ezz), the physical trace of
    the DENORMALIZED x1_hat is r = sum_c (x1_hat_c * std_c + mean_c) and
    d(r^2/2)/d(x1_hat_c) = r * std_c — analytic, no autograd needed. The nudge
    is applied as a velocity correction v <- v - eta * r * std / (1-t),
    scaled so a full remaining integration would cancel the residual at eta=1.

    Anchored mode (H2.1): pass `anchor` (normalized anchor field for token
    conditioning) and the RESIDUAL normalizer as tnorm_mean/std. Because the
    anchor is constructed with ezz = -(e1+e2) (exactly zero trace), the trace
    of the physical residual equals the trace of the full prediction, so the
    guidance formula is unchanged.

    Returns (S, B, N, C) samples in normalized (target or residual) space.
    """
    device = batch["latents"].device
    B, N = batch["pad_mask"].shape
    C = model.out_channels
    if guidance_eta > 0 and (tnorm_std is None or tnorm_mean is None):
        raise ValueError("trace guidance needs tnorm_mean/std (denorm params)")
    out = []
    for _ in range(n_samples):
        x = tau * torch.randn(B, N, C, device=device, generator=generator)
        for i in range(n_steps):
            t = torch.full((B,), i / n_steps, device=device)
            v = model(x, t, batch["latents"], batch["centers"], batch["theta"],
                      batch["stage"], batch["pad_mask"], anchor=anchor)
            if guidance_eta > 0:
                std = tnorm_std.to(device)
                mean = tnorm_mean.to(device)
                rem = 1.0 - i / n_steps
                x1_hat = x + rem * v
                trace = (x1_hat * std + mean).sum(-1, keepdim=True)  # physical tr(eps)
                # grad of trace^2/2 wrt x1_hat, unit-normalized by |std|^2 so
                # eta ~ fraction of residual removed per remaining trajectory
                v = v - guidance_eta * trace * std / (std.pow(2).sum() * max(rem, 1e-3))
            x = x + v / n_steps
        out.append(x)
    return torch.stack(out)
