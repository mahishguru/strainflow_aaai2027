"""E8 2D models: FiLM UNet2D, Meyer-Mohr-style vector decoder, and DDPM."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([a.cos(), a.sin()], -1)


class ResBlock(nn.Module):
    """GroupNorm-SiLU-conv x2 with FiLM (scale, shift) from the cond vector."""

    def __init__(self, cin, cout, cdim):
        super().__init__()
        self.n1 = nn.GroupNorm(min(32, cin // 4), cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.n2 = nn.GroupNorm(min(32, cout // 4), cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.film = nn.Linear(cdim, 2 * cout)
        nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, c):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.film(c)[:, :, None, None].chunk(2, 1)
        h = self.n2(h) * (1 + s) + b
        h = self.c2(F.silu(h))
        return h + self.skip(x)


class Attn(nn.Module):
    def __init__(self, ch, heads=4):
        super().__init__()
        self.n = nn.GroupNorm(32, ch)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1)
        self.o = nn.Conv2d(ch, ch, 1)
        self.h = heads

    def forward(self, x):
        B, C, Hh, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, self.h, C // self.h, Hh * W).unbind(1)
        a = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2),
                                           v.transpose(-1, -2))
        return x + self.o(a.transpose(-1, -2).reshape(B, C, Hh, W))


class UNet2D(nn.Module):
    """FiLM-conditioned UNet. 256 -> 16 (4 downsamplings), attention at 16^2.

    in_ch: image input channels; cond_dim: raw cond vector size (theta, MM
    vector, ...); time=True adds a diffusion timestep embedding to the cond.
    """

    def __init__(self, in_ch, out_ch=2, cond_dim=4, base=64, mults=(1, 2, 2, 4, 4),
                 nres=2, time=False):
        super().__init__()
        cdim = 4 * base
        self.time = time
        self.cond = nn.Sequential(nn.Linear(cond_dim, cdim), nn.SiLU(), nn.Linear(cdim, cdim))
        if time:
            self.tmlp = nn.Sequential(nn.Linear(base, cdim), nn.SiLU(), nn.Linear(cdim, cdim))
        self.base = base
        self.inp = nn.Conv2d(in_ch, base, 3, padding=1)
        chs = [base * m for m in mults]
        self.down = nn.ModuleList()
        skips = [base]
        c = base
        for i, co in enumerate(chs):
            for _ in range(nres):
                self.down.append(ResBlock(c, co, cdim)); c = co; skips.append(c)
            if i < len(chs) - 1:
                self.down.append(nn.Conv2d(c, c, 3, stride=2, padding=1)); skips.append(c)
        self.mid1 = ResBlock(c, c, cdim)
        self.mid_attn = Attn(c)
        self.mid2 = ResBlock(c, c, cdim)
        self.up = nn.ModuleList()
        for i, co in reversed(list(enumerate(chs))):
            for _ in range(nres + 1):
                self.up.append(ResBlock(c + skips.pop(), co, cdim)); c = co
            if i > 0:
                self.up.append(nn.Upsample(scale_factor=2, mode="nearest"))
        self.out = nn.Sequential(nn.GroupNorm(32, c), nn.SiLU(), nn.Conv2d(c, out_ch, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, cond, t=None):
        c = self.cond(cond)
        if self.time:
            c = c + self.tmlp(timestep_embedding(t, self.base))
        h = self.inp(x)
        hs = [h]
        for m in self.down:
            h = m(h, c) if isinstance(m, ResBlock) else m(h)
            hs.append(h)
        h = self.mid2(self.mid_attn(self.mid1(h, c)), c)
        for m in self.up:
            if isinstance(m, ResBlock):
                h = m(torch.cat([h, hs.pop()], 1), c)
            else:
                h = m(h)
        return self.out(h)


class VecDecoder(nn.Module):
    """Meyer-Mohr deterministic model: parameter vector -> transpose-CNN ->
    strain image (MLP to 8x8 seed, 5 upsampling stages to 256)."""

    def __init__(self, cond_dim, out_ch=2, base=64):
        super().__init__()
        self.seed_ch = 8 * base
        self.mlp = nn.Sequential(nn.Linear(cond_dim, 512), nn.SiLU(), nn.Linear(512, 512),
                                 nn.SiLU(), nn.Linear(512, self.seed_ch * 64))
        chs = [8 * base, 8 * base, 4 * base, 2 * base, base, base]
        layers = []
        for ci, co in zip(chs[:-1], chs[1:]):
            layers += [nn.ConvTranspose2d(ci, co, 4, stride=2, padding=1),
                       nn.GroupNorm(32, co), nn.SiLU(),
                       nn.Conv2d(co, co, 3, padding=1), nn.GroupNorm(32, co), nn.SiLU()]
        self.net = nn.Sequential(*layers, nn.Conv2d(base, out_ch, 3, padding=1))

    def forward(self, x, cond, t=None):  # x unused (API parity)
        h = self.mlp(cond).reshape(-1, self.seed_ch, 8, 8)
        return self.net(h)


class GaussianDiffusion:
    """DDPM (Ho et al. 2020), cosine schedule, epsilon prediction; DDIM
    sampler (Song et al. 2021) with eta=1 (ancestral-equivalent noise)."""

    def __init__(self, T=1000, device="cuda"):
        self.T = T
        s = 0.008
        t = torch.arange(T + 1, dtype=torch.float64) / T
        ab = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
        ab = ab / ab[0]
        beta = (1 - ab[1:] / ab[:-1]).clamp(max=0.999)
        self.abar = torch.cumprod(1 - beta, 0).float().to(device)

    def q_sample(self, x0, t, noise):
        a = self.abar[t][:, None, None, None]
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def loss(self, model, x0, cond, ctx=None):
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,), device=x0.device)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        inp = xt if ctx is None else torch.cat([xt, ctx], 1)
        return F.mse_loss(model(inp, cond, t).float(), noise)

    @torch.no_grad()
    def sample(self, model, shape, cond, ctx=None, steps=50, eta=1.0, generator=None):
        dev = cond.device
        x = torch.randn(shape, device=dev, generator=generator)
        ts = torch.linspace(self.T - 1, 0, steps, device=dev).round().long()
        for i, t in enumerate(ts):
            a = self.abar[t]
            a_prev = self.abar[ts[i + 1]] if i + 1 < steps else torch.tensor(1.0, device=dev)
            inp = x if ctx is None else torch.cat([x, ctx], 1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                eps = model(inp, cond, t.expand(shape[0])).float()
            x0 = (x - (1 - a).sqrt() * eps) / a.sqrt()
            x0 = x0.clamp(-20, 20)
            eps = (x - a.sqrt() * x0) / (1 - a).sqrt()
            sig = eta * ((1 - a_prev) / (1 - a) * (1 - a / a_prev)).clamp(min=0).sqrt()
            x = a_prev.sqrt() * x0 + (1 - a_prev - sig ** 2).clamp(min=0).sqrt() * eps
            if i + 1 < steps:
                x = x + sig * torch.randn(shape, device=dev, generator=generator)
        return x


# ---------------------------------------------------------------------------
# Meyer & Mohr (2025) reimplementation (Meyer & Mohr 2025, Sec. 4)
# ---------------------------------------------------------------------------

class MMVecCNN(nn.Module):
    """M&M deterministic CNN, Table 1 variant 4: FF {16, 32, 64} (ReLU) ->
    reshape 2x2x16 -> 5 transposed convs (k3 s2 p1 op1) with channels
    {128, 256, 512, 256, 128} (ReLU, no BN) -> linear 1x1 output layer.
    2 -> 64 px. out_ch=2 (eps1, eps2) instead of separate 1-channel models."""

    def __init__(self, cond_dim=11, out_ch=2, ff=(16, 32, 64), chans=(128, 256, 512, 256, 128)):
        super().__init__()
        self.ff = nn.Sequential(nn.Linear(cond_dim, ff[0]), nn.ReLU(), nn.Linear(ff[0], ff[1]),
                                nn.ReLU(), nn.Linear(ff[1], ff[2]), nn.ReLU())
        self.c0 = ff[2] // 4
        layers, c = [], self.c0
        for co in chans:
            layers += [nn.ConvTranspose2d(c, co, 3, stride=2, padding=1, output_padding=1), nn.ReLU()]
            c = co
        self.net = nn.Sequential(*layers, nn.Conv2d(c, out_ch, 1))

    def forward(self, x, cond, t=None):  # x unused
        return self.net(self.ff(cond).reshape(-1, self.c0, 2, 2))


class _RCB(nn.Module):
    """Residual convolution block: (conv3x3-BN-GELU) x2 + 1x1 skip."""

    def __init__(self, cin, cout):
        super().__init__()
        self.b = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.GELU(),
                               nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.GELU())
        self.s = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        return self.b(x) + self.s(x)


class _AttnGate(nn.Module):
    """Additive attention gate (Oktay et al. 2018) on a skip connection."""

    def __init__(self, cskip, cgate, cint):
        super().__init__()
        self.ws = nn.Conv2d(cskip, cint, 1)
        self.wg = nn.Conv2d(cgate, cint, 1)
        self.psi = nn.Conv2d(cint, 1, 1)

    def forward(self, skip, g):
        return skip * torch.sigmoid(self.psi(F.relu(self.ws(skip) + self.wg(g))))


def _emb(cin, cout):
    return nn.Sequential(nn.Linear(cin, cout), nn.GELU(), nn.Linear(cout, cout))


class MMUNet(nn.Module):
    """M&M DDP denoiser (Sec. 6.2 / appendix): RCB at 64^2 x nd; three DSBs
    (RCB + 2x2 max pool) -> 32^2 x nd, 16^2 x 2nd, 8^2 x 4nd; 8x8 mean pool to
    1x1 and transposed conv back to 8x8 + GELU; three USBs (transposed conv
    k2 s2, attention-gated skip, two RCBs) -> 16^2 x 4nd, 32^2 x 2nd, 64^2 x nd;
    conv-BN-GELU-conv output. Decoder conditioning: features multiplied by the
    x embedding and shifted by the step embedding (three parallel embedding
    blocks per input, sizes 4nd, 2nd, nd). in_ch > out_ch appends extra image
    channels (our MM-img extension: geometry images)."""

    def __init__(self, in_ch=2, out_ch=2, cond_dim=11, nd=128):
        super().__init__()
        self.time = True
        self.inc = _RCB(in_ch, nd)
        self.d1, self.d2, self.d3 = _RCB(nd, nd), _RCB(nd, 2 * nd), _RCB(2 * nd, 4 * nd)
        self.bott = nn.ConvTranspose2d(4 * nd, 4 * nd, 8)
        dims = (4 * nd, 2 * nd, nd)
        ups, cins, skips = [], (4 * nd, 4 * nd, 2 * nd), (2 * nd, nd, nd)
        self.ex = nn.ModuleList([_emb(cond_dim, d) for d in dims])
        self.et = nn.ModuleList([_emb(1, d) for d in dims])
        self.upT = nn.ModuleList([nn.ConvTranspose2d(ci, ci, 2, stride=2) for ci in cins])
        self.gate = nn.ModuleList([_AttnGate(cs, ci, max(cs // 2, 16)) for cs, ci in zip(skips, cins)])
        for ci, cs, co in zip(cins, skips, dims):
            ups.append(nn.Sequential(_RCB(ci + cs, co), _RCB(co, co)))
        self.ups = nn.ModuleList(ups)
        self.out = nn.Sequential(nn.Conv2d(nd, nd, 3, padding=1), nn.BatchNorm2d(nd), nn.GELU(),
                                 nn.Conv2d(nd, out_ch, 3, padding=1))
        self.T = 1000

    def forward(self, x, cond, t):
        h0 = self.inc(x)                              # 64
        h1 = F.max_pool2d(self.d1(h0), 2)             # 32, nd
        h2 = F.max_pool2d(self.d2(h1), 2)             # 16, 2nd
        h3 = F.max_pool2d(self.d3(h2), 2)             # 8, 4nd
        h = F.gelu(self.bott(h3.mean((2, 3), keepdim=True)))  # 8, 4nd
        tt = (t.float() / self.T)[:, None]
        for k, skip in enumerate((h2, h1, h0)):
            h = self.upT[k](h)
            s = self.gate[k](skip, h)
            h = self.ups[k](torch.cat([h, s], 1))
            h = h * self.ex[k](cond)[:, :, None, None] + self.et[k](tt)[:, :, None, None]
        return self.out(h)


class LinearDDPM(GaussianDiffusion):
    """M&M schedule: linear beta 1e-4 -> 0.02, T = 1000; ancestral sampling
    with posterior variance (their Eqs. 21-25); optional strided ancestral
    sampling (DDPM posterior on a sub-sequence of steps) when steps < T."""

    def __init__(self, T=1000, device="cuda"):
        self.T = T
        beta = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
        self.abar = torch.cumprod(1 - beta, 0).float().to(device)

    @torch.no_grad()
    def sample(self, model, shape, cond, ctx=None, steps=1000, eta=1.0, generator=None):
        # eta=1 with steps=T is exactly ancestral DDPM sampling with
        # sigma^2 = (1 - abar_{t-1}) / (1 - abar_t) * beta_t
        return super().sample(model, shape, cond, ctx=ctx, steps=steps, eta=eta,
                              generator=generator)
