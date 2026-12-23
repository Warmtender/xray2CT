"""Conditional diffusion prior over deformation control grids (step M2 of docs/diffusion_prior_plan.md).

x = control grid (3, c, c, c) of a backward field in mm (xray2ct.deform conventions), c = 16.
Condition = planning CT (mu, resampled on the control nodes at 2x: (1, 2c, 2c, 2c)), tumor mask
(same grid) and the kind of change (0 = breathing within a session, 1 = between sessions).
Model: small 3D U-Net with EDM preconditioning (Karras et al., NeurIPS 2022).
Sampling: Heun / Euler ODE steps on the EDM schedule, with an optional guidance callback that
adds the gradient of an observation log-likelihood evaluated on the denoised estimate (diffusion
posterior sampling, Chung et al., ICLR 2023).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def cond_grid(mu: torch.Tensor, tumor: torch.Tensor, c: int) -> torch.Tensor:
    """(2, 2c, 2c, 2c) conditioning volume: mu clipped to [0, 2] and the tumor mask, resampled with
    the control grid's corner convention (align_corners=True), so node j sits on voxel 2j."""
    x = torch.stack([mu.float().clamp(0, 2), tumor.float()])[None]
    x = F.interpolate(x, size=(2 * c - 1,) * 3, mode="trilinear", align_corners=True)
    return F.pad(x, (0, 1, 0, 1, 0, 1), mode="replicate")[0]


class Emb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim * 4))
        self.kind = nn.Embedding(2, dim * 4)

    def forward(self, c_noise, kind):
        half = self.dim // 2
        f = torch.exp(-math.log(10000.0) * torch.arange(half, device=c_noise.device) / half)
        e = torch.cat([torch.cos(c_noise[:, None] * f), torch.sin(c_noise[:, None] * f)], 1)
        return self.mlp(e) + self.kind(kind)


class Res(nn.Module):
    def __init__(self, cin, cout, edim):
        super().__init__()
        self.n1, self.n2 = nn.GroupNorm(8, cin), nn.GroupNorm(8, cout)
        self.c1, self.c2 = nn.Conv3d(cin, cout, 3, padding=1), nn.Conv3d(cout, cout, 3, padding=1)
        self.e = nn.Linear(edim, 2 * cout)
        self.skip = nn.Conv3d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.e(e)[:, :, None, None, None].chunk(2, 1)
        h = self.c2(F.silu(self.n2(h) * (1 + scale) + shift))
        return self.skip(x) + h


class UNet3D(nn.Module):
    """x (B, 3, c, c, c) + cond (B, 2, 2c, 2c, 2c) -> (B, 3, c, c, c); c divisible by 4."""

    def __init__(self, ch=(32, 64, 128), edim=64):
        super().__init__()
        self.emb = Emb(edim)
        e = edim * 4
        self.cond = nn.Sequential(nn.Conv3d(2, 16, 3, padding=1), nn.SiLU(), nn.Conv3d(16, 32, 3, stride=2, padding=1))
        self.inp = nn.Conv3d(3 + 32, ch[0], 3, padding=1)
        self.d0, self.d1, self.d2 = Res(ch[0], ch[0], e), Res(ch[0], ch[1], e), Res(ch[1], ch[2], e)
        self.mid = Res(ch[2], ch[2], e)
        self.u2, self.u1, self.u0 = Res(2 * ch[2], ch[1], e), Res(2 * ch[1], ch[0], e), Res(2 * ch[0], ch[0], e)
        self.out = nn.Sequential(nn.GroupNorm(8, ch[0]), nn.SiLU(), nn.Conv3d(ch[0], 3, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, c_noise, cond, kind):
        e = self.emb(c_noise, kind)
        h0 = self.d0(self.inp(torch.cat([x, self.cond(cond)], 1)), e)  # c
        h1 = self.d1(F.avg_pool3d(h0, 2), e)  # c / 2
        h2 = self.d2(F.avg_pool3d(h1, 2), e)  # c / 4
        m = self.mid(h2, e)
        y = self.u2(torch.cat([m, h2], 1), e)
        y = self.u1(torch.cat([F.interpolate(y, scale_factor=2, mode="trilinear"), h1], 1), e)
        y = self.u0(torch.cat([F.interpolate(y, scale_factor=2, mode="trilinear"), h0], 1), e)
        return self.out(y)


class EDM(nn.Module):
    """EDM denoiser D(x; sigma) = c_skip x + c_out F(c_in x, c_noise) in mm."""

    def __init__(self, sigma_data: float, sigma_max: float | None = None, net: nn.Module | None = None):
        """sigma_data: per-element std of the data; sigma_max: largest noise level, which must exceed
        the data's spread along its principal directions (fields are strongly correlated: their L2
        norm, hundreds of mm, matters, not the per-element std)."""
        super().__init__()
        self.sigma_data = sigma_data
        self.sigma_max = sigma_max or 20 * sigma_data
        self.net = net or UNet3D()

    def forward(self, x, sigma, cond, kind):
        sd = self.sigma_data
        s = sigma.view(-1, 1, 1, 1, 1)
        c_skip = sd ** 2 / (s ** 2 + sd ** 2)
        c_out = s * sd / (s ** 2 + sd ** 2).sqrt()
        c_in = 1 / (s ** 2 + sd ** 2).sqrt()
        return c_skip * x + c_out * self.net(c_in * x, sigma.log() / 4, cond, kind)

    def loss(self, x0, cond, kind, p_mean=-1.2, p_std=1.2, sigma_min=0.02):
        """Noise levels: half EDM's log-normal (relative to sigma_data), half log-uniform over the
        whole sampling range [sigma_min, sigma_max], so every level the sampler visits is trained."""
        b, dev = x0.shape[0], x0.device
        lognormal = (torch.randn(b, device=dev) * p_std + p_mean).exp() * self.sigma_data
        lo, hi = math.log(sigma_min), math.log(self.sigma_max)
        loguniform = (lo + (hi - lo) * torch.rand(b, device=dev)).exp()
        sigma = torch.where(torch.rand(b, device=dev) < 0.5, lognormal, loguniform)
        s = sigma.view(-1, 1, 1, 1, 1)
        w = (s ** 2 + self.sigma_data ** 2) / (s * self.sigma_data) ** 2
        d = self(x0 + s * torch.randn_like(x0), sigma, cond, kind)
        return (w * (d - x0).square()).mean()


def edm_sigmas(n, sigma_min, sigma_max, rho=7.0, device=None):
    i = torch.arange(n, device=device, dtype=torch.float32)
    s = (sigma_max ** (1 / rho) + i / (n - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    return torch.cat([s, torch.zeros(1, device=device)])


def sample(model: EDM, cond, kind, shape, steps=40, sigma_min=0.02, sigma_max=None, guidance=None,
           guide_step=None, generator=None):
    """Draw x (B, 3, c, c, c). guidance(x0_hat, i) -> scalar log-likelihood of the observations given
    the denoised estimate at step i (summed over the batch, step size included); its gradient w.r.t.
    x_t is added after each ODE step, as in diffusion posterior sampling (no Heun correction then).
    guide_step (mm): if given, the gradient is normalized per sample to this RMS step, which makes
    the guidance strength independent of the similarity's scale."""
    sigma_max = sigma_max or model.sigma_max
    device = cond.device
    sig = edm_sigmas(steps, sigma_min, sigma_max, device=device)
    x = torch.randn(shape, device=device, generator=generator) * sig[0]
    for i in range(steps):
        s, s_next = sig[i], sig[i + 1]
        sv = s.expand(shape[0])
        with torch.enable_grad():
            xg = x.detach().requires_grad_(guidance is not None)
            d = model(xg, sv, cond, kind)
            g = torch.autograd.grad(guidance(d, i), xg)[0] if guidance is not None else 0.0
        if guidance is not None and guide_step is not None:
            g = guide_step * g / g.square().mean((1, 2, 3, 4), keepdim=True).sqrt().clamp_min(1e-12)
        d = d.detach()
        dx = (x - d) / s  # probability-flow ODE drift
        x_next = x + (s_next - s) * dx
        if s_next > 0 and guidance is None:  # Heun correction (unguided sampling only)
            d2 = model(x_next, s_next.expand(shape[0]), cond, kind).detach()
            x_next = x + (s_next - s) * 0.5 * (dx + (x_next - d2) / s_next)
        x = (x_next + g).detach()
    return x
