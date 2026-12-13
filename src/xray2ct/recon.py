"""Baseline 0: prior-free, per-patient reconstruction by analysis-by-synthesis.

We solve
    min_{mu >= 0}  sum_k || P_k(mu) - y_k ||^2 / ||y||^2  +  lambda_tv * TV(mu)
where P_k is DiffDRR's Siddon line integral (Beer-Lambert in log domain) for view k,
y_k the observed radiographs and mu the voxel attenuation grid. With 1-2 views this is
massively under-determined: this baseline measures how far physics + a generic smoothness
prior can go, before any learned anatomical prior.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from diffdrr.drr import DRR
from tqdm import trange


@dataclass
class ReconConfig:
    iters: int = 300
    lr: float = 0.05
    lambda_tv: float = 1e-3
    init: float = 0.1  # initial (uniform) density


def total_variation(v: torch.Tensor) -> torch.Tensor:
    """Anisotropic 3D TV (mean absolute finite differences)."""
    return sum(torch.diff(v, dim=d).abs().mean() for d in range(3))


def render(drr: DRR, volume: torch.Tensor, source, target) -> torch.Tensor:
    img = drr.render(volume, source, target)
    return drr.reshape_transform(img, batch_size=source.shape[0])


def inverse_softplus(mu: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    mu = mu.clamp_min(eps)
    return mu + torch.log(-torch.expm1(-mu))


def reconstruct(drr: DRR, pose, observed: torch.Tensor, cfg: ReconConfig, log_every: int = 50,
                init: torch.Tensor | None = None, progress: bool = True):
    """Returns the reconstructed volume and the loss history.

    `init` (a density volume) replaces the uniform initialization; used for test-time refinement
    of a network prediction.
    """
    source, target = drr.detector(pose, None)
    scale = observed.pow(2).mean()

    # mu = softplus(theta) keeps attenuation non-negative with smooth gradients
    if init is None:
        init = torch.full_like(drr.density, cfg.init)
    theta = inverse_softplus(init.detach().float()).requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=cfg.lr)

    history = []
    pbar = trange(cfg.iters, desc="recon", mininterval=10, disable=not progress)
    for it in pbar:
        opt.zero_grad()
        mu = F.softplus(theta)
        pred = render(drr, mu, source, target)
        data = (pred - observed).pow(2).mean() / scale
        tv = total_variation(mu)
        loss = data + cfg.lambda_tv * tv
        loss.backward()
        opt.step()
        history.append({"iter": it, "loss": loss.item(), "data": data.item(), "tv": tv.item()})
        if it % log_every == 0 or it == cfg.iters - 1:
            pbar.set_postfix(data=f"{data.item():.2e}", tv=f"{tv.item():.3f}")
    return F.softplus(theta).detach(), history
