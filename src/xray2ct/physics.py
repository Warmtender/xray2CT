"""Physics mismatch between the simulated treatment-day radiographs and the registration model.

The registration renders clean line integrals (DiffDRR, mu = 1 + HU/1000). Real kV images differ:
bone attenuates more at kV energies, photons scatter, the detector blurs, quantum noise, and the
imager geometry is only calibrated to ~1 mm / ~0.5 degree. Each scenario perturbs only the
treatment-day images; the registration model is left unchanged, so the gap measures robustness.
Values are fixed a priori (no tuning), in the range of an on-board kV imager without grid.
"""

import torch
import torch.nn.functional as F

MU_WATER = 0.02  # 1/mm, water at ~60-70 keV effective: line integrals (mm x relative mu) -> attenuation

_ALL = {"bone_gain": 1.5, "scatter_spr": 0.5, "scatter_sigma_mm": 60.0, "blur_px": 0.7,
        "photons": 2000.0, "geom_rot_deg": 0.5, "geom_trans_mm": 1.0}
_NONE = {k: 0.0 for k in _ALL} | {"bone_gain": 1.0}
SCENARIOS = {
    "clean": _NONE,
    "bone": _NONE | {"bone_gain": _ALL["bone_gain"]},  # HU->mu of bone 1.5x steeper than the model
    "scatter": _NONE | {"scatter_spr": _ALL["scatter_spr"], "scatter_sigma_mm": _ALL["scatter_sigma_mm"]},
    "blur": _NONE | {"blur_px": _ALL["blur_px"]},  # detector + focal spot blur, sigma in detector pixels
    "quantum": _NONE | {"photons": _ALL["photons"]},  # Poisson, photons per unattenuated pixel
    "geom": _NONE | {"geom_rot_deg": _ALL["geom_rot_deg"], "geom_trans_mm": _ALL["geom_trans_mm"]},
    "all": _ALL,
}


def bone_mu(mu: torch.Tensor, gain: float) -> torch.Tensor:
    """Steeper HU->mu above soft tissue (HU > 100): bone attenuates more at kV than the linear model."""
    return mu if gain == 1.0 else mu + (gain - 1.0) * (mu - 1.1).clamp_min(0.0)


def blur2d(x: torch.Tensor, sigma_px: float) -> torch.Tensor:
    """Separable Gaussian blur of images (K, H, W), reflecting borders."""
    r = max(1, int(3 * sigma_px))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=torch.float32) / sigma_px) ** 2)
    k = k / k.sum()
    y = F.pad(x[:, None].float(), (r, r, r, r), mode="reflect")
    y = F.conv2d(y, k.view(1, 1, 1, -1))
    return F.conv2d(y, k.view(1, 1, -1, 1))[:, 0]


def degrade(line_int: torch.Tensor, p: dict, det_spacing_mm: float, gen: torch.Generator) -> torch.Tensor:
    """Clean line integrals (K, H, W) -> line integrals of a realistic radiograph.

    Intensity domain: primary T = exp(-MU_WATER * L); scatter S = spr * blur(T, large kernel)
    (convolution scatter model); detector blur; Poisson noise; back to -log(T + S) / MU_WATER.
    """
    if not (p["scatter_spr"] or p["blur_px"] or p["photons"]):
        return line_int
    t = torch.exp(-MU_WATER * line_int)
    if p["scatter_spr"]:
        t = t + p["scatter_spr"] * blur2d(t, p["scatter_sigma_mm"] / det_spacing_mm)
    if p["blur_px"]:
        t = blur2d(t, p["blur_px"])
    if p["photons"]:
        counts = torch.poisson((p["photons"] * t).cpu(), generator=gen).to(t.device)
        t = counts.clamp_min(1.0) / p["photons"]
    return -torch.log(t) / MU_WATER
