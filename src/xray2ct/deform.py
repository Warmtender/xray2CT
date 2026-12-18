"""Displacement fields on the preprocessed grid, for the radiotherapy setting.

Convention (backward warp): the treatment-day volume is V_k(x) = V_0(x + u(x)), with x and u in mm
in voxel-axis order (i, j, k) = (R, A, S) for the RAS-oriented preprocessed volumes. The field u is
the sum of a rigid patient-setup motion, a breathing motion and a smooth random residual, all
expressed on the same grid, so simulation and estimation share one parameterization.

Coordinates: voxel index i maps to (i - (n - 1) / 2) * spacing mm, i.e. the volume is centered on
the origin, as DiffDRR places it.
"""

import math

import torch
import torch.nn.functional as F

SPACING = 4.0  # mm, preprocessing grid
LUNG, HEART, VESSELS, AIRWAY, ESOPHAGUS, LIVER = 1, 2, 3, 4, 5, 6
TUMOR = 10  # label added by insert_tumor
AXIS_AP, AXIS_SI = 1, 2


def grid_mm(n: int, device=None) -> torch.Tensor:
    """(n, n, n, 3) voxel-center coordinates in mm, centered."""
    c = (torch.arange(n, device=device, dtype=torch.float32) - (n - 1) / 2) * SPACING
    return torch.stack(torch.meshgrid(c, c, c, indexing="ij"), -1)


def warp(vol: torch.Tensor, disp: torch.Tensor, mode="bilinear") -> torch.Tensor:
    """Sample vol (N, N, N) or (C, N, N, N) at x + disp(x); disp (N, N, N, 3) mm. Zero outside."""
    n = vol.shape[-1]
    pts = grid_mm(n, vol.device) + disp
    norm = pts * (2.0 / (n * SPACING))  # align_corners=False: voxel centers at (2i + 1) / n - 1
    grid = norm.flip(-1)[None]  # grid_sample wants (W, H, D) = (k, j, i) order
    x = vol if vol.dim() == 4 else vol[None]
    out = F.grid_sample(x[None].float(), grid, mode=mode, padding_mode="zeros", align_corners=False)[0]
    return out if vol.dim() == 4 else out[0]


def rotation_matrix(angles_deg: torch.Tensor) -> torch.Tensor:
    """Rotation about the i, then j, then k axis; angles (3,) in degrees, differentiable."""
    a = torch.deg2rad(angles_deg)
    c, s = torch.cos(a), torch.sin(a)
    one, zero = torch.ones_like(a[0]), torch.zeros_like(a[0])
    rx = torch.stack([one, zero, zero, zero, c[0], -s[0], zero, s[0], c[0]]).view(3, 3)
    ry = torch.stack([c[1], zero, s[1], zero, one, zero, -s[1], zero, c[1]]).view(3, 3)
    rz = torch.stack([c[2], -s[2], zero, s[2], c[2], zero, zero, zero, one]).view(3, 3)
    return rz @ ry @ rx


def rigid_disp(angles_deg: torch.Tensor, trans_mm: torch.Tensor, n: int) -> torch.Tensor:
    """Field of the rigid map x -> R x + t (rotation about the volume center)."""
    x = grid_mm(n, angles_deg.device)
    return x @ rotation_matrix(angles_deg).T + trans_mm - x


def ctrl_disp(ctrl: torch.Tensor, n: int) -> torch.Tensor:
    """Smooth field from a coarse control grid (3, c, c, c) of displacements in mm (trilinear)."""
    up = F.interpolate(ctrl[None], size=(n, n, n), mode="trilinear", align_corners=True)[0]
    return up.permute(1, 2, 3, 0)


def gaussian_blur(x: torch.Tensor, sigma_vox: float) -> torch.Tensor:
    """Separable Gaussian blur of a (N, N, N) volume."""
    r = max(1, int(3 * sigma_vox))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=torch.float32) / sigma_vox) ** 2)
    k = k / k.sum()
    y = x[None, None].float()
    for d in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + d] = -1
        pad = [0, 0, 0, 0, 0, 0]
        pad[2 * (2 - d)] = pad[2 * (2 - d) + 1] = r
        y = F.conv3d(F.pad(y, pad, mode="replicate"), k.view(shape))
    return y[0, 0]


def breathing_disp(labels: torch.Tensor, amplitude_mm: float) -> torch.Tensor:
    """Breathing-like field: superior-inferior motion of the lungs, heart and upper abdomen, largest
    at the lung base (diaphragm) and fading to zero at the lung apex, plus a smaller anterior motion
    (chest-wall expansion). Bones (spine, ribs) are left nearly still. amplitude_mm > 0 moves the
    organs inferiorly (inspiration) in the treatment-day volume."""
    n = labels.shape[-1]
    lung = labels == LUNG
    soft = torch.isin(labels, torch.tensor([LUNG, HEART, VESSELS, AIRWAY, ESOPHAGUS, LIVER], device=labels.device))
    weight = gaussian_blur(soft.float(), 3.0).clamp(max=1.0)
    z = torch.arange(n, device=labels.device, dtype=torch.float32)
    zs = z[lung.any(0).any(0)]
    base, apex = zs.min(), zs.max()
    profile = ((apex - z) / (apex - base)).clamp(0, 1)  # 1 at the lung base and below, 0 at the apex
    u = torch.zeros(n, n, n, 3, device=labels.device)
    u[..., AXIS_SI] = amplitude_mm * weight * profile.view(1, 1, n)
    u[..., AXIS_AP] = -0.3 * amplitude_mm * weight * profile.view(1, 1, n)
    return u


def insert_tumor(mu: torch.Tensor, labels: torch.Tensor, generator: torch.Generator, radius_mm=(8.0, 15.0)):
    """Insert a soft-tissue sphere (mu = 1.05, ~ +50 HU) at a random point of the lungs, at least one
    radius from the lung boundary. Returns new (mu, labels, center_mm, radius_mm)."""
    n = mu.shape[-1]
    r = radius_mm[0] + (radius_mm[1] - radius_mm[0]) * torch.rand(1, generator=generator).item()
    k = int(math.ceil(r / SPACING))
    lung = (labels == LUNG).float()[None, None]
    inner = -F.max_pool3d(-lung, 2 * k + 1, stride=1, padding=k)[0, 0] > 0.5  # erosion
    cand = inner.nonzero()
    if len(cand) == 0:
        cand = (labels == LUNG).nonzero()
    idx = cand[torch.randint(len(cand), (1,), generator=generator).item()]
    center = (idx.float() - (n - 1) / 2) * SPACING
    d = (grid_mm(n, mu.device) - center.to(mu.device)).norm(dim=-1)
    soft = torch.sigmoid((r - d) / 1.5)  # smooth edge, ~1.5 mm
    mu = torch.maximum(mu, 1.05 * soft)
    labels = torch.where(d <= r, torch.full_like(labels, TUMOR), labels)
    return mu, labels, center, r


def lung_from_ct(mu: torch.Tensor, threshold=0.6, min_voxels=200) -> torch.Tensor:
    """Lung mask from densities, for scans without lung contours: air (mu < 0.6, i.e. HU < -400)
    enclosed by the body in each axial slice (holes of the body mask), large components only."""
    import numpy as np
    from scipy import ndimage

    air = (mu < threshold).cpu().numpy()
    body = np.stack([ndimage.binary_fill_holes(~air[:, :, k]) for k in range(air.shape[2])], axis=2)
    lung = air & body
    lab, n = ndimage.label(lung)
    sizes = ndimage.sum(lung, lab, range(1, n + 1))
    keep = np.isin(lab, 1 + np.flatnonzero(sizes >= min_voxels))
    return torch.from_numpy(keep).to(mu.device)


def mask_centroid(mask: torch.Tensor) -> torch.Tensor:
    """Centroid in mm of a (soft) mask (N, N, N)."""
    w = mask.float()
    return (grid_mm(mask.shape[-1], mask.device) * w[..., None]).sum((0, 1, 2)) / w.sum().clamp(min=1e-6)


def bone_align(fixed: torch.Tensor, moving: torch.Tensor, iters=150, lr=0.1):
    """Rigid 3D/3D alignment of two CTs (mu) of the same patient on their bones, as a clinician
    aligns a new CT on the planning CT. Returns (u, ncc): warp(moving, u) is aligned with fixed.

    Bone image = clamp(mu - 1.15, 0, 1) (HU > 150). Initialization: bone centroids; then rotation +
    translation maximizing the 3D NCC of the bone images, coarse (blur 2 voxels) then fine (1 voxel).
    """
    n, dev = fixed.shape[-1], fixed.device
    bone = lambda mu: (mu - 1.15).clamp(0, 1)  # noqa: E731
    bf, bm = bone(fixed), bone(moving)
    t0 = mask_centroid(bm) - mask_centroid(bf)  # warp(V, t)(x) = V(x + t): moves content by -t
    rot = torch.zeros(3, device=dev, requires_grad=True)
    trans = torch.zeros(3, device=dev, requires_grad=True)

    def ncc3(a, b):
        a, b = a - a.mean(), b - b.mean()
        return (a * b).sum() / ((a.square().sum() * b.square().sum()).sqrt() + 1e-6)

    field = lambda: rigid_disp(rot, t0 + 4.0 * trans, n)  # noqa: E731  4 mm per unit
    with torch.enable_grad():
        for sigma in (2.0, 1.0):
            f, m = gaussian_blur(bf, sigma), gaussian_blur(bm, sigma)
            opt = torch.optim.Adam([rot, trans], lr=lr)
            for _ in range(iters):
                loss = 1 - ncc3(warp(m, field()), f)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
    with torch.no_grad():
        u = field()
        return u, ncc3(warp(bm, u), bf).item()


def couch_mask(mu: torch.Tensor, threshold=0.5) -> torch.Tensor:
    """External objects (CT couch, pads) to remove: any non-air voxel (mu > 0.05) outside the patient
    (carbon couch tops are only ~ -600 HU). Patient: dense voxels (mu > 0.5); in each axial slice, an opening with a vertical (anterior-posterior) segment of 4 voxels
    (16 mm) deletes thin horizontal plates such as the couch top, which can touch the back; the
    patient is the largest remaining component, and the region kept is its convex hull grown by
    2 voxels, so the skin and dense islands inside the lungs (nodules, vessels) are kept."""
    import numpy as np
    from scipy import ndimage
    from skimage.morphology import convex_hull_image

    x = (mu > threshold).cpu().numpy()
    inside = np.zeros_like(x)
    seg = np.ones((1, 4), dtype=bool)  # (i, j) plane: 4 voxels along j (anterior-posterior)
    for k in range(x.shape[2]):
        lab, n = ndimage.label(ndimage.binary_opening(x[:, :, k], structure=seg))
        if n:
            body = lab == 1 + int(np.argmax(ndimage.sum(lab > 0, lab, range(1, n + 1))))
            inside[:, :, k] = ndimage.binary_dilation(convex_hull_image(body), iterations=2)
    return (mu > 0.05) & ~torch.from_numpy(inside).to(mu.device)  # anything but air, outside the patient
