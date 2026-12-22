"""3D/3D deformable registration of two CTs of the same patient (training fields for a deformation prior).

Same field convention as xray2ct.deform: backward warp, warp(moving, u) ~ fixed, u in mm in voxel-axis
order, parameterized by a control grid (3, c, c, c) upsampled trilinearly (ctrl_disp). Coarse-to-fine
over control grids (4 -> 8 -> 16) and image resolutions (volumes downsampled at the coarse levels),
local NCC on mu clipped to [0, 2] (HU -1000..1000) inside the fixed field of view, diffusion
regularization on the control grid.
"""

import torch
import torch.nn.functional as F

from xray2ct.deform import SPACING


def _up(ctrl: torch.Tensor, size) -> torch.Tensor:
    """Trilinear resampling of a control grid (3, c, c, c) or a field to size (same corner convention
    as ctrl_disp: align_corners=True)."""
    return F.interpolate(ctrl[None], size=size, mode="trilinear", align_corners=True)[0]


def warp_any(vol: torch.Tensor, disp: torch.Tensor, extent_mm: float) -> torch.Tensor:
    """Sample vol (C, m, m, m) at x + disp(x) on its own grid of side extent_mm; disp (3, m, m, m) mm.
    Equivalent to deform.warp at full resolution, valid at any resolution of the same extent."""
    m = vol.shape[-1]
    c = (torch.arange(m, device=vol.device, dtype=torch.float32) + 0.5) * (2.0 / m) - 1.0
    base = torch.stack(torch.meshgrid(c, c, c, indexing="ij"), 0)  # (3, m, m, m), normalized
    pts = base + disp * (2.0 / extent_mm)
    grid = pts.permute(1, 2, 3, 0).flip(-1)[None]
    return F.grid_sample(vol[None], grid, mode="bilinear", padding_mode="border", align_corners=False)[0]


def box_mean(x: torch.Tensor, win: int) -> torch.Tensor:
    """Mean over a win^3 box (odd win) of (C, m, m, m), windows clipped at the borders (same as
    avg_pool3d(..., count_include_pad=False)), separable with cumulative sums: O(1) per voxel and
    axis instead of O(win^3)."""
    r = win // 2
    out = x
    for d in (1, 2, 3):
        m = out.shape[d]
        c = F.pad(out.cumsum(d).movedim(d, -1), (1, 0)).movedim(-1, d)  # c[k] = sum of the first k
        hi = torch.arange(m, device=x.device).add(r + 1).clamp(max=m)
        lo = torch.arange(m, device=x.device).sub(r).clamp(min=0)
        out = (c.index_select(d, hi) - c.index_select(d, lo)) / (hi - lo).to(x.dtype).view(
            [-1 if k == d else 1 for k in range(out.dim())])
    return out


def lncc(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor, win: int = 7, eps: float = 1e-3):
    """Mean local NCC (box window win^3) of (1, m, m, m) volumes over mask (1, m, m, m)."""
    pool = lambda x: box_mean(x, win)  # noqa: E731
    ma, mb = pool(a), pool(b)
    va = (pool(a * a) - ma * ma).clamp_min(0)
    vb = (pool(b * b) - mb * mb).clamp_min(0)
    cov = pool(a * b) - ma * mb
    cc = cov * cov / (va * vb + eps * eps)
    return (cc * mask).sum() / mask.sum().clamp_min(1.0)


def diffusion(ctrl: torch.Tensor, spacing_mm: float) -> torch.Tensor:
    """Mean squared gradient (mm / mm) of the control-grid displacements."""
    d = [ctrl.diff(dim=k) / spacing_mm for k in (1, 2, 3)]
    return sum(x.square().mean() for x in d) / 3


def register3d(fixed: torch.Tensor, moving: torch.Tensor, fov: torch.Tensor | None = None,
               levels=((4, 2), (8, 2), (16, 1)), iters=150, lr=0.5, reg=1.0, win=7):
    """Deformable registration, warp(moving, u) ~ fixed.

    fixed, moving: mu volumes (n, n, n) on the same grid (n * SPACING mm per side).
    levels: (control grid size c, image downsampling factor) from coarse to fine.
    Returns ctrl (3, c_last, c_last, c_last) in mm and a dict of the final similarity values.
    """
    n, dev = fixed.shape[-1], fixed.device
    extent = n * SPACING
    prep = lambda v: v.float().clamp(0.0, 2.0)[None]  # noqa: E731
    f_full, m_full = prep(fixed), prep(moving)
    mask_full = (fov if fov is not None else torch.ones_like(fixed, dtype=torch.bool)).float()[None]
    ctrl = torch.zeros(3, *(levels[0][0],) * 3, device=dev)
    for c, down in levels:
        ctrl = _up(ctrl, (c, c, c)).detach().requires_grad_(True)
        size = n // down
        f = F.avg_pool3d(f_full[None], down)[0] if down > 1 else f_full
        mv = F.avg_pool3d(m_full[None], down)[0] if down > 1 else m_full
        mask = (F.avg_pool3d(mask_full[None], down)[0] > 0.5).float() if down > 1 else mask_full
        ctrl_spacing = extent / (c - 1)
        opt = torch.optim.Adam([ctrl], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
        with torch.enable_grad():
            for _ in range(iters):
                u = _up(ctrl, (size,) * 3)
                sim = lncc(warp_any(mv, u, extent), f, mask, win)
                loss = -sim + reg * diffusion(ctrl, ctrl_spacing)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
    with torch.no_grad():
        u = _up(ctrl, (n, n, n))
        info = {"lncc_before": lncc(m_full, f_full, mask_full, win).item(),
                "lncc_after": lncc(warp_any(m_full, u, extent), f_full, mask_full, win).item()}
    return ctrl.detach(), info


def field_from_ctrl(ctrl: torch.Tensor, n: int) -> torch.Tensor:
    """(n, n, n, 3) field for deform.warp from a control grid (3, c, c, c)."""
    return _up(ctrl, (n, n, n)).permute(1, 2, 3, 0)


def jacobian_det(u: torch.Tensor) -> torch.Tensor:
    """Determinant of the Jacobian of x -> x + u(x), u (n, n, n, 3) mm, central differences."""
    g = torch.stack(torch.gradient(u, spacing=SPACING, dim=(0, 1, 2)), -1)  # (n, n, n, 3 comp, 3 dir)
    return torch.linalg.det(g + torch.eye(3, device=u.device))
