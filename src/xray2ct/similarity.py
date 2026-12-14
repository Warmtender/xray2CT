"""Image similarity for 2D/3D registration."""

import torch.nn.functional as F


def ncc(a, b, eps=1e-6):
    """Zero-normalized cross-correlation per image: (K, H, W) x2 -> (K,)."""
    a = a - a.mean((-1, -2), keepdim=True)
    b = b - b.mean((-1, -2), keepdim=True)
    return (a * b).sum((-1, -2)) / ((a.square().sum((-1, -2)) * b.square().sum((-1, -2))).sqrt() + eps)


def similarity(drr, img):
    """Mean NCC at full resolution and 4x downsampled (the coarse scale widens the capture range)."""
    lo = lambda x: F.avg_pool2d(x[:, None], 4)[:, 0]  # noqa: E731
    return 0.5 * (ncc(drr, img) + ncc(lo(drr), lo(img))).mean()
