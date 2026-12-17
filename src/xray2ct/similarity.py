"""Image similarity for 2D/3D registration."""

import torch.nn.functional as F


def ncc(a, b, eps=1e-6):
    """Zero-normalized cross-correlation per image: (K, H, W) x2 -> (K,)."""
    a = a - a.mean((-1, -2), keepdim=True)
    b = b - b.mean((-1, -2), keepdim=True)
    return (a * b).sum((-1, -2)) / ((a.square().sum((-1, -2)) * b.square().sum((-1, -2))).sqrt() + eps)


def _lo(x):
    return F.avg_pool2d(x[:, None], 4)[:, 0]


def similarity(drr, img):
    """Mean NCC at full resolution and 4x downsampled (the coarse scale widens the capture range)."""
    return 0.5 * (ncc(drr, img) + ncc(_lo(drr), _lo(img))).mean()


def gradient_correlation(a, b):
    """Gradient correlation (Penney et al. 1998): mean NCC of the horizontal and vertical finite
    differences, per image (K,). Insensitive to smooth, low-frequency intensity changes such as
    scatter, which barely change the image gradients."""
    gc = lambda d: ncc(d(a), d(b))  # noqa: E731
    return 0.5 * (gc(lambda x: x[..., :, 1:] - x[..., :, :-1]) + gc(lambda x: x[..., 1:, :] - x[..., :-1, :]))


def grad_similarity(drr, img):
    """Gradient correlation at full resolution and 4x downsampled (same two scales as similarity)."""
    return 0.5 * (gradient_correlation(drr, img) + gradient_correlation(_lo(drr), _lo(img))).mean()


SIMILARITIES = {"ncc": similarity, "grad": grad_similarity}
