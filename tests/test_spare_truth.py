"""Regression tests for the SPARE ground truth (scripts/prepare_spare.py): tumor shift and setup
must recover known translations, also when the treatment-day volume is a small, low-contrast CBCT
(three bugs so far: vertebra aliasing, flat windows, float32 cancellation).

    uv run --with pytest pytest tests/test_spare_truth.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import prepare_spare as P  # noqa: E402


def phantom(shape, seed=0):
    rng = np.random.default_rng(seed)
    return (ndimage.gaussian_filter(rng.normal(size=shape).astype(np.float32), 2) * 3000 - 500)


def to_cbct(vol, scale):
    """Same anatomy on a narrower intensity range (CBCT-like), still around air."""
    return vol * scale - 950 * (1 - scale)


@pytest.mark.parametrize("scale", [1.0, 0.05])
def test_tumor_shift(scale):
    vol = phantom((120, 60, 120))
    aff = np.diag([1.0, 3.0, 1.0, 1.0])
    aff[:3, 3] = [-60, -90, -60]
    true = np.array([6.3, -4.7, 11.2])
    aff_gt = aff.copy()
    aff_gt[:3, 3] += true  # same content, moved by +true
    idx = np.argwhere(np.ones((10, 5, 10))) + [55, 28, 55]
    tumor = (aff @ np.c_[idx, np.ones(len(idx))].T).T[:, :3]
    shift, peak = P.tumor_shift(vol, aff, to_cbct(vol, scale), aff_gt, tumor)
    assert np.abs(shift - true).max() < 0.3
    assert peak > 0.95


@pytest.mark.parametrize("scale", [1.0, 0.05])
def test_setup_small_cbct(scale):
    vol = phantom((96, 96, 96), seed=1)
    aff = np.diag([4.0, 4, 4, 1])
    aff[:3, 3] = -4 * 95 / 2
    true = np.array([12.0, -17.0, 48.0])  # 48 mm SI: about two vertebral levels
    aff_gt = aff.copy()
    aff_gt[:3, 3] += true + 4 * np.array([10, 10, 15])
    cbct = to_cbct(vol[10:80, 10:80, 15:75], scale)  # truncated field of view
    T, ncc = P.bony_setup(vol, aff, cbct, aff_gt)
    assert np.abs(T[:3, 3] + true).max() < 1.0
    assert 0.9 < ncc <= 1.01


def test_ncc_map_ignores_flat_windows():
    import torch
    search = torch.full((30, 30, 30), -1000.0)
    search[10:25, 10:25, 10:25] = torch.from_numpy(phantom((15, 15, 15), seed=2))
    tpl = search[12:20, 12:20, 12:20].clone()
    m = P.ncc_map(search, tpl)
    assert m.max() <= 1.0 + 1e-4
    i = np.unravel_index(int(m.argmax()), m.shape)
    assert tuple(int(x) for x in i) == (12, 12, 12)
