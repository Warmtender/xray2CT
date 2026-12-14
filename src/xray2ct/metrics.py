"""Volumetric evaluation: intensity fidelity (PSNR/SSIM) and bone geometry (Dice)."""

import numpy as np
import torch
from skimage.metrics import structural_similarity


def psnr(pred: torch.Tensor, gt: torch.Tensor) -> float:
    mse = torch.mean((pred - gt) ** 2).item()
    return float("inf") if mse == 0 else 10 * np.log10(gt.max().item() ** 2 / mse)


def ssim3d(pred: torch.Tensor, gt: torch.Tensor) -> float:
    g = gt.detach().cpu().numpy()
    return structural_similarity(pred.detach().cpu().numpy(), g, data_range=float(g.max() - g.min()))


def dice(pred: torch.Tensor, gt: torch.Tensor) -> float:
    inter = (pred & gt).sum().item()
    return 2 * inter / max(pred.sum().item() + gt.sum().item(), 1)


def evaluate(pred: torch.Tensor, gt: torch.Tensor, gt_bone: torch.Tensor, bone_thr: float) -> dict:
    pred, gt, gt_bone = pred.cpu(), gt.cpu(), gt_bone.cpu()
    return {
        "psnr": psnr(pred, gt),
        "ssim": ssim3d(pred, gt),
        "dice_bone_thr": dice(pred > bone_thr, gt > bone_thr),
        "dice_bone_labels": dice(pred > bone_thr, gt_bone),
    }
