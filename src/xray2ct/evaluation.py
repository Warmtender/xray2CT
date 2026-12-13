"""Shared evaluation protocol, so that every method is scored identically.

Protocol: for each subject of a split, the K views at the nominal arc poses (no jitter, no
noise), metrics computed inside the scanned FOV, bone reference = grouped bone labels.
"""

import csv
from pathlib import Path

import numpy as np
import torch

from .data import bone_density_threshold
from .labels import GROUPS
from .metrics import evaluate

BONE_IDS = [i for i, (_, g, _) in GROUPS.items() if g in ("vertebrae", "ribs", "skeleton")]


def subject_metrics(pred: torch.Tensor, mu: torch.Tensor, fov: torch.Tensor, labels: torch.Tensor) -> dict:
    """pred, mu (N, N, N) densities; fov bool; labels uint8 grouped labelmap."""
    gt_bone = torch.isin(labels.cpu(), torch.tensor(BONE_IDS))
    return evaluate(pred * fov, mu * fov, gt_bone, bone_density_threshold(None))


def load_labels(data_root, sid) -> torch.Tensor:
    return torch.load(Path(data_root) / f"{sid}.pt", weights_only=False)["labels"]


def summarize(rows: list[dict]) -> dict:
    keys = [k for k in rows[0] if k != "id"]
    mean = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    std = {f"{k}_std": float(np.std([r[k] for r in rows])) for k in keys}
    return mean | std | {"n": len(rows)}


def write_rows(path, rows: list[dict]):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
