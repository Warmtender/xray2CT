"""Loading CT volumes (+ optional TotalSegmentator labelmaps) as DiffDRR subjects."""

from pathlib import Path

import pandas as pd
import torch
from diffdrr.data import load_example_ct, read
from torchio import Subject

BONE_GROUPS = ("vertebrae", "ribs", "skeleton")
BONE_HU = 350.0  # DiffDRR's own soft-tissue / bone boundary


def load_subject(
    ct: str | Path | None = None,
    labelmap: str | Path | None = None,
    spacing: float = 4.0,
) -> Subject:
    """CT resampled to isotropic `spacing` mm. `ct=None` uses DiffDRR's bundled chest CT."""
    if ct is None:
        return load_example_ct(resample_target=spacing)
    return read(ct, labelmap, resample_target=spacing)


def bone_labels(subject: Subject) -> list[int]:
    """Label ids of bony structures, if the subject carries a TotalSegmentator table."""
    structures = getattr(subject, "structures", None)
    if not isinstance(structures, pd.DataFrame):
        return []
    return structures.loc[structures["group"].isin(BONE_GROUPS), "id"].tolist()


def bone_density_threshold(subject: Subject) -> float:
    """Normalized density corresponding to HU = BONE_HU, used to binarize volumes."""
    hu = subject.volume.data.squeeze()
    density = subject.density.data.squeeze()
    bone = hu > BONE_HU
    return density[bone].min().item() if bone.any() else 0.5


def bone_mask(subject: Subject) -> torch.Tensor:
    """Ground-truth bone mask: TotalSegmentator labels if present, else HU threshold."""
    ids = bone_labels(subject)
    if ids and subject.mask is not None:
        return torch.isin(subject.mask.data.squeeze(), torch.tensor(ids))
    return subject.volume.data.squeeze() > BONE_HU
