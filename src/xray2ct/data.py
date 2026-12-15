"""Loading CT volumes (+ optional TotalSegmentator labelmaps) as DiffDRR subjects.

Density convention: linear attenuation relative to water, mu/mu_water = 1 + HU/1000, clipped
at 0. Unlike DiffDRR's default (per-volume min/max normalization), this is the same mapping for
every patient, which a population prior needs.
"""

from pathlib import Path

import pandas as pd
import torch
from diffdrr.data import load_example_ct, read
from torchio import LabelMap, ScalarImage, Subject

from .labels import structures_table

BONE_GROUPS = ("vertebrae", "ribs", "skeleton")
BONE_HU = 350.0  # DiffDRR's own soft-tissue / bone boundary


def hu_to_mu(hu: torch.Tensor) -> torch.Tensor:
    return (1.0 + hu.float() / 1000.0).clamp_min(0.0)


def _set_density(subject: Subject) -> Subject:
    subject.density.set_data(hu_to_mu(subject.volume.data))
    return subject


def load_subject(
    ct: str | Path | None = None,
    labelmap: str | Path | None = None,
    spacing: float = 4.0,
) -> Subject:
    """Load a CT as a DiffDRR subject.

    `ct` may be None (DiffDRR's bundled chest CT), a preprocessed `.pt` file from
    scripts/prepare_totalseg.py, or a NIfTI volume (resampled to isotropic `spacing` mm).
    """
    if ct is None:
        return _set_density(load_example_ct(resample_target=spacing))
    ct = Path(ct)
    if ct.suffix == ".pt":
        return load_processed(ct)
    return _set_density(read(ct, labelmap, resample_target=spacing))


def load_processed(path: str | Path) -> Subject:
    d = torch.load(path, weights_only=False)
    volume = ScalarImage(tensor=d["ct"][None].float(), affine=d["affine"].numpy())
    mask = LabelMap(tensor=d["labels"][None].long(), affine=d["affine"].numpy())
    subject = read(volume, mask, structures=structures_table(), fov=d["fov"], landmarks=d.get("landmarks", {}), sid=d["id"])
    return _set_density(subject)


def bone_labels(subject: Subject) -> list[int]:
    """Label ids of bony structures, if the subject carries a structures table."""
    structures = getattr(subject, "structures", None)
    if not isinstance(structures, pd.DataFrame):
        return []
    return structures.loc[structures["group"].isin(BONE_GROUPS), "id"].tolist()


def bone_density_threshold(subject: Subject) -> float:
    """Density corresponding to HU = BONE_HU, used to binarize volumes."""
    return hu_to_mu(torch.tensor(BONE_HU)).item()


def bone_mask(subject: Subject) -> torch.Tensor:
    """Ground-truth bone mask: grouped labels if present, else HU threshold."""
    ids = bone_labels(subject)
    if ids and subject.mask is not None:
        return torch.isin(subject.mask.data.squeeze(), torch.tensor(ids))
    return subject.volume.data.squeeze() > BONE_HU
