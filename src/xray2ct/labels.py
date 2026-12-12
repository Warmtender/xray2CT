"""Grouping of TotalSegmentator's 117 structures into a few thoracic classes."""

import re

import pandas as pd

# id -> (name, group, regex on TotalSegmentator file stems). Later ids win on overlap.
# `group` reuses names from data.BONE_GROUPS ("vertebrae", "ribs", "skeleton") for bone classes.
GROUPS = {
    1: ("lung", "organs", r"lung_.*"),
    2: ("heart", "cardiac", r"heart|atrial_appendage_left"),
    3: ("great_vessels", "cardiac", r"aorta|pulmonary_vein|superior_vena_cava|inferior_vena_cava"
        r"|brachiocephalic_.*|subclavian_artery_.*|common_carotid_artery_.*"),
    4: ("airway", "organs", r"trachea"),
    5: ("esophagus", "organs", r"esophagus"),
    6: ("liver", "organs", r"liver"),
    7: ("other_bone", "skeleton", r"sternum|clavicula_.*|scapula_.*|humerus_.*"),
    8: ("ribs", "ribs", r"rib_(left|right)_\d+"),
    9: ("vertebrae", "vertebrae", r"vertebrae_.*|sacrum"),
}

THORACIC_VERTEBRAE = [f"vertebrae_T{i}" for i in range(1, 13)]


def group_of(stem: str) -> int | None:
    for gid, (_, _, pattern) in GROUPS.items():
        if re.fullmatch(pattern, stem):
            return gid
    return None


def structures_table() -> pd.DataFrame:
    """Same layout as DiffDRR's structures.csv (group, structure, id)."""
    return pd.DataFrame(
        [{"group": g, "structure": n, "id": i} for i, (n, g, _) in GROUPS.items()]
    )
