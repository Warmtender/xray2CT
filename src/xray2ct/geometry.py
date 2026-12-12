"""C-arm acquisition geometry: poses of the X-ray source/detector around the patient."""

import torch
from diffdrr.pose import RigidTransform, convert

SDD = 1020.0  # source-to-detector distance (mm)
SOURCE_DISTANCE = 850.0  # source-to-isocenter distance (mm)


def arc_poses(n_views: int, arc_deg: float = 90.0, device="cpu") -> RigidTransform:
    """`n_views` poses spread over `arc_deg` around the cranio-caudal axis.

    With the defaults, 1 view = AP, 2 views = AP + lateral (the clinical biplanar setup).
    """
    if n_views == 1:
        angles = torch.zeros(1)
    else:
        angles = torch.deg2rad(torch.linspace(0.0, arc_deg, n_views))
    rot = torch.zeros(n_views, 3)
    rot[:, 0] = angles
    trans = torch.tensor([[0.0, SOURCE_DISTANCE, 0.0]]).expand(n_views, 3)
    return convert(rot.to(device), trans.to(device), parameterization="euler_angles", convention="ZXY")
