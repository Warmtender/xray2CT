"""In-memory bank of preprocessed CTs, and on-the-fly DRR simulation on the GPU.

All preprocessed volumes share the same grid (N^3 voxels, same spacing, centered on the
world origin by DiffDRR), so a single DRR module built from one subject renders them all.
"""

import csv
import math
from pathlib import Path

import torch
from diffdrr.drr import DRR
from diffdrr.pose import convert
from tqdm import tqdm

from .data import hu_to_mu, load_processed
from .geometry import SDD, SOURCE_DISTANCE


class CTBank:
    """All subjects of one split as GPU tensors: mu (B, N, N, N) float16, fov bool."""

    def __init__(self, root: str | Path, split: str, device="cpu", limit: int | None = None):
        root = Path(root)
        with open(root / "index.csv") as f:
            rows = [r for r in csv.DictReader(f) if r["ok"] == "True" and r["split"] == split]
        self.ids = [r["id"] for r in rows][:limit]
        if not self.ids:
            raise ValueError(f"no subjects for split {split!r} in {root}")
        cts, fovs = [], []
        for sid in tqdm(self.ids, desc=f"load {split}", mininterval=5):
            d = torch.load(root / f"{sid}.pt", weights_only=False)
            cts.append(d["ct"])
            fovs.append(d["fov"])
        self.mu = hu_to_mu(torch.stack(cts)).half().to(device)
        self.fov = torch.stack(fovs).to(device)
        self.template = root / f"{self.ids[0]}.pt"

    def __len__(self):
        return len(self.ids)

    def sample(self, batch_size: int, generator=None):
        idx = torch.randint(len(self), (batch_size,), generator=generator)
        return idx, self.mu[idx.to(self.mu.device)].float(), self.fov[idx.to(self.fov.device)]


class Projector(torch.nn.Module):
    """Renders K views of a batch of volumes, with optional pose jitter."""

    def __init__(self, template: str | Path, n_views=2, arc_deg=90.0, det_size=128, det_spacing=3.0):
        super().__init__()
        self.drr = DRR(load_processed(template), sdd=SDD, height=det_size, delx=det_spacing)
        self.n_views, self.arc = n_views, arc_deg

    def nominal_params(self, batch_size: int):
        """Nominal pose parameters: Euler angles (B, K, 3) in radians (ZXY), translations (B, K, 3) in mm."""
        device = self.drr.device
        k = self.n_views
        base = torch.linspace(0.0, math.radians(self.arc), k, device=device) if k > 1 else torch.zeros(1, device=device)
        rot = torch.zeros(batch_size, k, 3, device=device)
        rot[..., 0] = base
        trans = torch.zeros(batch_size, k, 3, device=device)
        trans[..., 1] = SOURCE_DISTANCE
        return rot, trans

    @staticmethod
    def to_pose(rot: torch.Tensor, trans: torch.Tensor):
        """Pose parameters (..., 3), (..., 3) -> DiffDRR rigid transform with one entry per view."""
        return convert(rot.reshape(-1, 3), trans.reshape(-1, 3), parameterization="euler_angles", convention="ZXY")

    def poses(self, batch_size: int, rot_jitter_deg=0.0, trans_jitter_mm=0.0):
        """(B*K) poses: views spread over the arc, each perturbed independently."""
        rot, trans = self.nominal_params(batch_size)
        rot = rot + math.radians(rot_jitter_deg) * torch.randn_like(rot)
        trans = trans + trans_jitter_mm * torch.randn_like(trans)
        return self.to_pose(rot, trans)

    def forward(self, mu: torch.Tensor, pose) -> torch.Tensor:
        """mu (B, N, N, N), pose with B*K entries -> images (B, K, H, W)."""
        b, k = mu.shape[0], self.n_views
        source, target = self.drr.detector(pose, None)
        imgs = []
        for i in range(b):
            sl = slice(i * k, (i + 1) * k)
            img = self.drr.render(mu[i], source[sl], target[sl])
            imgs.append(self.drr.reshape_transform(img, batch_size=k)[:, 0])
        return torch.stack(imgs)

    def project_points(self, pose, pts: torch.Tensor) -> torch.Tensor:
        """World points (B*K, P, 3) -> detector coords in [-1, 1] (grid_sample convention)."""
        uv = self.drr.perspective_projection(pose, pts)
        det = self.drr.detector
        return torch.stack([2 * uv[..., 0] / det.width - 1, 2 * uv[..., 1] / det.height - 1], -1)

    def voxel_centers(self, size: int) -> torch.Tensor:
        """World coordinates (size^3, 3) of the centers of a size^3 grid covering the volume."""
        n = self.drr.density.shape[0]
        idx = (torch.arange(size, device=self.drr.device) + 0.5) * (n / size) - 0.5
        grid = torch.stack(torch.meshgrid(idx, idx, idx, indexing="ij"), -1).view(1, -1, 3)
        return self.drr.affine(grid)[0]
