"""Real cone-beam geometry (RTK Geometry.xml, as in the SPARE challenge) for DiffDRR rendering.

RTK stores, for every projection, a 3x4 matrix G mapping a point X of the patient frame (mm) to the
detector: w (u, v, 1)^T = G (X, 1)^T, with (u, v) in mm on the detector. From G alone we recover the
source (the null vector of G) and the ray through any detector point, so no angle or sign convention
of the scanner has to be re-implemented.

Patient frame (SPARE, IEC 61217): x to the patient's left, y inferior, z anterior. Our volumes are
RAS (x right, y anterior, z superior): ras = (-x, z, -y).

Rays are built in voxel coordinates of our grid and sent to DiffDRR through its own voxel->world
affine, so DiffDRR's frame conventions (orientation, centering) never matter.
"""

import xml.etree.ElementTree as ET

import torch
import torch.nn.functional as F

IEC_TO_RAS = torch.tensor([[-1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])  # ras = IEC_TO_RAS @ iec


def parse_geometry(path):
    """RTK ThreeDCircularProjectionGeometry XML -> dict of per-projection lists (angle in degrees,
    matrix 3x4) and the global SID / SDD / detector offsets when present."""
    root = ET.parse(path).getroot()

    def num(node, tag):
        e = node.find(tag)
        return float(e.text) if e is not None else None

    glob = {t: num(root, t) for t in ("SourceToIsocenterDistance", "SourceToDetectorDistance",
                                      "ProjectionOffsetX", "ProjectionOffsetY")}
    angles, mats, offx, offy = [], [], [], []
    for p in root.iter("Projection"):
        angles.append(num(p, "GantryAngle"))
        offx.append(num(p, "ProjectionOffsetX"))
        offy.append(num(p, "ProjectionOffsetY"))
        m = p.find("Matrix")
        mats.append(torch.tensor([float(v) for v in m.text.split()], dtype=torch.float64).view(3, 4))
    return glob | {"angles": angles, "matrices": mats, "offset_x": offx, "offset_y": offy}


def source_and_directions(G: torch.Tensor, u: torch.Tensor, v: torch.Tensor):
    """Source position (3,) and unit ray directions (P, 3), patient frame, for detector points (u, v) mm."""
    M, p = G[:, :3], G[:, 3]
    Minv = torch.linalg.inv(M)
    source = -Minv @ p
    d = (Minv @ torch.stack([u, v, torch.ones_like(u)]).to(G)).T
    d = d / d.norm(dim=-1, keepdim=True)
    # orient each direction from the source towards the detector: G maps points beyond the source
    # to w > 0, so pick the sign giving a positive w for source + d
    w = (G @ torch.cat([source[None] + d, torch.ones(len(d), 1, dtype=G.dtype)], 1).T)[2]
    return source, d * torch.sign(w)[:, None]


def detector_grid(nu, nv, spacing, bin_factor=1, origin=None):
    """Detector point coordinates (mm) of the centers of bin_factor x bin_factor pixel blocks.
    origin: (u0, v0) of the first pixel; default: detector centered on (0, 0) (RTK default)."""
    if origin is None:
        origin = (-(nu - 1) / 2 * spacing, -(nv - 1) / 2 * spacing)
    nb_u, nb_v = nu // bin_factor, nv // bin_factor
    cu = origin[0] + (torch.arange(nb_u, dtype=torch.float64) * bin_factor + (bin_factor - 1) / 2) * spacing
    cv = origin[1] + (torch.arange(nb_v, dtype=torch.float64) * bin_factor + (bin_factor - 1) / 2) * spacing
    vv, uu = torch.meshgrid(cv, cu, indexing="ij")
    return uu.flatten(), vv.flatten(), (nb_v, nb_u)


def bin_projection(proj: torch.Tensor, bin_factor: int) -> torch.Tensor:
    """(nv, nu) line-integral image -> (nv // b, nu // b), mean over b x b blocks."""
    if bin_factor == 1:
        return proj
    return F.avg_pool2d(proj[None, None].float(), bin_factor)[0, 0]


class RayProjector(torch.nn.Module):
    """Renders a volume on our grid along the rays of real projections. Same call as
    xray2ct.dataset.Projector: forward(mu (B, N, N, N), pose ignored) -> (B, K, H, W).

    drr: a DiffDRR DRR built on the template volume (its affine maps voxel indices to world).
    vox_from_ras: (4, 4) affine of our grid, RAS mm -> voxel indices (inverse of the .pt affine).
    views: list of (G (3, 4) patient IEC mm -> detector mm, u (P,), v (P,), (H, W)).
    """

    def __init__(self, drr, vox_from_ras: torch.Tensor, views, far_mm=3000.0):
        super().__init__()
        self.drr = drr
        sources, targets, self.shapes = [], [], []
        A = vox_from_ras.double()
        to_vox = lambda iec: (A[:3, :3] @ (IEC_TO_RAS.double() @ iec.T) + A[:3, 3:]).T  # noqa: E731
        for G, u, v, shape in views:
            s, d = source_and_directions(G.double(), u, v)
            sources.append(to_vox(s[None]))
            targets.append(to_vox(s[None] + far_mm * d))
            self.shapes.append(shape)
        dev = drr.density.device
        world = lambda x: drr.affine(x[None].float().to(dev))[0]  # noqa: E731  voxel -> DiffDRR world
        self.register_buffer("source", torch.stack([world(s) for s in sources]))  # (K, 1, 3)
        self.register_buffer("target", torch.stack([world(t) for t in targets]))  # (K, P, 3)
        self.n_views = len(views)

    def forward(self, mu: torch.Tensor, pose=None) -> torch.Tensor:
        out = []
        for i in range(mu.shape[0]):
            imgs = [self.drr.render(mu[i], self.source[k:k + 1], self.target[k:k + 1])[0, 0].view(*self.shapes[k])
                    for k in range(self.n_views)]
            out.append(torch.stack(imgs))
        return torch.stack(out)
