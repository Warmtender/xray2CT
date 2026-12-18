"""SPARE challenge data (Shieh et al., Med Phys 2019): MHA volumes, raw projections, view selection.

Frames. SPARE volumes and Geometry.xml share one patient frame (IEC 61217: x to the patient's left,
y inferior, z anterior; the isocenter is the origin). Our volumes are RAS; rtk.IEC_TO_RAS maps one
to the other. Projections: float32, no header, line integrals (-log I/I0), row-major (nv, nu).
"""

from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

from .rtk import IEC_TO_RAS, detector_grid, parse_geometry

IEC_TO_RAS_4 = np.eye(4)
IEC_TO_RAS_4[:3, :3] = IEC_TO_RAS.numpy()

# Monte Carlo datasets (README_DataInfo.txt): 512 x 384 pixels of 0.776 mm, SID 1000, SDD 1500,
# half-fan (lateral detector offset 148 mm, already inside the RTK matrices).
MC_DETECTOR = {"nu": 512, "nv": 384, "spacing": 0.776, "bin_factor": 4}
# Clinical datasets (SPARE paper, Table 1): Varian half-fan, Elekta full-fan (SDD 1536 in the XML).
VARIAN_DETECTOR = {"nu": 1024, "nv": 768, "spacing": 0.388, "bin_factor": 8}
ELEKTA_DETECTOR = {"nu": 512, "nv": 512, "spacing": 0.8, "bin_factor": 4}
DETECTORS = {"MC": MC_DETECTOR, "CV": VARIAN_DETECTOR, "CE": ELEKTA_DETECTOR}


def detector_for(scan_name: str) -> dict:
    """Detector of a scan from its SPARE name prefix (MC_, CV_, CE_)."""
    return DETECTORS[scan_name.split("_")[0]]


def read_mha(path):
    """Volume as an (x, y, z) array and its index -> patient (IEC) mm affine."""
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img).transpose(2, 1, 0)  # sitk is (z, y, x)
    aff = np.eye(4)
    aff[:3, :3] = np.array(img.GetDirection()).reshape(3, 3) * np.array(img.GetSpacing())
    aff[:3, 3] = img.GetOrigin()
    return arr, aff


def read_mha_ras(path):
    """Volume and its index -> RAS mm affine."""
    arr, aff = read_mha(path)
    return arr, IEC_TO_RAS_4 @ aff


def read_projection(path, nu, nv):
    return np.fromfile(path, dtype="<f4").reshape(nv, nu)


class Scan:
    """One SPARE cone-beam scan: geometry, respiratory bins, projections on demand."""

    def __init__(self, scan_dir, detector=None):
        self.dir = Path(scan_dir)
        self.det = detector or detector_for(self.dir.name)
        self.geom = parse_geometry(self.dir / "Proj" / "Geometry.xml")
        self.bins = np.array([int(float(x)) for x in (self.dir / "Proj" / "RespBin.csv").read_text().split()])
        self.angles = np.array(self.geom["angles"])
        first = next((self.dir / "Proj").glob("Proj_*.bin"), None)
        if first is not None and first.stat().st_size != 4 * self.det["nu"] * self.det["nv"]:
            # Varian P3-P5: 1006 x 750 pixels (README: 1008 x 752; the files hold 754500 floats)
            n = first.stat().st_size // 4
            alt = {1006 * 750: (1006, 750)}
            if n not in alt:
                raise ValueError(f"{first}: {n} pixels, detector {self.det['nu']} x {self.det['nv']} expected")
            self.det = self.det | {"nu": alt[n][0], "nv": alt[n][1]}
        assert len(self.bins) == len(self.angles), (len(self.bins), len(self.angles))

    def __len__(self):
        return len(self.angles)

    def projection(self, k):
        """Projection k (0-indexed; file Proj_{k+1:05d}.bin) as an (nv, nu) float32 array."""
        return read_projection(self.dir / "Proj" / f"Proj_{k + 1:05d}.bin", self.det["nu"], self.det["nv"])

    def detector_points(self, bin_factor=1, flip_u=False, flip_v=False, origin=None):
        """Detector (u, v) mm of the pixel-block centers, in image row-major order, and the image shape.
        flip_u / flip_v: the first image column / row is at the largest u / v."""
        uu, vv, shape = detector_grid(self.det["nu"], self.det["nv"], self.det["spacing"], bin_factor, origin)
        if flip_u:
            uu = -uu if origin is None else uu.max() + uu.min() - uu
        if flip_v:
            vv = -vv if origin is None else vv.max() + vv.min() - vv
        return uu, vv, shape

    def project_point(self, k, iec_xyz):
        """Detector (u, v) mm of a patient point (IEC mm) in projection k."""
        w = self.geom["matrices"][k] @ torch.tensor([*iec_xyz, 1.0], dtype=torch.float64)
        return (w[:2] / w[2]).tolist()

    def view(self, k, bin_factor=4, flip_u=False, flip_v=False, origin=None):
        """(G, u, v, shape) for rtk.RayProjector and the binned image (H, W) tensor."""
        from .rtk import bin_projection
        u, v, shape = self.detector_points(bin_factor, flip_u, flip_v, origin)
        img = bin_projection(torch.from_numpy(self.projection(k).copy()), bin_factor)
        return (self.geom["matrices"][k], u, v, shape), img


def select_sets(scan: Scan, target_bin: int, starts_deg, n_views=2, arc_deg=90.0, visible=None, tol_deg=10.0):
    """Sets of n_views projections of one respiratory bin spread over arc_deg, one set per start
    angle: first view = first projection of the bin at or after the start, view j = the projection of
    the bin closest to first + j * arc / (n_views - 1). Sets with a view more than tol_deg off, or a
    repeated projection, are skipped."""
    if n_views == 2:
        return select_pairs(scan, target_bin, starts_deg, arc_deg, visible)
    idx = np.nonzero(scan.bins == target_bin)[0]
    if visible is not None:
        idx = np.array([k for k in idx if visible(k)], dtype=int)
    if len(idx) < n_views:
        return []
    ang = scan.angles[idx] % 360
    sets = []
    for s in starts_deg:
        i1 = int(np.argmin((ang - s) % 360))
        chosen = [i1]
        for j in range(1, n_views):
            gap = np.abs(((ang - ang[i1] - j * arc_deg / (n_views - 1)) + 180) % 360 - 180)
            i = int(np.argmin(gap))
            if gap[i] > tol_deg or i in chosen:
                break
            chosen.append(i)
        if len(chosen) == n_views:
            sets.append(tuple(int(idx[i]) for i in chosen))
    return sets


def select_pairs(scan: Scan, target_bin: int, starts_deg, sep_deg=90.0, visible=None):
    """Projection pairs of one respiratory bin, about sep_deg apart, one pair per start angle.

    First view: the first projection of the bin at or after the start angle (that passes `visible`,
    a predicate on the projection index); second view: the projection of the bin, passing `visible`,
    whose angle is closest to first + sep_deg. Returns [(k1, k2)], skipping starts with no match.
    """
    idx = np.nonzero(scan.bins == target_bin)[0]
    if visible is not None:
        idx = np.array([k for k in idx if visible(k)], dtype=int)
    ang = scan.angles[idx] % 360
    pairs = []
    for s in starts_deg:
        after = (ang - s) % 360
        if len(idx) < 2:
            break
        i1 = int(np.argmin(after))
        gap = np.abs(((ang - ang[i1] - sep_deg) + 180) % 360 - 180)
        gap[i1] = np.inf
        i2 = int(np.argmin(gap))
        if gap[i2] <= 10:
            pairs.append((int(idx[i1]), int(idx[i2])))
    return pairs
