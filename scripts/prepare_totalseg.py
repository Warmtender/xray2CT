"""Preprocess TotalSegmentator v2 into fixed-size thoracic volumes.

For each subject whose scan covers the full thorax (T1..T12 present, lungs not cut at the
top/bottom of the scan) this writes `<out>/<id>.pt` with:
    ct        int16 (N, N, N)   HU, RAS, isotropic `spacing` mm, air (-1024) outside the scan
    labels    uint8 (N, N, N)   grouped classes, see xray2ct.labels.GROUPS
    fov       bool  (N, N, N)   voxel lies inside the original scan
    affine    float64 (4, 4)    voxel -> world (mm, RAS)
    landmarks dict[str, (3,)]   centroids (world mm) of the thoracic vertebrae T1..T12
and an `index.csv` with QC flags, metadata and the official TotalSegmentator split.

Resampling 1.5 mm -> 4 mm low-pass filters first (anti-aliasing), and labels are resampled
softly (per-class partial volume, then argmax) so that thin structures such as ribs survive.

Usage:
    uv run python scripts/prepare_totalseg.py data/v201 data/processed --workers 8
"""

import argparse
import csv
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage

from xray2ct.labels import GROUPS, THORACIC_VERTEBRAE, group_of

AIR_HU = -1024


def load_ras(path: Path):
    img = nib.as_closest_canonical(nib.load(path))
    return np.asarray(img.dataobj), img.affine


def output_grid(center_world, size: int, spacing: float):
    """Affine of an axis-aligned RAS box of size^3 voxels centered on center_world."""
    affine = np.diag([spacing, spacing, spacing, 1.0])
    affine[:3, 3] = np.asarray(center_world) - spacing * (size - 1) / 2
    return affine


def resample(volume, src_affine, dst_affine, size, order, cval, sigma=None):
    """Sample `volume` (given on src_affine) on the dst grid, with optional pre-smoothing."""
    if sigma is not None:
        volume = ndimage.gaussian_filter(volume.astype(np.float32), sigma)
    vox = np.linalg.inv(src_affine) @ dst_affine  # dst voxel -> src voxel
    return ndimage.affine_transform(
        volume, vox[:3, :3], offset=vox[:3, 3], output_shape=(size,) * 3,
        order=order, cval=cval, mode="constant",
    )


def process(subject_dir: Path, out_dir: Path, size: int, spacing: float) -> dict:
    sid = subject_dir.name
    row = {"id": sid, "ok": False}
    seg_dir = subject_dir / "segmentations"

    ct, affine = load_ras(subject_dir / "ct.nii.gz")
    src_spacing = np.sqrt((affine[:3, :3] ** 2).sum(0))

    # --- QC: full thorax coverage --------------------------------------------------
    # (masks are loaded one at a time: whole-body scans reach ~1e8 voxels)
    roi = np.zeros(ct.shape, bool)  # lungs + thoracic spine
    landmarks = {}
    for name in THORACIC_VERTEBRAE:
        m = load_ras(seg_dir / f"{name}.nii.gz")[0].astype(bool)
        if m.any():
            roi |= m
            c = np.argwhere(m).mean(0)
            landmarks[name] = torch.tensor((affine @ np.append(c, 1))[:3], dtype=torch.float32)
    lungs = np.zeros(ct.shape, bool)
    for p in seg_dir.glob("lung_*.nii.gz"):
        lungs |= load_ras(p)[0].astype(bool)
    zs = np.nonzero(lungs.any((0, 1)))[0]
    row["n_thoracic_vertebrae"] = len(landmarks)
    row["lung_cut"] = bool(len(zs) == 0 or zs[0] == 0 or zs[-1] == ct.shape[2] - 1)
    if len(landmarks) < 12 or row["lung_cut"]:
        row["reason"] = "incomplete thorax"
        return row

    # --- crop box: centered on the lungs + thoracic spine ------------------------
    roi |= lungs
    del lungs
    idx = np.argwhere(roi)
    del roi
    center_vox = (idx.min(0) + idx.max(0)) / 2
    center_world = (affine @ np.append(center_vox, 1))[:3]
    extent_mm = (idx.max(0) - idx.min(0) + 1) * src_spacing
    row["roi_extent_mm"] = "x".join(f"{e:.0f}" for e in extent_mm)
    row["roi_clipped"] = bool((extent_mm > size * spacing).any())
    dst_affine = output_grid(center_world, size, spacing)

    # --- CT: anti-aliased linear resampling ------------------------------------------
    sigma = np.maximum(spacing / src_spacing - 1, 0) / 2
    ct_out = resample(np.clip(ct, AIR_HU, 3071), affine, dst_affine, size, 1, AIR_HU, sigma)
    fov = resample(np.ones(ct.shape, np.float32), affine, dst_affine, size, 1, 0.0) > 0.5

    # --- labels: soft per-class resampling, argmax -------------------------------
    files = {gid: [] for gid in GROUPS}
    for p in seg_dir.glob("*.nii.gz"):
        gid = group_of(p.name.removesuffix(".nii.gz"))
        if gid is not None:
            files[gid].append(p)
    probs = [np.full((size,) * 3, 0.5, np.float32)]  # background wins below 50 % coverage
    for gid in sorted(GROUPS):
        mask = np.zeros(ct.shape, bool)
        for p in files[gid]:
            mask |= load_ras(p)[0].astype(bool)
        probs.append(resample(mask, affine, dst_affine, size, 1, 0.0, sigma))
        del mask
    labels = np.argmax(np.stack(probs), 0).astype(np.uint8)  # index == group id

    torch.save(
        {
            "ct": torch.from_numpy(np.rint(ct_out).astype(np.int16)),
            "labels": torch.from_numpy(labels),
            "fov": torch.from_numpy(fov),
            "affine": torch.from_numpy(dst_affine),
            "landmarks": landmarks,
            "id": sid,
        },
        out_dir / f"{sid}.pt",
    )
    row["fov_fraction"] = round(float(fov.mean()), 3)
    row["ok"] = True
    return row


def read_meta(root: Path) -> dict:
    with open(root / "meta.csv", encoding="utf-8-sig") as f:
        return {r["image_id"]: r for r in csv.DictReader(f, delimiter=";")}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path, help="extracted dataset (contains meta.csv and s*/)")
    p.add_argument("out", type=Path)
    p.add_argument("--size", type=int, default=96, help="output voxels per side")
    p.add_argument("--spacing", type=float, default=4.0, help="output voxel size, mm")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, help="only the first N subjects (debugging)")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    meta = read_meta(args.root)
    subjects = sorted(d for d in args.root.glob("s*") if (d / "ct.nii.gz").exists())[: args.limit]
    print(f"{len(subjects)} subjects, box {args.size}^3 x {args.spacing} mm = {args.size * args.spacing:.0f} mm")

    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(process, d, args.out, args.size, args.spacing): d for d in subjects}
        for i, fut in enumerate(as_completed(futures), 1):
            d = futures[fut]
            try:
                row = fut.result()
            except Exception:
                row = {"id": d.name, "ok": False, "reason": traceback.format_exc(limit=1).strip()[-200:]}
            m = meta.get(row["id"], {})
            row |= {k: m.get(k, "") for k in ("split", "study_type", "age", "gender", "pathology")}
            rows.append(row)
            print(f"[{i}/{len(subjects)}] {row['id']}: {'ok' if row['ok'] else row.get('reason')}", flush=True)

    rows.sort(key=lambda r: r["id"])
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k != "id", k != "ok", k != "split", k))
    with open(args.out / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if r["ok"]]
    by_split = {s: sum(r["split"] == s for r in ok) for s in ("train", "val", "test")}
    print(f"kept {len(ok)}/{len(rows)} subjects: {by_split} -> {args.out / 'index.csv'}")


if __name__ == "__main__":
    main()
