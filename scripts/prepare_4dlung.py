"""Preprocess TCIA 4D-Lung fan-beam 4D CTs (+ clinical contours) onto the phase-1 grid.

Input (as downloaded from IDC): <root>/<PatientID>/<StudyInstanceUID>/{CT_<uid>, RTSTRUCT_<uid>}/*.dcm,
one CT series per breathing phase (0-90 %) and one RTSTRUCT per phase (contours drawn on it).

For every session (patient + study) all phases are resampled onto ONE box: 96^3 voxels at 4 mm,
RAS, centered on the lungs of the reference phase (50 %, end of exhale; else the first one).
Phases of a session therefore share a frame, and the contours give the true breathing motion.
Per phase this writes <out>/<patient>_<date>_p<phase>.pt:
    ct      int16 (N, N, N)  HU, air outside the scan
    labels  uint8 (N, N, N)  1 lung, 2 heart, 4 trachea, 5 esophagus, 10 tumor, 11 spinal cord
    fov     bool  (N, N, N)  voxel inside the scan
    affine  float64 (4, 4)   voxel -> world (mm, RAS, scanner frame of the session)
    tumor_center  (3,) world mm (RAS), or None
and <out>/index.csv (one row per phase, with ROI names and volumes for QC).

    uv run python scripts/prepare_4dlung.py data/4dlung/4d_lung data/4dlung_processed --workers 8
"""

import argparse
import csv
import re
import sys
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk
import torch
from skimage.draw import polygon

sys.path.insert(0, str(Path(__file__).parent))
from prepare_totalseg import AIR_HU, output_grid, resample  # noqa: E402

ROIS = [  # (label, regex on the ROI name without the _cNN phase suffix), first match wins
    (10, r"^(tumou?r|gtv)"),
    (1, r"^(r|l)?lung"),
    (2, r"^heart"),
    (4, r"^trachea"),
    (5, r"^esophagus"),
    (11, r"^cord"),
]
PRIORITY = [1, 2, 4, 5, 11, 10]  # later overrides earlier (the tumor sits inside the lung)
LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])


def phase_of(desc: str):
    m = re.search(r"Gated, ([\d.]+)%", desc)
    return float(m.group(1)) if m else None


def read_ct(series_dir: Path):
    """HU array in (i, j, k) = sitk (x, y, z) order, and its voxel -> world LPS affine."""
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(reader.GetGDCMSeriesFileNames(str(series_dir)))
    img = reader.Execute()
    arr = sitk.GetArrayFromImage(img).transpose(2, 1, 0).astype(np.float32)  # (z,y,x) -> (x,y,z)
    aff = np.eye(4)
    aff[:3, :3] = np.array(img.GetDirection()).reshape(3, 3) * np.array(img.GetSpacing())
    aff[:3, 3] = img.GetOrigin()
    return arr, aff


def rasterize(rs: pydicom.Dataset, shape, aff_lps):
    """{roi name: bool mask (i, j, k)} from the closed planar contours of an RTSTRUCT."""
    inv = np.linalg.inv(aff_lps)
    names = {r.ROINumber: r.ROIName for r in rs.StructureSetROISequence}
    masks = {}
    for roi in rs.ROIContourSequence:
        name = names.get(roi.ReferencedROINumber, str(roi.ReferencedROINumber))
        m = np.zeros(shape, bool)
        for c in getattr(roi, "ContourSequence", []):
            pts = np.asarray(c.ContourData, float).reshape(-1, 3)
            if len(pts) < 3:
                continue
            vox = (inv @ np.c_[pts, np.ones(len(pts))].T)[:3].T
            k = int(round(vox[:, 2].mean()))
            if not 0 <= k < shape[2]:
                continue
            rr, cc = polygon(vox[:, 0], vox[:, 1], shape[:2])
            m[rr, cc, k] ^= True  # even-odd rule: nested contours make holes
        masks[name] = m
    return masks


def group_masks(masks):
    """Merge ROI masks into our label ids; return {label: mask} and the matched names."""
    out, used = {}, defaultdict(list)
    for name, m in masks.items():
        base = re.sub(r"_c\d+$", "", name.strip()).lower()
        for lab, rx in ROIS:
            if re.search(rx, base):
                out[lab] = out.get(lab, np.zeros_like(m)) | m
                used[lab].append(name)
                break
    return out, used


def process_session(session: dict, out_dir: Path, size: int, spacing: float) -> list[dict]:
    phases = sorted(session["phases"].items())
    ref = session["phases"].get(50.0) or phases[0][1]
    rows = []
    # Box center: lungs of the reference phase (scan center if no lung contour).
    arr, aff_lps = read_ct(ref["ct"])
    masks = rasterize(pydicom.dcmread(ref["rs"]), arr.shape, aff_lps) if ref.get("rs") else {}
    grouped, _ = group_masks(masks)
    aff = LPS_TO_RAS @ aff_lps
    if 1 in grouped and grouped[1].any():
        idx = np.argwhere(grouped[1])
        center_vox = (idx.min(0) + idx.max(0)) / 2
    else:
        center_vox = (np.array(arr.shape) - 1) / 2
    dst = output_grid((aff @ np.append(center_vox, 1))[:3], size, spacing)

    for phase, ph in phases:
        row = {"patient": session["patient"], "date": session["date"], "study": session["study"],
               "phase": phase, "ok": False, "file": ""}
        try:
            arr, aff_lps = read_ct(ph["ct"])
            aff = LPS_TO_RAS @ aff_lps
            src_spacing = np.linalg.norm(aff[:3, :3], axis=0)
            sigma = np.maximum(spacing / src_spacing - 1, 0) / 2  # anti-aliasing, in source voxels
            ct = resample(arr, aff, dst, size, order=1, cval=AIR_HU, sigma=sigma)
            fov = resample(np.ones(arr.shape, np.float32), aff, dst, size, order=0, cval=0) > 0.5
            labels = np.zeros((size,) * 3, np.uint8)
            used = {}
            if ph.get("rs"):
                grouped, used = group_masks(rasterize(pydicom.dcmread(ph["rs"]), arr.shape, aff_lps))
                soft = {lab: resample(m.astype(np.float32), aff, dst, size, order=1, cval=0, sigma=sigma)
                        for lab, m in grouped.items()}
                for lab in PRIORITY:
                    if lab in soft:
                        labels[soft[lab] > 0.5] = lab
            tumor = labels == 10
            center = None
            if tumor.any():
                center = (dst @ np.append(np.argwhere(tumor).mean(0), 1))[:3]
            name = f"{session['patient']}_{session['date']}_p{int(phase):02d}"
            torch.save({"ct": torch.from_numpy(np.round(ct).astype(np.int16)), "labels": torch.from_numpy(labels),
                        "fov": torch.from_numpy(fov), "affine": torch.from_numpy(dst),
                        "tumor_center": None if center is None else torch.tensor(center, dtype=torch.float32),
                        "id": name}, out_dir / f"{name}.pt")
            vox_cc = spacing ** 3 / 1000
            row.update(ok=True, file=f"{name}.pt", fov_frac=round(float(fov.mean()), 3),
                       tumor_cc=round(float(tumor.sum()) * vox_cc, 2),
                       lung_cc=round(float((labels == 1).sum()) * vox_cc, 1),
                       tumor_center=None if center is None else ";".join(f"{x:.1f}" for x in center),
                       tumor_in_fov=bool(center is not None and fov[tumor].all()),
                       rois=";".join(sorted(n for ns in used.values() for n in ns)))
        except Exception:
            row["error"] = traceback.format_exc(limit=2).replace("\n", " | ")
        rows.append(row)
    return rows


def discover(root: Path):
    """Sessions {(patient, study): {patient, study, date, phases: {phase: {ct, rs}}}}."""
    sessions, ct_by_uid = {}, {}
    for series in sorted(root.glob("*/*/*_*")):
        files = sorted(series.glob("*.dcm"))
        if not files:
            continue
        h = pydicom.dcmread(files[0], stop_before_pixels=True)
        key = (series.parts[-3], series.parts[-2])
        s = sessions.setdefault(key, {"patient": key[0], "study": key[1], "date": str(h.StudyDate), "phases": {}})
        if series.name.startswith("CT_"):
            ph = phase_of(str(h.SeriesDescription))
            if ph is not None:
                s["phases"].setdefault(ph, {})["ct"] = series
                ct_by_uid[str(h.SeriesInstanceUID)] = (key, ph)
    for rs_dir in sorted(root.glob("*/*/RTSTRUCT_*")):
        f = next(rs_dir.glob("*.dcm"), None)
        if f is None:
            continue
        h = pydicom.dcmread(f, stop_before_pixels=True)
        try:
            uid = str(h.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0]
                      .RTReferencedSeriesSequence[0].SeriesInstanceUID)
        except (AttributeError, IndexError):
            continue
        if uid in ct_by_uid:
            key, ph = ct_by_uid[uid]
            sessions[key]["phases"][ph]["rs"] = f
    return [s for s in sessions.values() if s["phases"]]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--size", type=int, default=96)
    p.add_argument("--spacing", type=float, default=4.0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, help="number of sessions (debugging)")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sessions = discover(args.root)[: args.limit]
    print(f"{len(sessions)} sessions, {sum(len(s['phases']) for s in sessions)} phases", flush=True)
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(process_session, s, args.out, args.size, args.spacing) for s in sessions]
        for i, f in enumerate(as_completed(futs), 1):
            rows += f.result()
            print(f"[{i}/{len(futs)}] sessions done", flush=True)
    rows.sort(key=lambda r: (r["patient"], r["date"], r["phase"]))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if r["ok"]]
    print(f"{len(ok)}/{len(rows)} phases ok, {sum(1 for r in ok if r.get('tumor_cc'))} with a tumor contour "
          f"-> {args.out / 'index.csv'}")


if __name__ == "__main__":
    main()
