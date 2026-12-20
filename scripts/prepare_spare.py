"""SPARE Monte Carlo datasets -> planning CTs, real projection pairs and tumor ground truth.

For each patient: the planning CT = one phase (--plan-bin) of the prior 4D-CT, on our RAS grid
centered on the isocenter, tumor = ITV voxels denser than lung (HU > -400). For each scan (NS: no
scatter, SC: scatter) and treatment-day bin: the ground-truth volume of that bin (the 4D-CT the
projections were simulated from), the true tumor shift, and pairs of real projections ~90 deg apart
acquired in that bin.

True tumor shift (fixed before any registration result was seen): translation t of a box
(tumor bounding box + 10 mm) maximizing the NCC between the planning CT and the ground-truth volume,
on 1 mm grids: exhaustive at 2 mm over +-40 mm, then 1 mm, then parabolic sub-voxel fit per axis.

    python scripts/prepare_spare.py data/SPARE/extracted/MonteCarloDatasets data/SPARE/extracted_gt/MonteCarloDatasets \
        data/spare_processed
"""

import argparse
import csv
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
from prepare_totalseg import output_grid, resample  # noqa: E402

from xray2ct.deform import TUMOR  # noqa: E402
from xray2ct.rtk import IEC_TO_RAS  # noqa: E402
from xray2ct.spare import Scan, read_mha_ras, select_sets  # noqa: E402

TUMOR_HU = -400.0


def to_grid(arr, aff, dst, size, spacing, order=1, cval=-1000.0):
    src_sp = np.linalg.norm(aff[:3, :3], axis=0)
    sigma = np.maximum(spacing / src_sp - 1, 0) / 2 if order else None
    return resample(arr.astype(np.float32), aff, dst, size, order=order, cval=cval, sigma=sigma)


def mu_to_hu(arr):
    """Attenuation volume -> HU, water = median of the soft-tissue voxels (> half the 99th percentile)."""
    arr = arr.astype(np.float32)
    if arr.min() < -100:  # already HU
        return arr
    soft = arr[arr > 0.5 * np.percentile(arr, 99)]
    return 1000 * (arr / np.median(soft) - 1)


def box_grid(lo, hi, step):
    """Affine of an axis-aligned RAS grid covering [lo, hi] (mm) at `step` mm, and its shape."""
    n = np.ceil((np.asarray(hi) - lo) / step).astype(int) + 1
    aff = np.diag([step, step, step, 1.0])
    aff[:3, 3] = lo
    return aff, tuple(int(x) for x in n)


def sample(arr, aff, dst, shape, cval=-1000.0):
    vox = np.linalg.inv(aff) @ dst
    return ndimage.affine_transform(arr, vox[:3, :3], offset=vox[:3, 3], output_shape=shape, order=1,
                                    cval=cval, mode="constant").astype(np.float32)


def ncc_map(search, tpl, min_var_frac=0.05):
    """NCC of tpl at every valid position in search (both 3D float tensors) -> (output volume).
    Windows whose variance is below min_var_frac of the 90th percentile of window variances (flat
    regions, e.g. outside the CBCT volume) get -1: there the normalization divides by ~0 and the NCC explodes.
    The threshold is relative to the search volume itself: CBCT and CT intensity ranges differ.

    float64 FFT correlation on centered data: the window variance is a difference of two sums of
    ~n * mean^2, and in float32 a low-contrast CBCT window's variance vanished in the rounding
    (n ~ 1e6 voxels); torch's float64 conv3d on CPU needs a huge unfolded buffer, FFT does not."""
    from scipy.signal import fftconvolve
    tp = np.asarray(tpl, dtype=np.float64)
    sr = np.asarray(search, dtype=np.float64)
    sr = sr - sr.mean()
    t = tp - tp.mean()
    t = t / (np.linalg.norm(t) + 1e-12)
    corr = lambda a, k: fftconvolve(a, k[::-1, ::-1, ::-1], mode="valid")  # noqa: E731
    ones = np.ones_like(tp)
    n = tp.size
    num = corr(sr, t)
    s1 = corr(sr, ones)
    s2 = corr(sr * sr, ones)
    var = s2 - s1 * s1 / n
    ok = var > min_var_frac * np.percentile(var, 90)
    out = np.where(ok, num / np.sqrt(np.clip(var, 1e-12, None)), -1.0)
    return torch.from_numpy(out.astype(np.float32))


def tumor_shift(plan_hu, plan_aff, gt_hu, gt_aff, tumor_ras, margin=10.0, search=40.0, init=None):
    """True tumor translation (RAS mm) from the planning CT to the ground truth, and the peak NCC."""
    lo, hi = tumor_ras.min(0) - margin, tumor_ras.max(0) + margin
    best = np.zeros(3) if init is None else np.asarray(init, float)
    gt_med = np.median(gt_hu[::4, ::4, ::4])
    for step, rng in ((2.0, search), (1.0, 3.0)):
        t_aff, t_shape = box_grid(lo, hi, step)
        tpl = torch.from_numpy(sample(plan_hu, plan_aff, t_aff, t_shape))
        s_aff = t_aff.copy()
        s_aff[:3, 3] = lo + best - rng
        r = int(round(rng / step))
        s_shape = tuple(n + 2 * r for n in t_shape)
        # outside the day's volume: its median, not air, so its edge is not a strong fake structure
        srch = torch.from_numpy(sample(gt_hu, gt_aff, s_aff, s_shape, cval=float(gt_med)))
        m = ncc_map(srch, tpl)  # (2r+1)^3, index i <-> shift best - rng + i * step
        i = np.unravel_index(int(m.argmax()), m.shape)
        sub = np.zeros(3)
        for a in range(3):  # parabolic refinement along each axis
            if 0 < i[a] < m.shape[a] - 1:
                idx = list(i)
                idx[a] -= 1
                ym = m[tuple(idx)].item()
                idx[a] += 2
                yp = m[tuple(idx)].item()
                y0 = m[i].item()
                d = ym - 2 * y0 + yp
                sub[a] = 0.5 * (ym - yp) / d if d < 0 else 0.0
        peak = m[i].item()
        best = best - rng + (np.array(i) + (sub if step == 1.0 else 0)) * step
    return best, peak


def tumor_mask(itv, hu):
    """ITV voxels denser than lung, largest component (the tumor at this phase)."""
    m = itv & (hu > TUMOR_HU)
    lab, n = ndimage.label(m)
    if n > 1:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    return m


def detector_rows(scan, bin_factor, si_half_mm, depth_mm=250.0, margin_mm=5.0):
    """Binned detector rows whose rays stay inside the CT's superior-inferior extent within
    depth_mm of the isocenter (the prior CT is short: rays at the top and bottom leave it)."""
    det = scan.det
    nb_v = det["nv"] // bin_factor
    v = (-(det["nv"] - 1) / 2 + np.arange(nb_v) * bin_factor + (bin_factor - 1) / 2) * det["spacing"]
    sid = 1000.0
    sdd = scan.geom["SourceToDetectorDistance"] or 1500.0
    v_max = (si_half_mm - margin_mm) * sdd / (sid + depth_mm)
    return np.abs(v) <= v_max


def save_plan(name, plan_hu, plan_aff, tumor_hi, dst, out, args):
    ct = to_grid(plan_hu, plan_aff, dst, args.size, args.spacing)
    tum = to_grid(tumor_hi.astype(np.float32), plan_aff, dst, args.size, args.spacing, cval=0.0) > 0.5
    fov = resample(np.ones(plan_hu.shape, np.float32), plan_aff, dst, args.size, order=0, cval=0) > 0.5
    labels = np.zeros(ct.shape, np.uint8)
    labels[tum] = TUMOR
    torch.save({"ct": torch.from_numpy(np.round(ct).astype(np.int16)), "labels": torch.from_numpy(labels),
                "fov": torch.from_numpy(fov), "affine": torch.from_numpy(dst), "id": name}, out / f"{name}.pt")
    return name, tum


def bony_setup(plan_hu, plan_aff, gt_hu, gt_aff, half=75.0, search=60.0, margin=20.0):
    """Translation T (4x4, RAS mm) aligning the planning CT on the anatomy of the treatment-day
    volume, as image-guided setup with a translational couch does: plan affine T^-1 @ plan_aff puts
    the plan in the treatment frame.

    Whole anatomy, not bones only: the spine is periodic (a vertebra every 25-30 mm) and bone-only
    matching locked onto the wrong level on clinical CBCTs; lungs, heart and diaphragm remove the
    ambiguity. Compared region: +-half mm around the isocenter, inside the CBCT volume minus margin
    (its reconstructed field of view is small); NCC search as tumor_shift (2 mm, then 1 mm)."""
    clip = lambda hu: np.clip(hu, -1000.0, 1000.0).astype(np.float32)  # noqa: E731
    ext = np.c_[gt_aff[:3, :3] @ np.zeros(3), gt_aff[:3, :3] @ (np.array(gt_hu.shape) - 1.0)].T + gt_aff[:3, 3]
    lo = np.maximum(ext.min(0) + margin, -half)
    hi = np.minimum(ext.max(0) - margin, half)
    s, ncc = tumor_shift(clip(plan_hu), plan_aff, clip(gt_hu), gt_aff, np.array([lo, hi]), margin=0.0, search=search)
    T = np.eye(4)
    T[:3, 3] = -s  # day anatomy = plan anatomy moved by +s; T maps treatment-frame points to plan points
    return T, float(ncc)


def process_patient(pdir: Path, gt_root: Path, root: Path, out: Path, args) -> list[dict]:
    prior = next(pdir.glob("*_Prior"))
    pid = prior.name.removesuffix("_Prior")  # MC_V_P1, CV_P1, CE_P1: unique across datasets
    rows = []
    dst = output_grid((0.0, 0.0, 0.0), args.size, args.spacing)  # isocenter = patient-frame origin
    plan_raw, plan_aff = read_mha_ras(prior / f"CT_{args.plan_bin:02d}.mha")
    plan_hu = plan_raw.astype(np.float32)
    target = prior / "ITV.mha" if (prior / "ITV.mha").exists() else prior / "PTV_1.mha"  # Elekta: PTV only
    itv_raw, itv_aff = read_mha_ras(target)
    assert np.allclose(itv_aff, plan_aff) and itv_raw.shape == plan_raw.shape
    if pid.split("_")[0] in ("CV", "CE"):  # clinical priors are in the planning-CT frame, not the
        # treatment frame: put the target centroid at the isocenter, as the plan isocenter is
        c = (plan_aff @ np.append(np.argwhere(itv_raw > 0).mean(0), 1))[:3]
        plan_aff = plan_aff.copy()
        plan_aff[:3, 3] -= c
        itv_aff = plan_aff
    tumor_hi = tumor_mask(itv_raw > 0, plan_hu)  # native resolution
    tumor_ras = (plan_aff @ np.c_[np.argwhere(tumor_hi), np.ones(tumor_hi.sum())].T).T[:, :3]
    center_ras = tumor_ras.mean(0)

    clinical = pid.split("_")[0] in ("CV", "CE")
    if not clinical:  # Monte Carlo: prior and projections share the frame, one plan for all scans
        plan_name, tum = save_plan(f"{pid}_plan_b{args.plan_bin:02d}", plan_hu, plan_aff, tumor_hi, dst, out, args)
    si_extent = abs((plan_aff[:3, :3] @ (np.array(plan_raw.shape) - 1.0))[2])  # RAS z = superior

    for sdir in sorted(d for d in pdir.iterdir() if d.is_dir() and "_V_" in d.name):
        parts = sdir.name.split("_")  # MC_V_P1_NS_01 -> NS; CV_P1_V_01 -> CV; CE_P1_V_01 -> CE
        kind = parts[3] if parts[0] == "MC" else parts[0]
        if kind not in args.kinds:
            continue
        scan = Scan(sdir)
        bin_factor = args.bin_factor or scan.det["bin_factor"]
        rows_ok = detector_rows(scan, bin_factor, si_extent / 2)
        det = scan.det
        half_u, half_v = (det["nu"] - 1) / 2 * det["spacing"], (det["nv"] - 1) / 2 * det["spacing"]

        for tb in args.target_bins:
            row0 = {"patient": pid, "scan": sdir.name, "kind": kind, "bin": tb, "ok": False}
            try:
                gt_path = gt_root / sdir.relative_to(root) / f"GTVol_{tb:02d}.mha"
                gt_raw, gt_aff = read_mha_ras(gt_path)
                gt_hu = mu_to_hu(gt_raw)
                extra = {}
                if clinical:  # the plan is placed on the bones of the day (image-guided setup)
                    T, bone_ncc = bony_setup(plan_hu, plan_aff, gt_hu, gt_aff)
                    s_aff = np.linalg.inv(T) @ plan_aff
                    plan_name, tum = save_plan(f"{sdir.name}_plan_b{tb:02d}", plan_hu, s_aff, tumor_hi, dst, out, args)
                    s_tumor = (s_aff @ np.c_[np.argwhere(tumor_hi), np.ones(tumor_hi.sum())].T).T[:, :3]
                    shift, peak = tumor_shift(plan_hu, s_aff, gt_hu, gt_aff, s_tumor, search=20.0)
                    extra = {"bone_ncc": round(bone_ncc, 3),
                             "bone_shift_mm": round(float(np.linalg.norm(T[:3, 3])), 1)}
                else:
                    s_tumor = tumor_ras
                    shift, peak = tumor_shift(plan_hu, plan_aff, gt_hu, gt_aff, tumor_ras)
                center_iec = IEC_TO_RAS.numpy().T @ s_tumor.mean(0)

                def visible(k):  # the planned tumor center falls on the detector, 30 mm inside its edges
                    u, v = scan.project_point(int(k), center_iec)
                    return abs(u) <= half_u - 30 and abs(v) <= half_v - 30

                gt_ct = to_grid(gt_hu, gt_aff, dst, args.size, args.spacing)
                gt_name = f"{sdir.name}_gt_b{tb:02d}"
                torch.save({"ct": torch.from_numpy(np.round(gt_ct).astype(np.int16)),
                            "tumor_shift": torch.tensor(shift, dtype=torch.float32), "shift_ncc": peak},
                           out / f"{gt_name}.pt")
                pairs = select_sets(scan, tb, args.starts, args.views, args.arc, visible)
                for j, ks in enumerate(pairs):
                    views, imgs = [], []
                    for k in ks:
                        (G, u, v, shape), img = scan.view(k, bin_factor)
                        keep = torch.from_numpy(rows_ok)
                        h = int(keep.sum())
                        u, v = u.view(shape)[keep].flatten(), v.view(shape)[keep].flatten()
                        views.append({"G": G, "u": u, "v": v, "shape": (h, shape[1])})
                        imgs.append(img[keep])
                    name = f"{sdir.name}_b{tb:02d}_{j}"
                    torch.save({"views": views, "images": torch.stack(imgs), "proj": list(ks),
                                "angles": [scan.angles[k] for k in ks]}, out / f"{name}.pt")
                    rows.append(row0 | extra | {"plan": f"{plan_name}.pt", "id": name, "ok": True, "views": f"{name}.pt", "gt": f"{gt_name}.pt",
                                        "angles": ";".join(f"{scan.angles[k]:.1f}" for k in ks), "n_views": len(ks),
                                        "shift_mm": round(float(np.linalg.norm(shift)), 2),
                                        "shift": ";".join(f"{x:.2f}" for x in shift), "shift_ncc": round(peak, 3),
                                        "tumor_cc": round(float(tum.sum()) * args.spacing ** 3 / 1000, 2)})
                if not pairs:
                    rows.append(row0 | {"id": f"{sdir.name}_b{tb:02d}", "error": "no visible pair"})
                print(f"{sdir.name} bin {tb}: shift {np.round(shift, 1)} mm (NCC {peak:.2f}), {len(pairs)} pairs {extra}",
                      flush=True)
            except Exception:
                rows.append(row0 | {"id": f"{sdir.name}_b{tb:02d}",
                                    "error": traceback.format_exc(limit=3).replace("\n", " | ")})
                print(rows[-1]["error"], flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path, help=".../MonteCarloDatasets (projections and priors)")
    p.add_argument("gt_root", type=Path, help=".../MonteCarloDatasets of the ground-truth archive")
    p.add_argument("out", type=Path)
    p.add_argument("--set", default="Validation", help="Monte Carlo: Validation; clinical sets: ''")
    p.add_argument("--plan-bin", type=int, default=6, help="planning phase: 6 = end exhale")
    p.add_argument("--target-bins", type=int, nargs="+", default=[6, 1])
    p.add_argument("--kinds", nargs="+", default=["NS", "SC", "CV", "CE"])
    p.add_argument("--starts", type=float, nargs="+", default=[0, 90, 180, 270])
    p.add_argument("--views", type=int, default=2, help="projections per treatment-day image set")
    p.add_argument("--arc", type=float, default=90.0, help="angular span of the set, degrees")
    p.add_argument("--size", type=int, default=112)
    p.add_argument("--spacing", type=float, default=4.0)
    p.add_argument("--bin-factor", type=int, default=0, help="0: per detector (~3 mm pixels)")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    if (args.out / "index.csv").exists():  # several datasets can share one output directory
        with open(args.out / "index.csv") as f:
            done = {(r["scan"], r["bin"]) for r in csv.DictReader(f)}
            f.seek(0)
            rows = [r for r in csv.DictReader(f)]
        print(f"appending to {len(rows)} existing rows ({len(done)} scan-bins)")
    for pdir in sorted((args.root / args.set).iterdir()):
        if pdir.is_dir() and pdir.name.startswith("P"):
            rows += process_patient(pdir, args.gt_root, args.root, args.out, args)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{sum(str(r['ok']) == 'True' for r in rows)} pairs -> {args.out / 'index.csv'}")


if __name__ == "__main__":
    main()
