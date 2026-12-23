"""Radiotherapy setting: estimate the treatment-day anatomy from the planning CT + 2 kV radiographs.

Synthetic cases from the preprocessed TotalSegmentator volumes. Per patient (seeded, identical for
every method):
  planning CT = preprocessed CT + a synthetic lung tumor (soft-tissue sphere, 8-15 mm radius);
  treatment day = planning CT warped by a known field u_true = rigid setup error (rotation std
  --setup-rot deg, translation std --setup-trans mm) + breathing (SI amplitude std --breath-std mm)
  + smooth random residual (--resid-std mm on a 4^3 control grid);
  radiographs = 2 DRRs (AP + lateral, nominal calibrated geometry) of the treatment-day volume.
Methods (--method) estimate u from the planning CT and the radiographs only:
  none     no correction (u = 0): where the tumor is if one trusts the planning CT;
  rigid    6-DoF rigid 2D/3D registration (current clinical practice);
  motion   rigid + breathing amplitude along the patient's own motion model (as from a 4D planning CT);
  deform   rigid, then rigid + generic smooth deformation (--ctrl^3 control grid);
  pca      rigid, then rigid + a linear motion prior (PCA of real 3D/3D fields, --prior; step M1 of
           docs/diffusion_prior_plan.md): the coefficients of the K modes replace the free grid;
  diffusion rigid, then samples of the conditional diffusion prior over deformations guided by the
           radiographs (--diffusion; steps M3/M4 of docs/diffusion_prior_plan.md): field = rigid +
           mean of the samples; uncertainty = spread of the tumor centroid over the samples (unc_mm);
  tumor    rigid, then a local translation of the tumor region (3 parameters) on top of the frozen
           rigid field, weighted by w(x) = exp(-d(x)^2 / 2 sigma^2) with d the distance to the
           planning tumor (--tumor-sigma), measured only in the detector region where the tumor
           projects (--roi-margin): the tumor moves relative to the bones, and 2 views triangulate
           a local 3D translation far better than a whole-thorax deformation;
  oracle   u = u_true (sanity check: errors 0).
Metrics (mm): tumor centroid error, mean field error in the lungs, in the tumor, in the vertebrae;
tumor Dice; PSNR of the warped planning CT against the treatment-day CT.

--dataset 4dlung (real anatomy, TCIA 4D-Lung, scripts/prepare_4dlung.py): per session, planning
CT = phase --plan-phase (default 50 %, end of exhale), treatment day = phase --target-phase
(default 0 %, end of inhale) of the same 4D CT, moved by a simulated rigid setup error.
Patients: --split dev (5 patients, for tuning) or test (the other 15). Lungs come from the
densities when a phase has no lung contour (most phases only have the tumor contour). The true
breathing motion is unknown voxelwise; the references are the clinical contours of the target
phase (tumor, lungs, heart), so field errors are not reported.

--physics SCENARIO (src/xray2ct/physics.py): the treatment-day radiographs are rendered with a
physics the registration model does not know (bone, scatter, blur, quantum, geom, all); clean =
the same renderer for both. Output tag gets the suffix _<scenario>.
--body-only: CT couch removed from both CTs (dense voxels outside the body set to air); suffix _body.
--views K: K radiographs over the same 90 degree arc (default 2); tag suffix _v<K>.
--sim grad: gradient correlation instead of NCC (robust to low-frequency scatter); tag suffix _grad.

    uv run python scripts/rt_eval.py --method rigid --split val --out runs/rt
    uv run python scripts/rt_eval.py --dataset 4dlung --data data/4dlung_processed --split dev --method deform --out runs/rt4d
"""

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from xray2ct.data import hu_to_mu
from xray2ct.dataset import Projector
from xray2ct.deform import (HEART, LUNG, SPACING, TUMOR, bone_align, couch_mask, breathing_disp, ctrl_disp, insert_tumor, lung_from_ct, mask_centroid,
                            rigid_disp, warp)
from xray2ct.evaluation import summarize, write_rows
from xray2ct.metrics import psnr
from xray2ct.diffusion import EDM, cond_grid, sample
from xray2ct.motion_prior import ctrl_from_coeffs, patient_folds
from xray2ct.physics import SCENARIOS, bone_mu, degrade
from xray2ct.rtk import RayProjector
from xray2ct.similarity import SIMILARITIES

TRANS_UNIT = 2.5  # mm per optimization unit (rotation: 1 degree, deformation: 1 mm)
VERTEBRAE = 9


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=["none", "rigid", "motion", "deform", "pca", "diffusion", "tumor", "oracle"], default="rigid")
    p.add_argument("--dataset", choices=["synthetic", "4dlung", "spare"], default="synthetic")
    p.add_argument("--kind", choices=["NS", "SC", "CV", "CE"], default="NS",
                   help="spare: Monte Carlo without (NS) / with (SC) scatter, clinical Varian (CV) / Elekta (CE)")
    p.add_argument("--target-bin", type=int, default=6, help="spare: respiratory bin of the projections")
    p.add_argument("--plan-phase", type=int, default=50, help="4dlung: phase (%%) used as planning CT")
    p.add_argument("--target-phase", type=int, default=0, help="4dlung: phase (%%) used as treatment day")
    p.add_argument("--pairs", choices=["intra", "inter"], default="intra",
                   help="4dlung: intra = two phases of one session; inter = first session (planning) vs each "
                        "later session (treatment day), aligned on the bones")
    p.add_argument("--body-only", action="store_true",
                   help="4dlung: remove the CT couch and external objects (keep the body) in both CTs")
    p.add_argument("--data", default="data/processed")
    p.add_argument("--split", default="val")
    p.add_argument("--limit", type=int)
    p.add_argument("--setup-rot", type=float, default=1.0, help="std of the setup rotation, degrees")
    p.add_argument("--setup-trans", type=float, default=5.0, help="std of the setup translation, mm")
    p.add_argument("--breath-std", type=float, default=6.0, help="std of the breathing SI amplitude, mm")
    p.add_argument("--resid-std", type=float, default=2.0, help="std of the random residual control points, mm")
    p.add_argument("--noise", type=float, default=0.01, help="relative Gaussian noise on the radiographs")
    p.add_argument("--physics", choices=list(SCENARIOS), default="clean",
                   help="physics mismatch of the treatment-day radiographs (see xray2ct/physics.py)")
    p.add_argument("--sim", choices=list(SIMILARITIES), default="ncc",
                   help="registration similarity: ncc (intensities) or grad (gradient correlation, scatter-robust)")
    p.add_argument("--views", type=int, default=2,
                   help="number of radiographs, equally spaced over a 90 degree arc (2 = AP + lateral)")
    p.add_argument("--ctrl", type=int, default=5, help="deform: control grid size")
    p.add_argument("--iters", type=int, default=200, help="iterations per optimization stage")
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--prior-weight", type=float, default=0.01, help="weight of the Gaussian priors (0 = off)")
    p.add_argument("--def-sigma", type=float, default=3.0, help="deform: prior std of control displacements, mm")
    p.add_argument("--tumor-sigma", type=float, default=10.0,
                   help="tumor: fall-off (mm) of the local translation's weight outside the tumor")
    p.add_argument("--tumor-prior", type=float, default=5.0, help="tumor: prior std of the local translation, mm")
    p.add_argument("--roi-margin", type=int, default=8,
                   help="tumor: margin (detector pixels) around the tumor's projected bounding box")
    p.add_argument("--prior", help="pca: prior file (scripts/build_pca_prior.py); '{fold}' is replaced by "
                   "the case's patient fold, so a case never meets a prior trained on its patient")
    p.add_argument("--diffusion", help="diffusion: checkpoint (scripts/train_diffusion.py); '{fold}' as for --prior")
    p.add_argument("--diff-samples", type=int, default=8)
    p.add_argument("--diff-steps", type=int, default=40)
    p.add_argument("--guide-step", type=float, default=0.1, help="diffusion: guidance step per sampling step, mm RMS")
    p.add_argument("--diff-kind", choices=["intra", "inter"],
                   help="diffusion: kind of change to sample (default: inter for --pairs inter and SPARE)")
    p.add_argument("--shard", type=int, default=0, help="run cases shard::nshards only (tag suffix _s<shard>)")
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--tag", default="", help="suffix of the output tag (hyperparameter sweeps)")
    p.add_argument("--out", default="runs/rt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def load_ids(root, split, limit):
    with open(Path(root) / "index.csv") as f:
        ids = [r["id"] for r in csv.DictReader(f) if r["ok"] == "True" and r["split"] == split]
    return ids[:limit]


DEV_PATIENTS = 5  # 4D-Lung: the first 5 patients (sorted IDs) tune methods, the other 15 are the test set


def load_pairs(root, plan_phase, target_phase, limit, split="dev", pairs="intra"):
    """4D-Lung sessions with both phases, a tumor contour fully inside the box in both.
    split: dev (first DEV_PATIENTS patients), test (the others) or all.
    pairs: intra = (plan_phase, target_phase) of one session; inter = plan_phase of the patient's first
    session vs target_phase of each later session."""
    by_session = {}
    with open(Path(root) / "index.csv") as f:
        for r in csv.DictReader(f):
            ok = r["ok"] == "True" and r.get("tumor_in_fov") == "True"
            if ok:
                by_session.setdefault((r["patient"], r["date"]), {})[int(float(r["phase"]))] = r["file"]
    patients = sorted({p for p, _ in by_session})
    keep = {"dev": patients[:DEV_PATIENTS], "test": patients[DEV_PATIENTS:], "all": patients}[split]
    if pairs == "intra":
        out = [(f"{p}_{d}", ph[plan_phase], ph[target_phase]) for (p, d), ph in sorted(by_session.items())
               if p in keep and plan_phase in ph and target_phase in ph]
    else:
        out = []
        for p in keep:
            sessions = sorted((d, ph) for (q, d), ph in by_session.items() if q == p)
            plan = [(d, ph) for d, ph in sessions if plan_phase in ph]
            if not plan:
                continue
            d0, ph0 = plan[0]
            out += [(f"{p}_{d0}to{d}", ph0[plan_phase], ph[target_phase]) for d, ph in sessions
                    if d > d0 and target_phase in ph]  # id: <patient>_<plan date>to<date>
    return out[:limit]


def masks_of(lab):
    return {"tumor": (lab == TUMOR).float(), "lung": (lab == LUNG).float(), "heart": (lab == HEART).float()}


def make_case(path, args, gen, device):
    """Planning (mu0, lab0), treatment-day (mu_k), true field and its parts."""
    d = torch.load(path, weights_only=False)
    mu0, lab0 = hu_to_mu(d["ct"].float()), d["labels"].clone()
    mu0, lab0, _, radius = insert_tumor(mu0, lab0, gen)
    mu0, lab0, fov = mu0.to(device), lab0.to(device), d["fov"].to(device)
    n = mu0.shape[-1]
    rot = args.setup_rot * torch.randn(3, generator=gen)
    trans = args.setup_trans * torch.randn(3, generator=gen)
    amp = args.breath_std * torch.randn(1, generator=gen).item()
    resid = args.resid_std * torch.randn(3, 4, 4, 4, generator=gen)
    u = (rigid_disp(rot.to(device), trans.to(device), n) + breathing_disp(lab0, amp)
         + ctrl_disp(resid.to(device), n))
    truth = {"setup_rot_deg": rot.abs().mean().item(), "setup_trans_mm": trans.abs().mean().item(),
             "breath_amp_mm": amp, "tumor_radius_mm": radius}
    refs = {k: warp(m, u) for k, m in masks_of(lab0).items()}
    return {"mu0": mu0, "lab0": lab0, "fov": warp(fov.float(), u) > 0.5, "mu_k": warp(mu0, u), "refs": refs,
            "u_true": u, "truth": truth}


def make_case_4d(plan_path, target_path, args, gen, device):
    """Planning = one phase, treatment day = another phase of the same 4D CT (--pairs intra) or of a
    later session aligned on the bones (--pairs inter), + a simulated setup error."""
    p, t = (torch.load(x, weights_only=False) for x in (plan_path, target_path))
    mu0, lab0 = hu_to_mu(p["ct"].float()).to(device), p["labels"].to(device)
    mu_t, lab_t, fov_t = hu_to_mu(t["ct"].float()).to(device), t["labels"].to(device), t["fov"].to(device)
    extra = {}
    if args.body_only:  # the couch moves relative to the patient between sessions; clinical DRRs drop it
        mu0 = mu0.masked_fill(couch_mask(mu0), 0.0)
        mu_t = mu_t.masked_fill(couch_mask(mu_t), 0.0)
    if args.pairs == "inter":  # put the later CT in the planning frame, bones on bones (clinical setup)
        u_bone, bone_ncc = bone_align(mu0, mu_t)
        mu_t = warp(mu_t, u_bone)
        lab_t = warp(lab_t.float(), u_bone, mode="nearest").round().long()
        fov_t = warp(fov_t.float(), u_bone) > 0.5
        extra = {"bone_ncc": bone_ncc, "bone_shift_mm": u_bone.mean((0, 1, 2)).norm().item(),
                 "tumor_cc_target": (lab_t == TUMOR).sum().item() * 0.064}
    lung_from_hu = not ((lab0 == LUNG).any() and (lab_t == LUNG).any())
    if lung_from_hu:  # most phases only have a tumor contour: lungs from densities, in both
        for mu, lab in ((mu0, lab0), (mu_t, lab_t)):
            lab[lab == LUNG] = 0  # same definition in both phases
            lab[lung_from_ct(mu) & (lab == 0)] = LUNG
    n = mu0.shape[-1]
    rot = args.setup_rot * torch.randn(3, generator=gen)
    trans = args.setup_trans * torch.randn(3, generator=gen)
    u_setup = rigid_disp(rot.to(device), trans.to(device), n)
    breath = (mask_centroid(lab_t == TUMOR) - mask_centroid(lab0 == TUMOR)).norm().item()
    truth = {"setup_rot_deg": rot.abs().mean().item(), "setup_trans_mm": trans.abs().mean().item(),
             "tumor_breath_motion_mm": breath,  # inter: tumor motion relative to the bones
             "tumor_cc": (lab0 == TUMOR).sum().item() * 0.064,
             "lung_from_hu": float(lung_from_hu)} | extra
    refs = {k: warp(m, u_setup) for k, m in masks_of(lab_t).items()}
    return {"mu0": mu0, "lab0": lab0, "fov": warp(fov_t.float(), u_setup) > 0.5, "mu_k": warp(mu_t, u_setup),
            "refs": refs, "u_true": None, "truth": truth}


def load_spare(root, kind, target_bin, limit):
    with open(root / "index.csv") as f:
        rows = [r for r in csv.DictReader(f)
                if r["ok"] == "True" and r["kind"] == kind and int(r["bin"]) == target_bin]
    return rows[:limit]


def make_case_spare(root, row, drr, device):
    """Planning CT (prior 4D-CT, one phase) + two real projections of the scan + true tumor shift."""
    p, g, v = (torch.load(root / row[k], weights_only=False) for k in ("plan", "gt", "views"))
    mu0, lab0 = hu_to_mu(p["ct"].float()).to(device), p["labels"].long().to(device)
    n = mu0.shape[-1]
    shift = g["tumor_shift"].to(device)  # RAS mm, planning -> treatment day
    u_shift = (-shift).expand(n, n, n, 3)  # backward warp: V(x) = V0(x - shift)
    refs = {"tumor": warp((lab0 == TUMOR).float(), u_shift), "lung": torch.zeros_like(mu0),
            "heart": torch.zeros_like(mu0)}
    views = [(d["G"], d["u"], d["v"], d["shape"]) for d in v["views"]]
    proj = RayProjector(drr, torch.linalg.inv(p["affine"].double()), views).to(device)
    a1, a2 = (float(x) for x in row["angles"].split(";")[:2])
    truth = {"tumor_shift_mm": shift.norm().item(), "shift_ncc": g["shift_ncc"], "angle1": a1, "angle2": a2,
             "tumor_cc": (lab0 == TUMOR).sum().item() * 0.064}
    return {"mu0": mu0, "lab0": lab0, "fov": p["fov"].to(device), "mu_k": hu_to_mu(g["ct"].float()).to(device),
            "refs": refs, "u_true": None, "truth": truth, "images": v["images"].float().to(device), "proj": proj}


def optimize(objective, params, iters, lr):
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    for _ in range(iters):
        loss = objective()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return loss.item()


def tumor_weight(lab0, sigma_mm):
    """w(x) = 1 in the planning tumor, Gaussian fall-off with the distance to it outside."""
    tumor = (lab0 == TUMOR).cpu().numpy()
    if not tumor.any():
        raise ValueError("no tumor label in the planning CT")
    d = distance_transform_edt(~tumor) * SPACING
    return torch.from_numpy(np.exp(-0.5 * (d / sigma_mm) ** 2)).float().to(lab0.device)


def tumor_rois(proj, pose, w, margin):
    """Per view, the detector box (r0, r1, c0, c1) where the core of the weight (w > 0.5) projects."""
    with torch.no_grad():
        p = proj((w > 0.5).float()[None], pose)[0]  # (K, H, W)
    rois = []
    for img in p:
        rows, cols = torch.nonzero(img > 1e-3 * img.max(), as_tuple=True)
        h, wd = img.shape
        r0, r1 = max(int(rows.min()) - margin, 0), min(int(rows.max()) + margin + 1, h)
        c0, c1 = max(int(cols.min()) - margin, 0), min(int(cols.max()) + margin + 1, wd)
        rois.append((r0, r1, c0, c1))
    return rois


def roi_similarity(sim, drr, imgs, rois):
    """Mean similarity over the per-view tumor boxes."""
    return torch.stack([sim(d[None, r0:r1, c0:c1], i[None, r0:r1, c0:c1])
                        for d, i, (r0, r1, c0, c1) in zip(drr, imgs, rois)]).mean()


def estimate_tumor(mu0, lab0, imgs, proj, pose, args, u_rigid):
    """Local translation of the tumor region on top of the frozen rigid field (see --method tumor)."""
    w = tumor_weight(lab0, args.tumor_sigma)
    rois = tumor_rois(proj, pose, warp(w, u_rigid), args.roi_margin)
    t = torch.zeros(3, device=mu0.device, requires_grad=True)  # units of TRANS_UNIT mm
    sim = SIMILARITIES[args.sim]

    def field():
        return u_rigid + w[..., None] * (TRANS_UNIT * t)

    def f():
        loss = 1 - roi_similarity(sim, proj(warp(mu0, field())[None], pose)[0], imgs, rois)
        if args.prior_weight:
            loss = loss + args.prior_weight * 0.5 * (TRANS_UNIT * t / args.tumor_prior).square().mean()
        return loss

    with torch.enable_grad():
        optimize(f, [t], args.iters, args.lr)
    with torch.no_grad():
        return field()


def estimate_diffusion(mu0, lab0, imgs, proj, pose, args, u_rigid):
    """Guided samples of the diffusion prior on top of the rigid field; returns (field, extra metrics)."""
    model, c = args.diffusion_model
    n, dev, S = mu0.shape[-1], mu0.device, args.diff_samples
    cond = cond_grid(mu0, lab0 == TUMOR, c)[None].expand(S, -1, -1, -1, -1)
    kind = torch.full((S,), int(args.diff_kind == "inter"), device=dev)
    sim = SIMILARITIES[args.sim]

    def guidance(d, i):
        return sum(sim(proj(warp(mu0, u_rigid + ctrl_disp(d[s], n))[None], pose)[0], imgs) for s in range(S))

    gen = torch.Generator(device=dev).manual_seed(args.seed)
    x = sample(model, cond, kind, (S, 3, c, c, c), steps=args.diff_steps, guidance=guidance,
               guide_step=args.guide_step, generator=gen)
    with torch.no_grad():
        tumor = (lab0 == TUMOR).float()
        cents = torch.stack([mask_centroid(warp(tumor, u_rigid + ctrl_disp(x[s], n))) for s in range(S)])
        u = u_rigid + ctrl_disp(x.mean(0), n)
        mean_c = mask_centroid(warp(tumor, u))
    return u, {"unc_mm": cents.var(0).sum().sqrt().item(),
               "sample_spread_mm": (cents - mean_c).norm(dim=1).mean().item()}


def estimate(method, mu0, lab0, imgs, proj, pose, args):
    """Estimated field u (N, N, N, 3) from the planning CT and the radiographs imgs (K, H, W)."""
    n, dev = mu0.shape[-1], mu0.device
    if method == "none":
        return torch.zeros(n, n, n, 3, device=dev)
    if method == "diffusion":
        u_rigid = estimate("rigid", mu0, lab0, imgs, proj, pose, args)
        u, args.extra_metrics = estimate_diffusion(mu0, lab0, imgs, proj, pose, args, u_rigid)
        return u
    if method == "tumor":
        u_rigid = estimate("rigid", mu0, lab0, imgs, proj, pose, args)
        return estimate_tumor(mu0, lab0, imgs, proj, pose, args, u_rigid)
    rot = torch.zeros(3, device=dev, requires_grad=True)
    trans = torch.zeros(3, device=dev, requires_grad=True)
    amp = torch.zeros(1, device=dev, requires_grad=True)
    ctrl = torch.zeros(3, args.ctrl, args.ctrl, args.ctrl, device=dev, requires_grad=True)
    prior = args.prior_data if method == "pca" else None
    coef = torch.zeros(len(prior["std"]) if prior else 1, device=dev, requires_grad=True)
    basis = breathing_disp(lab0, 1.0) if method == "motion" else None  # linear in the amplitude
    w = args.prior_weight
    sim = SIMILARITIES[args.sim]

    def field(with_def):
        u = rigid_disp(rot, TRANS_UNIT * trans, n)
        if with_def and method == "motion":
            u = u + amp * basis
        if with_def and method == "deform":
            u = u + ctrl_disp(ctrl, n)
        if with_def and method == "pca":
            u = u + ctrl_disp(ctrl_from_coeffs(prior, coef), n)
        return u

    def objective(with_def):
        def f():
            loss = 1 - sim(proj(warp(mu0, field(with_def))[None], pose)[0], imgs)
            if w:
                z = [rot / args.setup_rot, TRANS_UNIT * trans / args.setup_trans]
                if with_def and method == "motion":
                    z.append(amp / args.breath_std)
                if with_def and method == "deform":
                    z.append(ctrl.flatten() / args.def_sigma)
                if with_def and method == "pca":
                    z.append(coef)
                loss = loss + w * 0.5 * torch.cat(z).square().mean()
            return loss
        return f

    with torch.enable_grad():
        optimize(objective(False), [rot, trans], args.iters, args.lr)  # stage 1: rigid
        if method in ("motion", "deform", "pca"):
            params = [rot, trans] + {"motion": [amp], "deform": [ctrl], "pca": [coef]}[method]
            optimize(objective(True), params, args.iters, args.lr)  # stage 2: rigid + deformation
    with torch.no_grad():
        return field(True)


def dice(a, b):
    """Dice of soft masks at 0.5; NaN when either mask is empty (structure contoured in one phase only)."""
    a, b = a > 0.5, b > 0.5
    if not (a.any() and b.any()):
        return float("nan")
    return 2 * (a & b).sum().item() / (a.sum().item() + b.sum().item())


def case_metrics(case, u_est):
    mu0, lab0, refs, u_true = case["mu0"], case["lab0"], case["refs"], case["u_true"]
    est = {k: warp(m, u_est) for k, m in masks_of(lab0).items()}
    m = {"tumor_err_mm": (mask_centroid(est["tumor"]) - mask_centroid(refs["tumor"])).norm().item(),
         "tumor_dice": dice(est["tumor"], refs["tumor"]),
         "lung_dice": dice(est["lung"], refs["lung"]),
         "heart_dice": dice(est["heart"], refs["heart"]),
         "psnr": psnr(warp(mu0, u_est) * case["fov"], case["mu_k"] * case["fov"])}
    if u_true is not None:
        lab_k = warp(lab0.float(), u_true, mode="nearest").long()
        err = (u_est - u_true).norm(dim=-1)
        mean_in = lambda mask: err[mask].mean().item() if mask.any() else float("nan")  # noqa: E731
        m |= {"field_err_tumor_mm": mean_in(lab_k == TUMOR), "field_err_lung_mm": mean_in(lab_k == LUNG),
              "field_err_vert_mm": mean_in(lab_k == VERTEBRAE)}
    return m


def save_figure(path, mu0, mu_k, mu_est, lab0, u_est):
    c = mask_centroid(lab0 == TUMOR)
    n = mu0.shape[-1]
    j = int(round(c[1].item() / 4.0 + (n - 1) / 2))  # coronal slice through the tumor
    sl = lambda v: v[:, j, :].T.flip(0).cpu()  # noqa: E731
    panels = [("planning CT", sl(mu0), "gray", (0, 2)), ("treatment day (truth)", sl(mu_k), "gray", (0, 2)),
              ("estimate (warped planning)", sl(mu_est), "gray", (0, 2)),
              ("truth - planning", sl(mu_k - mu0), "bwr", (-0.5, 0.5)),
              ("truth - estimate", sl(mu_k - mu_est), "bwr", (-0.5, 0.5)),
              ("|u_est| (mm)", sl(u_est.norm(dim=-1)), "magma", (0, 15))]
    fig, ax = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.4))
    for a, (t, im, cmap, (lo, hi)) in zip(ax, panels):
        a.imshow(im, cmap=cmap, vmin=lo, vmax=hi)
        a.set_title(t, fontsize=9)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def treatment_images(mu_k, proj, pose, phys, gen, args):
    """Treatment-day radiographs (K, H, W). With phys = clean: the registration's own renderer + noise.
    With phys = clean no extra random draw, so clean images are unchanged by the physics option."""
    img_pose = pose
    if phys["geom_rot_deg"] or phys["geom_trans_mm"]:  # imager miscalibration, independent per view
        rot, trans = proj.nominal_params(1)
        rot = rot + torch.deg2rad(phys["geom_rot_deg"] * torch.randn(rot.shape, generator=gen)).to(rot.device)
        trans = trans + phys["geom_trans_mm"] * torch.randn(trans.shape, generator=gen).to(trans.device)
        img_pose = proj.to_pose(rot, trans)
    imgs = proj(bone_mu(mu_k, phys["bone_gain"])[None], img_pose)[0]
    noise = torch.randn(imgs.shape, generator=gen).to(imgs.device) if args.noise > 0 else None
    imgs = degrade(imgs, phys, proj.drr.detector.delx, gen)
    if noise is not None:
        imgs = imgs + args.noise * imgs.std() * noise
    return imgs


def main():
    args = parse_args()
    out = Path(f"{args.out}_{args.method}")
    out.mkdir(parents=True, exist_ok=True)
    root = Path(args.data)
    if args.dataset == "4dlung":
        if args.method == "oracle":
            raise SystemExit("no oracle on real data: the true field is unknown")
        if args.split not in ("dev", "test", "all"):
            raise SystemExit("--split must be dev, test or all with --dataset 4dlung")
        cases = load_pairs(root, args.plan_phase, args.target_phase, args.limit, args.split, args.pairs)
        if not cases:
            raise SystemExit("no pair found")
        inter = "inter_" if args.pairs == "inter" else ""
        args.split = f"4dlung_{inter}{args.split}_p{args.plan_phase}to{args.target_phase}"  # output tag
        template = root / cases[0][1]
    elif args.dataset == "spare":
        if args.method == "oracle":
            raise SystemExit("no oracle on real data")
        cases = [(r["id"], r, None) for r in load_spare(root, args.kind, args.target_bin, args.limit)]
        if not cases:
            raise SystemExit("no SPARE case")
        prefix = "spare_mc" if args.kind in ("NS", "SC") else "spare"
        args.split = f"{prefix}_{args.kind}_b{args.target_bin}"
        args.physics = "clean"  # real projections: the physics is the data's
        template = root / cases[0][1]["plan"]
    else:
        cases = [(sid, f"{sid}.pt", None) for sid in load_ids(root, args.split, args.limit)]
        template = root / cases[0][1]
    if args.physics != "clean":
        args.split += f"_{args.physics}"
    if args.sim != "ncc":
        args.split += f"_{args.sim}"
    if args.views != 2:
        args.split += f"_v{args.views}"
    if args.body_only:
        args.split += "_body"
    if args.tag:
        args.split += f"_{args.tag}"
    order = list(range(len(cases)))  # case index -> seed: a shard keeps the seeds of the full run
    if args.nshards > 1:
        order = order[args.shard::args.nshards]
        args.split += f"_s{args.shard}"
    phys = SCENARIOS[args.physics]
    proj = Projector(template, n_views=args.views, arc_deg=90.0).to(args.device)
    pose = proj.poses(1)  # calibrated nominal geometry; the patient moves, not the imager
    if args.method in ("pca", "diffusion"):
        source = args.prior if args.method == "pca" else args.diffusion
        if not source:
            raise SystemExit(f"--method {args.method} needs --{'prior' if args.method == 'pca' else 'diffusion'}")
        if args.diff_kind is None:
            args.diff_kind = "inter" if args.pairs == "inter" or args.dataset == "spare" else "intra"
        priors, folds = {}, {}
        if "{fold}" in source and args.dataset == "4dlung":
            with open(root / "index.csv") as f:
                folds = patient_folds(r["patient"] for r in csv.DictReader(f) if r["ok"] == "True")
        def prior_for(cid):  # noqa: E306
            path = source.format(fold=folds[next(p for p in folds if cid.startswith(p))]) if folds else source
            if path not in priors:
                d = torch.load(path, weights_only=False, map_location=args.device)
                if args.method == "pca":
                    priors[path] = {k: (v.to(args.device) if torch.is_tensor(v) else v) for k, v in d.items()}
                else:
                    model = EDM(d["sigma_data"], d.get("sigma_max")).to(args.device)
                    model.load_state_dict(d["ema"])
                    priors[path] = (model.eval().requires_grad_(False), d["c"])
            return priors[path]
    rows, t0 = [], time.time()
    for i, (cid, plan, target) in ((k, cases[k]) for k in order):
        gen = torch.Generator().manual_seed(args.seed * 100_003 + i)  # same case for every method
        if args.dataset == "spare":
            case = make_case_spare(root, plan, proj.drr, args.device)
            imgs, case_proj = case["images"], case["proj"]
        else:
            if args.dataset == "4dlung":
                case = make_case_4d(root / plan, root / target, args, gen, args.device)
            else:
                case = make_case(root / plan, args, gen, args.device)
            with torch.no_grad():
                imgs = treatment_images(case["mu_k"], proj, pose, phys, gen, args)
            case_proj = proj
        if args.method == "pca":
            args.prior_data = prior_for(cid)
        if args.method == "diffusion":
            args.diffusion_model = prior_for(cid)
        args.extra_metrics = {}
        if args.method == "oracle":
            u_est = case["u_true"]
        else:
            u_est = estimate(args.method, case["mu0"], case["lab0"], imgs, case_proj, pose, args)
        m = case_metrics(case, u_est)
        rows.append({"id": cid} | m | args.extra_metrics | case["truth"])
        print(f"[{i + 1}/{len(cases)}] {cid} tumor {m['tumor_err_mm']:.2f} mm, dice {m['tumor_dice']:.2f}, "
              f"lung dice {m['lung_dice']:.3f} ({time.time() - t0:.0f} s)", flush=True)
        if i == 0:
            save_figure(out / f"case_{args.split}.png", case["mu0"], case["mu_k"], warp(case["mu0"], u_est),
                        case["lab0"], u_est)
    summary = summarize(rows) | {k: v for k, v in vars(args).items() if k not in ("device", "prior_data", "diffusion_model", "extra_metrics")}
    write_rows(out / f"eval_{args.split}_per_subject.csv", rows)
    (out / f"eval_{args.split}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: round(v, 3) for k, v in summary.items() if isinstance(v, float) and not k.endswith("_std")}, indent=2))


if __name__ == "__main__":
    main()
