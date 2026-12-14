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
  oracle   u = u_true (sanity check: errors 0).
Metrics (mm): tumor centroid error, mean field error in the lungs, in the tumor, in the vertebrae;
tumor Dice; PSNR of the warped planning CT against the treatment-day CT.

    uv run python scripts/rt_eval.py --method rigid --split val --out runs/rt
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from xray2ct.data import hu_to_mu
from xray2ct.dataset import Projector
from xray2ct.deform import (LUNG, TUMOR, breathing_disp, ctrl_disp, insert_tumor, mask_centroid, rigid_disp,
                            warp)
from xray2ct.evaluation import summarize, write_rows
from xray2ct.metrics import psnr
from xray2ct.similarity import similarity

TRANS_UNIT = 2.5  # mm per optimization unit (rotation: 1 degree, deformation: 1 mm)
VERTEBRAE = 9


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=["none", "rigid", "motion", "deform", "oracle"], default="rigid")
    p.add_argument("--data", default="data/processed")
    p.add_argument("--split", default="val")
    p.add_argument("--limit", type=int)
    p.add_argument("--setup-rot", type=float, default=1.0, help="std of the setup rotation, degrees")
    p.add_argument("--setup-trans", type=float, default=5.0, help="std of the setup translation, mm")
    p.add_argument("--breath-std", type=float, default=6.0, help="std of the breathing SI amplitude, mm")
    p.add_argument("--resid-std", type=float, default=2.0, help="std of the random residual control points, mm")
    p.add_argument("--noise", type=float, default=0.01, help="relative Gaussian noise on the radiographs")
    p.add_argument("--ctrl", type=int, default=5, help="deform: control grid size")
    p.add_argument("--iters", type=int, default=200, help="iterations per optimization stage")
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--prior-weight", type=float, default=0.01, help="weight of the Gaussian priors (0 = off)")
    p.add_argument("--def-sigma", type=float, default=3.0, help="deform: prior std of control displacements, mm")
    p.add_argument("--out", default="runs/rt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def load_ids(root, split, limit):
    import csv

    with open(Path(root) / "index.csv") as f:
        ids = [r["id"] for r in csv.DictReader(f) if r["ok"] == "True" and r["split"] == split]
    return ids[:limit]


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
    mu_k = warp(mu0, u)
    truth = {"setup_rot_deg": rot.abs().mean().item(), "setup_trans_mm": trans.abs().mean().item(),
             "breath_amp_mm": amp, "tumor_radius_mm": radius}
    return mu0, lab0, fov, mu_k, u, truth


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


def estimate(method, mu0, lab0, imgs, proj, pose, args):
    """Estimated field u (N, N, N, 3) from the planning CT and the radiographs imgs (K, H, W)."""
    n, dev = mu0.shape[-1], mu0.device
    if method == "none":
        return torch.zeros(n, n, n, 3, device=dev)
    rot = torch.zeros(3, device=dev, requires_grad=True)
    trans = torch.zeros(3, device=dev, requires_grad=True)
    amp = torch.zeros(1, device=dev, requires_grad=True)
    ctrl = torch.zeros(3, args.ctrl, args.ctrl, args.ctrl, device=dev, requires_grad=True)
    basis = breathing_disp(lab0, 1.0) if method == "motion" else None  # linear in the amplitude
    w = args.prior_weight

    def field(with_def):
        u = rigid_disp(rot, TRANS_UNIT * trans, n)
        if with_def and method == "motion":
            u = u + amp * basis
        if with_def and method == "deform":
            u = u + ctrl_disp(ctrl, n)
        return u

    def objective(with_def):
        def f():
            loss = 1 - similarity(proj(warp(mu0, field(with_def))[None], pose)[0], imgs)
            if w:
                z = [rot / args.setup_rot, TRANS_UNIT * trans / args.setup_trans]
                if with_def and method == "motion":
                    z.append(amp / args.breath_std)
                if with_def and method == "deform":
                    z.append(ctrl.flatten() / args.def_sigma)
                loss = loss + w * 0.5 * torch.cat(z).square().mean()
            return loss
        return f

    with torch.enable_grad():
        optimize(objective(False), [rot, trans], args.iters, args.lr)  # stage 1: rigid
        if method in ("motion", "deform"):
            params = [rot, trans] + ([amp] if method == "motion" else [ctrl])
            optimize(objective(True), params, args.iters, args.lr)  # stage 2: rigid + deformation
    with torch.no_grad():
        return field(True)


def case_metrics(mu0, lab0, fov, mu_k, u_true, u_est):
    tumor0 = (lab0 == TUMOR).float()
    t_true, t_est = warp(tumor0, u_true), warp(tumor0, u_est)
    lab_k = warp(lab0.float(), u_true, mode="nearest").long()
    err = (u_est - u_true).norm(dim=-1)
    mean_in = lambda m: err[m].mean().item() if m.any() else float("nan")  # noqa: E731
    inter = ((t_est > 0.5) & (t_true > 0.5)).sum().item()
    dice = 2 * inter / max((t_est > 0.5).sum().item() + (t_true > 0.5).sum().item(), 1)
    return {"tumor_err_mm": (mask_centroid(t_est) - mask_centroid(t_true)).norm().item(),
            "tumor_dice": dice,
            "field_err_tumor_mm": mean_in(lab_k == TUMOR),
            "field_err_lung_mm": mean_in(lab_k == LUNG),
            "field_err_vert_mm": mean_in(lab_k == VERTEBRAE),
            "psnr": psnr(warp(mu0, u_est) * fov, mu_k * fov)}


def save_figure(path, mu0, mu_k, mu_est, lab0, u_true):
    c = mask_centroid(lab0 == TUMOR)
    n = mu0.shape[-1]
    j = int(round(c[1].item() / 4.0 + (n - 1) / 2))  # coronal slice through the tumor
    sl = lambda v: v[:, j, :].T.flip(0).cpu()  # noqa: E731
    panels = [("planning CT", sl(mu0), "gray", (0, 2)), ("treatment day (truth)", sl(mu_k), "gray", (0, 2)),
              ("estimate (warped planning)", sl(mu_est), "gray", (0, 2)),
              ("truth - planning", sl(mu_k - mu0), "bwr", (-0.5, 0.5)),
              ("truth - estimate", sl(mu_k - mu_est), "bwr", (-0.5, 0.5)),
              ("|u_true| (mm)", sl(u_true.norm(dim=-1)), "magma", (0, 15))]
    fig, ax = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.4))
    for a, (t, im, cmap, (lo, hi)) in zip(ax, panels):
        a.imshow(im, cmap=cmap, vmin=lo, vmax=hi)
        a.set_title(t, fontsize=9)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    args = parse_args()
    out = Path(f"{args.out}_{args.method}")
    out.mkdir(parents=True, exist_ok=True)
    ids = load_ids(args.data, args.split, args.limit)
    proj = Projector(Path(args.data) / f"{ids[0]}.pt", n_views=2, arc_deg=90.0).to(args.device)
    pose = proj.poses(1)  # calibrated nominal geometry; the patient moves, not the imager
    rows, t0 = [], time.time()
    for i, sid in enumerate(ids):
        gen = torch.Generator().manual_seed(args.seed * 100_003 + i)  # same case for every method
        mu0, lab0, fov, mu_k, u_true, truth = make_case(Path(args.data) / f"{sid}.pt", args, gen, args.device)
        with torch.no_grad():
            imgs = proj(mu_k[None], pose)[0]
            if args.noise > 0:
                imgs = imgs + args.noise * imgs.std() * torch.randn(imgs.shape, generator=gen).to(imgs.device)
        u_est = u_true if args.method == "oracle" else estimate(args.method, mu0, lab0, imgs, proj, pose, args)
        m = case_metrics(mu0, lab0, fov, mu_k, u_true, u_est)
        rows.append({"id": sid} | m | truth)
        print(f"[{i + 1}/{len(ids)}] {sid} tumor {m['tumor_err_mm']:.2f} mm, lung {m['field_err_lung_mm']:.2f} mm, "
              f"vert {m['field_err_vert_mm']:.2f} mm, dice {m['tumor_dice']:.2f} "
              f"(breath {truth['breath_amp_mm']:+.1f} mm) ({time.time() - t0:.0f} s)", flush=True)
        if i == 0:
            save_figure(out / f"case_{args.split}.png", mu0, mu_k, warp(mu0, u_est), lab0, u_true)
    summary = summarize(rows) | {k: v for k, v in vars(args).items() if k != "device"}
    write_rows(out / f"eval_{args.split}_per_subject.csv", rows)
    (out / f"eval_{args.split}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: round(v, 3) for k, v in summary.items() if isinstance(v, float) and not k.endswith("_std")}, indent=2))


if __name__ == "__main__":
    main()
