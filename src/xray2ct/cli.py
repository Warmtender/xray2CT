"""Command line: simulate radiographs from a CT, reconstruct it back, evaluate."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from diffdrr.drr import DRR

from .data import bone_density_threshold, bone_mask, load_subject
from .geometry import SDD, arc_poses
from .metrics import evaluate
from .recon import ReconConfig, reconstruct, render


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="xray2ct", description=__doc__)
    p.add_argument("--ct", help="CT NIfTI path (default: DiffDRR's bundled chest CT)")
    p.add_argument("--labelmap", help="TotalSegmentator labelmap NIfTI (optional)")
    p.add_argument("--spacing", type=float, default=4.0, help="isotropic voxel size, mm")
    p.add_argument("--views", type=int, default=2)
    p.add_argument("--arc", type=float, default=90.0, help="angular span of views, degrees")
    p.add_argument("--det-size", type=int, default=128, help="detector pixels per side")
    p.add_argument("--det-spacing", type=float, default=3.0, help="detector pixel size, mm")
    p.add_argument("--noise", type=float, default=0.0, help="relative Gaussian noise on radiographs")
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--lambda-tv", type=float, default=1e-3)
    p.add_argument("--out", default="runs/baseline")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def save_figure(path, gt, pred, observed, rendered):
    n = observed.shape[0]
    fig, ax = plt.subplots(3, max(n, 3), figsize=(3 * max(n, 3), 9), squeeze=False)
    for a in ax.flat:
        a.axis("off")
    for k in range(n):
        ax[0, k].imshow(observed[k, 0].cpu(), cmap="gray")
        ax[0, k].set_title(f"observed view {k}")
        ax[1, k].imshow(rendered[k, 0].cpu(), cmap="gray")
        ax[1, k].set_title(f"re-projected view {k}")
    # mid slices (RAS volume: dims = x, y, z); coronal + axial for GT vs reconstruction
    x, y, z = (s // 2 for s in gt.shape)
    vmax = gt.max().item()
    panels = [("GT coronal", gt[:, y, :]), ("recon coronal", pred[:, y, :]), ("recon axial", pred[:, :, z])]
    for a, (title, sl) in zip(ax[2], panels):
        a.imshow(sl.T.cpu().flip(0), cmap="gray", vmin=0, vmax=vmax)
        a.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    subject = load_subject(args.ct, args.labelmap, args.spacing)
    drr = DRR(subject, sdd=SDD, height=args.det_size, delx=args.det_spacing).to(args.device)
    pose = arc_poses(args.views, args.arc, device=args.device)

    with torch.no_grad():
        observed = drr(pose)
        if args.noise > 0:
            observed = observed + args.noise * observed.std() * torch.randn_like(observed)

    cfg = ReconConfig(iters=args.iters, lr=args.lr, lambda_tv=args.lambda_tv)
    volume, history = reconstruct(drr, pose, observed, cfg)

    with torch.no_grad():
        source, target = drr.detector(pose, None)
        rendered = render(drr, volume, source, target)
    metrics = evaluate(volume, drr.density, bone_mask(subject), bone_density_threshold(subject))
    metrics.update(views=args.views, arc=args.arc, iters=args.iters, lambda_tv=args.lambda_tv)
    print(json.dumps(metrics, indent=2))

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "history.json").write_text(json.dumps(history))
    torch.save({"volume": volume.cpu(), "affine": drr._affine.cpu(), "args": vars(args)}, out / "volume.pt")
    save_figure(out / "summary.png", drr.density, volume, observed, rendered)


if __name__ == "__main__":
    main()
