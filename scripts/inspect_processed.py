"""Visual QC of preprocessed subjects: mid slices with labels, and AP/lateral DRRs.

Usage: uv run python scripts/inspect_processed.py data/processed/s0310.pt [...] --out qc/
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from diffdrr.drr import DRR

from xray2ct.data import load_subject
from xray2ct.geometry import SDD, arc_poses


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("qc"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for f in args.files:
        s = load_subject(f)
        ct, lab = s.volume.data[0], s.mask.data[0]
        drr = DRR(s, sdd=SDD, height=128, delx=3.0)
        with torch.no_grad():
            img = drr(arc_poses(2, 90.0))
        x, y, z = (n // 2 for n in ct.shape)
        fig, ax = plt.subplots(1, 5, figsize=(20, 4.5))
        for a, (title, sl, ls) in zip(
            ax[:3],
            [("coronal", ct[:, y, :], lab[:, y, :]), ("sagittal", ct[x, :, :], lab[x, :, :]), ("axial", ct[:, :, z], lab[:, :, z])],
        ):
            a.imshow(sl.T.flip(0), cmap="gray", vmin=-1000, vmax=1000)
            a.imshow(ls.T.flip(0).float().masked_fill(ls.T.flip(0) == 0, float("nan")), cmap="tab10", alpha=0.35, vmin=0, vmax=9)
            a.set_title(f"{s.sid} {title}")
        for k, a in enumerate(ax[3:]):
            a.imshow(img[k, 0], cmap="gray")
            a.set_title(["DRR AP", "DRR lateral"][k])
        for a in ax:
            a.axis("off")
        fig.tight_layout()
        fig.savefig(args.out / f"{s.sid}.png", dpi=90)
        plt.close(fig)
        print(f"{s.sid}: mu range {s.density.data.min():.2f}..{s.density.data.max():.2f}, DRR max {img.max():.1f} -> {args.out / f'{s.sid}.png'}")


if __name__ == "__main__":
    main()
