"""Visual QC of SPARE preprocessing: for each scan-bin, the planning CT after setup next to the
treatment-day volume (axial and coronal through the planned tumor), tumor contour in red.

    python scripts/spare_qc.py data/spare_clinical runs/spare_qc --bin 6
"""

import argparse
import csv
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from xray2ct.deform import TUMOR  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--bin", type=int, default=6)
    p.add_argument("--per-page", type=int, default=6)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.data / "index.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["ok"] == "True" and int(r["bin"]) == args.bin]
    seen, todo = set(), []
    for r in rows:
        if r["scan"] not in seen:
            seen.add(r["scan"])
            todo.append(r)
    for page in range(0, len(todo), args.per_page):
        chunk = todo[page:page + args.per_page]
        fig, ax = plt.subplots(len(chunk), 4, figsize=(12, 3 * len(chunk)), squeeze=False)
        for i, r in enumerate(chunk):
            pl = torch.load(args.data / r["plan"], weights_only=False)
            gt = torch.load(args.data / r["gt"], weights_only=False)
            tum = pl["labels"] == TUMOR
            c = torch.nonzero(tum).float().mean(0).round().long() if tum.any() else torch.tensor(pl["ct"].shape) // 2
            for j, (vol, name) in enumerate(((pl["ct"], "plan (after setup)"), (gt["ct"], "treatment day"))):
                ax_ = vol[:, :, c[2]].T.flip(0)
                cor = vol[:, c[1], :].T.flip(0)
                ax[i, 2 * j].imshow(ax_, cmap="gray", vmin=-1000, vmax=400)
                ax[i, 2 * j + 1].imshow(cor, cmap="gray", vmin=-1000, vmax=400)
                for k, sl in ((2 * j, tum[:, :, c[2]].T.flip(0)), (2 * j + 1, tum[:, c[1], :].T.flip(0))):
                    if sl.any():
                        ax[i, k].contour(sl.float(), [0.5], colors="r", linewidths=0.8)
                ax[i, 2 * j].set_title(f"{r['scan']} {name}", fontsize=8)
            extra = f"setup {r.get('bone_shift_mm', '')} mm, setup NCC {r.get('bone_ncc', '')}"
            ax[i, 3].set_title(f"truth {r['shift_mm']} mm (NCC {r['shift_ncc']}); {extra}", fontsize=7)
        for a in ax.flat:
            a.axis("off")
        fig.tight_layout()
        fig.savefig(args.out / f"qc_b{args.bin}_{page // args.per_page}.png", dpi=55)
        plt.close(fig)
    print(f"{len(todo)} scans -> {args.out}")


if __name__ == "__main__":
    main()
