"""Results table across methods, with paired Wilcoxon tests against a reference method.

    uv run python scripts/compare.py baseline0=runs/baseline0 approach1=runs/ff_v2 --split test
    uv run python scripts/compare.py none=runs/rt_none rigid=runs/rt_rigid --split val --metrics rt
"""

import argparse
import csv

import numpy as np
from scipy.stats import wilcoxon

METRIC_SETS = {
    "recon": ["psnr", "ssim", "dice_bone_thr", "dice_bone_labels"],
    "rt": ["tumor_err_mm", "field_err_lung_mm", "field_err_vert_mm", "tumor_dice"],
    "rt4d": ["tumor_err_mm", "tumor_dice", "lung_dice", "heart_dice"],
}


def load(run_dir, split, metrics):
    with open(f"{run_dir}/eval_{split}_per_subject.csv") as f:
        return {r["id"]: {k: float(r[k]) for k in metrics} for r in csv.DictReader(f)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="name=run_dir; the first one is the reference")
    p.add_argument("--split", default="test")
    p.add_argument("--metrics", default="recon", help="recon, rt, or a comma-separated list of columns")
    args = p.parse_args()
    METRICS = METRIC_SETS.get(args.metrics) or args.metrics.split(",")

    runs = dict(r.split("=", 1) for r in args.runs)
    data = {name: load(d, args.split, METRICS) for name, d in runs.items()}
    ids = sorted(set.intersection(*(set(v) for v in data.values())))
    ref = next(iter(data))
    print(f"{len(ids)} subjects common to all runs; p-values: paired Wilcoxon vs {ref}\n")

    print(f"{'method':<14}" + "".join(f"{m:>26}" for m in METRICS))
    for name, d in data.items():
        cells = []
        for m in METRICS:
            x = np.array([d[i][m] for i in ids])
            cell = f"{x.mean():.3f} ± {x.std():.3f}"
            if name != ref:
                y = np.array([data[ref][i][m] for i in ids])
                pval = wilcoxon(x, y).pvalue if np.any(x != y) else 1.0
                cell += f" (p={pval:.1g})"
            cells.append(cell)
        print(f"{name:<14}" + "".join(f"{c:>26}" for c in cells))


if __name__ == "__main__":
    main()
