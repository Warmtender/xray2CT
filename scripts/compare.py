"""Results table across methods, with paired Wilcoxon tests against a reference method.

    uv run python scripts/compare.py baseline0=runs/baseline0 approach1=runs/ff_v2 --split test
    uv run python scripts/compare.py none=runs/rt_none rigid=runs/rt_rigid --split val --metrics rt
    uv run python scripts/compare.py rigid=runs/rt4d_rigid deform=runs/rt4d_deform --split 4dlung_test_p50to0 --metrics rt4d --by-patient --fail 5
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


def by_patient(rows, metrics):
    groups = {}
    for i, r in rows.items():
        groups.setdefault(i.rsplit("_", 1)[0], []).append(r)
    return {p: {m: float(np.nanmean([r[m] for r in rs])) if any(np.isfinite(r[m]) for r in rs) else float("nan")
                for m in metrics} for p, rs in groups.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="name=run_dir or name=run_dir@split_tag; the first one is the reference")
    p.add_argument("--split", default="test")
    p.add_argument("--metrics", default="recon", help="recon, rt, or a comma-separated list of columns")
    p.add_argument("--by-patient", action="store_true",
                   help="average the sessions of each patient first (id = <patient>_<date>), so n = patients")
    p.add_argument("--fail", type=float, help="also print median, 95th percentile and %% of cases above this "
                   "threshold for the first metric (e.g. 5 for tumor_err_mm)")
    args = p.parse_args()
    METRICS = METRIC_SETS.get(args.metrics) or args.metrics.split(",")

    runs = dict(r.split("=", 1) for r in args.runs)
    data = {name: load(*(d.split("@", 1) if "@" in d else (d, args.split)), METRICS) for name, d in runs.items()}
    if args.by_patient:
        data = {name: by_patient(d, METRICS) for name, d in data.items()}
    ids = sorted(set.intersection(*(set(v) for v in data.values())))
    ref = next(iter(data))
    print(f"{len(ids)} subjects common to all runs; p-values: paired Wilcoxon vs {ref}\n")

    print(f"{'method':<14}" + "".join(f"{m:>26}" for m in METRICS))
    for name, d in data.items():
        cells = []
        for m in METRICS:
            x = np.array([d[i][m] for i in ids])
            y = np.array([data[ref][i][m] for i in ids])
            ok = np.isfinite(x) & np.isfinite(y)  # e.g. heart Dice is NaN where the heart is not contoured
            cell = f"{x[ok].mean():.3f} ± {x[ok].std():.3f}" if ok.any() else "n/a"
            if name != ref and ok.any():
                pval = wilcoxon(x[ok], y[ok]).pvalue if np.any(x[ok] != y[ok]) else 1.0
                cell += f" (p={pval:.1g})"
            cells.append(cell)
        print(f"{name:<14}" + "".join(f"{c:>26}" for c in cells))

    if args.fail is not None:
        m = METRICS[0]
        print(f"\n{m}: {'median':>8} {'p95':>8} {'> ' + str(args.fail):>8}")
        for name, d in data.items():
            x = np.array([d[i][m] for i in ids])
            x = x[np.isfinite(x)]
            print(f"{name:<14}{np.median(x):>8.2f} {np.percentile(x, 95):>8.2f} {100 * (x > args.fail).mean():>7.0f}%")


if __name__ == "__main__":
    main()
