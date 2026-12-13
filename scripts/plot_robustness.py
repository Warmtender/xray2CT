"""Plot the robustness sweep written by scripts/robustness.sh.

    uv run python scripts/plot_robustness.py runs/ff_bone4 [--split test]

Reads <run>/eval_<split>[_rot*_tr*_noise*].json and writes <run>/robustness_<split>.png and a
markdown table on stdout.
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRICS = [("psnr", "PSNR (dB)"), ("ssim", "SSIM"), ("dice_bone_labels", "Bone Dice (labels)")]


def load(run: Path, split: str):
    pat = re.compile(rf"eval_{split}(?:_rot([\d.]+)_tr([\d.]+)_noise([\d.]+))?\.json$")
    out = []
    for f in run.glob(f"eval_{split}*.json"):
        m = pat.search(f.name)
        if m:
            rot, tr, noise = (float(x) if x else 0.0 for x in m.groups())
            out.append((rot, tr, noise, json.loads(f.read_text())))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--split", default="test")
    args = p.parse_args()
    run = Path(args.run)
    res = load(run, args.split)
    clean = [r for r in res if r[:3] == (0, 0, 0)]
    if not clean:
        raise SystemExit(f"no eval_{args.split}.json in {run}: run the clean evaluation first")
    pose = sorted([r for r in res if r[2] == 0], key=lambda r: (r[0], r[1]))
    noise = sorted([r for r in res if r[0] == 0 and r[1] == 0], key=lambda r: r[2])

    print("| Pose error (rot °, trans mm) | Noise | " + " | ".join(n for _, n in METRICS) + " |")
    print("|---|---|" + "---|" * len(METRICS))
    for rot, tr, nz, m in pose + noise[1:]:
        cells = " | ".join(f"{m[k]:.3f} ± {m[k + '_std']:.3f}" for k, _ in METRICS)
        print(f"| {rot:g}, {tr:g} | {nz:g} | {cells} |")

    fig, ax = plt.subplots(2, len(METRICS), figsize=(4 * len(METRICS), 6.5))
    for j, (k, name) in enumerate(METRICS):
        for i, (rows, x, xlabel, mark) in enumerate([
            (pose, [r[0] for r in pose], "pose error std: rotation ° (translation = 2.5 mm/°)", 2),
            (noise, [r[2] for r in noise], "image noise (relative std)", 0.01),
        ]):
            a = ax[i, j]
            mean = [r[3][k] for r in rows]
            std = [r[3][k + "_std"] for r in rows]
            a.errorbar(x, mean, yerr=std, marker="o", capsize=3)
            a.axvline(mark, color="gray", ls="--", lw=1, label="training augmentation")
            a.set_xlabel(xlabel, fontsize=8)
            a.set_title(name, fontsize=10)
            a.grid(alpha=0.3)
            if i == 0 and j == 0:
                a.legend(fontsize=8)
    fig.suptitle(f"{run.name}: robustness on {args.split} (mean ± std over patients)")
    fig.tight_layout()
    fig.savefig(run / f"robustness_{args.split}.png", dpi=110)
    print(f"\nwrote {run / f'robustness_{args.split}.png'}")


if __name__ == "__main__":
    main()
