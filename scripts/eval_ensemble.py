"""Deep-ensemble evaluation: mean prediction + voxel-wise uncertainty, and its calibration.

Each run directory must contain args.json and best.pt (models trained with different --seed).
Reports the usual metrics for the ensemble mean, and how well the ensemble spread (std across
models) predicts the actual error:
  - spearman: rank correlation between std and |error| over voxels inside the FOV;
  - decile table: mean |error| in each decile of std (should increase from low to high std).

    uv run python scripts/eval_ensemble.py runs/ff_s0 runs/ff_s1 runs/ff_s2 runs/ff_s3 runs/ff_s4 \
        --split test --out runs/ensemble5
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from train import Pipeline  # noqa: E402

from xray2ct.dataset import CTBank  # noqa: E402
from xray2ct.evaluation import load_labels, subject_metrics, summarize, write_rows  # noqa: E402

N_BINS = 10


def load_members(runs, template, device):
    members = []
    for r in runs:
        a = json.loads((Path(r) / "args.json").read_text())
        a.update(device=device, refine_iters=0)
        pipe = Pipeline(argparse.Namespace(**a), template)
        ck = torch.load(Path(r) / "best.pt", map_location=device, weights_only=False)
        pipe.model.load_state_dict(ck["model"])
        pipe.model.eval()
        members.append(pipe)
    return members


def save_figure(path, gt, mean, std, err):
    c = gt.shape[1] // 2
    panels = [("GT", gt, 2.0, "gray"), ("ensemble mean", mean, 2.0, "gray"),
              ("|error|", err, 0.5, "magma"), ("ensemble std", std, None, "magma")]
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.6))
    for a, (t, v, vmax, cmap) in zip(ax, panels):
        a.imshow(v[:, c, :].T.flip(0).cpu(), cmap=cmap, vmin=0, vmax=vmax)
        a.set_title(f"{t} (coronal)", fontsize=9)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--data", default="data/processed")
    p.add_argument("--split", default="test")
    p.add_argument("--out", default="runs/ensemble")
    p.add_argument("--limit", type=int)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    bank = CTBank(args.data, args.split, args.device, args.limit)
    members = load_members(args.runs, bank.template, args.device)
    print(f"{len(members)} members, {len(bank)} subjects")

    rows, all_std, all_err = [], [], []
    for i, sid in enumerate(bank.ids):
        mu, fov = bank.mu[i : i + 1].float(), bank.fov[i : i + 1]
        imgs, pose, _ = members[0].simulate(mu, train=False)  # deterministic: same for all members
        preds = torch.stack([m.predict(imgs, pose)[0] for m in members])
        mean, std = preds.mean(0), preds.std(0)
        err = (mean - mu[0]).abs()
        m = subject_metrics(mean, mu[0], fov[0], load_labels(args.data, sid))
        s, e = std[fov[0]].cpu().numpy(), err[fov[0]].cpu().numpy()
        sub = np.random.default_rng(0).choice(len(s), min(len(s), 200_000), replace=False)
        m["spearman_std_err"] = float(spearmanr(s[sub], e[sub]).statistic)
        m["mean_std"] = float(s.mean())
        rows.append({"id": sid} | m)
        all_std.append(s[sub])
        all_err.append(e[sub])
        if i == 0:
            save_figure(out / f"ensemble_{args.split}.png", mu[0] * fov[0], mean * fov[0], std * fov[0], err * fov[0])
        print(f"[{i + 1}/{len(bank)}] {sid}: psnr {m['psnr']:.2f} spearman {m['spearman_std_err']:.3f}", flush=True)

    # calibration curve: mean |error| per decile of ensemble std, pooled over subjects
    s, e = np.concatenate(all_std), np.concatenate(all_err)
    edges = np.quantile(s, np.linspace(0, 1, N_BINS + 1))
    bins = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, N_BINS - 1)
    curve = [{"decile": b + 1, "mean_std": float(s[bins == b].mean()), "mean_abs_err": float(e[bins == b].mean())}
             for b in range(N_BINS)]

    summary = summarize(rows) | {"members": len(members), "runs": args.runs, "calibration": curve}
    write_rows(out / f"eval_{args.split}_per_subject.csv", rows)
    (out / f"eval_{args.split}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "calibration"}, indent=2))
    print("\ndecile  mean_std  mean_|err|")
    for c in curve:
        print(f"{c['decile']:>6}  {c['mean_std']:.4f}    {c['mean_abs_err']:.4f}")


if __name__ == "__main__":
    main()
