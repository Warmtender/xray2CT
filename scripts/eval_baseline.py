"""Evaluate baseline 0 (prior-free voxel optimization) with the shared protocol.

Same radiographs as approach 1's evaluation (nominal poses, no jitter, no noise), same metrics.

    uv run python scripts/eval_baseline.py --split test --out runs/baseline0
"""

import argparse
import json
from pathlib import Path

import torch

from xray2ct.dataset import CTBank, Projector
from xray2ct.evaluation import load_labels, subject_metrics, summarize, write_rows
from xray2ct.recon import ReconConfig, reconstruct


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/processed")
    p.add_argument("--split", default="test")
    p.add_argument("--out", default="runs/baseline0")
    p.add_argument("--views", type=int, default=2)
    p.add_argument("--arc", type=float, default=90.0)
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--lambda-tv", type=float, default=1e-3)
    p.add_argument("--limit", type=int)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    bank = CTBank(args.data, args.split, args.device, args.limit)
    proj = Projector(bank.template, args.views, args.arc).to(args.device)
    cfg = ReconConfig(iters=args.iters, lr=args.lr, lambda_tv=args.lambda_tv)
    pose = proj.poses(1)  # nominal poses, no jitter

    rows = []
    for i, sid in enumerate(bank.ids):
        mu, fov = bank.mu[i].float(), bank.fov[i]
        with torch.no_grad():
            observed = proj(mu[None], pose)[0][:, None]  # (K, 1, H, W)
        pred, _ = reconstruct(proj.drr, pose, observed, cfg, log_every=10**9)
        m = subject_metrics(pred, mu, fov, load_labels(args.data, sid))
        rows.append({"id": sid} | m)
        print(f"[{i + 1}/{len(bank)}] {sid}: psnr {m['psnr']:.2f} ssim {m['ssim']:.3f}", flush=True)

    summary = summarize(rows) | {"method": "baseline0", "split": args.split, "iters": args.iters}
    write_rows(out / f"eval_{args.split}_per_subject.csv", rows)
    (out / f"eval_{args.split}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
