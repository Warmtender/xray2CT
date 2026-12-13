"""Train the feed-forward radiographs -> CT network (approach 1).

Each step: sample CTs from the train split, render K DRRs on the GPU with random pose jitter
and noise, predict the volume, and minimize
    L1(mu_pred, mu) inside the scanned FOV  +  lambda_proj * L1(DRR(mu_pred), DRRs) / IMG_SCALE.

Checkpoints go to <out>/last.pt and the run resumes from it automatically, so a job can be
resubmitted after hitting the cluster time limit. SIGTERM / SIGUSR1 save before exiting.

    uv run python scripts/train.py --data data/processed --out runs/ff_v2
    uv run python scripts/train.py --data data/processed --out runs/ff_v2 --eval-only --eval-split test
"""

import argparse
import json
import signal
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from xray2ct.data import bone_density_threshold
from xray2ct.dataset import CTBank, Projector
from xray2ct.evaluation import load_labels, subject_metrics, summarize, write_rows
from xray2ct.model import IMG_SCALE, XrayToCT
from xray2ct.recon import ReconConfig, reconstruct


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/processed")
    p.add_argument("--out", default="runs/ff")
    p.add_argument("--views", type=int, default=2)
    p.add_argument("--arc", type=float, default=90.0)
    p.add_argument("--steps", type=int, default=50_000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lambda-proj", type=float, default=0.1)
    p.add_argument("--bone-weight", type=float, default=0.0,
                   help="extra L1 weight on voxels that are bone in the target (mu > 1.35)")
    p.add_argument("--rot-jitter", type=float, default=2.0, help="std of view rotation noise, degrees")
    p.add_argument("--trans-jitter", type=float, default=5.0, help="std of source translation noise, mm")
    p.add_argument("--noise", type=float, default=0.01, help="relative Gaussian noise on DRRs")
    p.add_argument("--pose-unknown", action="store_true",
                   help="train: give the model the nominal pose, not the jittered one used to render")
    p.add_argument("--width", type=int, default=32, help="network width")
    p.add_argument("--coarse", type=int, default=48, help="lifting grid size (output is 2x)")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--val-every", type=int, default=2000)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--limit", type=int, help="subjects per split (debugging)")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--eval-split", default="val")
    p.add_argument("--refine-iters", type=int, default=0,
                   help="eval only: test-time refinement of the prediction with DiffDRR (0 = off)")
    p.add_argument("--refine-lr", type=float, default=0.01)
    p.add_argument("--refine-tv", type=float, default=1e-3)
    p.add_argument("--test-rot-err", type=float, default=0.0,
                   help="eval: std of the unknown pose rotation error, degrees (the model is given the nominal pose)")
    p.add_argument("--test-trans-err", type=float, default=0.0, help="eval: std of the unknown pose translation error, mm")
    p.add_argument("--test-noise", type=float, default=0.0, help="eval: relative Gaussian noise on the radiographs")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def amp_dtype(device: str):
    if device != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


class Pipeline:
    def __init__(self, args, template):
        self.args = args
        self.proj = Projector(template, args.views, args.arc).to(args.device)
        self.model = XrayToCT(args.views, coarse=args.coarse, width=args.width).to(args.device)
        g = args.coarse
        self.pts = self.proj.voxel_centers(g)  # (G^3, 3) world
        lin = torch.linspace(-1, 1, g, device=args.device)
        self.coords = torch.stack(torch.meshgrid(lin, lin, lin, indexing="ij"), -1).view(-1, 3)
        self.dtype = amp_dtype(args.device)

    def simulate(self, mu, train: bool):
        """Render radiographs; return them with the pose the model is told.

        Returns (imgs, pose given to the model, true pose used to render).
        Training: the model gets the jittered pose (augmentation), or the nominal one with
        --pose-unknown, so it learns to tolerate geometry errors.
        Evaluation: images are rendered with a perturbed (true) pose, but the model only gets the
        nominal pose, as with an imperfectly calibrated scanner. Defaults (0) give the ideal case.
        """
        a = self.args
        if train:
            rot, trans, noise = a.rot_jitter, a.trans_jitter, a.noise
        else:
            rot, trans, noise = (getattr(a, k, 0.0) for k in ("test_rot_err", "test_trans_err", "test_noise"))
        true_pose = self.proj.poses(mu.shape[0], rot, trans)
        with torch.no_grad():
            imgs = self.proj(mu, true_pose)
            if noise > 0:
                imgs = imgs + noise * imgs.std() * torch.randn_like(imgs)
        nominal = self.proj.poses(mu.shape[0])  # equals true_pose when rot = trans = 0
        known = train and not getattr(a, "pose_unknown", False)
        return imgs, (true_pose if known else nominal), true_pose

    def predict(self, imgs, pose):
        b = imgs.shape[0]
        uv = self.proj.project_points(pose, self.pts.expand(b * self.args.views, -1, -1))
        with torch.autocast("cuda", dtype=self.dtype, enabled=self.dtype is not None):
            mu = self.model(imgs, uv, self.coords)
        return mu.float()


def save_ckpt(path, pipe, opt, scaler, step, best):
    tmp = path.with_suffix(".tmp")
    torch.save({"model": pipe.model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                "step": step, "best": best, "args": vars(pipe.args)}, tmp)
    tmp.replace(path)


@torch.no_grad()
def validate(pipe, bank, out_png=None, max_subjects=None, return_rows=False):
    pipe.model.eval()
    rows = []
    n = len(bank) if max_subjects is None else min(len(bank), max_subjects)
    for i in range(n):
        mu, fov = bank.mu[i : i + 1].float(), bank.fov[i : i + 1]
        imgs, pose, _ = pipe.simulate(mu, train=False)
        pred = pipe.predict(imgs, pose)
        if pipe.args.refine_iters > 0:
            a = pipe.args
            cfg = ReconConfig(iters=a.refine_iters, lr=a.refine_lr, lambda_tv=a.refine_tv)
            with torch.enable_grad():
                refined, _ = reconstruct(pipe.proj.drr, pose, imgs[0][:, None], cfg, init=pred[0], progress=False)
            pred = refined[None]
        m = subject_metrics(pred[0], mu[0], fov[0], load_labels(pipe.args.data, bank.ids[i]))
        rows.append({"id": bank.ids[i]} | m)
        if i == 0 and out_png is not None:
            save_figure(out_png, imgs[0], mu[0], (pred * fov)[0])
    pipe.model.train()
    return (summarize(rows), rows) if return_rows else summarize(rows)


def save_figure(path, imgs, gt, pred):
    gt, pred = gt.cpu(), pred.cpu()
    k = imgs.shape[0]
    c = gt.shape[0] // 2
    panels = [(f"input view {v}", imgs[v].cpu(), None) for v in range(k)]
    panels += [("GT coronal", gt[:, c, :].T.flip(0), 2.0), ("pred coronal", pred[:, c, :].T.flip(0), 2.0),
               ("GT sagittal", gt[c, :, :].T.flip(0), 2.0), ("pred sagittal", pred[c, :, :].T.flip(0), 2.0),
               ("GT axial", gt[:, :, c].T.flip(0), 2.0), ("pred axial", pred[:, :, c].T.flip(0), 2.0)]
    fig, ax = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.2))
    for a, (t, im, vmax) in zip(ax, panels):
        a.imshow(im, cmap="gray", vmin=0, vmax=vmax)
        a.set_title(t, fontsize=9)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "last.pt"

    val = CTBank(args.data, args.eval_split, args.device, args.limit)
    pipe = Pipeline(args, val.template)
    print(f"model: {sum(p.numel() for p in pipe.model.parameters()) / 1e6:.1f} M params, device {args.device}, amp {pipe.dtype}")
    opt = torch.optim.AdamW(pipe.model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(enabled=pipe.dtype == torch.float16)
    step, best = 0, -1.0
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=args.device, weights_only=False)
        pipe.model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        step, best = ck["step"], ck["best"]
        print(f"resumed from step {step}")

    if args.eval_only:
        if (out / "best.pt").exists():
            pipe.model.load_state_dict(torch.load(out / "best.pt", map_location=args.device, weights_only=False)["model"])
        tag = args.eval_split + (f"_refine{args.refine_iters}" if args.refine_iters else "")
        if args.test_rot_err or args.test_trans_err or args.test_noise:
            tag += f"_rot{args.test_rot_err:g}_tr{args.test_trans_err:g}_noise{args.test_noise:g}"
        torch.manual_seed(args.seed)  # same perturbation directions at every level: paired comparison
        m, rows = validate(pipe, val, out / f"eval_{tag}.png", return_rows=True)
        write_rows(out / f"eval_{tag}_per_subject.csv", rows)
        print(json.dumps(m, indent=2))
        (out / f"eval_{tag}.json").write_text(json.dumps(m, indent=2))
        return

    train = CTBank(args.data, "train", args.device, args.limit)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.02, last_epoch=step - 1 if step else -1)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    stop = {"flag": False}
    for sig in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, lambda *_: stop.update(flag=True))

    log = open(out / "log.jsonl", "a")
    t0, acc = time.time(), {"vol": 0.0, "proj": 0.0, "n": 0}
    while step < args.steps and not stop["flag"]:
        _, mu, fov = train.sample(args.batch_size)
        imgs, pose, true_pose = pipe.simulate(mu, train=True)
        pred = pipe.predict(imgs, pose)
        weight = 1.0 + args.bone_weight * (mu > bone_density_threshold(None)).float()
        loss_vol = ((pred - mu).abs() * weight)[fov].mean()
        loss = loss_vol
        loss_proj = torch.zeros(())
        if args.lambda_proj > 0:
            loss_proj = (pipe.proj(pred, true_pose) - imgs).abs().mean() / IMG_SCALE
            loss = loss + args.lambda_proj * loss_proj
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        acc["vol"] += loss_vol.item()
        acc["proj"] += loss_proj.item()
        acc["n"] += 1

        if step % args.log_every == 0:
            rec = {"step": step, "loss_vol": acc["vol"] / acc["n"], "loss_proj": acc["proj"] / acc["n"],
                   "lr": sched.get_last_lr()[0], "s_per_step": (time.time() - t0) / acc["n"]}
            if args.device == "cuda":
                free, total = torch.cuda.mem_get_info()
                rec["gpu_mem_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
                rec["gpu_mem_total_gb"] = round(total / 1e9, 1)
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            t0, acc = time.time(), {"vol": 0.0, "proj": 0.0, "n": 0}
        if step % args.val_every == 0 or step == args.steps:
            m = validate(pipe, val, out / f"val_{step:07d}.png")
            print(json.dumps({"step": step, "val": m}), flush=True)
            log.write(json.dumps({"step": step, "val": m}) + "\n")
            if m["psnr"] > best:
                best = m["psnr"]
                save_ckpt(out / "best.pt", pipe, opt, scaler, step, best)
        if step % args.save_every == 0:
            save_ckpt(ckpt_path, pipe, opt, scaler, step, best)

    save_ckpt(ckpt_path, pipe, opt, scaler, step, best)
    print(f"stopped at step {step} ({'signal' if stop['flag'] else 'done'}), best val PSNR {best:.2f}")
    sys.exit(0)


if __name__ == "__main__":
    main()
