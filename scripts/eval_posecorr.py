"""Test-time pose estimation by 2D/3D registration with DiffDRR, then precise reconstruction.

The radiographs are rendered with an unknown pose error (same perturbations as
scripts/robustness.sh, so results pair with it). Per patient:
  1. coarse volume from the pose-tolerant model (--coarse, e.g. runs/ff_poseunk) at the current
     pose estimate (nominal at first);
  2. registration: optimize a 6-DoF correction per view (3 Euler angles, 3 translations) so that
     DRRs of the coarse volume match the radiographs (normalized cross-correlation, 2 scales);
  3. repeat 1-2 for --rounds; final volume from the precise model (--fine, e.g. runs/ff_bone4)
     at the estimated pose.
--mode selfcons skips the coarse model: it optimizes the pose through the precise network so
that its own prediction reprojects onto both radiographs (at a wrong pose the two views disagree).
Registering to a volume predicted from the same images at the nominal pose (mode register) is
circular: that volume already matches the images at the nominal pose.
--mode nominal (fine model, nominal pose: no correction) and --mode oracle (fine model, true
pose: upper bound) give the reference rows. Every mode logs the self-consistency at the nominal
and at the true pose (sc_nominal, sc_true): selfcons can only work if sc_true > sc_nominal.

    uv run python scripts/eval_posecorr.py --coarse runs/ff_poseunk --fine runs/ff_bone4 \\
        --test-rot-err 4 --test-trans-err 10 --out runs/posecorr

Writes <out>/eval_<split>_rot*_tr*_noise0{.json,_per_subject.csv}, readable by compare.py with
--split <split>_rot*_tr*_noise0.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from train import Pipeline  # noqa: E402

from xray2ct.dataset import CTBank  # noqa: E402
from xray2ct.evaluation import load_labels, subject_metrics, summarize, write_rows  # noqa: E402

TRANS_UNIT = 2.5  # mm per optimization unit (rotation unit: 1 degree)


def load_pipe(run, template, device):
    a = json.loads((Path(run) / "args.json").read_text())
    a.update(device=device, refine_iters=0)
    pipe = Pipeline(argparse.Namespace(**a), template)
    ck = torch.load(Path(run) / "best.pt", map_location=device, weights_only=False)
    pipe.model.load_state_dict(ck["model"])
    pipe.model.eval()
    return pipe


def ncc(a, b, eps=1e-6):
    """Zero-normalized cross-correlation per image: (K, H, W) x2 -> (K,)."""
    a = a - a.mean((-1, -2), keepdim=True)
    b = b - b.mean((-1, -2), keepdim=True)
    return (a * b).sum((-1, -2)) / ((a.square().sum((-1, -2)) * b.square().sum((-1, -2))).sqrt() + eps)


def similarity(drr, img):
    """Mean NCC at full resolution and 4x downsampled (the coarse scale widens the capture range)."""
    lo = lambda x: F.avg_pool2d(x[:, None], 4)[:, 0]  # noqa: E731
    return 0.5 * (ncc(drr, img) + ncc(lo(drr), lo(img))).mean()


def register(proj, volume, imgs, rot, trans, iters, lr):
    """Optimize per-view corrections of (rot, trans) (1, K, 3) so DRR(volume) matches imgs (K, H, W)."""
    delta = torch.zeros(*rot.shape[:-1], 6, device=rot.device, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    vol = volume.detach()[None]
    for _ in range(iters):
        r = rot + torch.deg2rad(delta[..., :3])
        t = trans + TRANS_UNIT * delta[..., 3:]
        loss = 1 - similarity(proj(vol, proj.to_pose(r, t))[0], imgs)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        return rot + torch.deg2rad(delta[..., :3]), trans + TRANS_UNIT * delta[..., 3:], 1 - loss.item()


def self_consistency(pipe, imgs, rot, trans):
    """Similarity between the radiographs and the reprojection of the network's own prediction."""
    pose = pipe.proj.to_pose(rot, trans)
    pred = pipe.predict(imgs, pose)
    return similarity(pipe.proj(pred, pose)[0], imgs[0])


def register_selfcons(pipe, imgs, rot, trans, iters, lr):
    """Optimize per-view pose corrections through the network: maximize self-consistency."""
    delta = torch.zeros(*rot.shape[:-1], 6, device=rot.device, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    for _ in range(iters):
        sim = self_consistency(pipe, imgs, rot + torch.deg2rad(delta[..., :3]), trans + TRANS_UNIT * delta[..., 3:])
        opt.zero_grad(set_to_none=True)
        (1 - sim).backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        return rot + torch.deg2rad(delta[..., :3]), trans + TRANS_UNIT * delta[..., 3:], sim.item()


def pose_errors(rot, trans, true_rot, true_trans):
    return {"rot_err_deg": torch.rad2deg((rot - true_rot).abs()).mean().item(),
            "trans_err_mm": (trans - true_trans).abs().mean().item()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--coarse", default="runs/ff_poseunk", help="pose-tolerant run, used for registration")
    p.add_argument("--fine", default="runs/ff_bone4", help="precise run, used for the final volume")
    p.add_argument("--mode", choices=["selfcons", "register", "nominal", "oracle"], default="selfcons")
    p.add_argument("--data", default="data/processed")
    p.add_argument("--split", default="test")
    p.add_argument("--test-rot-err", type=float, default=4.0)
    p.add_argument("--test-trans-err", type=float, default=10.0)
    p.add_argument("--rounds", type=int, default=2, help="register mode only")
    p.add_argument("--reg-iters", type=int, default=150)
    p.add_argument("--reg-lr", type=float, default=0.1)
    p.add_argument("--out", default="runs/posecorr", help="mode selfcons; other modes append _<mode>")
    p.add_argument("--limit", type=int)
    p.add_argument("--seed", type=int, default=0, help="must match the robustness sweep (train.py --seed)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    out = Path(args.out) if args.mode == "selfcons" else Path(f"{args.out}_{args.mode}")
    out.mkdir(parents=True, exist_ok=True)
    bank = CTBank(args.data, args.split, args.device, args.limit)
    fine = load_pipe(args.fine, bank.template, args.device)
    fine.model.requires_grad_(False)
    coarse = load_pipe(args.coarse, bank.template, args.device) if args.mode == "register" else None
    proj = fine.proj

    torch.manual_seed(args.seed)  # same perturbations as train.py --eval-only --test-rot-err ...
    rows, t0 = [], time.time()
    for i, sid in enumerate(bank.ids):
        mu, fov = bank.mu[i : i + 1].float(), bank.fov[i : i + 1]
        # Same random calls, in the same order, as Pipeline.simulate at evaluation.
        nom_rot, nom_trans = proj.nominal_params(1)
        true_rot = nom_rot + math.radians(args.test_rot_err) * torch.randn_like(nom_rot)
        true_trans = nom_trans + args.test_trans_err * torch.randn_like(nom_trans)
        proj.poses(1)
        with torch.no_grad():
            imgs = proj(mu, proj.to_pose(true_rot, true_trans))  # (1, K, H, W)

        rot, trans, sim = nom_rot, nom_trans, float("nan")
        with torch.no_grad():
            sc_nom = self_consistency(fine, imgs, nom_rot, nom_trans).item()
            sc_true = self_consistency(fine, imgs, true_rot, true_trans).item()
        if args.mode == "oracle":
            rot, trans = true_rot, true_trans
        elif args.mode == "register":
            for _ in range(args.rounds):
                with torch.no_grad():
                    vol = coarse.predict(imgs, proj.to_pose(rot, trans))[0]
                with torch.enable_grad():
                    rot, trans, sim = register(proj, vol, imgs[0], rot, trans, args.reg_iters, args.reg_lr)
        elif args.mode == "selfcons":
            with torch.enable_grad():
                rot, trans, sim = register_selfcons(fine, imgs, rot, trans, args.reg_iters, args.reg_lr)
        with torch.no_grad():
            pred = fine.predict(imgs, proj.to_pose(rot, trans))
        m = subject_metrics(pred[0], mu[0], fov[0], load_labels(args.data, sid))
        before = pose_errors(nom_rot, nom_trans, true_rot, true_trans)
        after = pose_errors(rot, trans, true_rot, true_trans)
        rows.append({"id": sid} | m | {"ncc": sim, "sc_nominal": sc_nom, "sc_true": sc_true, "rot_err_deg_before": before["rot_err_deg"],
                                       "trans_err_mm_before": before["trans_err_mm"]} | after)
        print(f"[{i + 1}/{len(bank)}] {sid} psnr {m['psnr']:.2f} dice_lab {m['dice_bone_labels']:.3f} "
              f"rot {before['rot_err_deg']:.2f}->{after['rot_err_deg']:.2f} deg "
              f"trans {before['trans_err_mm']:.1f}->{after['trans_err_mm']:.1f} mm "
              f"sc nom {sc_nom:.4f} true {sc_true:.4f} "
              f"({time.time() - t0:.0f} s)", flush=True)

    tag = f"{args.split}_rot{args.test_rot_err:g}_tr{args.test_trans_err:g}_noise0"
    summary = summarize(rows) | {k: v for k, v in vars(args).items() if k not in ("device",)}
    write_rows(out / f"eval_{tag}_per_subject.csv", rows)
    (out / f"eval_{tag}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
