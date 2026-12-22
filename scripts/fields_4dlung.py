"""Deformation fields between real CTs of 4D-Lung (training data of the deformation prior, step M0 of
docs/diffusion_prior_plan.md), by 3D/3D registration (xray2ct.register3d).

Pairs (moving = planning CT, phase 50 %):
  intra  phase 50 % -> every other phase of the same session (breathing);
  inter  phase 50 % of session a -> phase 50 % of session b (every ordered pair of sessions of a
         patient), b first aligned on the bones of a (deform.bone_align), CT couch removed in both.
Per pair: the control grid (3, c, c, c) in mm (warp(plan, u) ~ target, deform conventions) in
<out>/<id>.pt, and a row in <out>/index_<shard>.csv with checks against the target's own contours:
tumor centroid error and Dice before / after, lung Dice, Jacobian (folds), similarity.

    uv run python scripts/fields_4dlung.py --data data/4dlung_processed --out data/fields_4dlung/v1 \
        --pairs intra --split dev --shard 0 --nshards 1
"""

import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

import torch

from xray2ct.data import hu_to_mu
from xray2ct.deform import LUNG, TUMOR, bone_align, couch_mask, mask_centroid, warp
from xray2ct.register3d import field_from_ctrl, jacobian_det, register3d

DEV_PATIENTS = 5  # same split as scripts/rt_eval.py


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/4dlung_processed")
    p.add_argument("--out", required=True)
    p.add_argument("--pairs", choices=["intra", "inter", "both"], default="both")
    p.add_argument("--split", choices=["dev", "all"], default="all")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--reg", type=float, default=1.0, help="diffusion regularization weight")
    p.add_argument("--win", type=int, default=7, help="local NCC window (voxels)")
    p.add_argument("--iters", type=int, default=150, help="iterations per level")
    p.add_argument("--limit", type=int)
    p.add_argument("--device", default="cpu")
    return p.parse_args()


def list_pairs(root, which, split):
    sessions = defaultdict(dict)  # (patient, date, study) -> {phase: file}
    with open(root / "index.csv") as f:
        for r in csv.DictReader(f):
            if r["ok"] == "True":
                sessions[(r["patient"], r["date"], r["study"])][int(float(r["phase"]))] = r["file"]
    patients = sorted({k[0] for k in sessions})
    keep = set(patients[:DEV_PATIENTS] if split == "dev" else patients)
    sid = lambda k: f"{k[0]}_{k[1]}_{k[2][-4:]}"  # noqa: E731  two studies can share a date
    pairs = []
    for k, ph in sorted(sessions.items()):
        if k[0] in keep and which in ("intra", "both") and 50 in ph:
            pairs += [(f"{sid(k)}_p50to{q:02d}", k[0], "intra", ph[50], ph[q]) for q in sorted(ph) if q != 50]
    if which in ("inter", "both"):
        by_patient = defaultdict(list)
        for k, ph in sorted(sessions.items()):
            if k[0] in keep and 50 in ph:
                by_patient[k[0]].append((k, ph[50]))
        for pat, ss in by_patient.items():
            pairs += [(f"{sid(a)}_to_{sid(b)[len(pat) + 1:]}", pat, "inter", fa, fb)
                      for a, fa in ss for b, fb in ss if a != b]
    return pairs


def dice(a, b):
    a, b = a > 0.5, b > 0.5
    s = a.sum().item() + b.sum().item()
    return 2 * (a & b).sum().item() / s if s else float("nan")


def main():
    args = parse_args()
    root, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pairs = list_pairs(root, args.pairs, args.split)[: args.limit][args.shard :: args.nshards]
    rows_path = out / f"index_{args.shard}.csv"
    done = set()
    if rows_path.exists():
        with open(rows_path) as f:
            done = {r["id"] for r in csv.DictReader(f)}
    print(f"{len(pairs)} pairs in this shard, {len(done)} already done", flush=True)
    dev = torch.device(args.device)
    for i, (pid, patient, kind, f_plan, f_target) in enumerate(pairs):
        if pid in done:
            continue
        t0 = time.time()
        p, t = (torch.load(root / x, weights_only=False) for x in (f_plan, f_target))
        mu0, lab0 = hu_to_mu(p["ct"].float()).to(dev), p["labels"].to(dev)
        mut, labt, fovt = hu_to_mu(t["ct"].float()).to(dev), t["labels"].to(dev), t["fov"].to(dev)
        bone_shift, bone_ncc = 0.0, float("nan")
        if kind == "inter":  # target in the planning frame, bones on bones, couch removed
            mu0 = mu0.masked_fill(couch_mask(mu0), 0.0)
            mut = mut.masked_fill(couch_mask(mut), 0.0)
            u_bone, bone_ncc = bone_align(mu0, mut)
            mut = warp(mut, u_bone)
            labt = warp(labt.float(), u_bone, mode="nearest").round().long()
            fovt = warp(fovt.float(), u_bone) > 0.5
            bone_shift = u_bone.mean((0, 1, 2)).norm().item()
        ctrl, info = register3d(mut, mu0, fovt, iters=args.iters, lr=0.5, reg=args.reg, win=args.win)
        n = mu0.shape[-1]
        u = field_from_ctrl(ctrl, n)
        jac = jacobian_det(u)
        t_0, t_t = (lab0 == TUMOR).float(), (labt == TUMOR).float()
        l_0, l_t = (lab0 == LUNG).float(), (labt == LUNG).float()
        has_tumor = bool(t_0.sum() > 0 and t_t.sum() > 0)
        t_w, l_w = warp(t_0, u), warp(l_0, u)
        nan = float("nan")
        row = {"id": pid, "patient": patient, "kind": kind, "plan": f_plan, "target": f_target,
               "tumor_err_before": (mask_centroid(t_0) - mask_centroid(t_t)).norm().item() if has_tumor else nan,
               "tumor_err_after": (mask_centroid(t_w) - mask_centroid(t_t)).norm().item() if has_tumor else nan,
               "tumor_dice_before": dice(t_0, t_t) if has_tumor else nan,
               "tumor_dice_after": dice(t_w, t_t) if has_tumor else nan,
               "lung_dice_before": dice(l_0, l_t), "lung_dice_after": dice(l_w, l_t),
               "jac_min": jac.min().item(), "fold_pct": 100 * (jac <= 0).float().mean().item(),
               "u_max_mm": u.norm(dim=-1).max().item(), "u_mean_mm": u.norm(dim=-1).mean().item(),
               "lncc_before": info["lncc_before"], "lncc_after": info["lncc_after"],
               "bone_shift_mm": bone_shift, "bone_ncc": bone_ncc, "seconds": time.time() - t0}
        meta = {k: v for k, v in row.items() if k not in ("seconds",)}
        torch.save({"ctrl": ctrl.cpu().float(), "reg": args.reg, "win": args.win} | meta, out / f"{pid}.pt")
        new = not rows_path.exists()
        with open(rows_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        print(f"[{i + 1}/{len(pairs)}] {pid}: tumor {row['tumor_err_before']:.2f} -> {row['tumor_err_after']:.2f} mm, "
              f"lung dice {row['lung_dice_before']:.3f} -> {row['lung_dice_after']:.3f}, folds {row['fold_pct']:.3f} %, "
              f"{row['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
