"""Train the conditional diffusion prior over deformation control grids (step M2 of
docs/diffusion_prior_plan.md) on the 4D-Lung fields of scripts/fields_4dlung.py.

The patients of --fold are left out (the model for fold f is only ever used on fold f); their
fields give the held-out denoising loss. Augmentation: left-right flip of the condition and the
field (the R component changes sign). EMA weights are saved.

    uv run python scripts/train_diffusion.py --fields data/fields_4dlung/v1 --data data/4dlung_processed \
        --fold 0 --steps 20000 --out runs/diffusion/fold0.pt --device cpu
"""

import argparse
import copy
import csv
import time
from pathlib import Path

import torch

from xray2ct.data import hu_to_mu
from xray2ct.deform import TUMOR
from xray2ct.diffusion import EDM, cond_grid, sample
from xray2ct.motion_prior import patient_folds


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fields", required=True)
    p.add_argument("--data", default="data/4dlung_processed")
    p.add_argument("--fold", type=int, required=True, help="patients left out (-1: train on all)")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--kind", choices=["intra", "inter", "both"], default="both",
                   help="fields used (gate M0 passed for intra only: inter fields are not validated)")
    p.add_argument("--device", default="cpu")
    return p.parse_args()


def load_set(fields, data, rows, c):
    """Stacked (ctrl, cond, kind) for the given index rows; one condition per planning CT."""
    conds, cache = [], {}
    for r in rows:
        if r["plan"] not in cache:
            p = torch.load(data / r["plan"], weights_only=False)
            cache[r["plan"]] = cond_grid(hu_to_mu(p["ct"].float()), p["labels"] == TUMOR, c)
        conds.append(cache[r["plan"]])
    ctrls = torch.stack([torch.load(fields / f"{r['id']}.pt", weights_only=False)["ctrl"] for r in rows])
    kinds = torch.tensor([int(r["kind"] == "inter") for r in rows])
    return ctrls, torch.stack(conds), kinds


def flip_lr(ctrl, cond):
    """Mirror across the sagittal plane (axis 0 = R): the field's R component changes sign."""
    ctrl = ctrl.flip(2) * torch.tensor([-1.0, 1.0, 1.0], device=ctrl.device).view(1, 3, 1, 1, 1)
    return ctrl, cond.flip(2)


@torch.no_grad()
def heldout_loss(model, x, cond, kind, sigmas=(0.5, 2.0, 8.0, 64.0), gen=None):
    """Denoising MSE (mm^2) at fixed noise levels, a stable number to compare checkpoints."""
    out = []
    for s in sigmas:
        noise = torch.randn(x.shape, generator=gen, device=x.device) * s
        sv = torch.full((x.shape[0],), s, device=x.device)
        d = torch.cat([model(x[i:i + 32] + noise[i:i + 32], sv[i:i + 32], cond[i:i + 32], kind[i:i + 32])
                       for i in range(0, len(x), 32)])
        out.append((d - x).square().mean().item())
    return out


def main():
    a = parse_args()
    torch.manual_seed(a.seed)
    fields, data, dev = Path(a.fields), Path(a.data), torch.device(a.device)
    rows = []
    for f in sorted(fields.glob("index_*.csv")):
        with open(f) as fh:
            rows += list(csv.DictReader(fh))
    folds = patient_folds(r["patient"] for r in rows)
    kind_ok = lambda r: a.kind == "both" or r["kind"] == a.kind  # noqa: E731
    rows = [r for r in rows if kind_ok(r)]
    train = [r for r in rows if folds[r["patient"]] != a.fold]
    held = [r for r in rows if folds[r["patient"]] == a.fold]
    c = torch.load(fields / f"{rows[0]['id']}.pt", weights_only=False)["ctrl"].shape[-1]
    x, cond, kind = (t.to(dev) for t in load_set(fields, data, train, c))
    hx, hcond, hkind = (t.to(dev) for t in load_set(fields, data, held, c)) if held else (None,) * 3
    sigma_data = x.std().item()
    sigma_max = 1.5 * x.flatten(1).norm(dim=1).max().item()  # beyond the largest field (L2, mm)
    print(f"fold {a.fold}: {len(train)} training fields ({len(set(r['patient'] for r in train))} patients), "
          f"{len(held)} held out; sigma_data {sigma_data:.2f} mm, sigma_max {sigma_max:.0f} mm", flush=True)
    model = EDM(sigma_data, sigma_max).to(dev)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    gen = torch.Generator(device=dev).manual_seed(1)
    t0, run = time.time(), 0.0
    for step in range(1, a.steps + 1):
        i = torch.randint(len(x), (a.batch,), device=dev)
        xb, cb = x[i], cond[i]
        flip = torch.rand(a.batch, device=dev) < 0.5
        fx, fc = flip_lr(xb, cb)
        xb = torch.where(flip.view(-1, 1, 1, 1, 1), fx, xb)
        cb = torch.where(flip.view(-1, 1, 1, 1, 1), fc, cb)
        loss = model.loss(xb, cb, kind[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - a.ema)
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 1000 == 0 or step == a.steps:
            msg = f"step {step}: loss {run:.4f}"
            if hx is not None:
                msg += " | held-out MSE at sigma 0.5/2/8/64 mm: " + " / ".join(
                    f"{v:.3f}" for v in heldout_loss(ema, hx, hcond, hkind, gen=gen))
            print(msg + f" ({time.time() - t0:.0f} s)", flush=True)
    if hx is not None:  # sample amplitude check (a collapsed sampler gives fields far smaller than the data)
        with torch.no_grad():
            rms = lambda v: v.square().mean((1, 2, 3, 4)).sqrt()  # noqa: E731
            j = torch.linspace(0, len(hx) - 1, 8).long()
            xs = sample(ema, hcond[j], hkind[j], (8, *hx.shape[1:]), generator=gen)
            print(f"held-out sample RMS {rms(xs).mean():.2f} mm vs true fields {rms(hx).mean():.2f} mm", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"ema": ema.state_dict(), "sigma_data": sigma_data, "sigma_max": sigma_max, "fold": a.fold, "c": c,
                "train_patients": sorted({r["patient"] for r in train}), "args": vars(a)}, a.out)


if __name__ == "__main__":
    main()
