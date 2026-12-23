"""Gate M2 of docs/diffusion_prior_plan.md: is the diffusion prior a better model of real deformations
than a PCA prior, on patients it never saw? No radiographs here: priors only.

For each held-out field of --fold (its patients were left out of both priors), draw S samples from
each prior (diffusion conditioned on the planning CT and the kind of change; PCA with a ~ N(0, I))
and measure:
  coverage   min over the S samples of the RMS distance to the true control grid (mm): can the prior
             produce the real deformation? Also for the zero field and the PCA mean;
  tumor      min over samples of the error of the tumor centroid displacement (mm);
  realism    folds (% voxels with Jacobian <= 0) and mean |u| of the samples vs the true fields.

    uv run python scripts/eval_prior.py --fields data/fields_4dlung/v1 --data data/4dlung_processed \
        --fold 0 --diffusion runs/diffusion/fold0.pt --pca data/priors/pca_fold0.pt --out runs/prior_eval
"""

import argparse
import csv
import json
from pathlib import Path

import torch

from xray2ct.data import hu_to_mu
from xray2ct.deform import TUMOR, ctrl_disp, mask_centroid, warp
from xray2ct.diffusion import EDM, cond_grid, sample
from xray2ct.motion_prior import ctrl_from_coeffs, patient_folds
from xray2ct.register3d import jacobian_det


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fields", required=True)
    p.add_argument("--data", default="data/4dlung_processed")
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--diffusion", required=True)
    p.add_argument("--pca", required=True)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--limit", type=int, default=80, help="held-out fields evaluated (evenly spaced)")
    p.add_argument("--out", required=True)
    p.add_argument("--kind", choices=["intra", "inter", "both"], default="both",
                   help="fields used (gate M0 passed for intra only: inter fields are not validated)")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    fields, data, dev = Path(a.fields), Path(a.data), torch.device(a.device)
    rows = []
    for f in sorted(fields.glob("index_*.csv")):
        with open(f) as fh:
            rows += list(csv.DictReader(fh))
    folds = patient_folds(r["patient"] for r in rows)
    kind_ok = lambda r: a.kind == "both" or r["kind"] == a.kind  # noqa: E731
    rows = [r for r in rows if kind_ok(r)]
    held = sorted((r for r in rows if folds[r["patient"]] == a.fold), key=lambda r: r["id"])
    held = held[:: max(1, len(held) // a.limit)][: a.limit]
    ck = torch.load(a.diffusion, weights_only=False, map_location=dev)
    model = EDM(ck["sigma_data"], ck.get("sigma_max")).to(dev)
    model.load_state_dict(ck["ema"])
    model.eval().requires_grad_(False)
    pca = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in torch.load(a.pca, weights_only=False).items()}
    c, S = ck["c"], a.samples
    gen = torch.Generator(device=dev).manual_seed(0)
    out_rows = []
    for j, r in enumerate(held):
        pl = torch.load(data / r["plan"], weights_only=False)
        mu0, tumor = hu_to_mu(pl["ct"].float()).to(dev), (pl["labels"] == TUMOR).float().to(dev)
        n = mu0.shape[-1]
        true = torch.load(fields / f"{r['id']}.pt", weights_only=False)["ctrl"].to(dev)
        cond = cond_grid(mu0, tumor, c)[None].expand(S, -1, -1, -1, -1)
        kind = torch.full((S,), int(r["kind"] == "inter"), device=dev)
        with torch.no_grad():
            xd = sample(model, cond, kind, (S, 3, c, c, c), generator=gen)
            xp = torch.stack([ctrl_from_coeffs(pca, torch.randn(len(pca["std"]), generator=gen, device=dev))
                              for _ in range(S)])
            rms = lambda x: (x - true).square().mean((1, 2, 3, 4)).sqrt()  # noqa: E731
            has_tumor = tumor.sum() > 0
            c0 = mask_centroid(tumor)
            disp = lambda x: mask_centroid(warp(tumor, ctrl_disp(x, n))) - c0  # noqa: E731
            t_true = disp(true) if has_tumor else None
            terr = lambda xs: min((disp(x) - t_true).norm().item() for x in xs) if has_tumor else float("nan")  # noqa: E731
            jd = [jacobian_det(ctrl_disp(x, n)) for x in xd]
            row = {"id": r["id"], "patient": r["patient"], "kind": r["kind"],
                   "true_rms_mm": true.square().mean().sqrt().item(),
                   "cov_zero": rms(torch.zeros_like(true)[None]).item(),
                   "cov_pca_mean": rms(pca["mean"][None]).item(),
                   "cov_pca": rms(xp).min().item(), "cov_diff": rms(xd).min().item(),
                   "tumor_true_mm": t_true.norm().item() if has_tumor else float("nan"),
                   "tumor_zero": t_true.norm().item() if has_tumor else float("nan"),
                   "tumor_pca": terr(xp), "tumor_diff": terr(xd),
                   "diff_fold_pct": sum(100 * (d <= 0).float().mean().item() for d in jd) / S,
                   "diff_u_mean": ctrl_disp(xd[0], n).norm(dim=-1).mean().item(),
                   "true_u_mean": ctrl_disp(true, n).norm(dim=-1).mean().item()}
        out_rows.append(row)
        print(f"[{j + 1}/{len(held)}] {r['id']}: coverage zero {row['cov_zero']:.2f} pca {row['cov_pca']:.2f} "
              f"diff {row['cov_diff']:.2f} mm | tumor {row['tumor_zero']:.2f} / {row['tumor_pca']:.2f} / "
              f"{row['tumor_diff']:.2f} mm", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"prior_eval_fold{a.fold}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    keys = [k for k in out_rows[0] if k not in ("id", "patient", "kind")]
    med = {k: float(torch.tensor([r[k] for r in out_rows]).nanmedian()) for k in keys}
    (out / f"prior_eval_fold{a.fold}.json").write_text(json.dumps(med, indent=2))
    print(json.dumps({k: round(v, 3) for k, v in med.items()}, indent=2))


if __name__ == "__main__":
    main()
