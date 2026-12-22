"""Build a PCA deformation prior from the fields of scripts/fields_4dlung.py (step M1).

Population prior for fold f: fields of every patient outside fold f (never its own test patients).
Patient-specific prior: the intra-session fields of one session (the planning 4D-CT), valid only
when the treatment day is another session (inter-session pairs, SPARE): for intra-session pairs
the target phase's own field would be inside the prior.

    uv run python scripts/build_pca_prior.py --fields data/fields_4dlung/v1 --fold 0 --kind both \
        --k 10 --out data/priors/pca_fold0.pt
"""

import argparse
import csv
from pathlib import Path

import torch

from xray2ct.motion_prior import fit_pca, patient_folds


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fields", required=True)
    p.add_argument("--fold", type=int, required=True, help="population prior: exclude this fold's patients")
    p.add_argument("--kind", choices=["intra", "inter", "both"], default="both")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    root = Path(a.fields)
    rows = []
    for f in sorted(root.glob("index_*.csv")):
        with open(f) as fh:
            rows += list(csv.DictReader(fh))
    folds = patient_folds(r["patient"] for r in rows)
    keep = [r for r in rows if folds[r["patient"]] != a.fold and (a.kind == "both" or r["kind"] == a.kind)]
    ctrls = torch.stack([torch.load(root / f"{r['id']}.pt", weights_only=False)["ctrl"] for r in keep])
    prior = fit_pca(ctrls, a.k) | {"fold": a.fold, "kind": a.kind,
                                   "patients": sorted({r["patient"] for r in keep})}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(prior, a.out)
    print(f"fold {a.fold}: {prior['n_fields']} fields from {len(prior['patients'])} patients, "
          f"{a.k} modes explain {100 * prior['explained']:.1f} %, std {prior['std'][:5].numpy().round(2)} mm")


if __name__ == "__main__":
    main()
