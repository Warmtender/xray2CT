"""Linear (PCA) priors over deformation control grids: the baselines of step M1 of
docs/diffusion_prior_plan.md, and the patient folds that keep every prior away from its test patients.

A prior is a dict {"mean": (3, c, c, c), "modes": (K, 3, c, c, c) orthonormal, "std": (K,)} in mm:
u = ctrl_disp(mean + sum_k a_k std_k modes_k), with a ~ N(0, I) a priori.
"""

import torch

DEV_PATIENTS = 5  # first 5 patients (sorted IDs) = fold 0 = the dev patients of scripts/rt_eval.py
N_FOLDS = 5


def patient_folds(patients):
    """{patient: fold}; fold 0 = the dev patients, the others split in N_FOLDS - 1 contiguous blocks."""
    ps = sorted(set(patients))
    folds = {p: 0 for p in ps[:DEV_PATIENTS]}
    rest = ps[DEV_PATIENTS:]
    for i, p in enumerate(rest):
        folds[p] = 1 + i * (N_FOLDS - 1) // len(rest)
    return folds


def fit_pca(ctrls: torch.Tensor, k: int) -> dict:
    """PCA of control grids (N, 3, c, c, c) -> prior with the k leading modes."""
    n = ctrls.shape[0]
    x = ctrls.reshape(n, -1).double()
    mean = x.mean(0)
    _, s, vt = torch.linalg.svd(x - mean, full_matrices=False)
    k = min(k, vt.shape[0])
    shape = ctrls.shape[1:]
    std = s[:k] / max(n - 1, 1) ** 0.5
    explained = (s[:k].square().sum() / s.square().sum()).item()
    return {"mean": mean.reshape(shape).float(), "modes": vt[:k].reshape(k, *shape).float(),
            "std": std.float(), "explained": explained, "n_fields": n}


def ctrl_from_coeffs(prior: dict, a: torch.Tensor) -> torch.Tensor:
    """Control grid (3, c, c, c) from standardized coefficients a (K,)."""
    return prior["mean"] + torch.einsum("k,k...->...", a * prior["std"], prior["modes"])
