# Plan: a diffusion prior over deformations (phase 3)

Status: plan, nothing implemented. Written 2026-12-21, while the tumor-focused method is under test.

## 1. Question

Can a learned prior over **how thoraxes deform** make 2-view registration more accurate and, above
all, tell when it is wrong?

What the results so far say (see `RESULTS.md`):

- The planning CT is a better image prior than any population model (phase 1 lesson). The unknown
  in radiotherapy is a small deformation of it, not the anatomy.
- The free 7³ deformation is under-determined by 2 views: it gains from more views (Monte Carlo:
  3.3 → 2.5 mm with 8 views), "explains" scatter by moving anatomy (4D-Lung `all` physics), and
  fails on Elekta. The bottleneck is the deformation model, not the image model.
- So the prior should live in **deformation space**: it can only move the patient's real anatomy,
  never invent it. A diffusion model that generates CT images from 2 radiographs (X2CT-style) is
  explicitly out of scope: plausible is not true, and a hallucinated tumor is unacceptable here.

## 2. Method

**Representation.** Backward displacement field u on the 96³ × 4 mm grid, parameterized by a coarse
control grid of c³ × 3 values (c = 16: 12 288 numbers, control spacing ≈ 25 mm; c = 7 as today for
comparison). Small enough for a 3D U-Net that trains on CPU or a quarter GPU.

**Model.** Denoising diffusion (DDPM/EDM-style, v- or ε-prediction) over the control grid,
**conditioned on the planning CT** (downsampled to 48³, plus the tumor mask): p(u | CT₀). Motion
depends on the anatomy (diaphragm level, tumor site), so a conditional prior is the target; an
unconditional one is a first step.

**Inference (posterior sampling).** Sample u from p(u | CT₀, images) with likelihood guidance:
at each reverse step, gradient of the image term 1 − GC(DRR(warp(CT₀, u)), images) through the
existing differentiable chain (`warp` → `RayProjector` → gradient correlation), as in diffusion
posterior sampling (Chung et al., ICLR 2023). Rigid setup estimated first as today, kept fixed.
Draw S = 8 samples per case (batched in the projector's B dimension).

**Outputs.** Posterior mean field → tumor position (same metric as every other method), and the
spread of the tumor centroid over the S samples → **uncertainty in mm**.

## 3. Training data

Targets are deformation fields between real CTs, obtained by **3D/3D** registration (full 3D
information, so far more accurate than any 2D/3D estimate):

- intra-session: phase 50 % → every other phase of each 4D-Lung session (breathing);
- inter-session: phase 50 % of the first session → phase 50 % of each later one, after bony
  alignment (week-to-week change, the case where deform + grad beat the ideal bony setup).

Source: 4D-Lung, 20 patients, ~790 preprocessed volumes → several hundred field pairs.
3D/3D registrar: same control-grid parameterization at c = 16, NCC on the 3D volumes + bending
penalty, multi-resolution, in torch (no new dependency). Validation before use (gate M0):
tumor contour carried by the field vs the contour drawn on the target phase (centroid error,
Dice), and landmark error on DIR-Lab 4DCT if access is granted (300 landmarks per case).

**Leakage rule.** A case is only ever registered with a prior trained without its patient.
4D-Lung: 5 folds by patient (the 5 dev patients form fold 0); every patient is predicted by the
model trained on the other folds. All tuning on fold 0 predictions only. SPARE (different
hospitals and scanners): model trained on all 20 4D-Lung patients, pure external test.

## 4. Baselines (same protocol, same cases)

1. Current methods: rigid + grad, deform + grad (7³ free), tumor-focused (if confirmed).
2. **Patient-specific PCA motion model** from the planning 4D-CT (classic approach, e.g. Li et al.,
   Med Phys 2010): 3 PCA modes of the patient's own phase-to-phase fields, coefficients fitted to
   the 2 views. Available for SPARE (prior 4D-CT) and 4D-Lung. Strong and cheap; the diffusion prior
   must beat it to justify itself, at least for inter-session change, which a 4D-CT cannot model.
3. Population PCA in the same control-grid space (linear version of the learned prior).

## 5. Milestones and go / no-go gates

| Step | Content | Gate to continue |
|---|---|---|
| M0 | 3D/3D fields for all 4D-Lung pairs, validation | tumor centroid carried within ~1.5 mm of the drawn contour (median) |
| M1 | PCA baselines in the 2D/3D pipeline | if population PCA does not beat free 7³ deform on fold 0, a learned prior is unlikely to help: stop or rethink the representation |
| M2 | Diffusion prior training (conditional) | on held-out patients (`scripts/eval_prior.py`, 8 samples per field): samples realistic (mean folds < 0.1 %), and the best of 8 samples closer to the true field than the best of 8 PCA samples (median control-grid RMS and tumor displacement error). Replaces a likelihood comparison, which is costly and hard to compare across model types |
| M3 | Posterior sampling with DRR guidance, tuning on fold 0 | gain on fold 0 over the best baseline, uncertainty correlated with error |
| M4 | Pre-registered test, run once | — |

## 6. Pre-registration (to be fixed in `RESULTS.md` before M4)

- **H1 (accuracy):** diffusion posterior mean < best existing method on tumor error, per patient,
  4D-Lung inter-session (folds 1–4) and SPARE clinical primary set; paired Wilcoxon.
- **H2 (uncertainty):** Spearman correlation between predicted spread and actual tumor error > 0
  (one-sided, pooled cases); coverage of the 90 % interval reported (calibration).
- Secondary: intra-session 4D-Lung, SPARE Monte Carlo, `all` physics vs clean.

## 7. Compute

CPU first (GPU nodes are often saturated). Training: 3D U-Net on 16³ × 3 fields with a 48³
conditioning branch, a few million parameters; hours on a quarter H100 (`dev_gpu`), roughly a day
on 16 CPU cores. Inference: S = 8 samples × ~200 guided steps ≈ the cost of 8 current registrations
per case (batched); the full test fits CPU arrays like the current runs.

## 8. Risks

- **Few patients (20):** the prior may learn patient identity, not motion. Mitigations: augmentation
  (flips across the sagittal plane, small rotations, amplitude scaling), leave-patients-out folds,
  the PCA baselines to show whether learning adds anything.
- **Registration errors become the prior:** gate M0, and report results against the drawn
  contours, never against the fields themselves.
- **Domain shift to SPARE:** smaller in deformation space than in image space (no scanner
  intensities), but motion patterns may differ; SPARE is reported as an external test.
- **Guidance vs prior balance:** too strong guidance reproduces the free-deformation failure under
  scatter; the guidance scale is tuned on fold 0 under `all` physics.
- **Dependency on the tumor-method result:** if the tumor-focused method already brings the error
  close to the truth noise (~1 mm), the main value left is the calibrated uncertainty (H2).
