# Results

All numbers come from the shared protocol in `src/xray2ct/evaluation.py`, on the official
TotalSegmentator v2 **test** split restricted to full-thorax scans (31 patients). Only methods
evaluated with the same protocol are comparable.

## Protocol

- **Data:** TotalSegmentator v2.0.1, preprocessed by `scripts/prepare_totalseg.py`. 96³ voxels
  at 4 mm (38 cm cube centered on lungs + thoracic spine), μ/μ_water = 1 + HU/1000.
  509 patients kept (449 train, 29 val, 31 test); list in `scripts/kept_subjects.txt`.
- **Input:** 2 simulated radiographs (DiffDRR, Siddon), AP + lateral (0° and 90°),
  source-to-detector distance 1020 mm, source to isocenter 850 mm, 128×128 pixels of 3 mm.
  Nominal poses, no jitter, no noise.
- **Metrics,** computed inside the scanned FOV mask:
  - PSNR and 3D SSIM on μ;
  - bone Dice (HU threshold): predicted μ > 1.35 (350 HU) vs true μ > 1.35;
  - bone Dice (labels): predicted μ > 1.35 vs TotalSegmentator bone labels (vertebrae, ribs,
    sternum, clavicles, scapulae, humeri).
- **Statistics:** mean ± std over patients; two-sided paired Wilcoxon test against baseline 0
  (`scripts/compare.py`). With n = 31, the smallest attainable p-value is 2/2³¹ ≈ 9×10⁻¹⁰.

## Test set, 2 views (2026-12-13)

| Method | PSNR (dB) | SSIM | Bone Dice (HU thr.) | Bone Dice (labels) |
|---|---|---|---|---|
| Baseline 0: voxel optimization + TV, no prior | 18.84 ± 2.47 | 0.404 ± 0.103 | 0.001 ± 0.006 | 0.000 ± 0.002 |
| Approach 1: feed-forward network | 26.15 ± 2.48 | 0.783 ± 0.063 | 0.241 ± 0.115 | 0.109 ± 0.053 |
| Approach 1 + bone-weighted loss | 26.24 ± 2.49 | 0.792 ± 0.066 | 0.392 ± 0.102 | **0.281 ± 0.076** |
| Approach 1 + bone loss, ensemble of 3 | **26.86 ± 2.49** | **0.807 ± 0.061** | **0.397 ± 0.111** | 0.238 ± 0.082 |

Every learned method beats baseline 0 on every test patient, for every metric (p = 9×10⁻¹⁰, the
smallest attainable value).

**Pairwise tests between learned methods** (paired Wilcoxon, test, n = 31):

| Comparison | Δ PSNR | Δ SSIM | Δ Dice (HU thr.) | Δ Dice (labels) |
|---|---|---|---|---|
| Bone loss vs approach 1 | +0.09 (p = 0.4) | +0.009 (p = 0.007) | **+0.151 (p = 5×10⁻⁹)** | **+0.172 (p = 9×10⁻¹⁰)** |
| Ensemble vs bone loss | **+0.63 (p = 9×10⁻¹⁰)** | **+0.015 (p = 9×10⁻¹⁰)** | +0.005 (p = 0.2) | **−0.043 (p = 9×10⁻¹⁰)** |
| Refinement (25 it.) vs bone loss | +0.05 (p = 0.007) | **−0.007 (p = 3×10⁻⁹)** | −0.003 (p = 0.6) | **−0.020 (p = 0.001)** |

## Test-time refinement (`ff_bone4`)

The network output initializes baseline 0's optimization (DiffDRR data term on the 2 input views
+ TV, Adam lr 0.01, λ_TV = 10⁻³), run for N iterations.

Val (29 patients), to choose N:

| N | PSNR | SSIM | Dice (HU thr.) | Dice (labels) |
|---|---|---|---|---|
| 0 | 27.07 | **0.807** | 0.368 | **0.239** |
| 25 | 27.13 | 0.800 | 0.374 | 0.215 |
| 50 | 27.16 | 0.800 | 0.378 | 0.211 |
| 100 | **27.21** | 0.801 | 0.378 | 0.197 |

PSNR rises by at most 0.14 dB while bone Dice (labels) falls with every iteration. On test,
N = 25 confirms it: +0.05 dB PSNR, −0.007 SSIM, −0.020 bone Dice (labels). Refinement is not
used in the final method.

### Run details

**Baseline 0** (`scripts/eval_baseline.py`, default settings): 300 Adam iterations, lr 0.05,
λ_TV = 10⁻³, softplus parameterization, uniform initialization μ = 0.1. Settings not tuned on
val yet.

**Approach 1** (`scripts/train.py`, default settings, run `runs/ff_v2`, code `7b8ea0b`):
- 2D encoder per view, geometric lifting to a 48³ grid along the X-ray paths, 3D U-Net to 96³;
  width 32.
- Loss: L1 on μ inside the FOV + 0.1 × L1 projection consistency.
- 50,000 steps, batch 4, AdamW (weight decay 10⁻⁴), OneCycle lr (max 3×10⁻⁴, 2 % warmup, cosine
  decay), gradient clipping at 1.
- Augmentation: rotation jitter 2°, translation jitter 5 mm, Gaussian noise 1 %.
- Hardware: 1 × H100 NVL (94 GB), bf16, 0.064 s/step, about 55 min, 8.3 GB GPU memory.
- Checkpoint: `best.pt` (best val PSNR, 27.0 dB). At the last step, val (29 patients):
  PSNR 26.90 ± 3.03, SSIM 0.803 ± 0.086, bone Dice 0.287 / 0.115.

**Approach 1 + bone-weighted loss** (run `runs/ff_bone4`, code `52e2661`): same model, loss
weight `1 + 4 × (μ > 1.35)` on bone voxels. Batch 8, max lr 4×10⁻⁴, 25,000 steps (same number of
samples as `ff_v2`), 1 × H100 NVL, 0.123 s/step, about 51 min, 12.2 GB. Best val PSNR 27.07 dB.
Caveat: batch size and lr changed together with the loss, so the gain is not attributed to the bone
weight alone (no `ff_bs8` ablation).

**Ensemble:** `ff_bone4` (seed 0) + `runs/ffb_s1` + `runs/ffb_s2`, identical settings, seeds 1
and 2, trained on quarter H100 slices. Prediction = mean of the 3 members; uncertainty = voxelwise
std across members (`scripts/eval_ensemble.py`, `runs/ensemble3`).

## Uncertainty calibration (ensemble of 3, test)

Spearman correlation between voxelwise std and absolute error: **0.68 ± 0.08** (per patient,
200k voxels each). Mean std 0.037 μ/μ_water.

| Std decile | Mean std | Mean \|error\| |
|---|---|---|
| 1 | 0.0002 | 0.010 |
| 2 | 0.0015 | 0.020 |
| 3 | 0.0040 | 0.032 |
| 4 | 0.0070 | 0.042 |
| 5 | 0.0108 | 0.051 |
| 6 | 0.0158 | 0.060 |
| 7 | 0.0232 | 0.073 |
| 8 | 0.0361 | 0.094 |
| 9 | 0.0670 | 0.142 |
| 10 | 0.2080 | 0.258 |

The error grows monotonically with the std: the uncertainty ranks voxels correctly. It is
over-confident in absolute terms: the std is smaller than the error in every decile, by a factor
of about 50 in decile 1 and 1.2 in decile 10.

## Robustness (`ff_bone4`, test)

The radiographs are rendered with a perturbed pose, but the model is given the nominal pose
(unknown geometry error, as with a miscalibrated system or patient motion). Each view gets an
independent Gaussian error on its 3 rotation angles and 3 translations; same random directions at
every level (`scripts/robustness.sh`, `scripts/plot_robustness.py`, figure
`runs/ff_bone4/robustness_test.png`). Training used jitter of 2° / 5 mm, but with the true pose
given to the model.

| Pose error std (rot °, trans mm) | Noise | PSNR | SSIM | Bone Dice (labels) |
|---|---|---|---|---|
| 0, 0 | 0 | 26.24 ± 2.49 | 0.792 ± 0.066 | 0.281 ± 0.076 |
| 1, 2.5 | 0 | 24.71 ± 2.29 | 0.741 ± 0.062 | 0.231 ± 0.062 |
| 2, 5 | 0 | 22.92 ± 2.36 | 0.665 ± 0.074 | 0.168 ± 0.042 |
| 4, 10 | 0 | 20.58 ± 2.47 | 0.555 ± 0.089 | 0.104 ± 0.032 |
| 8, 20 | 0 | 18.13 ± 2.42 | 0.441 ± 0.089 | 0.065 ± 0.033 |
| 0, 0 | 0.02 | 26.24 ± 2.49 | 0.791 ± 0.066 | 0.282 ± 0.075 |
| 0, 0 | 0.05 | 26.20 ± 2.50 | 0.790 ± 0.067 | 0.286 ± 0.073 |
| 0, 0 | 0.1 | 26.06 ± 2.51 | 0.784 ± 0.069 | 0.296 ± 0.071 |
| 0, 0 | 0.2 | 25.62 ± 2.54 | 0.767 ± 0.075 | 0.311 ± 0.068 |

- **Pose error is the main weakness.** 1° / 2.5 mm already costs 1.5 dB; 2° / 5 mm costs 3.3 dB
  and 40 % of bone Dice. At 8° / 20 mm the network falls below baseline 0's clean score (18.84 dB).
  The geometric lifting samples each view's features where the nominal pose projects each voxel;
  a wrong pose misplaces them, and the two views no longer agree.
- **Image noise is not a problem:** −0.6 dB at 20 % noise (20× the training level). Bone Dice
  even rises slightly with noise; this is not better bone recovery but more voxels crossing the
  fixed threshold, to be checked on the figure before interpreting.

### Training with unknown pose (`runs/ff_poseunk`)

Same settings as `ff_bone4`, but `--pose-unknown --rot-jitter 4 --trans-jitter 10`: radiographs
rendered with the jittered pose, model given the nominal pose (projection loss still uses the true
pose). Half H100, 0.26 s/step, 25,000 steps. Val at the last step: PSNR 23.78, bone Dice 0.140.

| Pose error std (rot °, trans mm) | PSNR | SSIM | Bone Dice (labels) |
|---|---|---|---|
| 0, 0 | 23.37 ± 2.26 | 0.662 ± 0.082 | 0.050 ± 0.032 |
| 1, 2.5 | 23.35 ± 2.28 | 0.661 ± 0.081 | 0.048 ± 0.032 |
| 2, 5 | 23.28 ± 2.33 | 0.658 ± 0.082 | 0.046 ± 0.031 |
| 4, 10 | 22.96 ± 2.41 | 0.646 ± 0.083 | 0.041 ± 0.030 |
| 8, 20 | 21.66 ± 2.45 | 0.594 ± 0.082 | 0.035 ± 0.034 |

Image noise up to 0.2: no effect (PSNR 23.35, bone Dice 0.049).

Paired comparison with `ff_bone4` (Wilcoxon, n = 31):

| Pose error | Δ PSNR | Δ SSIM | Δ Bone Dice (labels) |
|---|---|---|---|
| 0 | −2.87 (p = 9×10⁻¹⁰) | −0.130 (p = 9×10⁻¹⁰) | −0.231 (p = 9×10⁻¹⁰) |
| 2°, 5 mm | +0.35 (p = 0.2) | −0.007 (p = 0.5) | −0.122 (p = 9×10⁻¹⁰) |
| 4°, 10 mm | +2.37 (p = 2×10⁻⁸) | +0.091 (p = 2×10⁻⁷) | −0.063 (p = 3×10⁻⁹) |

- Tolerating the error works for intensities: the curve is almost flat (−1.7 dB at 8° vs −8.1 dB
  for `ff_bone4`), and it overtakes `ff_bone4` beyond about 2°.
- It costs the bones at every level: bone Dice 0.05, below `ff_bone4` even at 4° error. Without
  the true pose, the same radiographs are compatible with several volumes, and the L1 regression
  returns their average: a blurred CT where thin bones vanish.
- Conclusion: geometry errors should be **estimated, not tolerated**. Next: test-time pose
  estimation by 2D/3D registration with DiffDRR, then prediction with the precise `ff_bone4`.

### Test-time pose estimation (`scripts/eval_posecorr.py`)

**Registration to a coarse volume** (`--mode register`): predict a volume with `ff_poseunk` at the
current pose estimate, optimize the 6 pose parameters of each view (Adam, 150 iterations, lr 0.1,
cosine decay) so that its DRRs match the radiographs (NCC at 2 scales), 2 rounds; final volume
from `ff_bone4` at the estimated pose. **Oracle:** `ff_bone4` at the true pose.

| Pose error | Method | PSNR | SSIM | Bone Dice (labels) |
|---|---|---|---|---|
| 2°, 5 mm | no correction | **22.92** | **0.665** | **0.168** |
| | registration | 22.05 (p = 0.009) | 0.624 (p = 0.02) | 0.148 (p = 0.02) |
| | oracle | 26.16 | 0.790 | 0.279 |
| 4°, 10 mm | no correction | 20.58 | 0.555 | 0.104 |
| | registration | **21.91** (p = 0.001) | **0.614** (p = 0.001) | **0.147** (p = 2×10⁻⁴) |
| | oracle | 25.85 | 0.778 | 0.271 |
| 8°, 20 mm | no correction | 18.13 | 0.441 | 0.065 |
| | registration | **21.31** (p = 5×10⁻⁹) | **0.586** (p = 2×10⁻⁸) | **0.124** (p = 2×10⁻⁷) |
| | oracle | 24.63 | 0.735 | 0.238 |

(p: paired Wilcoxon vs no correction, n = 31.)

- Registration helps for large errors (+1.3 dB at 4°, +3.2 dB at 8°, bone Dice ×1.9 at 8°) but
  hurts at 2° (−0.9 dB). Its result barely depends on the initial error (21.3–22.0 dB): it
  converges to a residual pose error of its own, larger than a 2° error. Likely cause: the coarse
  volume is predicted from the same radiographs at the nominal pose, so it partly matches them
  there already (circularity; NCC 0.985 before registration on 3 patients).
- Compared with tolerance (`ff_poseunk`, 23.3 / 23.0 / 21.7 dB), it has lower PSNR but 3× the bone
  Dice (0.15 vs 0.05): it keeps the sharp model.
- The oracle stays far above (24.6–26.2 dB): the remaining gap is pose-estimation error. The oracle
  itself drops at 8° because such poses are outside `ff_bone4`'s training jitter (2°).

**Self-consistency** (`--mode selfcons`): optimize the pose of each view through `ff_bone4` itself
(Adam, 150 iterations, lr 0.1), so that its prediction reprojects onto both radiographs (NCC at
2 scales); gradients flow through DiffDRR, the network and the feature sampling. On 5 patients the
true pose always had higher self-consistency than the nominal one (e.g. 0.998 vs 0.983).

All four pose-error levels (PSNR / bone Dice labels; p: paired Wilcoxon vs no correction, n = 31):

| Pose error | No correction | Registration | Self-consistency | Oracle |
|---|---|---|---|---|
| 1°, 2.5 mm | **24.71** / **0.231** | 22.07 / 0.146 (p = 9×10⁻¹⁰) | 23.77 / 0.209 (p = 0.001) | 26.24 / 0.280 |
| 2°, 5 mm | 22.92 / 0.168 | 22.05 / 0.148 (p = 0.009) | **23.06** / **0.185** (p = 0.7) | 26.16 / 0.279 |
| 4°, 10 mm | 20.58 / 0.104 | **21.91** / **0.147** (p = 0.001) | 21.26 / 0.136 (p = 0.004) | 25.85 / 0.271 |
| 8°, 20 mm | 18.13 / 0.065 | **21.31** / **0.124** (p = 5×10⁻⁹) | 18.51 / 0.080 (p = 0.1) | 24.63 / 0.238 |

Mean absolute pose error per parameter, before → after (rotation °, translation mm):

| Pose error std | Registration | Self-consistency |
|---|---|---|
| 1°, 2.5 mm | 0.75 → 2.39, 1.9 → 9.1 | 0.75 → 1.06, 1.9 → 3.8 |
| 2°, 5 mm | 1.49 → 2.45, 3.9 → 9.2 | 1.49 → 1.33, 3.9 → 4.1 |
| 4°, 10 mm | 2.98 → 2.62, 7.7 → 9.5 | 2.98 → 2.19, 7.7 → 6.7 |
| 8°, 20 mm | 5.96 → 3.57, 15.4 → 10.3 | 5.96 → 4.83, 15.4 → 14.2 |

- **Registration has a wide capture range but a bias:** whatever the start, it ends near 2.5° /
  9–10 mm. This fixed point confirms the circularity: the coarse volume carries part of the
  nominal-pose error. Useful only when the error is larger than its bias (≥ 4°).
- **Self-consistency is more precise but local:** it ends near 1–1.3° from small errors, but
  removes only ~20 % of large errors (local optima of a narrow objective). Common translations of
  both views are not observable (they shift the whole scene consistently): translation error stays.
- Neither beats doing nothing below 2°. Pose error per parameter does not fully predict
  reconstruction quality: a motion common to both views mostly shifts the volume.
- The two are complementary (wide capture vs precision), hence the hybrid below.

**Hybrid + pose prior** (`--mode hybrid --prior-weight 0.01`): 2 registration rounds on
`ff_poseunk`, then self-consistency on `ff_bone4`, both with a Gaussian prior on the deviation from
the nominal pose, `w · mean(((pose − nominal)/σ)²)/2`, σ = the assumed calibration accuracy (here
the injected error std). Weight tuned on **val** at 1° and 4° (`scripts/tune_prior.sh`):

| Val (PSNR / bone Dice labels) | No correction | w = 0 | **w = 0.01** | w = 0.03 |
|---|---|---|---|---|
| 1°, 2.5 mm | 25.35 / 0.201 | 22.83 / 0.142 | **25.49 / 0.208** | 25.41 / 0.203 |
| 4°, 10 mm | 21.03 / 0.097 | 22.63 / 0.136 | **22.79 / 0.146** | 22.15 / 0.120 |

Test, all methods (PSNR / bone Dice labels; p: paired Wilcoxon on PSNR vs no correction, n = 31):

| Pose error | No correction | Registration | Self-consistency | **Hybrid + prior** | Oracle |
|---|---|---|---|---|---|
| 1°, 2.5 mm | **24.71** / 0.231 | 22.07 / 0.146 | 23.77 / 0.209 | **24.76** / **0.235** (p = 0.5) | 26.24 / 0.280 |
| 2°, 5 mm | 22.92 / 0.168 | 22.05 / 0.148 | 23.06 / 0.185 | **23.37** / **0.190** (p = 0.005) | 26.16 / 0.279 |
| 4°, 10 mm | 20.58 / 0.104 | 21.91 / 0.147 | 21.26 / 0.136 | **22.37** / **0.161** (p = 2×10⁻⁷) | 25.85 / 0.271 |
| 8°, 20 mm | 18.13 / 0.065 | **21.31** / **0.124** | 18.51 / 0.080 | 21.10 / 0.120 (p = 3×10⁻⁹) | 24.63 / 0.238 |

- The hybrid is the only method that **never loses** against no correction: neutral at 1°
  (p = 0.5), then +0.45 dB at 2°, +1.79 dB at 4° (bone Dice +55 %) and +2.96 dB at 8°.
  It is the best method up to 4°, and ties with registration at 8°, where the prior (σ = 8°,
  weight tuned at 1° and 4° only) brings little.
- The prior is what makes it safe: without it, the hybrid loses 2.5 dB on val at 1°.
- 2.5–3.5 dB remain between the hybrid and the oracle: the residual error is mostly the motion
  common to both views, which 2 radiographs barely constrain (it shifts the whole volume).

## Observations

- With 2 views and no learned prior, the reconstruction cannot place anatomy in depth
  (bone Dice ≈ 0). All of approach 1's gain comes from the prior learned on 449 patients.
- Approach 1 still produces blurred bones (bone Dice 0.11–0.24): L1 regression returns an average
  over plausible depths, which never exceeds the bone threshold for thin structures such as ribs.
- Test is about 0.8 dB below val, consistent with `best.pt` being selected on val.
- The bone-weighted loss raises bone Dice (labels) from 0.11 to 0.28 (p = 9×10⁻¹⁰); PSNR is
  unchanged (p = 0.4) and SSIM slightly better (p = 0.007).
- Ensembling gains +0.6 dB PSNR and +0.015 SSIM on every patient, but lowers bone Dice (labels)
  from 0.28 to 0.24, also on every patient:
  averaging 3 predictions that place thin bones (ribs) at slightly different positions smooths
  them below the bone threshold. Averaging helps intensity metrics and hurts threshold metrics.
- Test-time refinement does not help: the network already matches the 2 projections (its loss
  includes projection consistency), so the remaining error lies along the rays, where 2 views give
  no gradient. Meanwhile TV, with nothing holding the learned shape, smooths thin bones below the
  threshold. A learned prior inside the refinement (approach 2) is what is missing.
- With 3 members, the std underestimates the error: a deep ensemble only sees the disagreement
  between models, not the error they share (all members miss the same depth ambiguity).

## Open items

- Tune baseline 0 on val (iterations, λ_TV) before final reporting.
- Recalibrate the std (single scale factor fitted on val) and report calibration on test.
- Approach 2: diffusion prior + DiffDRR-guided posterior sampling, with uncertainty.

---

# Phase 2: radiotherapy setting (planning CT + 2 kV radiographs)

Goal: from the patient's planning CT and 2 kV radiographs of the treatment day, estimate the
treatment-day anatomy, in particular the tumor position (mm). Script: `scripts/rt_eval.py`.

## Synthetic protocol

Per patient (seeded, identical for every method): planning CT = preprocessed CT + a synthetic lung
tumor (soft-tissue sphere, radius 8–15 mm, ≥ 1 radius inside the lung). Treatment day = planning
CT warped by a known field: rigid setup error (rotation std 1°, translation std 5 mm per axis) +
breathing (superior-inferior amplitude std 6 mm, largest at the diaphragm, zero at the lung apex,
spine still, 0.3× anterior chest-wall motion) + smooth random residual (std 2 mm on a 4³ control
grid). Radiographs: 2 DRRs (AP + lateral, calibrated nominal geometry), 1 % noise.
Estimation from planning CT + radiographs only, by 2D/3D registration through DiffDRR (NCC at 2
scales, Adam, 200 iterations per stage, Gaussian priors, weight 0.01):
- **rigid** (M0, current clinical practice): 6 parameters;
- **motion**: rigid + 1 breathing amplitude along the patient's motion model (from a 4D planning
  CT in practice);
- **deform** (M1): rigid, then rigid + 5³ control grid (381 parameters, prior std 3 mm).
The simulated breathing is not exactly representable by the deform model (no inverse crime on
the deformation). The same DRR renderer simulates and registers (inverse crime on the physics,
to be tested).

## Val (29 patients, 2026-12-14)

| Method | Tumor error (mm) | Field error, lungs (mm) | Field error, vertebrae (mm) | Tumor Dice |
|---|---|---|---|---|
| No correction | 8.93 ± 3.25 | 8.57 ± 2.86 | 8.21 ± 2.93 | 0.45 ± 0.18 |
| Rigid (M0) | 2.68 ± 1.54 | 2.70 ± 0.58 | 2.18 ± 0.54 | 0.81 ± 0.11 |
| Rigid + breathing model | 2.22 ± 1.33 | 2.33 ± 0.46 | 2.03 ± 0.48 | 0.84 ± 0.11 |
| **Deformable (M1)** | **1.00 ± 0.67** | **1.24 ± 0.26** | **1.13 ± 0.34** | **0.91 ± 0.07** |

All methods beat no correction on every patient (p = 4×10⁻⁹, n = 29). The deformable model
reduces the tumor error 2.7× compared with rigid registration. Not tuned; test not run (real data
used instead, below).

## Real data: TCIA 4D-Lung (2026-12-15)

**Data.** 4D-Lung (TCIA, via Imaging Data Commons): 20 patients, fan-beam 4D planning and weekly
CTs, 10 respiratory phases each, with clinical tumor contours on every phase
(`scripts/prepare_4dlung.py`: DICOM CT + RTSTRUCT onto the 96³, 4 mm grid; 800/800 phases
converted). Sessions kept when the tumor is fully inside the box in both phases.

**Protocol.** Planning CT = phase 50 % (end of exhale) of a session. Treatment day = phase 0 %
(end of inhale) of the same session, moved by a simulated rigid setup error (rotation std 1°,
translation std 5 mm per axis); its 2 radiographs are DRRs of that CT (1 % noise). The breathing
motion is real; the setup error and the imaging are simulated. Reference: the clinicians' tumor
contour on phase 0 %, moved by the same setup error. Tumor error = distance between estimated and
reference tumor centroids. Lungs: clinical contours when both phases have them, otherwise derived
from densities in both phases (Dice 0.92 against the clinical contour on one checked case); this
was the case for 96 % of test sessions, so lung Dice mostly measures self-consistency. Heart Dice
is not reported (heart contoured on few phases).

**Split by patient.** Dev = first 5 patients (5 sessions), used for every choice; test = other
15 patients (69 sessions from 14 patients; one has no usable session), run once.

**Dev (5 sessions).** No correction 6.30 mm, rigid 2.60, motion 2.49, deform (5³) 2.99. Control
grid {3, 5, 7}³ × prior std {1, 3} mm: 2.67–4.30 mm, best 7³ / 3 mm (2.67 mm, best tumor and
lung Dice), differences far below the spread (± 1.4 mm). Frozen: deform = 7³ grid, 3 mm prior.
Per session, deform was bimodal on dev (3 clear gains, 2 failures at 4–7 mm) while improving the
image similarity in every case: the failures are not detectable from the radiographs.

**Test, per session (n = 69; p: paired Wilcoxon vs rigid).**

| Method | Tumor error (mm) | Median | p95 | > 5 mm | Tumor Dice | Lung Dice |
|---|---|---|---|---|---|---|
| No correction | 8.40 ± 3.82 | 7.74 | 14.05 | 80 % | 0.55 | 0.83 |
| Rigid (M0) | 3.36 ± 1.65 | 3.12 | 6.17 | 16 % | 0.76 | 0.90 |
| Rigid + breathing model | 3.29 ± 1.56 (p = 0.09) | 3.04 | 5.70 | 17 % | 0.76 | 0.90 |
| **Deformable (M1, 7³)** | **2.79 ± 2.13 (p = 8×10⁻⁴)** | **2.35** | **5.50** | **9 %** | **0.80** | **0.94** |

**Test, per patient (sessions averaged, n = 14).**

| Method | Tumor error (mm) | p vs rigid | > 5 mm |
|---|---|---|---|
| No correction | 8.04 ± 2.20 | 2×10⁻⁴ | 86 % |
| Rigid (M0) | 3.31 ± 1.10 | | 7 % |
| Rigid + breathing model | 3.24 ± 1.06 | 0.4 | 0 % |
| Deformable (M1, 7³) | 2.88 ± 1.34 | 0.3 | 7 % |

**Findings.**
- Registration from 2 radiographs + the planning CT cuts the tumor error from 8.4 to ~3 mm on
  unseen patients with real breathing (p = 2×10⁻⁴ per patient; > 5 mm: 86 % → 7 % of patients).
- Deformable beats rigid per session (−0.6 mm, fewer failures) but not significantly per patient
  (−0.4 mm, p = 0.3, n = 14): a trend, underpowered. Sessions of a patient are not independent;
  the per-patient analysis is the one to cite.
- The one-parameter breathing model brings nothing on real data (its template does not match
  real breathing), unlike in the synthetic setting.
- **Breathing is not tracked yet.** The tumor moves 2.75 mm on average between the two phases
  (test), which is the error a perfect setup correction would leave. Deform reaches 2.79 mm: it
  matches a perfect setup correction, not better. On synthetic data deform went well below
  (1.0 mm), because the synthetic breathing was smooth and large (std 6 mm); the real one is
  smaller and slides along the chest wall.
- Ranking on 5 dev sessions (rigid ≥ deform) was reversed on test: dev was too small to choose
  between methods, which is why the configuration was frozen before the test.

**Limits.** Same DRR renderer simulates and registers (no scatter, detector or HU→μ mismatch);
intra-session pairs only (no anatomical change between weeks); 14 test patients; centroid error
only (no landmarks).

## Physics stress test (4D-Lung test, 69 sessions, 2026-12-15)

The treatment-day radiographs are rendered with a physics the registration model does not know
(`src/xray2ct/physics.py`, `scripts/rt_physics.sh`); values fixed a priori, no tuning:
bone (HU→μ 1.5× steeper above 100 HU), scatter (convolution model, scatter-to-primary ratio 0.5,
60 mm kernel, no anti-scatter grid), blur (σ 0.7 px), quantum (Poisson, 2000 photons per
unattenuated pixel), geom (imager miscalibration per view, 0.5° and 1 mm), all (everything).
Same cases, setup errors and configuration as the clean test (deform = 7³ grid).

Tumor error (mm), mean ± std / median / % of sessions > 5 mm. No correction: 8.40 / 7.74 / 80 %.

| Scenario | Rigid (M0) | Deformable (M1) |
|---|---|---|
| clean | 3.36 ± 1.65 / 3.12 / 16 % | 2.79 ± 2.13 / 2.35 / 9 % |
| bone | 3.37 / 3.11 / 14 % | 2.92 / 2.54 / 9 % |
| blur | 3.35 / 3.09 / 17 % | 2.80 / 2.32 / 9 % |
| quantum | 3.37 / 3.15 / 16 % | 2.97 / 2.59 / 9 % |
| geom | 3.63 / 3.50 / 19 % | 3.16 / 2.65 / 10 % |
| **scatter** | **5.24 ± 2.55 / 4.86 / 45 %** | **7.81 ± 3.88 / 6.98 / 75 %** |
| **all** | **5.45 ± 2.70 / 5.11 / 54 %** | **8.17 ± 3.78 / 8.05 / 80 %** |

- Bone, blur, quantum noise and imager miscalibration cost ≤ 0.4 mm (statistically detectable for
  some, clinically negligible): the NCC similarity absorbs them.
- **Scatter breaks the registration**, the deformable model most: 2.79 → 7.81 mm, close to no
  correction (8.40 mm); rigid 3.36 → 5.24 mm. With all effects, deform (8.17 mm) is no better than
  no correction and worse than rigid (5.45 mm). The deformable advantage of the clean test relies
  on the registration model matching the image formation (inverse crime).
- Interpretation: scatter adds a low-frequency haze that is nonlinear after the log transform
  (strong behind the mediastinum and spine, weak in the lungs). NCC cannot absorb it; the
  deformable field has enough freedom to "explain" it by moving anatomy, the rigid one does not.
- Caveat: the convolution model also scatters from the unattenuated beam around the patient,
  which probably overestimates scatter at the body edges; clinical systems apply scatter
  correction. Still, scatter must be handled before the deformable model can be used.

## Scatter-robust similarity: gradient correlation (2026-12-18)

`--sim grad` (`src/xray2ct/similarity.py`): NCC of the horizontal and vertical image differences
(gradient correlation, Penney et al. 1998), at the same 2 scales as the NCC. Scatter is a
low-frequency haze and barely changes image gradients.

**Dev (5 sessions), decision rule fixed beforehand:** keep grad if it clearly lowers the tumor
error in `all` without degrading clean by more than ~0.3 mm.
Deform: clean 2.67 → 2.08 mm, all 6.47 → 3.81 mm (pass). Rigid: clean 2.60 → 3.63 mm, all 4.86 →
4.22 mm (fail on clean). Primary test hypothesis, fixed before the test: in `all`, deform + grad
beats deform + NCC and rigid + NCC (current practice). Rigid + grad: secondary analysis.

**Test (69 sessions / 14 patients; p: paired Wilcoxon vs rigid + NCC in `all`).**

| Method | Clean: mean / median / > 5 mm | All: mean / median / > 5 mm | All, per patient: mean (p) / > 5 mm |
|---|---|---|---|
| Rigid + NCC (current practice) | 3.36 / 3.12 / 16 % | 5.45 / 5.11 / 54 % | 5.50 / 64 % |
| Deform + NCC | 2.79 / 2.35 / 9 % | 8.17 / 8.05 / 80 % | 8.36 (p = 0.001, worse) / 93 % |
| **Rigid + grad** | 2.93 / 2.40 / 16 % | **3.97 / 3.72 / 23 %** | **3.92 (p = 0.01) / 14 %** |
| Deform + grad | 2.84 / 2.37 / 12 % | 4.78 / 4.41 / 39 % | 4.77 (p = 0.2) / 29 % |

- Primary hypothesis only partly confirmed: deform + grad is far better than deform + NCC under
  realistic physics (8.17 → 4.78 mm), but not significantly better than rigid + NCC (p = 0.1 per
  session, 0.2 per patient).
- Secondary finding: **rigid + gradient correlation is the most robust method**: in `all` 3.97 mm
  vs 5.45 mm for current practice (p = 0.01 per patient, sessions > 5 mm 54 % → 23 %), and on
  clean images 2.93 mm, as good as the deformable model (2.79 mm). Dev (5 sessions) had predicted
  the opposite for rigid on clean images; this is a post hoc result to confirm on independent data.
- Under realistic physics, the deformable model loses to the rigid one even with gradients (4.78 vs
  3.97 mm): its clean-image advantage (≤ 0.6 mm) does not survive a physics mismatch.
- The 5-session dev set misled twice (rigid vs deform on clean, rigid + grad on clean). Next
  choices should be fixed a priori or made on a larger dev set.

**Confirmatory plan for SPARE (real kV projections, fixed now):** primary comparison rigid + grad
vs rigid + NCC; secondary deform + grad.

## Inter-session (planning week vs later weeks, 4D-Lung, 2026-12-18)

`--pairs inter --target-phase 50`: planning CT = phase 50 % of the patient's first session;
treatment day = phase 50 % of each later session, aligned on the bones to the planning CT
(`bone_align`, rigid 3D/3D NCC on HU > 150, checked: 0.2 mm on a known motion; visual QC of 4
pairs), then a simulated setup error. What remains to find is the real tumor change relative to
the bones between weeks (median 8.4 mm, with volume changes). Methods fixed beforehand, no tuning,
all patients with ≥ 2 sessions: 55 pairs, 12 patients. CT couch removed from both CTs
(`--body-only`; it moves relative to the patient between sessions; removing it changed results by
< 0.4 mm, so it was not the cause of the NCC's weakness). Reference "ideal bony setup" = the error
left by a perfect bone match = tumor shift relative to the bones.

| Method (couch removed) | Clean: mean / median / > 5 mm | p vs ideal bony (sessions / patients) | All-physics: mean / median |
|---|---|---|---|
| No correction | 13.13 / 11.53 / 96 % | | |
| Ideal bony setup (reference) | 9.60 / 8.39 / 71 % | | |
| Rigid + NCC | 10.97 / 9.68 / 73 % | 0.26 / 0.18 | 13.89 / 12.38 |
| Rigid + grad | 8.70 / 6.93 / 71 % | 0.015 / 0.15 | 9.33 / 7.35 |
| **Deform + grad** | **6.99 / 4.57 / 44 %** | **8×10⁻⁸ / 0.001** | **7.90 / 5.79** |

- **Here the deformable model is clearly useful**: when the tumor moves relative to the bones
  between weeks, deform + grad beats even a perfect bone match (9.6 → 7.0 mm, p = 0.001 per
  patient, n = 12); rigid registration cannot do better than bony alignment.
- Sensitivity: without the one pair with an inconsistent contour (113, 52 mm shift, threshold
  30 mm set after seeing it): deform + grad 6.39 vs ideal bony 8.81 mm; on the 16 pairs where the
  tumor volume changed ≤ 20 %: 4.80 vs 6.67 mm.
- Under the all-physics mismatch the gain shrinks (7.90 mm, p = 0.34 per patient vs bony).
- Limits: weekly 4D-Lung contours are drawn independently (contour variability counts as error);
  tumor regression changes the centroid and cannot be reproduced by deforming the planning CT.

## Three views instead of two (4D-Lung test, 69 sessions / 14 patients)

`--views 3`: 0°, 45°, 90° instead of 0°, 90°. Hypothesis fixed beforehand: the third view helps
deform + grad under the physics mismatch and narrows the gap with rigid + grad.

| Method | Clean, 2 → 3 views (mm) | All, 2 → 3 views (mm) | p per patient (all) |
|---|---|---|---|
| Rigid + NCC | 3.36 → 3.46 | 5.45 → 5.54 | 0.81 |
| Rigid + grad | 2.93 → 2.98 | 3.97 → 3.90 | 0.36 |
| Deform + grad | 2.84 → 2.77 | 4.78 → **4.30** | 0.035 |

A third view inside the same 90° arc brings ≤ 0.5 mm: it helps the deformable model a little under
the physics mismatch (4.78 → 4.30 mm, > 5 mm 39 → 33 %), not enough to catch rigid + grad (3.90 mm).

## SPARE Monte Carlo: protocol fixed before any registration result (2026-12-18)

Data: SPARE challenge (Shieh et al., Med Phys 2019;46(9):3799), Monte Carlo validation set, 9 patients.
Projections simulated by Monte Carlo from a 4D-CT (the ground truth), with (SC) or without (NS)
scatter; planning CT = another 4D-CT of the same patient (the prior), so the treatment day differs by
real anatomy, not by a simulated field. Geometry: SPARE's own RTK matrices (half-fan, 148 mm
offset), checked on P1: the detector convention "centered, no flip" gives NCC 0.89 between real and
rendered projections against ≤ 0.74 for every other convention (`scripts/spare_check.py`).

- Planning CT: prior bin 6 (end exhale), 112³ × 4 mm grid centered on the isocenter. Tumor = ITV
  voxels with HU > −400, largest component.
- Treatment-day images: 2 real projections of one respiratory bin, ≈ 90° apart, binned 4×4
  (128 × ~75 px, rows whose rays leave the 213 mm-long CT removed), tumor centre ≥ 30 mm inside the
  detector edges. 4 pairs per scan, first view at the first such projection after 0, 90, 180, 270°.
  Targets: bin 6 (same phase: inter-session change only) and bin 1 (end inhale: plus breathing).
- Truth: tumor translation planning → ground-truth volume of the same bin = NCC template match of
  the tumor box (+10 mm) on 1 mm grids (2 mm exhaustive ±40 mm, then 1 mm, then parabolic).
- Metric: tumor centroid error (mm), per pair, per scan and per patient (n = 9).
- Methods unchanged from 4D-Lung (no tuning on SPARE): none, rigid + NCC, rigid + grad, deform + grad
  (7³ control grid, σ 3 mm, prior weight 0.01, 200 + 200 iterations).
- **Primary (pre-registered):** on SC, rigid + grad < rigid + NCC (paired Wilcoxon per patient,
  bin 6). Secondary: deform + grad vs rigid + grad; the NS → SC degradation of each method.

### SPARE Monte Carlo: results (run once, protocol above unchanged)

124 pairs of real projections, 9 patients (NS: 8, P9 has no NS scan). Tumor centroid error (mm),
mean over pairs / mean over patients; p = paired Wilcoxon vs rigid + NCC over patients.

| Method | SC bin 6 | SC bin 1 | NS bin 6 | NS bin 1 |
|---|---|---|---|---|
| True shift (no correction) | 6.70 / 7.19 | 6.77 / 6.98 | 5.93 / 5.83 | 6.90 / 8.31 |
| Rigid + NCC | 8.82 / 9.44 | 7.45 / 7.79 | 6.85 / 6.57 | 6.40 / 7.24 |
| Rigid + grad | 4.39 / 4.88 (p = 0.004) | 4.17 / 4.45 (p = 0.008) | 4.02 / 3.85 (p = 0.055) | 4.70 / 5.11 (p = 0.04) |
| **Deform + grad** | **3.40 / 3.53** (p = 0.004) | **3.61 / 3.77** (p = 0.004) | **2.54 / 2.42** (p = 0.04) | **3.52 / 3.63** (p = 0.016) |
| > 5 mm: rigid NCC / rigid grad / deform grad | 82 / 21 / 15 % | 86 / 29 / 11 % | 60 / 28 / 8 % | 57 / 27 / 20 % |

- **Primary hypothesis confirmed**: with real scatter (SC, bin 6) rigid + grad beats rigid + NCC
  in 9/9 patients (4.88 vs 9.44 mm, p = 0.0039, the smallest p possible with 9 pairs).
- **Rigid + NCC is worse than no correction on real projections**, even without scatter (NS):
  the intensity model of our renderer (μ = 1 + HU/1000, monoenergetic, no detector response or
  bowtie) does not match real kV images; gradient correlation only needs edges to match.
- Secondary: deform + grad vs rigid + grad, per patient: better in 6/9, 5/9, 7/8, 7/8 patients
  (p = 0.07, 0.65, 0.11, 0.02); about 1 mm better on average, not significant on SC.
- NS → SC: rigid + grad 3.85 → 4.88, deform + grad 2.42 → 3.53 mm (different scans and patients
  sets per kind, so a descriptive comparison only).
- Sensitivity, without the 2 patients whose truth registration is weaker (P3, P4: template NCC
  0.69–0.74 vs ≥ 0.77 elsewhere): SC bin 6 rigid NCC 8.13, rigid grad 3.60, deform grad 2.35 mm.
- Limits: 9 patients; truth = 3D template match of the tumor box, not a contour; the treatment-day
  "patient" is a 4D-CT simulated by Monte Carlo, not a clinical scan (Varian / Elekta sets next).

This is the first test on real cone-beam projections: the gradient-correlation choice made on
simulations (and pre-registered) carries over, and the approach reaches ~3.5 mm tumor
localization from 2 projections with scatter, against 7 mm without correction.

## SPARE clinical (Varian, Elekta): protocol fixed before extraction of the projections

Same pipeline and settings as the Monte Carlo set, no change after seeing the Monte Carlo results.
Validation scans only (their ground truth is in the evaluation archive): Varian 5 patients × 5 scans
(1024 × 768, 0.388 mm, binned 8×8, half-fan), Elekta 5 patients × 2–4 scans (512 × 512, 0.8 mm,
binned 4×4, full fan, SDD 1536). Planning tumor: ITV (Varian) or PTV_1 (Elekta, only PTVs given)
∩ HU > −400, largest component. Truth: same template match, against the FDK reconstruction of the
full projection set of the bin (`GTVol_XX`, clinical CBCT: noisier, other HU scale, so the truth is
weaker than in Monte Carlo; reported with its NCC). Detector conventions re-checked per vendor with
`spare_check.py` before any registration.
- **Confirmatory hypotheses:** on clinical projections (Varian and Elekta pooled, per patient, n = 10,
  bin 6): (1) rigid + grad < rigid + NCC; (2) rigid + grad < no correction. Secondary: deform + grad
  vs rigid + grad; bin 1; each vendor separately.
- **Deviation, decided after inspecting the ground-truth shifts but before any registration on
  clinical data.** SPARE clinical priors are in the planning-CT frame, not the treatment frame
  (Monte Carlo priors were): centering on the target left 30–55 mm offsets on some scans, and P2 has
  two targets (likely two isocenters). So, as image-guided setup does, each planning CT is first
  placed on the bones of the day (translation only, like a 3-DoF couch: NCC of bone images in a
  ±75 mm box around the isocenter, ±60 mm search; checked: exact on a known 45 mm offset with a
  truncated field of view), and the truth is the tumor motion relative to the bones (±20 mm search).
  This makes the clinical question the inter-session one of 4D-Lung: "none" = ideal bony setup.
- **Exclusion rule, fixed before the clinical registration:** scan-bins whose truth template NCC is
  < 0.5 (truth unreliable on the FDK image) or whose bone NCC is < 0.5 are excluded and counted.
- **Amendment to the exclusion rule (before any clinical registration result).** Seen in the
  preprocessing log: bone NCC between a planning CT and an FDK CBCT is structurally low
  (0.17–0.54 even where the setup is consistent across scans), so "bone NCC ≥ 0.5" would drop
  almost every scan; and some truths sit on the ±20 mm search boundary (not found). Primary
  analysis set: truth NCC ≥ 0.5, truth not on the search boundary (all components < 19.5 mm), and a
  consistent bony setup within the scan (bin 6 and bin 1 setups differ by ≤ 3 mm: bones do not
  breathe). The originally registered rule is reported as a sensitivity analysis.
- Varian P3–P5 projections are 1006 × 750 (754 500 floats; the README says 1008 × 752); geometry
  re-checked: NCC 0.93 (P3), 0.96 (P1) for the same "centered, no flip" convention.

### SPARE clinical, first run (bone-only setup): not conclusive, ground truth broken

With the bone-only setup, the pre-fixed reliability rule kept 31/124 pairs (5/10 patients) at bin 6;
on them rigid + grad 4.5 mm vs rigid + NCC 6.7 vs none 6.8 (per patient; p = 0.06 vs NCC, the
smallest p a two-sided Wilcoxon can give with 5 patients is 0.0625: the rule left too few patients
to ever reject). Same order of methods as Monte Carlo, not confirmed. Visual QC then showed the
cause of the excluded cases: the bone-only setup locked onto the wrong vertebral level (spine is
periodic) — e.g. CV P5 plan at shoulder level vs mid-thorax CBCT (~80 mm SI), CE P1 liver vs lung.
Lesson: on clinical data the reference (prior → FDK CBCT) is the bottleneck, not the 2D/3D method.
Fix (decided from QC, before any new registration result): setup on the whole anatomy (HU clipped
to ±1000, lungs and diaphragm disambiguate the level) inside the CBCT volume; every scan inspected
visually (`scripts/spare_qc.py`) before the registration is re-run. Power note for the re-run: with
n patients a two-sided Wilcoxon cannot go below 2/2^n (n = 5: 0.0625; n ≥ 6 needed for p < 0.05).

## SPARE Monte Carlo: number of projections (exploratory, data already seen)

Sets of 4 projections over 90° and 8 over 180° in the same respiratory bin, compared with the 2
orthogonal views **on the same scan-bins** (8-view sets exist only where the tumor stays on the
half-fan detector in every view, an easier subset: comparing against all 2-view cases would mix
"more views" with "easier cases"). NS + SC, bins 6 + 1 pooled; per-scan-bin mean, then per patient;
p = paired Wilcoxon over patients.

| Method | 2 → 4 views (90°) | 2 → 8 views (180°) |
|---|---|---|
| Rigid + NCC | 7.87 → 7.36 mm (7/9 better, p = 0.07) | 7.59 → 7.03 (7/8, p = 0.06) |
| Rigid + grad | 4.80 → 4.62 (7/9, p = 0.13) | 4.56 → 4.42 (4/8, p = 0.31) |
| **Deform + grad** | **3.35 → 2.78** (7/9, p = 0.02) | **3.23 → 2.52** (7/8, p = 0.02) |

The rigid estimate is already determined by 2 views (6 parameters); the deformable one (3 × 7³
control displacements) is under-determined and gains ~0.6–0.7 mm from more angles. To confirm on
held-out data (e.g. the SPARE clinical sets or the Monte Carlo training set) before claiming it.

### SPARE clinical, final run (whole-anatomy setup, fixed truth): results

Truth pipeline fixed and regression-tested (`tests/test_spare_truth.py`), every scan inspected
visually before opening the results. Primary set (rule above): 97/122 pairs, 9/10 patients at
bin 6 (excluded: CE P3 entirely — an abdominal target with no CBCT contrast, truth NCC 0.25–0.40 —
and 13 pairs of CV P2/P3). The originally registered rule gives the same set here. Tumor motion
left after the ideal bony setup is small at end exhale: median 2.8 mm (bin 6), 5.7 mm (bin 1).

| Bin 6, per patient (n = 9) | Mean (mm) | > 5 mm (pairs) | vs rigid + NCC | vs ideal bony setup |
|---|---|---|---|---|
| Ideal bony setup ("none": the plan placed on the day's CBCT bones) | 4.42 | 22 % | | |
| Rigid + NCC | 8.14 | 65 % | | 1/9 better |
| **Rigid + grad** | **4.95** | 36 % | **9/9 better, p = 0.0039** | 3/9 better, p = 0.25 |
| Deform + grad | 5.13 | 23 % | 6/9, p = 0.07 | 4/9, p = 0.91 |

- **Confirmatory hypothesis 1 confirmed on clinical projections**: rigid + grad beats rigid + NCC in
  9/9 patients (p = 0.0039), as on Monte Carlo. Intensity NCC degrades the setup by ~4 mm on real
  kV images; gradient correlation does not.
- **Confirmatory hypothesis 2 not confirmed**: rigid + grad does not beat the ideal bony setup
  (4.95 vs 4.42 mm). Note this baseline is strong by construction: it is a 3D/3D registration on the
  full CBCT, and the 2-view methods start from it; with ~3 mm of residual tumor motion there is
  little to gain, and the 2-view rigid estimate adds ~0.5 mm of noise.
- Vendors: Varian (n = 5) deform + grad 2.83 vs bony 3.71 mm (3/5, p = 0.44; 6 % of pairs > 5 mm
  vs 14 %); Elekta (n = 4) deform + grad fails (8.0 mm; full-fan small-FOV images, PTV-derived
  tumor masks). Bin 1 (inhale, more tumor motion): deform + grad 4.93 vs bony 5.66 mm (4/9, n.s.).
- Reading: on clinical data, 2 kV projections with gradient correlation reproduce a CBCT-quality
  bony setup to ~0.5 mm, and NCC must be avoided; beating a CBCT-based setup on tumor position needs
  the deformable model to work reliably (it does on Varian, not on Elekta) and more motion to
  recover than end-exhale offers.

## Tumor-focused registration: protocol fixed before any result on real data (2026-12-21)

Every result so far points at the same lever: the tumor moves relative to the bones, the rigid
model cannot follow it, and the 7³ whole-thorax deformation is under-determined by 2 views (it
gains from more views, fails on Elekta, breaks under physics mismatch). `--method tumor`
(`scripts/rt_eval.py`): rigid + grad as before, then a **local translation of the tumor region**
(3 parameters) on top of the frozen rigid field, with weight w(x) = exp(−d²/2σ²) (d = distance to
the planning tumor, σ = `--tumor-sigma`), Gaussian prior on the translation (`--tumor-prior`), and
the similarity computed only in the detector boxes where the tumor projects (± `--roi-margin` px).
Two views triangulate a 3D point well: 3 parameters seen in 2 views are well determined.

- **Defaults fixed a priori:** σ = 10 mm, prior 5 mm, margin 8 px, gradient correlation, same
  optimizer as the other methods (200 + 200 Adam iterations).
- **Dev check (4D-Lung dev patients only, `all` physics, grad):** intra (phase 50 → 0) and inter
  sessions (`--body-only`). Grid σ ∈ {5, 10, 20} mm × prior ∈ {5, 10} mm, with rigid + grad and
  deform + grad as references. Decision rule: keep the defaults unless another setting lowers the
  mean tumor error by more than 0.5 mm on **both** dev sets (the 5-patient dev set misled twice).
- **Confirmatory test, run once with the frozen setting:**
  - Primary (SPARE clinical, primary set of the clinical protocol above, 9 patients, per-patient
    mean over bins 6 and 1): H1 tumor + grad < rigid + grad; H2 tumor + grad < ideal bony setup
    ("none"). Paired Wilcoxon over patients, two-sided, α = 0.05 each (n = 9: minimum p 0.004).
  - Secondary: SPARE Monte Carlo SC and NS (9 patients, bins pooled); 4D-Lung test patients, intra
    and inter, `all` physics. Same two comparisons.
  - These data were used before for other methods, never for this one; nothing will be tuned on them.

**Dev check result (4D-Lung dev, intra phase 50 → 0, `all` physics, grad, 5 sessions).** Tumor error,
mean (mm): rigid + grad 4.22, deform + grad 3.79; tumor method σ/prior 5/5 **2.79**, 5/10 3.58,
**10/5 (default) 3.34**, 10/10 4.28, 20/5 3.80, 20/10 4.56. Inter-session dev set: **empty** (each dev
patient has a single session; the protocol should have checked this). The decision rule required a
> 0.5 mm gain on both dev sets; it cannot be met, so the **a priori defaults are kept (σ 10 mm,
prior 5 mm)**, although σ 5 mm looked 0.55 mm better on 5 sessions (the 5-session dev set misled
twice before). Observed on dev, not used for any choice: the tighter prior (5 mm) beat 10 mm at
every σ. Inter-session results are therefore test-only, as planned.

### Tumor-focused registration: confirmatory test (run once, frozen defaults σ 10 mm, prior 5 mm)

Tumor error per patient (mm), mean; p = paired Wilcoxon over patients, two-sided.

| Data set | Bony / none | Rigid + grad | Deform + grad | **Tumor + grad** | Tumor vs rigid + grad | Tumor vs bony |
|---|---|---|---|---|---|---|
| **SPARE clinical, primary (9 pts, bins 6 + 1)** | 4.96 (ideal bony) | 5.42 | 5.18 | **4.63** | 5/9, −0.79, p = 0.30 | 4/9, −0.33, p = 1 |
| SPARE Monte Carlo SC (9 pts) | 7.04 (none) | 4.67 | 3.68 | **3.13** | **8/9, −1.54, p = 0.012** | |
| SPARE Monte Carlo NS (8 pts) | 7.13 (none) | 4.52 | 3.06 | **2.37** | **8/8, −2.15, p = 0.008** | |
| 4D-Lung test intra, `all` (14 pts) | 2.88 (ideal bony) | 3.92 | 4.78 | 4.96 | 5/14, +1.05, p = 0.15 | 4/14, +2.09, p = 0.017 (worse) |
| 4D-Lung test inter, `all` (12 pts) | 9.56 (ideal bony) | 9.28 | 8.26 | 9.19 | 7/12, −0.09, p = 0.73 | 6/12, −0.37, p = 0.85 |

- **Primary hypotheses not confirmed** on SPARE clinical: H1 (vs rigid + grad) p = 0.30, H2 (vs ideal
  bony setup) p = 1. The tumor method has the lowest mean of all methods (4.63 mm; Varian 3.82 vs
  bony 4.47, Elekta 5.63 vs 5.58), but the gains are not consistent across patients.
- **Secondary, Monte Carlo (real projections, no physics mismatch beyond the data's own): clear
  gain**, best method in both sets, 8/9 and 8/8 patients better than rigid + grad, and fewer
  failures (pairs > 5 mm: SC 9 % vs 25 % rigid + grad, 13 % deform + grad; NS 4 %).
- **4D-Lung (simulated `all` physics): no gain, worse than rigid + grad on intra-session.** The
  dev check had predicted the opposite (3.34 vs 4.22 mm on 5 sessions): the 5-session dev set
  misled a third time.
- Exploratory (after the test, not for claims): on 4D-Lung intra the local translation hurts most
  when the true tumor motion is small (Spearman −0.36 between the gain and the motion) and on small
  tumors; it helps on large inter-session changes of large tumors. The 3 free parameters add noise
  when there is little to find: the method needs to know when not to move — which is the
  uncertainty question of the diffusion plan (`docs/diffusion_prior_plan.md`).

## Diffusion prior, step M0: real deformation fields (protocol, 2026-12-22)

Plan: `docs/diffusion_prior_plan.md`. 3D/3D registration (`src/xray2ct/register3d.py`: control
grids 4 → 8 → 16, local NCC on μ, diffusion regularization) of every 4D-Lung pair
(`scripts/fields_4dlung.py`): 720 intra-session pairs (phase 50 % → each other phase) and 354
inter-session pairs (every ordered pair of sessions, bone-aligned, couch removed).
First check on one dev session: lung Dice 0.90 → 0.98 and 0.95 → 0.98, tumor centroid 2.6 → 1.5
and 2.3 → 0.7 mm, folds ≤ 0.005 % of voxels.

- **Tuning (dev patients, 45 intra pairs):** regularization ∈ {0.3, 1, 3} × local NCC window ∈ {5,
  7, 9} voxels. Rule: lowest median tumor centroid error among settings with mean folds < 0.1 % and
  median lung Dice ≥ 0.97; within 0.1 mm, the stronger regularization.
- **Gate M0 (all pairs, reported separately for intra and inter):** median tumor centroid error
  after registration ≤ 1.5 mm. The drawn contours themselves vary between phases, so this is an
  upper bound on the field error at the tumor.

**Tuning result (dev, 45 intra pairs; median tumor centroid error before registration 2.23 mm).**
After: 1.08–1.27 mm for every setting, lung Dice 0.975–0.979 (before 0.951), folds ≤ 0.002 %.
Lowest median 1.08 mm (reg 0.3, window 9); within 0.1 mm, the strongest regularization is reg 3 /
window 9 (1.11 mm, no folding at all: Jacobian > 0 everywhere) → **frozen: reg 3, window 9**.

**Gate M0 (all 1074 pairs, reg 3 / window 9).** Tumor centroid of the planning contour carried by
the field vs the target's own contour, median:
- intra-session (720 pairs, 666 with a tumor in both): 1.13 → **1.17 mm** (mean 1.84 → 1.68,
  p90 3.51), lung Dice 0.950 → 0.974, folds ~0 → **pass**. The median does not drop because the
  phase contours are nearly identical already (tumor Dice 0.91 before registration: they were
  probably propagated from one phase); the lung Dice shows the fields do follow the breathing.
- inter-session (354 pairs): 5.50 → **2.98 mm** (p90 7.4), tumor Dice 0.64 → 0.73, folds 0.15 % on
  average (Jacobian ≤ 0 somewhere in 137 pairs) → **fail**. Still 2.84 mm on the 136 pairs whose
  tumor volume changed ≤ 20 % (exploratory): registration error and independently drawn contours
  cannot be separated here.
- Decision (plan: no unvalidated training data): **the prior is trained on intra-session fields
  only** for now; inter-session fields need a better registration or another validation
  (landmarks) before use.

## Diffusion prior, step M1: PCA baselines (protocol)

Population PCA of the intra-session fields, K = 10 modes (fixed a priori), one prior per fold
trained without the fold's patients. 2D/3D test on fold 0 (= the dev patients, prior trained on
the 15 others): 4D-Lung dev intra, `all` physics, grad, target phases 0, 10, 20, 80, 90 % (25 cases,
5 sessions). Gate: PCA mean tumor error < deform + grad (free 7³ grid) on these 25 cases; otherwise
the learned-prior route is reconsidered before training the diffusion model further.

**Gate M1 result (fold 0, 25 cases).** Mean tumor error: rigid + grad 3.55 mm, deform + grad (free
7³) 3.06, **PCA prior (10 modes) 2.86**, ideal bony setup 3.25. PCA < deform in 16/25 cases and
4/5 sessions → **pass**, by a small margin (0.2 mm on 5 sessions).

## Diffusion prior, step M2 (fold 0 = dev patients, 45 held-out intra fields, 8 samples each)

Medians, best of 8 samples. Three runs on fold 0, all reported:

| Run | Sample amplitude (vs true) | Field coverage RMS, PCA → diffusion | Tumor displacement error, PCA → diffusion |
|---|---|---|---|
| v1 | 0.27 vs 1.35 mm (collapsed) | 0.98 → 0.98 (24/45, p = 0.30) | 1.27 → 1.59 (worse, p = 0.002) |
| v2: training noise covers the sampling range | 0.27 vs 1.35 mm (collapsed) | 0.98 → 1.01 | 1.27 → 1.83 (worse) |
| **v3: σ_max from the fields' L2 norm (543 mm instead of 24)** | 0.86 vs 1.28 mm (RMS, sampling check) | 0.98 → **0.88** (38/45 better, p = 3×10⁻⁸) | 1.27 → 1.39 (24/45, p = 0.79) |

- v1/v2 bug: σ_max was set from the per-element std (20 × 1.2 mm). Deformation fields are strongly
  correlated: along their principal directions they extend over hundreds of mm (L2), so the
  starting "noise" did not hide the data and the sampler never created the deformation (the
  denoiser recovered a true field from noise σ = 24 mm to 0.66 mm: σ_max hid nothing).
- v3: the diffusion prior covers held-out deformations better than PCA over the whole field, but
  not at the tumor (tie), and its samples are still ~1/3 too small. **Gate M2 as written (better on
  both) is not met.** No folds in any sample.

**Decision (with the project owner): exploratory M3 on fold 0 despite the unmet M2 gate.**
Guided diffusion (v3 fold-0 model, 8 samples, 40 steps, gradient correlation) in the 2D/3D
pipeline on the 25 dev cases of gate M1 (`all` physics), guidance step ∈ {0.05, 0.1, 0.2} mm,
against rigid, free deform and PCA from M1. Exploratory: fold 0 has now been used for every
choice; any conclusion needs folds 1–4. If diffusion does not beat PCA here, PCA becomes the
candidate for the confirmatory test.

**Exploratory M3 result (fold 0, 25 cases, `all` physics).** Mean tumor error: **PCA 2.86 mm**, free
deform 3.06, guided diffusion 3.07 (step 0.1) / 3.25 (0.05) / 3.27 (0.2), ideal bony 3.25, rigid
3.55. Diffusion < PCA in 8–11/25 cases: **diffusion does not beat PCA** → PCA is the candidate for
the confirmatory test, as decided beforehand. One encouraging signal, to verify on other folds:
the spread of the tumor over the 8 guided samples follows the actual error (Spearman ρ = +0.35,
+0.38, +0.47 for steps 0.05, 0.1, 0.2; n = 25): the uncertainty idea (H2 of the plan) may hold
even if the accuracy idea (H1) does not.

## PCA motion prior: confirmatory test (protocol fixed before running)

4D-Lung test patients (folds 1–4, 69 sessions / 14 patients), intra phase 50 → 0, `all` physics,
gradient correlation; each case uses the PCA prior of its own fold (trained without its patients;
K = 10, frozen at M1). Primary: PCA + grad < deform + grad (free 7³, the earlier test run), per
patient, paired Wilcoxon two-sided. Secondary: PCA vs rigid + grad and vs the ideal bony setup.

## Diffusion as an uncertainty estimator (H2): protocol fixed before running

The point estimate is the PCA prior (best method on dev); the guided diffusion is used only to
say how much to trust it. Diffusion v3 trained per fold (folds 1–4, intra fields, same recipe as
fold 0); guided sampling with step 0.2 mm (highest uncertainty–error correlation on fold 0; chosen
on dev), 8 samples, 40 steps; 4D-Lung test, intra phase 50 → 0, `all` physics, grad (69 sessions,
14 patients). Uncertainty u = spread of the tumor centroid over the 8 samples (`unc_mm`).

- **H2 (primary):** Spearman ρ(u, error of PCA + grad on the same session) > 0, one-sided,
  α = 0.05, 69 sessions. Sessions of one patient are not independent: also reported with
  patient-level averages (n = 14) and a permutation test within patients.
- Secondary: ρ with the errors of rigid + grad, of deform + grad and of the diffusion mean itself;
  error of PCA on the sessions kept when the 20 % most uncertain are flagged, vs all sessions.
