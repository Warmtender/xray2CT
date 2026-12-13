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
| Approach 1: feed-forward network | **26.15 ± 2.48** | **0.783 ± 0.063** | **0.241 ± 0.115** | **0.109 ± 0.053** |
| *p-value vs baseline 0* | *9×10⁻¹⁰* | *9×10⁻¹⁰* | *9×10⁻¹⁰* | *9×10⁻¹⁰* |

Approach 1 is better than baseline 0 on every test patient, for every metric.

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

## Observations

- With 2 views and no learned prior, the reconstruction cannot place anatomy in depth
  (bone Dice ≈ 0). All of approach 1's gain comes from the prior learned on 449 patients.
- Approach 1 still produces blurred bones (bone Dice 0.11–0.24): L1 regression returns an average
  over plausible depths, which never exceeds the bone threshold for thin structures such as ribs.
- Test is about 0.8 dB below val, consistent with `best.pt` being selected on val.

## Open items

- Tune baseline 0 on val (iterations, λ_TV) before final reporting.
- Approach 1 variants: bone-weighted loss, wider network, larger batch, test-time refinement.
- Approach 2: diffusion prior + DiffDRR-guided posterior sampling, with uncertainty.
