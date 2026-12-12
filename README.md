# xray2ct

Patient-specific 3D CT reconstruction from one or two 2D radiographs, using
differentiable rendering ([DiffDRR](https://github.com/eigenvivek/DiffDRR)) as the
physical forward model and, in later stages, a learned anatomical prior.

## Problem

Given radiographs `y_k`, k = 1..K (K = 1-2), with known C-arm geometry, recover the
attenuation volume `mu`:

    y_k = P_k(mu) + noise,     P_k = line integrals along X-rays (Beer-Lambert, log domain)

With K = 2 the system has ~2·128² equations for ~90³ unknowns: the problem is severely
ill-posed, so the null space of `{P_k}` must be filled by a prior `p(mu)`.

## Setup

```bash
uv sync --extra cpu      # laptop (no GPU)
uv sync --extra cu124    # GPU cluster (CUDA 12.4 wheels)
```

## Usage

```bash
# Simulate 2 radiographs (AP + lateral) from DiffDRR's bundled chest CT, reconstruct, evaluate
uv run xray2ct --views 2 --iters 300 --out runs/v2

# Your own CT + TotalSegmentator labelmap
uv run xray2ct --ct path/ct.nii.gz --labelmap path/seg.nii.gz --views 2
```

### Data: TotalSegmentator v2

```bash
# zenodo.org/records/10047292, 23.6 GB, md5 fe250e5718e0a3b5df4c4ea9d58a62fe
unzip -q data/Totalsegmentator_dataset_v201.zip -d data/v201
uv run python scripts/prepare_totalseg.py data/v201 data/processed --workers 8
uv run python scripts/inspect_processed.py data/processed/s0322.pt --out runs/qc
uv run xray2ct --ct data/processed/s0322.pt --views 2
```

Only scans covering the full thorax are kept (T1-T12 present, lungs not cut). Each is cropped
to a 96³ × 4 mm box around lungs + thoracic spine, with labels grouped into 9 classes
(`labels.py`) and the T1-T12 centroids as landmarks. The official TotalSegmentator split
(train/val/test) is kept in `data/processed/index.csv`. Densities use the fixed
mapping μ/μ_water = 1 + HU/1000, the same for every patient.

Known limits: regions outside the scanned FOV are filled with air (`fov` mask stored), and the
scanner table is still in the volume.

### Training approach 1 (feed-forward radiographs → CT)

```bash
# quick CPU smoke test
uv run python scripts/train.py --out runs/smoke --limit 4 --steps 4 --batch-size 2 --width 16
# real run (GPU); resumes automatically from runs/ff_v2/last.pt
uv run python scripts/train.py --data data/processed --out runs/ff_v2
sbatch scripts/slurm/train.sbatch          # on the cluster, adapt partition/gres first
# final numbers on the held-out test split
uv run python scripts/train.py --out runs/ff_v2 --eval-only --eval-split test
```

DRRs are rendered on the GPU at every step with pose jitter and noise. The network
encodes each view in 2D, lifts the features into 3D along the true X-ray paths, and a 3D U-Net
outputs μ at 96³. The loss is L1 on volume plus a projection-consistency term.

Each run writes `metrics.json` (PSNR, 3D SSIM, bone Dice), `history.json`, `volume.pt`
and `summary.png` to `--out`.

## Code

| module | role |
|---|---|
| `data.py` | CT/labelmap loading (TorchIO subjects), bone masks from TotalSegmentator groups |
| `geometry.py` | C-arm poses (views spread over an arc) |
| `recon.py` | baseline 0: voxel-grid optimization, projection MSE + TV, softplus positivity |
| `metrics.py` | PSNR, SSIM-3D, Dice |
| `cli.py` | simulate → reconstruct → evaluate → save |

## Roadmap

- [x] **0. Prior-free baseline**: analysis-by-synthesis on a voxel grid with TV.
  Reproduces the projections almost exactly, but gives a volume smeared along rays.
  This is the lower bound.
- [ ] **1. Data**: TotalSegmentator v2 (Zenodo, ~1.2k CTs + 117 structures). Standard
  thoracic crop, 2-4 mm resampling, train/val/test split by patient. Synthetic DRR pairs
  rendered on the fly with DiffDRR.
- [ ] **2. Implicit representation**: per-patient neural field (hash-grid MLP) in place of
  the voxel grid, to compare against baseline 0.
- [ ] **3. Learned prior (main contribution)**: 3D diffusion prior on CT (latent or
  patch-based), with posterior sampling guided by the DiffDRR likelihood (DPS / DDS-style).
  Multiple samples give a voxel-wise uncertainty map, which tells us where the depth
  ambiguity remains.
- [ ] **4. Realism**: unknown or perturbed pose (jointly optimize SE(3) and volume),
  noise, scatter, and the domain gap between DRRs and real radiographs.
- [ ] **5. Evaluation**: PSNR/SSIM; per-structure Dice and Chamfer/HD95 by running
  TotalSegmentator on the reconstruction; a target-localization error as a proxy for
  radiotherapy positioning; and a comparison with feed-forward baselines (X2CT-GAN-like).
