#!/bin/bash
# Train the 5 ensemble members (seeds 0-4) as a SLURM job array: one job per seed.
# Members run in parallel if several GPUs are free, otherwise one after the other.
#
#   sbatch scripts/slurm/train_ensemble.sbatch
#   EXTRA="--bone-weight 4" PREFIX=runs/ffb sbatch scripts/slurm/train_ensemble.sbatch
#
# TODO(cluster): adapt partition / gres names to the Curie cluster (`sinfo -s`).
#SBATCH --job-name=xray2ct-ens
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-4
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
DATA=${DATA:-data/processed}
PREFIX=${PREFIX:-runs/ff}
EXTRA=${EXTRA:-}
SEED=${SLURM_ARRAY_TASK_ID}

nvidia-smi --query-gpu=name,memory.total --format=csv
uv run python scripts/train.py --data "$DATA" --out "${PREFIX}_s${SEED}" --seed "$SEED" $EXTRA
