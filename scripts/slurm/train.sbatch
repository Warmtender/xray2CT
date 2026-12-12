#!/bin/bash
# Train approach 1 on one GPU. Resubmits itself when the time limit is reached; training
# resumes from <out>/last.pt.
#
#   sbatch scripts/slurm/train.sbatch                  # defaults below
#   OUT=runs/ff_v2_w64 EXTRA="--width 64" sbatch scripts/slurm/train.sbatch
#
# TODO(cluster): adapt partition / gres names to the Curie cluster (`sinfo -s`).
#SBATCH --job-name=xray2ct
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --signal=B:USR1@300          # warn 5 min before the time limit

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
DATA=${DATA:-data/processed}
OUT=${OUT:-runs/ff_v2}
EXTRA=${EXTRA:-}

nvidia-smi --query-gpu=name,memory.total --format=csv

# Forward the warning to python (saves a checkpoint), then requeue if not finished.
uv run python scripts/train.py --data "$DATA" --out "$OUT" $EXTRA &
PID=$!
trap 'kill -USR1 $PID; wait $PID; sbatch --dependency=singleton --export=ALL scripts/slurm/train.sbatch; exit 0' USR1
wait $PID
