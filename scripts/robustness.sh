#!/usr/bin/env bash
# Robustness sweep of a trained run on the test split: unknown pose error, then image noise.
# The model always receives the nominal pose; the radiographs are rendered with the perturbed one.
#     bash scripts/robustness.sh runs/ff_bone4 [extra train.py args]
# Then: uv run python scripts/plot_robustness.py runs/ff_bone4
set -euo pipefail
RUN=$1; shift
SPLIT=${SPLIT:-test}

# Pose error: (rotation std in degrees, translation std in mm). Training jitter was (2, 5).
for lvl in "0 0" "1 2.5" "2 5" "4 10" "8 20"; do
    read -r rot tr <<< "$lvl"
    uv run python scripts/train.py --out "$RUN" --eval-only --eval-split "$SPLIT" \
        --test-rot-err "$rot" --test-trans-err "$tr" "$@"
done

# Image noise, relative to the image std. Training noise was 0.01.
for n in 0.02 0.05 0.1 0.2; do
    uv run python scripts/train.py --out "$RUN" --eval-only --eval-split "$SPLIT" --test-noise "$n" "$@"
done
