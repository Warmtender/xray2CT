#!/usr/bin/env bash
# Physics stress test: treatment-day radiographs rendered with a physics the registration does not
# model (src/xray2ct/physics.py). Reuses the clean runs of rt_sweep.sh (same OUT, same split).
#     OUT=runs/rt4d bash scripts/rt_physics.sh test --dataset 4dlung --data data/4dlung_processed --ctrl 7
set -euo pipefail
SPLIT=${1:-val}; shift || true
OUT=${OUT:-runs/rt}
SCENARIOS=${SCENARIOS:-"bone scatter blur quantum geom all"}
METHODS=${METHODS:-"rigid deform"}
TAG=$SPLIT; METRICS=rt
if [[ " $* " == *" 4dlung "* ]]; then TAG="4dlung_${SPLIT}_p50to0"; METRICS=rt4d; fi
for s in $SCENARIOS; do for m in $METHODS; do
    uv run python scripts/rt_eval.py --method "$m" --split "$SPLIT" --out "$OUT" --physics "$s" "$@" | grep -vE '^\['
done; done
for m in $METHODS; do
    echo; echo "=== $m: each scenario vs clean ==="
    uv run python scripts/compare.py clean=${OUT}_$m@$TAG $(for s in $SCENARIOS; do echo -n "$s=${OUT}_$m@${TAG}_$s "; done) \
        --split "$TAG" --metrics "$METRICS" --fail 5
done
