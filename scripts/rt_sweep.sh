#!/usr/bin/env bash
# Radiotherapy setting: run every method on one split and print the paired comparison.
#     bash scripts/rt_sweep.sh val [extra rt_eval.py args]
#     OUT=runs/rt4d bash scripts/rt_sweep.sh dev --dataset 4dlung --data data/4dlung_processed
set -euo pipefail
SPLIT=${1:-val}; shift || true
OUT=${OUT:-runs/rt}
for m in none rigid motion deform; do
    uv run python scripts/rt_eval.py --method "$m" --split "$SPLIT" --out "$OUT" "$@" | grep -vE '^\['
done
TAG=$SPLIT; METRICS=rt
if [[ " $* " == *" 4dlung "* ]]; then TAG="4dlung_${SPLIT}_p50to0"; METRICS=rt4d; fi
uv run python scripts/compare.py none=${OUT}_none rigid=${OUT}_rigid motion=${OUT}_motion deform=${OUT}_deform \
    --split "$TAG" --metrics "$METRICS"
