#!/usr/bin/env bash
# Radiotherapy setting: run every method on one split and print the paired comparison.
#     bash scripts/rt_sweep.sh val [extra rt_eval.py args]
set -euo pipefail
SPLIT=${1:-val}; shift || true
OUT=${OUT:-runs/rt}
for m in none rigid motion deform; do
    uv run python scripts/rt_eval.py --method "$m" --split "$SPLIT" --out "$OUT" "$@" | grep -vE '^\['
done
uv run python scripts/compare.py none=${OUT}_none rigid=${OUT}_rigid motion=${OUT}_motion deform=${OUT}_deform \
    --split "$SPLIT" --metrics rt
