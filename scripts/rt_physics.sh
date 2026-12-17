#!/usr/bin/env bash
# Physics stress test: treatment-day radiographs rendered with a physics the registration does not
# model (src/xray2ct/physics.py). Each scenario is compared with the clean run of the same method
# (include "clean" in SCENARIOS to compute it, otherwise it must exist, e.g. from rt_sweep.sh).
#     OUT=runs/rt4d bash scripts/rt_physics.sh test --dataset 4dlung --data data/4dlung_processed --ctrl 7
#     SIM=grad SCENARIOS="clean all" OUT=runs/rt4dsim bash scripts/rt_physics.sh dev --dataset 4dlung ...
set -euo pipefail
SPLIT=${1:-val}; shift || true
OUT=${OUT:-runs/rt}
SCENARIOS=${SCENARIOS:-"bone scatter blur quantum geom all"}
METHODS=${METHODS:-"rigid deform"}
SIM=${SIM:-ncc}
SFX=""; [[ $SIM != ncc ]] && SFX="_$SIM"
TAG=$SPLIT; METRICS=rt
if [[ " $* " == *" 4dlung "* ]]; then TAG="4dlung_${SPLIT}_p50to0"; METRICS=rt4d; fi
tag_of() { [[ $1 == clean ]] && echo "${TAG}${SFX}" || echo "${TAG}_$1${SFX}"; }
LOG=${OUT}_physics_${TAG}${SFX}.log  # per-case progress: tail -f it while the job runs
for s in $SCENARIOS; do for m in $METHODS; do
    echo "== $s / $m / $SIM ==" >> "$LOG"
    uv run python scripts/rt_eval.py --method "$m" --split "$SPLIT" --out "$OUT" --physics "$s" --sim "$SIM" "$@" \
        | tee -a "$LOG" | grep --line-buffered -vE '^\['
done; done
for m in $METHODS; do
    echo; echo "=== $m ($SIM): each scenario vs clean ==="
    uv run python scripts/compare.py clean=${OUT}_$m@$(tag_of clean) \
        $(for s in $SCENARIOS; do [[ $s != clean ]] && echo -n "$s=${OUT}_$m@$(tag_of $s) "; done) \
        --split "$TAG" --metrics "$METRICS" --fail 5
done
