#!/usr/bin/env bash
# Physics stress test: treatment-day radiographs rendered with a physics the registration does not
# model (src/xray2ct/physics.py). Each scenario is compared with the clean run of the same method
# (include "clean" in SCENARIOS to compute it, otherwise it must exist, e.g. from rt_sweep.sh).
#     OUT=runs/rt4d bash scripts/rt_physics.sh test --dataset 4dlung --data data/4dlung_processed --ctrl 7
#     SIM=grad SCENARIOS="clean all" OUT=runs/rt4dsim bash scripts/rt_physics.sh dev --dataset 4dlung ...
#     inter-session: ... bash scripts/rt_physics.sh all --dataset 4dlung --pairs inter --target-phase 50 ...
set -euo pipefail
SPLIT=${1:-val}; shift || true
OUT=${OUT:-runs/rt}
SCENARIOS=${SCENARIOS:-"bone scatter blur quantum geom all"}
METHODS=${METHODS:-"rigid deform"}
SIM=${SIM:-ncc}
VIEWS=${VIEWS:-2}
SFX=""; [[ $SIM != ncc ]] && SFX="_$SIM"
[[ $VIEWS != 2 ]] && SFX="${SFX}_v$VIEWS"
BODY=${BODY:-0}  # 1: remove the CT couch (--body-only)
BODYARG=(); [[ $BODY == 1 ]] && { SFX="${SFX}_body"; BODYARG=(--body-only); }
TAG=$SPLIT; METRICS=rt
if [[ " $* " == *" 4dlung "* ]]; then METRICS=rt4d; TAG="4dlung_${SPLIT}_p50to0"
    [[ " $* " == *" inter "* ]] && TAG="4dlung_inter_${SPLIT}_p50to50"  # --pairs inter --target-phase 50
fi
tag_of() { [[ $1 == clean ]] && echo "${TAG}${SFX}" || echo "${TAG}_$1${SFX}"; }
LOG=${OUT}_physics_${TAG}${SFX}.log  # per-case progress: tail -f it while the job runs
for s in $SCENARIOS; do for m in $METHODS; do
    echo "== $s / $m / $SIM ==" >> "$LOG"
    uv run python scripts/rt_eval.py --method "$m" --split "$SPLIT" --out "$OUT" --physics "$s" --sim "$SIM" --views "$VIEWS" "${BODYARG[@]}" "$@" \
        | tee -a "$LOG" | grep --line-buffered -vE '^\['
done; done
for m in $METHODS; do
    echo; echo "=== $m ($SIM): each scenario vs clean ==="
    uv run python scripts/compare.py clean=${OUT}_$m@$(tag_of clean) \
        $(for s in $SCENARIOS; do [[ $s != clean ]] && echo -n "$s=${OUT}_$m@$(tag_of $s) "; done) \
        --split "$TAG" --metrics "$METRICS" --fail 5
done
