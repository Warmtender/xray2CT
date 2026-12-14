#!/usr/bin/env bash
# Pose-correction sweep on the test split, same pose-error levels as scripts/robustness.sh.
#     bash scripts/posecorr.sh [extra eval_posecorr.py args]
#     MODES=hybrid bash scripts/posecorr.sh --prior-weight 0.01
# Writes runs/posecorr (self-consistency pose estimation) and runs/posecorr_oracle (true pose, upper bound).
# The "no correction" row is runs/ff_bone4 from robustness.sh.
set -euo pipefail
for lvl in "1 2.5" "2 5" "4 10" "8 20"; do
    read -r rot tr <<< "$lvl"
    for mode in ${MODES:-selfcons oracle}; do
        uv run python scripts/eval_posecorr.py --mode "$mode" --test-rot-err "$rot" --test-trans-err "$tr" "$@" \
            2>&1 | grep -vE '^\[' | grep -E '"(psnr|dice_bone_labels|rot_err_deg|trans_err_mm)"|Error|Traceback' \
            | sed "s/^/$mode rot=$rot tr=$tr /"
    done
done
