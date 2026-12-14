#!/usr/bin/env bash
# Tune the pose-prior weight of the hybrid pose estimation on the val split, at a small and a
# large pose error. Prints PSNR / bone Dice per (level, weight); pick the best weight overall.
#     bash scripts/tune_prior.sh
set -euo pipefail
WEIGHTS=${WEIGHTS:-"0 0.01 0.03"}
for lvl in "1 2.5" "4 10"; do
    read -r rot tr <<< "$lvl"
    uv run python scripts/train.py --out runs/ff_bone4 --eval-only --eval-split val \
        --test-rot-err "$rot" --test-trans-err "$tr" > /dev/null   # no-correction reference
    for w in $WEIGHTS; do
        uv run python scripts/eval_posecorr.py --mode hybrid --split val --prior-weight "$w" \
            --test-rot-err "$rot" --test-trans-err "$tr" "$@" > /dev/null
    done
done
uv run python - <<'PY'
import json, glob
for lvl in ("rot1_tr2.5", "rot4_tr10"):
    rows = [("no correction", f"runs/ff_bone4/eval_val_{lvl}_noise0.json")]
    rows += [(f.split("/")[1], f) for f in sorted(glob.glob(f"runs/posecorr_hybrid*/eval_val_{lvl}_noise0.json"))]
    print(lvl)
    for name, f in rows:
        d = json.load(open(f))
        extra = f"  rot err {d['rot_err_deg']:.2f} deg" if "rot_err_deg" in d else ""
        print(f"  {name:28s} psnr {d['psnr']:.2f}  dice_lab {d['dice_bone_labels']:.3f}{extra}")
PY
