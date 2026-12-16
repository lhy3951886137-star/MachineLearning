#!/usr/bin/env bash
# One-click pure-geometry closed-loop evaluation demo for Task 3 (unified_v36)
# Requires a Linux GPU host with RoboTwin 2.0 + SAPIEN installed (see env_refs/).
# Usage:
#   ROBOTWIN_ROOT=/path/to/RoboTwin bash run_eval_demo.sh [seed] [n_objects]

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SEED="${1:-88203012}"
N_OBJ="${2:-3}"
OUT_DIR="${3:-$ROOT/demo_out_seed${SEED}}"

if [[ -d "$ROOT/policies/G-fullrand-clean-r2" ]]; then
  P="$ROOT/policies"
elif [[ -d "$ROOT/../../2_模型权重/03_generalized_pushing/policies/G-fullrand-clean-r2" ]]; then
  P="$ROOT/../../2_模型权重/03_generalized_pushing/policies"
else
  echo "[ERROR] Cannot locate 12 DP3+ policy weights in policies/ or ../../2_模型权重/03_generalized_pushing/policies/" >&2
  exit 1
fi

if [[ -z "${ROBOTWIN_ROOT:-}" ]]; then
  echo "[INFO] ROBOTWIN_ROOT not set; assuming RoboTwin is already on PYTHONPATH."
  export PYTHONPATH="${ROOT}/source:${ROOT}/teacher-frozen:${PYTHONPATH:-}"
else
  export PYTHONPATH="${ROOT}/source:${ROOT}/teacher-frozen:${ROBOTWIN_ROOT}:${PYTHONPATH:-}"
fi

cd "$ROOT"
python -u -m pointworld_dp3.multi_object \
  --controller-preset unified_v36 \
  --n-objects "$N_OBJ" --full-random --use-subgoal \
  --policy "$P/G-fullrand-clean-r2/best.pt,$P/G-fullrand-clean/best.pt,$P/G-merged-r1/best.pt,$P/G-v3-r0/best.pt,$P/G-v4-r0/best.pt,$P/G-v4-r1/best.pt" \
  --edge-policy "$P/G-multi-edge-r4a/best.pt,$P/G-multi-edge-r4b/best.pt,$P/G-fullrand-clean-r2/best.pt,$P/G-merged-r1/best.pt,$P/G-v4-r0/best.pt,$P/G-v4-r1/best.pt" \
  --triangle-policy "$P/G-triangle-fullrand-r3/best.pt,$P/G-multi-edge-r4a/best.pt,$P/G-merged-r1/best.pt,$P/G-v3-r0/best.pt,$P/G-triangle-fullrand-r3/best.pt,$P/G-v4-r1/best.pt" \
  --bystander-policy "$P/G-bystander-r6a/best.pt,$P/G-bystander-r6b/best.pt,$P/G-bystander-r5b/best.pt,$P/G-multi-edge-r4a/best.pt,$P/G-fullrand-clean-r2/best.pt,$P/G-merged-r1/best.pt" \
  --seeds "$SEED" --output "$OUT_DIR"
