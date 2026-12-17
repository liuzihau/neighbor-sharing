#!/usr/bin/env bash
# Stage 1a on one GPU. Safe to re-run at any time: finished runs are skipped, interrupted runs resume.
#   bash scripts/stage1a.sh                     # calibration, then spatial arms, then S(a) decision
#   bash scripts/stage1a.sh --phase continue --confirm-continue   # after checking decisions/spatial.json
#   bash scripts/stage1a.sh --dry-run           # print the plan
# Decisions are written to runs/<data>/stage1a/decisions/. Status: python -m nbs.stage status --data owt
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD/src
DATA=${DATA:-owt}
mkdir -p logs
if [ ! -f "runs/$DATA/stage0/benchmark.json" ]; then
  echo "[stage1a] run scripts/stage0.sh first (it fixes the micro-batch size for all arms)" >&2; exit 1
fi
PHASE_ARGS=("$@")
if [ ${#PHASE_ARGS[@]} -eq 0 ]; then PHASE_ARGS=(--phase calibration); fi
python -m nbs.stage stage1a --data "$DATA" "${PHASE_ARGS[@]}" 2>&1 | tee -a "logs/stage1a-$DATA.log"
if [ "${PHASE_ARGS[*]}" = "--phase calibration" ]; then
  python -m nbs.stage stage1a --data "$DATA" --phase spatial 2>&1 | tee -a "logs/stage1a-$DATA.log"
fi
python -m nbs.stage status --data "$DATA"
