#!/usr/bin/env bash
# Stage 0 on the H200: unit tests, micro-batch benchmark (writes runs/<data>/stage0/benchmark.json),
# and a 200-update smoke run of every Stage-1a arm (writes runs/<data>/stage0/smoke.json).
# Usage: bash scripts/stage0.sh [owt|lm1b]
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${1:-owt}
export PYTHONPATH=$PWD/src
mkdir -p logs
python -m nbs.stage stage0 --data "$DATA" 2>&1 | tee -a "logs/stage0-$DATA.log"
