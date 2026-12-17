#!/usr/bin/env bash
# Build token data. OWT is primary (~13 GB download, ~18 GB tokens, about 1 h with 16 workers).
# Usage: bash scripts/prepare_data.sh [owt|lm1b] [workers]
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${1:-owt}
WORKERS=${2:-16}
export HF_HOME=${HF_HOME:-$PWD/.cache/huggingface}
if [ "$DATA" = owt ]; then
  python -m nbs.data owt --root data/owt --workers "$WORKERS"
else
  python -m nbs.data lm1b --root data/lm1b
fi
python - "$DATA" <<'PY'
import json, sys
meta = json.load(open(f"data/{sys.argv[1]}/meta.json"))
print(json.dumps(meta, indent=2))
PY
