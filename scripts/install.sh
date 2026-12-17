#!/usr/bin/env bash
# Create the conda env `nbs` and install PyTorch for the H200 (CUDA 13.0 driver).
# Usage: bash scripts/install.sh [env-name]
set -eo pipefail          # no `set -u`: conda's (de)activate hooks reference unset variables
ENV=${1:-nbs}
cd "$(dirname "$0")/.."
if ! command -v conda >/dev/null; then echo "conda not found; install Miniconda first" >&2; exit 1; fi
source "$(conda info --base)/etc/profile.d/conda.sh"
if ! conda env list | awk '{print $1}' | grep -qx "$ENV"; then
  conda env create -n "$ENV" -f environment.yml
fi
# Use the env's own interpreter explicitly, so a failing activation hook cannot
# leave us installing into the base env.
PREFIX=$(conda env list | awk -v e="$ENV" '$1==e {print $NF}')
PY="$PREFIX/bin/python"
if [ ! -x "$PY" ]; then echo "[install] cannot find $PY" >&2; exit 1; fi
echo "[install] using $PY"
"$PY" -m pip install --upgrade pip
# PyTorch: CUDA 13.0 wheels first; the cu128 wheels also run on a CUDA 13 driver.
if ! "$PY" -m pip install torch --index-url https://download.pytorch.org/whl/cu130; then
  echo "[install] cu130 wheel unavailable; installing the cu128 wheel" >&2
  "$PY" -m pip install torch --index-url https://download.pytorch.org/whl/cu128
fi
"$PY" -m pip install -e ".[legacy]"
"$PY" - <<'PY'
import torch, nbs, yaml, scipy, pyarrow, transformers
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0), "bf16", torch.cuda.is_bf16_supported())
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
    print("matmul ok", float((x @ x).float().abs().mean()) > 0)
print("nbs", nbs.__version__, "from", nbs.__file__)
PY
echo "[install] done. Now run: conda activate $ENV"
