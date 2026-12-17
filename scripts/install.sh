#!/usr/bin/env bash
# Create the conda env `nbs` and install PyTorch for the H200 (CUDA 13.0 driver).
# Usage: bash scripts/install.sh [env-name]
set -euo pipefail
ENV=${1:-nbs}
cd "$(dirname "$0")/.."
if ! command -v conda >/dev/null; then echo "conda not found; install Miniconda first" >&2; exit 1; fi
source "$(conda info --base)/etc/profile.d/conda.sh"
if ! conda env list | awk '{print $1}' | grep -qx "$ENV"; then
  conda env create -n "$ENV" -f environment.yml
fi
conda activate "$ENV"
python -m pip install --upgrade pip
# PyTorch: CUDA 13.0 wheels first; the cu128 wheels also run on a CUDA 13 driver.
if ! python -m pip install torch --index-url https://download.pytorch.org/whl/cu130; then
  echo "[install] cu130 wheel unavailable; installing the cu128 wheel" >&2
  python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
fi
python -m pip install -e ".[legacy]"
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0), "bf16", torch.cuda.is_bf16_supported())
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
    print("matmul ok", float((x @ x).float().abs().mean()) > 0)
PY
echo "[install] done: conda activate $ENV"
