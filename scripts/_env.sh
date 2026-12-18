# Sourced by the stage scripts: run from the repo root, put src/ on the path, and refuse to run
# under a Python without torch (usually: the nbs env is not active).
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
if ! python -c "import torch, yaml, scipy, pyarrow, transformers" 2>/dev/null; then
  echo "[nbs] $(command -v python) lacks torch/yaml/scipy/pyarrow/transformers." >&2
  echo "[nbs] Run 'bash scripts/install.sh' and then 'conda activate nbs' first." >&2
  exit 1
fi
if [ "$(basename "${CONDA_DEFAULT_ENV:-none}")" != "nbs" ]; then
  echo "[nbs] note: the active conda env is '${CONDA_DEFAULT_ENV:-none}', not 'nbs'" >&2
fi
