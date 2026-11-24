#!/usr/bin/env bash
# Environment setup on the Linux lab PC (venv + CUDA 12.8 wheels).
# Requires Python >= 3.12 (numpy 2.5 / scipy 1.18 pins). Choose the interpreter
# with PY=/path/to/python3.12 bash scripts/linux/setup_env.sh
# Without a system Python >= 3.12 use conda (environment.yml) or uv instead; see README_LAB.md.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python3.12}
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "ERROR: interpreter '$PY' not found. Install Python >= 3.12 or set PY=..., or use conda/uv (README_LAB.md)." >&2
  exit 1
fi
if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)'; then
  echo "ERROR: $("$PY" --version 2>&1) found; Python >= 3.12 is required (see README_LAB.md)." >&2
  exit 1
fi
echo "Using $("$PY" --version 2>&1) at $(command -v "$PY")"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  echo "Note: CUDA 12.8 wheels need an NVIDIA driver >= 570."
else
  echo "WARNING: nvidia-smi not found; training would run on CPU." >&2
fi
"$PY" -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python scripts/fetch_weights.py --check || echo "ImageNet weights missing: run 'python scripts/fetch_weights.py' (internet) or copy them (README_LAB.md)."
