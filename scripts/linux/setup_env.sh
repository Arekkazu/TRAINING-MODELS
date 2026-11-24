#!/usr/bin/env bash
# Environment setup on the Linux lab PC (CUDA 12.8 wheels).
set -euo pipefail
cd "$(dirname "$0")/../.."
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
