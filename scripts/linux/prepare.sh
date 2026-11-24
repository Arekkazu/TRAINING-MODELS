#!/usr/bin/env bash
# Data preparation: split (already versioned), cache, train-only normalisation stats.
set -euo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
python -m pytest tests -q
python scripts/prepare_dataset.py --workers 8
python scripts/compute_norm_stats.py
python scripts/smoke_test.py
