#!/usr/bin/env bash
# Data preparation: tests, weights check, image cache, norm-stats check, smoke test.
# data/manifest.csv and data/norm_stats.json are versioned and are NOT regenerated here.
set -euo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
mkdir -p results
python scripts/fetch_weights.py --check
python -m pytest tests -q
python scripts/prepare_dataset.py --workers 8
# recompute train-only statistics into results/ and compare with the versioned file
python scripts/compute_norm_stats.py --out results/norm_stats_check.json --force --compare data/norm_stats.json
python scripts/smoke_test.py
