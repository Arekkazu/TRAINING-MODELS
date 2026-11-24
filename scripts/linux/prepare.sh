#!/usr/bin/env bash
# Data preparation: tests, weights check, image cache, norm-stats check, smoke test.
# data/manifest.csv and data/norm_stats.json are versioned and are NOT regenerated here.
set -euo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
mkdir -p results
python scripts/fetch_weights.py          # downloads the missing ImageNet weights (needs internet)
python scripts/fetch_weights.py --check  # fails if anything is still missing
python scripts/check_dataset.py          # every manifest image present? (prints what to copy)
python -m pytest tests -q
python scripts/prepare_dataset.py --workers 8                              # 708x1024 (final runs)
python scripts/prepare_dataset.py --workers 8 "data.image_size=[512,736]"  # Bayesian search
python scripts/prepare_dataset.py --workers 8 dataset=fused                # sensitivity analysis
# recompute train-only statistics into results/ and compare with the versioned files
python scripts/compute_norm_stats.py --out results/norm_stats_check.json --force --compare data/norm_stats.json
python scripts/compute_norm_stats.py --out results/norm_stats_512_check.json --force \
    --compare data/norm_stats_512.json "data.image_size=[512,736]"
python scripts/smoke_test.py
