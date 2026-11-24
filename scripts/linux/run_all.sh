#!/usr/bin/env bash
# Full experimental run. Usage: bash scripts/linux/run_all.sh [seeds...]  (default 42 43 44)
set -euo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
SEEDS=${*:-42 43 44}
BEST=results/bo_CSANetMedical/best_params.yaml
mkdir -p results
python optimize_hyperparams.py 2>&1 | tee results/bo_CSANetMedical.log
python scripts/run_ablation.py --seeds $SEEDS -- hparams_file=$BEST
python scripts/run_baselines.py --seeds $SEEDS
python scripts/model_complexity.py
python scripts/gradcam.py --exp-dir results/A4_s42 --n 40
python scripts/failure_cases.py --exp-dir results/A4_s42
python scripts/quantize_benchmark.py --exp-dir results/A4_s42
