#!/usr/bin/env bash
# Full experimental run, resumable. Run inside tmux, or:
#   nohup bash scripts/linux/run_all.sh 42 43 44 > results/run_all.log 2>&1 &
# Steps (README_LAB.md): BO -> final model -> ablation -> baselines -> quality ->
# complexity -> Grad-CAM / failure cases -> quantization -> analyze_results.
# A failing step is logged and the script continues; the exit code is the number
# of failed steps. Finished runs are skipped when relaunched.
set -uo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
SEEDS=${*:-42 43 44}
FIRST_SEED=${SEEDS%% *}
BEST=results/bo_CSANetMedical/best_params.yaml
mkdir -p results
FAILED=()
step() {  # step <name> <command...>
  local name=$1; shift
  echo "=== [$(date '+%F %T')] $name: $*"
  if "$@"; then echo "=== [$(date '+%F %T')] $name OK"; else echo "=== [$(date '+%F %T')] $name FAILED"; FAILED+=("$name"); fi
}
python scripts/fetch_weights.py --check || { echo "ImageNet weights missing (README_LAB.md, step 2)"; exit 1; }
step bayes_opt    python optimize_hyperparams.py
if [ ! -f "$BEST" ]; then echo "no $BEST; stopping"; exit 1; fi
step ablation     python scripts/run_ablation.py --seeds $SEEDS -- hparams_file=$BEST
# Baseline protocol (hyper-parameters) is pending an author decision (audit M1).
step baselines    python scripts/run_baselines.py --seeds $SEEDS
step quality      python -m src.evaluation.quality --manifest data/manifest.csv --root dataset/fused_dataset --out-dir results/quality --splits train test
step complexity   python scripts/model_complexity.py
step gradcam      python scripts/gradcam.py --exp-dir results/A4_s$FIRST_SEED --n 40
step failures     python scripts/failure_cases.py --exp-dir results/A4_s$FIRST_SEED
step quantization python scripts/quantize_benchmark.py --exp-dir results/A4_s$FIRST_SEED
step analyze      python scripts/analyze_results.py \
    --ablation results/A[0-6]_s* results/A4_lam*_s* \
    --baselines results/EfficientNetB3Plain_s* results/AGCNNMedical_s* results/MARRNetMedical_s* \
                results/CAMCLMedical_s* results/DRFNetBaseline_s* results/A4_s* \
    --proposed A4 --ablation-reference A4 \
    --quality-train results/quality/quality_train.csv --quality-test results/quality/quality_test.csv \
    --out results/tables
echo "failed steps: ${#FAILED[@]} ${FAILED[*]:-}"
exit ${#FAILED[@]}
