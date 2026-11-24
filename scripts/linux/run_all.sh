#!/usr/bin/env bash
# Full experimental plan, resumable. Run inside tmux, or:
#   nohup bash scripts/linux/run_all.sh 42 43 44 > results/run_all.log 2>&1 &
# Environment variables:
#   APTOS_CSV / APTOS_IMAGES  APTOS 2019 train.csv and train_images/ (external validation; optional)
#   EXTRA                     extra hydra overrides for every training run, e.g.
#                             EXTRA="train.batch_size=2"  (effective batch stays 16)
#   ALLOW_NO_DISC_RULE=1      accept prior.low_confidence=none on purpose (see scripts/preflight.py)
#   BO_EXTRA                  extra overrides for the Bayesian search, e.g. BO_EXTRA="bo.batch_size=4"
# Steps (README_LAB.md): per-model BO (512x736) -> ablation + lambda sweep (708x1024) ->
# baselines -> fused sensitivity -> external APTOS -> quality -> complexity ->
# Grad-CAM / failure cases -> quantization -> analyze_results.
# A failing step is logged and the script continues; exit code = number of failed steps.
set -uo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
SEEDS=${*:-42 43 44}
FIRST_SEED=${SEEDS%% *}
EXTRA=${EXTRA:-}
BO_EXTRA=${BO_EXTRA:-}
MODELS="csanet_medical efficientnet_b3_plain agcnn_medical marrnet_medical camcl_medical drfnet_baseline"
mkdir -p results
FAILED=()
step() {  # step <name> <command...>
  local name=$1; shift
  echo "=== [$(date '+%F %T')] $name: $*"
  if "$@"; then echo "=== [$(date '+%F %T')] $name OK"; else echo "=== [$(date '+%F %T')] $name FAILED"; FAILED+=("$name"); fi
}
# 0. pre-flight: weights, BLIND disc validation done and prior.low_confidence fixed BEFORE the search
python scripts/preflight.py ${ALLOW_NO_DISC_RULE:+--allow-no-disc-rule} || exit 1

# 1. Bayesian search per architecture, identical budget, at bo.image_size (512x736)
for m in $MODELS; do step "bo_$m" python optimize_hyperparams.py --model "$m" $BO_EXTRA; done
# 2. proposed model + factorial ablation + lambda sweep (EyePACS, 708x1024)
step ablation      python scripts/run_ablation.py --seeds $SEEDS -- $EXTRA
# 3. baselines, each with its own best_params_<Model>.yaml
step baselines     python scripts/run_baselines.py --seeds $SEEDS -- $EXTRA
# 4. sensitivity analysis on the fused EyePACS+APTOS manifest (exp_id prefix fused_)
step fused_ablation python scripts/run_ablation.py --dataset fused --seeds $SEEDS --only A0 A4 --lambdas -- $EXTRA
# 5. external validation on APTOS 2019: main models -> full APTOS 2019, fused_ models -> minus their APTOS
if [ -n "${APTOS_CSV:-}" ] && [ -n "${APTOS_IMAGES:-}" ]; then
  step prepare_external python scripts/prepare_external.py --csv "$APTOS_CSV" --images "$APTOS_IMAGES"
  for d in results/A[0-6]_s* results/A4_lam*_s* results/EfficientNetB3Plain_s* results/AGCNNMedical_s*            results/MARRNetMedical_s* results/CAMCLMedical_s* results/DRFNetBaseline_s* results/fused_*_s*; do
    [ -f "$d/best.ckpt" ] && [ ! -f "$d/predictions_external.csv" ] &&       step "external_$(basename "$d")" python scripts/evaluate.py --exp-dir "$d" --external auto
  done
else
  echo "APTOS_CSV/APTOS_IMAGES not set: external validation skipped"
fi
# 6. image quality, complexity, interpretability, deployment
step quality       python -m src.evaluation.quality --manifest data/manifest.csv --root dataset/fused_dataset --out-dir results/quality --splits train test
step complexity    python scripts/model_complexity.py
step gradcam       python scripts/gradcam.py --exp-dir results/A4_s$FIRST_SEED --n 40
step failures      python scripts/failure_cases.py --exp-dir results/A4_s$FIRST_SEED
step quantization  python scripts/quantize_benchmark.py --exp-dir results/A4_s$FIRST_SEED
# 7. tables (statistics module)
step analyze       python scripts/analyze_results.py \
    --ablation results/A[0-6]_s* results/A4_lam*_s* \
    --baselines results/EfficientNetB3Plain_s* results/AGCNNMedical_s* results/MARRNetMedical_s* \
                results/CAMCLMedical_s* results/DRFNetBaseline_s* results/A4_s* \
    --proposed A4 --ablation-reference A4 \
    --quality-train results/quality/quality_train.csv --quality-test results/quality/quality_test.csv \
    --out results/tables
step analyze_fused python scripts/analyze_results.py     --ablation results/fused_A0_s* results/fused_A4_s* --proposed fused_A4 --out results/tables/fused
shopt -s nullglob
EXT=(results/A[0-6]_s*/predictions_external.csv results/EfficientNetB3Plain_s*/predictions_external.csv      results/AGCNNMedical_s*/predictions_external.csv results/MARRNetMedical_s*/predictions_external.csv      results/CAMCLMedical_s*/predictions_external.csv results/DRFNetBaseline_s*/predictions_external.csv)
EXT_FUSED=(results/fused_*_s*/predictions_external.csv)
shopt -u nullglob
[ ${#EXT[@]} -gt 0 ] && step analyze_external python scripts/analyze_results.py     --baselines "${EXT[@]}" --proposed A4 --out results/tables/external
[ ${#EXT_FUSED[@]} -gt 0 ] && step analyze_external_fused python scripts/analyze_results.py     --baselines "${EXT_FUSED[@]}" --proposed fused_A4 --out results/tables/external_fused
echo "failed steps: ${#FAILED[@]} ${FAILED[*]:-}"
exit ${#FAILED[@]}
