#!/usr/bin/env bash
# Full experimental plan in two compute tiers (README_LAB.md), resumable.
#   bash scripts/linux/run_all.sh --tier 1      # essential results (run first)
#   bash scripts/linux/run_all.sh --tier 2      # extensions; needs tier-1 searches
# Run inside tmux, or:
#   nohup bash scripts/linux/run_all.sh --tier 1 > results/run_tier1.log 2>&1 &
# Environment variables:
#   APTOS_CSV / APTOS_IMAGES  APTOS 2019 train.csv and train_images/ (external validation)
#   EXTRA                     extra overrides for every training run, e.g. EXTRA="train.batch_size=2"
#   BO_EXTRA                  extra overrides for every search, e.g. BO_EXTRA="bo.batch_size=4"
#   BATCH_MAP                 physical train.batch_size PER MODEL (README_LAB table), e.g.
#                             BATCH_MAP="csanet_medical=4 efficientnet_b3_plain=4 agcnn_medical=8"
#                             (do not also put train.batch_size in EXTRA: EXTRA would win)
#   BO_BATCH_MAP              bo.batch_size per model for the searches, same syntax
#   ALLOW_NO_DISC_RULE=1      accept prior.low_confidence=none on purpose (scripts/preflight.py)
# The steps of each tier are listed in scripts/run_plan.py; finished runs are skipped.
set -uo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
TIER=1
while [ $# -gt 0 ]; do
  case "$1" in
    --tier) TIER=$2; shift 2 ;;
    --tier=*) TIER=${1#--tier=}; shift ;;
    *) echo "unknown argument $1"; exit 2 ;;
  esac
done
mkdir -p results
ARGS=(--tier "$TIER")
[ -n "${APTOS_CSV:-}" ] && ARGS+=(--aptos-csv "$APTOS_CSV")
[ -n "${APTOS_IMAGES:-}" ] && ARGS+=(--aptos-images "$APTOS_IMAGES")
[ -n "${ALLOW_NO_DISC_RULE:-}" ] && ARGS+=(--allow-no-disc-rule)
[ -n "${BO_EXTRA:-}" ] && ARGS+=(--bo-overrides ${BO_EXTRA})
[ -n "${BATCH_MAP:-}" ] && ARGS+=(--batch-map ${BATCH_MAP})
[ -n "${BO_BATCH_MAP:-}" ] && ARGS+=(--bo-batch-map ${BO_BATCH_MAP})
python scripts/run_plan.py "${ARGS[@]}" -- ${EXTRA:-}
