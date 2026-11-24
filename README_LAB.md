# Running the experiments on the Linux lab PC

1. `git clone` the repository, check out `revision-vico`, copy the dataset to
   `dataset/fused_dataset/{0..4}/` (not versioned).
2. `bash scripts/linux/setup_env.sh` (venv + CUDA 12.8 wheels + requirements).
3. `bash scripts/linux/prepare.sh` (tests, image cache, train-only norm stats,
   smoke test). `data/manifest.csv` is versioned; do not regenerate it unless the
   split must change (then commit the new manifest and say so in the paper).
4. `bash scripts/linux/run_all.sh 42 43 44` (Bayesian search, ablation A0-A6 +
   lambda sweep, baselines, complexity, Grad-CAM, failure cases, quantization).
5. Copy back `results/` (predictions, logs, configs, study.db; checkpoints are
   large) and run `python scripts/analyze_results.py ...` for the tables.

Runs are resumable: finished experiments (with `predictions_test.csv`) are
skipped; the Optuna study continues from `study.db`.
