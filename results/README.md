# Results

Everything needed to recompute the manuscript's tables without retraining.
No retinal images and no model weights are stored here.

| Folder | Contents |
|---|---|
| `runs/<config>_s<seed>/` | Per-image predictions (`predictions_{val,test,external}.csv`; deployment variants `predictions_test_{fp32,fp16,int8,fp32_cpu}.csv`), resolved config, training log, commit hash, quantisation summary. `runs/*_runs.csv` lists the runs. |
| `tables/` | Output of `scripts/analyze_results.py` for the internal test set; `tables/external/` (APTOS) and `tables/fused/` likewise. |
| `tables_5seeds/` | Same analysis with five seeds (42-46) in all twelve main configurations and B = 20,000: `internal/`, `external/`, `fused/` (the lambda sweep and the fused set keep three seeds), plus `equivalence_qwk.csv` (D7). `comparisons_monte_carlo.csv` adds the Monte Carlo interval of each bootstrap p-value and the resulting decision. `tables/` is the earlier analysis (3-5 seeds, B = 2000). |
| `quality/` | Per-image quality scores used in the quality-stratified analysis. |
| `complexity/` | Parameters, FLOPs and size per model. |
| `localization_idrid/` | Pre-registered protocol, per-image localisation scores (`per_image/`) and tables. |
| `localization_idrid/tables_5seeds/` | Two-level bootstrap, t-test with variance components and equivalence with five seeds (D5-D7); `*_3seeds.csv` is the same analysis with seeds 42-44. The pre-specified analysis stays in `localization_idrid/tables/`. |
| `localization_ddr/` | Localisation on DDR: protocol, image list, per-image scores for 60 runs and tables, including the sensitivity analysis on images with an uncorrected crop (D8). No DDR image or mask is stored here (CC BY-NC-SA 4.0). |
| `disc_validation/` | Optic-disc heuristic validation (protocol, blind results). |
| `provenance/` | Selected hyper-parameters, best-baseline record, training environment, determinism check. |

Statistical deviations from the planned analysis are listed in `../ANALYSIS_DEVIATIONS.md`.

Image identifiers refer to the public datasets (EyePACS / Kaggle DR, APTOS 2019, IDRiD, DDR);
the images must be obtained from their original sources under their own terms.
