# Results

Everything needed to recompute the manuscript's tables without retraining.
No retinal images and no model weights are stored here.

| Folder | Contents |
|---|---|
| `runs/<config>_s<seed>/` | Per-image predictions (`predictions_{val,test,external}.csv`; deployment variants `predictions_test_{fp32,fp16,int8,fp32_cpu}.csv`), resolved config, training log, commit hash, quantisation summary. `runs/*_runs.csv` lists the runs. |
| `tables/` | Output of `scripts/analyze_results.py` for the internal test set; `tables/external/` (APTOS) and `tables/fused/` likewise. |
| `quality/` | Per-image quality scores used in the quality-stratified analysis. |
| `complexity/` | Parameters, FLOPs and size per model. |
| `localization_idrid/` | Pre-registered protocol, per-image localisation scores (`per_image/`) and tables. |
| `disc_validation/` | Optic-disc heuristic validation (protocol, blind results). |
| `provenance/` | Selected hyper-parameters, best-baseline record, training environment, determinism check. |

Statistical deviations from the planned analysis are listed in `../ANALYSIS_DEVIATIONS.md`.

Image identifiers refer to the public datasets (EyePACS / Kaggle DR, APTOS 2019, IDRiD);
the images must be obtained from their original sources under their own terms.
