# Deviations from the planned analysis

Every change to the statistical analysis made after results were seen is listed
here, with its reason and what was kept for comparison. The manuscript must
report each one.

## D1. Primary classification analysis: seed-aggregated instead of seed 42 (2026-11-27)

**Planned.** Paired tests (McNemar, cluster-robust DeLong, patient bootstrap) of
the proposed model against each comparator on one representative seed (42); the
other seeds were summarised as mean ± SD and as per-seed repeated tests.

**Changed to.** For each configuration the point estimate is the mean of the
metric over all its seeds (A4 and MARRNetMedical: 42-46; others: 42-44; the
seeds were fixed before training). Uncertainty and p-values come from a
two-level bootstrap: in each replicate the test patients are resampled within
grade strata (the same resample for both models, so the comparison stays paired
at image level) and each configuration's seeds are resampled with replacement.
Holm-Bonferroni within the same families and endpoints as planned
(`scripts/analyze_results.py --primary-analysis seed-aggregated`, the default;
implementation `src/evaluation/analysis.SeedAggregate`).

**Why.** The per-seed results showed that the ranking of configurations changes
with the training seed (internal grade-1 sensitivity and external accuracy vary
by more than the differences between models), and that seed 42 is the worst
seed of A4 on grade 1. A conclusion that depends on which seed is labelled
"representative" is not reproducible. The seed-aggregated estimand (expected
performance over training randomness) answers the question the paper asks.

**Kept.** The single-seed analysis is still computed and reported as a
sensitivity analysis: families `<group>-seed42-primary/-secondary` in
`comparisons_all.csv`, `metrics_long.csv`, and the per-seed repeated tests in
`comparisons_by_seed*.csv`. The quality-stratified analysis remains on seed 42.

**Disclosure.** This change was decided after the per-seed results had been
seen; it is reported as a post-hoc deviation, with both analyses shown.

## D2. Deployment: reference precision and duplicate rows (2026-11-27)

The FP16/INT8 variants were compared with `predictions_test.csv`, which comes
from the training-time evaluation under automatic mixed precision (AMP). They
are now compared with the pure-FP32 inference of the same benchmark pipeline
(`predictions_test_fp32.csv`): FP32 vs AMP differ on 3 of 531 images (near-tied
probabilities). The table also listed A4_s42 twice (reachable as baseline and as
ablation); each `quantization.json` is now read once (Holm family m = 3, not 8).
This is a correction of an error, not a change of the question.

## D3. INT8 reported as a limitation (2026-11-27)

Post-training static INT8 quantisation (FX graph mode, x86 engine, per-channel
weights, calibration on 256 validation images; anatomical attention modules kept
in FP32) lowers A4's test accuracy from 0.486 (FP32) to 0.309 (McNemar
p < 1e-11). No further tuning (layer exclusion, larger calibration,
quantisation-aware training) was attempted, to avoid optimising the deployment
result on the test set. FP16 is reported as the deployment variant (identical
accuracy, half the size, 1.5x faster on GPU); the INT8 failure is reported as a
limitation (a plausible cause, not tested here, is the sensitivity of
EfficientNet's SiLU and squeeze-and-excitation layers to post-training
quantisation; cite literature if stated in the manuscript).

## D4. Localisation: two-level bootstrap with seed variance (sensitivity analysis, 2026-11-28)

The pre-specified localisation analysis (`results/localization_idrid/PROTOCOL.md`) averages each
configuration's per-image score over its three seeds and tests A4 vs each comparator with a Wilcoxon
signed-rank test over the 81 images, so training-seed variability does not enter its uncertainty. The internal
audit pointed out that this contradicts the paper's own finding that seed variability is large. The same
comparisons were therefore repeated with the two-level bootstrap of D1 (images resampled with the same draw for
both models x seeds resampled per configuration, B = 2000, seed 2026, Holm within the protocol's families):
`scripts/localization_seed_bootstrap.py` -> `results/localization_idrid/tables/localization_seed_bootstrap.csv`.

The pre-specified Wilcoxon analysis remains the primary analysis and is reported unchanged; the two-level
bootstrap is reported as a post-hoc sensitivity analysis. Where the two disagree, the manuscript says so.
Decided after the pre-specified results had been seen.

## D5. Seeds 45 and 46 added to ten configurations (decided 2026-12-29, before the runs)

A4 and MARRNetMedical had five seeds and the other ten main configurations three. Seeds 45 and 46 are added to those
ten (20 runs) and the 24 missing IDRiD evaluations are computed. Decided **after** the 3-seed results had been seen,
because three seeds are too few to estimate between-seed variance. All runs are used and no further seeds will be
added. The pre-specified IDRiD analysis (seeds 42-44) is kept unchanged. Rules: `results/localization_ddr/PROTOCOL.md`, block A.

## D6. More bootstrap replicates and a small-sample check (decided 2026-12-29, before the analysis)

With B = 2000 the smallest Holm-adjusted p for m = 44 is 0.044, so some conclusions sat on that floor; B becomes
20,000. The two-level bootstrap underestimates between-seed variance when there are few seeds, so a t-test with
variance components is added, and "robust to the training seed" now requires both. Decided after seeing that A4 vs
DRFNetBaseline on IDRiD gave p = 0.001 with the bootstrap and 0.089 with this t-test (3 seeds). Rules: same file, block C.

## D7. Equivalence margins (decided 2026-12-29, before the equivalence tests)

"Similar" performance had been inferred from non-significance. Equivalence is now tested with margins of 0.05 (QWK)
and 0.02 (lesion AUROC), set **after** the observed differences were known; the smallest margin that would give
equivalence is reported for each contrast. Rules: same file, block C.

## D8. DDR: corrected field-of-view crop and one image per eye (decided 2026-12-29, before any model saw DDR)

Found while checking the images, after the protocol had been committed and before loading any model.

**Crop.** The training pipeline crops to the pixels brighter than a fixed threshold. In part of DDR (207 of 757 images)
the background is not black or carries bright specks, so background stays inside the crop, the retina is squeezed and
the anatomical prior no longer matches the disc and macula. Those images get a corrected box
(`scripts/localization_ddr.py`, `ddr_bbox`; manifest column `crop_corrected`); the others are processed exactly as in
training. Sensitivity analysis: the primary contrasts on the images that needed no correction. The same criterion
would flag 24 of the 81 IDRiD images, with a smaller mismatch; they are left as they were because that analysis was
pre-specified and its results are known. This is reported as a limitation.

In those images the disc-side heuristic also runs on the corrected crop instead of the raw image. This was in the
code before any model saw DDR but was missing from this entry; it was added on 2026-12-31 after the internal audit.
Against the manual annotation the heuristic was right in 24 of 28 images with a corrected crop and 70 of 72 without.

**Same eye.** Comparing all pairs, 8 pairs of DDR images show the same eye in two different photographs (confirmed
visually). The first file name of each pair is kept (`results/localization_ddr/excluded_images.csv`), leaving 749
images. DDR does not identify patients, so two eyes of one patient cannot be detected.

**Duplicate confirmation.** The perceptual hash gave too many candidates for one-by-one visual review. Candidates were
screened by matching vessel keypoints (altered copies: 97 or more matched points; different photographs in the
validation: at most 3) and every pair with 8 or more was reviewed visually. No DDR image matched EyePACS, APTOS or
IDRiD (17,565 candidate pairs, at most 6 matched points).

## Note on the five-seed classification results (2026-12-31, after the results)

The t-test of D6 was specified for the primary localisation contrasts only. Four secondary APTOS contrasts are
significant after Holm correction with the two-level bootstrap (B3 + APA below AGCNNMedical and DRFNetBaseline in
referable AUC and grade-1 AUC). A t-test of the same type, computed after seeing them, gives unadjusted p between 0.001
and 0.005, none of which survives a Bonferroni correction for the 88 secondary tests. They are not described as robust to the training seed.

In the localisation tables, `decision` takes precedence over `significant_holm`: a result whose Monte Carlo interval
contains its Holm threshold is "unresolved" even if its adjusted p is below 0.05.
