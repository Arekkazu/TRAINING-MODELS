# Experimental reinforcement: five seeds, DDR lesion localisation, small-sample and equivalence analyses

Approved by the corresponding author and committed on 2026-12-29, **before** any run, download or evaluation
described here. Any later change must be listed in `ANALYSIS_DEVIATIONS.md`.

**What was already known.** All results on the internal test set, APTOS and IDRiD (seeds 42-44; A4 and
MARRNetMedical 42-46 for classification). Blocks A and C are therefore not blind (deviations D5-D7). Block B is
prospective: no model of this study had been evaluated on DDR. A planning calculation on the published IDRiD
scores (t-test of block C, 3 seeds, unadjusted) gave p = 0.089 for A4 vs DRFNetBaseline, against 0.001 with the
two-level bootstrap; this motivated block A.

Order: A, then B, then C. DDR is evaluated once, with every seed already trained.

## Block A. Five seeds
* Train seeds 45 and 46 for A0, A1, A2, A3, A5, A6, EfficientNetB3Plain, AGCNNMedical, CAMCLMedical and
  DRFNetBaseline (20 runs). A4 and MARRNetMedical already have them. The lambda sweep and the fused dataset stay at 3.
* Same selected hyper-parameters (no new search), data, split, 708x1024, physical batch 4 and machine. Training
  code is unchanged between `a2ceaa4` (the 58 runs) and `f5a7f96`.
* Prior check: DRFNetBaseline_s42 is retrained in a separate folder; its 531 test classes and probabilities
  (tolerance 1e-6) must match the saved ones. Otherwise stop.
* All 20 runs are used whatever their result. A run is repeated only after a technical failure, with the same seed.
  No comparison is computed until all 20 are finished. No further seeds are added.
* Then: internal and APTOS predictions for the 20 runs, and IDRiD Grad-CAM for 24 runs (the 20, plus A4 and
  MARRNetMedical seeds 45, 46).
* Classification: the seed-aggregated analysis (D1) with 5 seeds in all 12 configurations becomes the main one; the
  previous one moves to the supplement. IDRiD: the pre-specified Wilcoxon analysis (seeds 42-44) is kept and
  reported unchanged; the seed-variance analysis (D4) uses 5 seeds and the 3-seed version is also shown.

## Block B. DDR
**Data.** Images of DDR (Li et al., 2019) with pixel-level masks of MA, HE, EX and SE (757 according to the
literature), from the official source (https://github.com/nkicsl/DDR-dataset, CC BY-NC-SA 4.0). No DDR image or mask
is redistributed or shown; only numerical scores, with attribution.

**Checks before any model is loaded.**
1. Count images and masks per type; every mask must be binary and have the size of its image.
2. Duplicates against every EyePACS, APTOS and IDRiD image used, and within DDR: exact (SHA-1) and near (64-bit
   perceptual hash, distance <= 6, confirmed visually). Any match with another dataset is excluded, whatever its
   split; for internal duplicates the first file name is kept.
3. Images without any lesion pixel are excluded (AUROC undefined) and counted.
4. The author reviews 30 random mask overlays (seed 2026).
5. The author annotates the optic-disc side of 100 random images, blind to the heuristic. Non-visible discs do not
   count; if fewer than 80 are visible, more are annotated until 80.

Stop and consult if fewer than 500 images remain; more than 5 % of images have an unreadable mask or one of
different size; 3 or more of the 30 overlays are misaligned; or the heuristic is right in less than 85 % of visible
discs. The final image list is committed before running the models.

**Evaluation.** As in `results/localization_idrid/PROTOCOL.md` (preprocessing, inclusive mask downsampling, FOV,
normalisation, constant maps), except: every image that passes the checks, whatever its DDR split; 12
configurations x seeds 42-46; only the Grad-CAM of the most probable DR class (grades 1-4) and the reference maps;
no optic-disc endpoint. A timing pilot (10 images, one smoke-test model) is run without looking at the scores.

**Endpoints.** Primary: pixel-level lesion AUROC. Secondary: energy ratio, pointing game, IoU top-10 %. AUROC per
lesion type is descriptive.

**Main analysis.** Two-level bootstrap (images x seeds), two-sided, Holm within each family:
`ddr-baselines-primary` (A4 vs the 5 reference backbones, m = 5), `ddr-ablation-primary` (A4 vs A0, A1, A2, A3, A5,
A6, m = 6), `ddr-secondary` (11 comparators x 3 endpoints, m = 33).
* H1: A4 localises better than MARRNetMedical, CAMCLMedical and DRFNetBaseline.
* H2: the prior gives no relevant improvement (assessed by equivalence, not by lack of significance).

"Replicated" applies only to the three H1 contrasts and requires the same sign and the robustness rule below in both
IDRiD (5 seeds) and DDR. A contrast that meets it only in DDR is "significant in DDR, not robust in IDRiD"; any other
significant DDR contrast is a new finding. IDRiD and DDR are not pooled. Limitations: the unit is the image unless
DDR identifies patients; annotation criteria differ from IDRiD.

## Block C. Statistics
**Replicates.** B = 20,000 (was 2,000) in every two-level bootstrap, seed 2026. Each p-value carries its 95 % Monte
Carlo interval; if it contains the threshold for that rank in Holm's procedure (0.05 / number of hypotheses not yet
rejected) the result is declared unresolved. B is not increased again.

**Small number of seeds.** For each primary localisation contrast, a t-test with standard error
sqrt(s2_img/n + s2_A/S_A + s2_B/S_B) and Satterthwaite degrees of freedom, Holm in the same family. s2_img: variance
over images of the seed-averaged difference; s2_A, s2_B: between-seed variance of each configuration's mean. An
advantage is called "robust to the training seed" only if it is significant after Holm in both the bootstrap and
this test.

**Equivalence.** Two one-sided tests at 5 %: the 90 % CI of the difference must lie within the margin with both
methods (bootstrap and t). For QWK, the sampling variance of the t version is that of the patient bootstrap with
seeds fixed, with (patients - 1) degrees of freedom.
* Internal QWK, A4 vs the other 11 configurations (no lambda sweep): +-0.05 (about twice the between-seed SD of A4).
* Lesion AUROC, A4 vs A0-A6, in IDRiD and in DDR: +-0.02 (less than half the smallest robust difference between
  architectures, 0.052).

Margins were set knowing the current differences and do not come from a published clinical criterion; the smallest
margin that would give equivalence (the larger of both methods) is reported for every contrast. Families: QWK vs
reference backbones, QWK vs A0-A6, AUROC vs A0-A6 in IDRiD, the same in DDR. Equivalence of a family requires all its
contrasts; otherwise those that meet it are named.

## Reporting
Every result is reported whatever its direction. Disagreements between analyses are stated.
