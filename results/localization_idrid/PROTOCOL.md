# Lesion-localisation analysis on IDRiD (pre-specified protocol)

Written and committed **before** any model was evaluated on IDRiD. Every model
was already trained (tier 1) and none ever saw an IDRiD image, so all 81 images
are an independent evaluation set. Nothing below may be changed after looking
at the results; any deviation must be reported as such.

## Question
(a) **Prior effect (ablation family).** Does the anatomical prior (injection +
alignment loss, configuration A4) make the model's visual explanations fall on
the retinal lesions that define diabetic retinopathy more than the same backbone
without it (A0: no attention; A1: attention without prior) or with partial or
control priors (A2, A3, A5 centred, A6 mirrored)?
(b) **Architecture comparison (baselines family).** How does A4 compare with the
reference backbones? Note: under the training protocol (`prior_mode=same`)
AGCNNMedical, MARRNetMedical and CAMCLMedical were trained **with the same
attention module, prior injection and alignment loss** as A4, whereas
EfficientNetB3Plain and DRFNetBaseline have neither attention nor prior. This
family therefore compares architectures; it is not a test of the prior, which
is question (a). The with-prior / without-prior grouping of the backbones is
reported descriptively only.
Secondary: does the prior push the explanation towards the optic disc (an
anatomical shortcut that is not a DR lesion)?

## Data
IDRiD, part "A. Segmentation" (Porwal et al., 2018; CC BY 4.0): 81 colour
fundus images (4288x2848, all with DR) with pixel-level masks of microaneurysms
(MA), haemorrhages (HE), hard exudates (EX), soft exudates (SE; 40 images) and
the optic disc (OD). The IDRiD train/test split is irrelevant here: all 81 are
used.

## Preprocessing (identical to training)
Image: field-of-view (FOV) bounding-box crop (`src/data/io.fov_bbox`) and
resize to `data.image_size` (708x1024) with INTER_AREA, train-split
normalisation, prior from the disc-side heuristic v2 on the raw image (the
deployed pipeline; `prior.low_confidence: none`).
Masks: the same crop box, then **inclusive** downsampling (INTER_AREA on the
binary mask, pixel = lesion if any covered source pixel is lesion), so that
microaneurysms of a few pixels are not lost; this slightly inflates lesion area
and depends on the resolution, so areas are reported at 708x1024 only. Masks
are read ignoring any alpha channel (IDRiD_81_EX.tif is RGBA). Expected file
counts (MA 81, HE 80, EX 81, SE 40, OD 81) and plausible mask areas are checked. Evaluation region: FOV of the
processed image (`src/evaluation/quality.fov_mask`). "Lesions" = MA ∪ HE ∪ EX ∪ SE.

## Saliency maps
* **Grad-CAM** (`src/interpretability/gradcam.py`) at each model's
  `gradcam_layer` (last convolutional stage), upsampled bilinearly to 708x1024,
  min-max normalised.
  * Primary target class: **the most probable DR class among grades 1-4**
    (all IDRiD images have DR; the explanation of "DR evidence" is what the
    lesion masks annotate).
  * Secondary target: the predicted class (argmax over 0-4).
* **Intrinsic attention** (secondary, models that have it): the deepest
  attention map, channel mean (as in the alignment loss), upsampled.
* **Reference maps** (no model): the anatomical prior itself, the
  centred-Gaussian prior and a uniform map, to show how much localisation
  is explained by the prior geometry alone.

Every map is min-max normalised **inside the FOV**. A map that is constant in
the FOV (e.g. an all-zero Grad-CAM) carries no location information and is
scored as uniform (AUROC 0.5, energy ratio 1); the number of such maps is
reported per model.

## Endpoints (per image, inside the FOV)
* **Primary: pixel-level AUROC** of the Grad-CAM map (DR target) for the
  lesion mask (threshold-free; chance = 0.5).
* Secondary: energy ratio = (share of saliency mass on lesions) / (lesion
  area share) (chance = 1); pointing game (maximum within 15 px of a lesion
  at 1024 px width, scaled with the width; tied maxima count fractionally); IoU of
  exactly the top-10 % FOV pixels (ties at the cut broken at random, fixed seed) with the lesions;
  AUROC per lesion type; **OD energy ratio** (shortcut check);
  Pearson correlation of the map with the prior that model received.

## Models
The tier-1 runs on the main (EyePACS) dataset: ablation A0-A6 and the five
reference backbones (EfficientNetB3Plain, AGCNNMedical, MARRNetMedical,
CAMCLMedical, DRFNetBaseline), seeds 42, 43, 44 (`best.ckpt`). The λ sweep
(one seed) is reported descriptively only.

## Statistics
Unit = image (n = 81). For each configuration, the per-image score is the mean
over its seeds. Summary: mean with 95 % percentile bootstrap CI over images
(B = 2000, seed 2026). Paired comparisons A4 vs comparator on the per-image
difference: two-sided Wilcoxon signed-rank test (zero differences dropped,
Wilcoxon's method), bootstrap CI of the mean difference; both estimates and the
difference use the same complete pairs. The analysis refuses to run unless every
configuration has all three seeds and all 81 images computed with the current
masks (provenance recorded per experiment). Holm-Bonferroni within each family:
* `loc-ablation-primary`: A4 vs A0, A1, A2, A3, A5, A6 (m = 6), primary endpoint;
* `loc-baselines-primary`: A4 vs the five reference backbones (m = 5), primary endpoint;
* `loc-secondary`: A4 vs all 11 comparators on energy ratio, pointing game,
  IoU top-10 % and OD energy ratio (m = 44).
Seed-level robustness: the same primary comparison per seed (A4_s vs comparator_s),
reported as the number of seeds whose difference has the same sign as the
seed-averaged difference.
Optic-disc side: accuracy of the heuristic v2 against the OD-mask centroid
(Wilson CI) and the distance between the prior's disc centre and the true OD
centroid (fraction of the image diagonal).
