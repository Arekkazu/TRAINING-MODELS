# Optic-disc-side heuristic: development / test protocol

Purpose: decide which side of the image (left/right) the anatomical prior places the optic disc on.

## Data
| Set | File | Images | Blind | Role |
|---|---|---|---|---|
| Development (dev) | `data/disc_side_annotations_unblinded_v1.csv` (sample `data/disc_side_annotation_sample_unblinded_v1.csv`) | 240 (221 with the disc visible) | no: the window showed the image_id, which contains `_left`/`_right` | heuristic design, parameter grid, choice of the rule and its thresholds |
| Test | `data/disc_side_annotations.csv` (sample `data/disc_side_annotation_sample.csv`, seed 43, **disjoint** from dev) | 240 | yes (`protocol = blind_v2`: only "k/N" shown) | evaluated **once**, after everything was frozen |

Both sets are stratified samples by source × grade × confidence bin of the **v1** heuristic (`[0,0.1)`, `[0.1,0.3)`, `[0.3,0.6)`, `[0.6,0.95)`, `[0.95,1]`). One annotator (DFRL).

## What was observed before the change
Heuristic v1 on the blind set (`heuristic_v1_blind/`, computed by the orchestrator, kept unmodified) showed a U shape. At confidence `[0.95,1]` it was right in 10/28 cases, while the file laterality was right in 26/28. Most errors there were bright FOV rims, reflexes or uneven illumination on the side opposite the disc.

That observation on the test set motivated the *kind* of change: rim exclusion, illumination flattening, disc-scale band-pass, and a separation-based confidence. It is the only information from the test set used. **No parameter, threshold or rule was tuned on the test set.**

## Development (dev set only)
1. **Heuristic v2** (`src/data/disc_side.py`), in order:
   1. FOV crop at 256 px width;
   2. channel = mean of red and green;
   3. illumination flattened by dividing by a masked Gaussian background (σ = 0.15·W);
   4. difference of Gaussians at the disc scale (σ = 0.03·W and 0.08·W);
   5. outer ring excluded (12 % of the FOV radius) and only the central vertical band ±30 % kept;
   6. side = the half with the larger maximum;
   7. confidence = (best − other) / (|best| + |other|).
2. **Parameter grid** (72 settings): rim ∈ {0.05, 0.12, 0.20}, background σ ∈ {0.08, 0.15}, small σ ∈ {0.02, 0.03, 0.045}, large σ ∈ {0.08, 0.15}, channel ∈ {green, red+green}.
   - Criterion: raw accuracy on the 221 visible dev images.
   - Selected: rim 0.12, background 0.15, σ 0.03/0.08, red+green, with **0.946**. Neighbouring settings gave 0.93–0.94; the v1 heuristic gave 0.828 on the same images.
3. **Disc rule**: heuristic if `t_low <= conf < t_high`, otherwise fallback to laterality (EyePACS) or a centred disc-free prior (APTOS, or `centered` mode).
   - Grid: t_low ∈ {0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1}, t_high ∈ {0.8, 0.9, 0.95, none}, fallback ∈ {laterality, centered}.
   - Score: correct side = 1, wrong = 0, centred = 0.5.
   - Pre-declared parsimony rule: adopt a fallback only if it raises the dev score by ≥ 1 percentage point over "heuristic everywhere".
   - Result: the best rule (t_low 0.005, centered) gave 0.9525 vs 0.9457. That is +0.7 points (3 images), below the parsimony margin, so the rule is **heuristic everywhere**: `prior.low_confidence: none`, `low_confidence_threshold: 0.0`, `high_confidence_threshold: null`.
   - Reason on dev: in the lowest v2-confidence quintile the heuristic was 73 % correct and the file laterality 56 %.
4. Frozen in git **before** the test evaluation (commit history): `src/data/disc_side.py`, `config/config.yaml` (rule), manifests regenerated with v2 (`scripts/update_disc_side.py`; v1 kept as `*_v1` columns), and this protocol.

## Test (blind set, evaluated once)
`python scripts/validate_disc_heuristic.py --gallery` writes `summary.json`, `by_bin.csv`, `confusion.csv`, `per_image.csv` and `errors_v2_conf_*.png` in this folder. It reports, on images with a visible disc:
- the raw accuracy, with a Wilson CI;
- the **population accuracy** for each manifest, post-stratified by the design strata (source × grade × v1-confidence bin), with a stratified-bootstrap 95 % CI;
- the same figures for the rule and for v1, plus per-bin tables (v1 bins and v2 bins).

The development numbers are in `dev_v1/` (same script with `--allow-unblinded`).
`scripts/preflight.py` accepts only a `summary.json` computed from blind annotations whose rule and heuristic version match `config/config.yaml`.

## Results

### Development set (v1, `dev_v1/`, 221 images with a visible disc)

| Heuristic | Raw accuracy (95% Wilson CI) | Weighted accuracy, `manifest` |
|---|---|---|
| v1 | 183/221 = 0.828 [0.773, 0.872] | — |
| v2 | 209/221 = 0.946 [0.908, 0.969] | 0.978 [0.956, 0.995] |

### Test set (blind_v2, this folder; evaluated once, after commit b3a1172)
- 240 annotated images, 25 with the disc not visible, so 215 evaluated.

| Heuristic | Raw accuracy (95% Wilson CI) | Weighted accuracy, `manifest` (bootstrap CI) | Weighted accuracy, `manifest_fused` |
|---|---|---|---|
| **v2** | 204/215 = **0.949** [0.911, 0.971] | **0.945** [0.907, 0.979] (coverage 0.997) | 0.947 [0.909, 0.982] |
| v1 | 180/215 = 0.837 | 0.913 [0.873, 0.949] | 0.910 |

- The rule (heuristic everywhere) gives the same figures as v2.
- File-name laterality (EyePACS): 117/179 = 0.654.

**By v1-confidence bin (the design strata), v2 correct vs v1 correct:**

| v1-confidence bin | v2 correct | v1 correct |
|---|---|---|
| [0, 0.1) | 7/10 | 6/10 |
| [0.1, 0.3) | 41/43 | 41/43 |
| [0.3, 0.6) | 74/75 | 74/75 |
| [0.6, 0.95) | 55/59 | 49/59 |
| [0.95, 1] | **27/28** | 10/28 |

**By v2-confidence bin, v2 correct:**

| v2-confidence bin | v2 correct |
|---|---|
| [0, 0.05) | 8/14 |
| [0.05, 0.1) | 6/6 |
| [0.1, 0.2) | 11/16 |
| [0.2, 0.4) | 23/23 |
| [0.4, 0.6) | 62/62 |
| [0.6, 1] | 94/94 |

All 11 remaining errors have a v2 confidence below 0.2 (`errors_v2_conf_*.png`). They are central bright lesions or reflexes competing with the disc, or a disc close to the centre.

**Post-hoc note (not acted on, per protocol):** on the test set a low-confidence fallback might help. Changing the rule now would use the test set for tuning, so the frozen rule stands. Any future change needs a new independent annotated set.

## Reproducing the development grid
`python scripts/dev_disc_grid.py` writes `dev_v1/grid.csv` (72 settings, development set only). The script is the development harness used on 2026-11-24, moved into the repository after the final audit. It reproduces the selection: a unique maximum of 209/221 = 0.9457 at the `DiscParams` defaults.
