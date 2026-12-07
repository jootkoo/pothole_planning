# Phase 1.5 threshold evaluation

The selected cutoff is **0.73** for the published PotNet-256 checkpoint. The 0.50 run matched every saved confusion count on all 496 validation images and each source. One CNN pass per image supplied the full coarse and fine sweeps. The checkpoint SHA-256 matched before and after evaluation.

The 25 thresholds include the coarse 0.10–0.90 grid and 0.01 steps from 0.70 through 0.80. Each cutoff was applied to sigmoid probabilities with an inclusive comparison. Foreground metrics pool pixel counts. FPR is FP divided by all labeled background pixels. FNR is FN divided by all labeled pothole pixels. A small target occupies at most 1% of the 256 × 256 label. Small-image detection requires IoU of at least 0.50 on that frame. Any foreground pixel on an empty target counts as an image with a false positive.

## Selection and trade-offs

| Metric | 0.50 | 0.73 | Change (percentage points) |
| --- | ---: | ---: | ---: |
| IoU | 44.55% | 45.07% | +0.52 |
| Dice | 61.64% | 62.14% | +0.50 |
| Precision | 65.51% | 71.43% | +5.92 |
| Recall | 58.21% | 54.98% | -3.22 |
| FPR | 0.50% | 0.36% | -0.14 |
| FNR | 41.79% | 45.02% | +3.22 |
| Small-target pixel recall | 54.27% | 50.21% | -4.05 |
| Small-image detection recall | 38.60% | 36.84% | -1.75 |
| Pothole-free frames with any false positive | 69.23% | 59.62% | -9.62 |

Compared with 0.50, 0.73 removed 45,078 false-positive pixels and missed 16,777 additional pothole pixels. Predicted area fell from 88.85% to 76.98% of labeled area. At 0.73, 124 of 208 empty images still produced foreground predictions.

| Candidate criterion | Cutoff | IoU | Precision | Recall | Small pixel recall | Small hits / 57 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Highest IoU | 0.73 | 0.4507 | 71.43% | 54.98% | 50.21% | 21 |
| Highest Dice | 0.73 | 0.4507 | 71.43% | 54.98% | 50.21% | 21 |
| Highest lower value of precision and recall | 0.30 | 0.4325 | 60.18% | 60.59% | 57.41% | 21 |
| Highest recall at or above 0.50 baseline precision | 0.50 | 0.4455 | 65.51% | 58.21% | 54.27% | 22 |
| Most small images at IoU ≥ 0.50, tie broken by small pixel recall | 0.15 | 0.4115 | 54.41% | 62.80% | 60.46% | 22 |

The top validation IoU gained 0.52 percentage points and beat 0.50 on the original image grid. The native-grid peak at 0.75 reached 0.3136 IoU, within 0.005 percentage points of 0.73. The 0.73 choice uses the primary 256-grid IoU ranking, with restored-mask IoU as a check. The material-gain rule required at least 0.5 percentage points of IoU improvement.

## Dataset sources

| Source | Images | IoU 0.50 | IoU 0.73 | Recall 0.50 | Recall 0.73 | False-positive pixels 0.50 → 0.73 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cnr-road-dataset | 2 | 0.7574 | 0.7033 | 77.48% | 70.58% | 318 → 49 |
| crack500 | 50 | 0.0000 | 0.0000 | — | — | 12,106 → 6,593 |
| cracks-and-potholes-in-road | 200 | 0.1171 | 0.1061 | 13.52% | 11.92% | 26,203 → 20,792 |
| edmcrack600 | 60 | 0.0000 | 0.0000 | — | — | 6,110 → 3,675 |
| gaps384 | 4 | 0.0000 | 0.0000 | — | — | 706 → 504 |
| pothole600 | 180 | 0.5959 | 0.6089 | 79.69% | 75.82% | 114,160 → 82,912 |

Pothole-600 validation IoU improved while recall fell. Cracks and Potholes in Road Images lost IoU at 0.73, and its recall stayed low at every tested cutoff. The crack-only datasets have empty pothole targets, so their false-positive counts carry the information. The CNR validation row represents two images.

## Why pixels were missing

- overall had 217,640 missed pixels at 0.50. 86.55% were below 0.10 and 92.75% were below 0.25.
- pothole600 had 68,686 missed pixels at 0.50. 68.96% were below 0.10 and 82.90% were below 0.25.
- cracks-and-potholes-in-road had 145,839 missed pixels at 0.50. 95.56% were below 0.10 and 97.77% were below 0.25.

At 0.50, 93.23% of missing interior pixels and 90.33% of missing edge pixels scored below 0.25. Interior means a fully labeled 3 × 3 neighborhood. Edge pixels are the remaining labeled foreground. At 0.30, the model recovered 12,427 pothole pixels and added 49,146 false-positive pixels. IoU fell to 0.4325. The measured confidence distributions point to low model confidence and source differences as the main limits. This frozen-checkpoint experiment cannot isolate the contributions of annotation, camera view, or the learned model.

The matched examples include a lower-cutoff gain on Pothole-600 frame 0148 and growth of a separate false-positive region on frame 0169. The forward-road examples show low scores across shadowed and repair-like labeled areas even at 0.20. [Side-by-side examples](figures/mask_comparison_01.png) · [Probability heatmaps](figures/probability_heatmaps.png) · [Class distributions](figures/class_probabilities.png) · [Error categories](figures/error_probabilities.png)

## Native masks and held-out test

| Partition and scoring grid | Images | IoU 0.50 | IoU 0.73 | Precision 0.50 → 0.73 | Recall 0.50 → 0.73 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation, native | 496 | 0.2997 | 0.3136 | 48.75% → 58.63% | 43.76% → 40.27% |
| Official test, 256 × 256 | 504 | 0.3846 | 0.3541 | 55.54% → 61.22% | 55.57% → 45.65% |
| Official test, native | 504 | 0.1731 | 0.1950 | 20.14% → 25.42% | 55.16% → 45.58% |

Native scores resize the 256-grid probabilities to each original mask shape with bilinear interpolation and then apply the cutoff. This is the same restoration used for ZED measurement. The cutoff was written to the inference config before opening official test. An RGB file-hash comparison found zero byte-identical images spanning the three official splits.

On the held-out Pothole-600 subset, IoU fell from 0.4063 to 0.3675 on the 256 grid and from 0.4065 to 0.3671 on the native grid at 0.73. Across the native test mix, false-positive pixels fell from 6,386,635 to 3,904,396 and precision was 25.42% at the selected cutoff. The result supports using 0.73 as the validation-derived setting for integration testing. Field accuracy still depends on the camera view, mask coverage, depth validity, and measured pose.

## Reconstruction verification

The RGB inference config is loaded by the measurement command. The implementation unprojects the masked pixels with rectified left intrinsics and transforms points into a calibrated Z-up frame. The authors' axis-aligned bounding box supplies horizontal extents and a vertical-span estimate. The depth bands use the 5 cm and 30 cm cutoffs from the authors' experimental planner. [Chaaban et al.](https://doi.org/10.1109/IC2AI62984.2025.10932181) · [Authors' implementation](https://github.com/AUBVRL/pothole-detection-avoidance-agv) · [ZED depth API](https://docs.stereolabs.com/docs/development/zed-sdk/modules/depth-sensing/using-the-api)

All 79 automated tests passed against the published code. A 400 × 400 RGB frame with an artificial 8 cm depth step exercised the real checkpoint, threshold config, native restoration, and geometry export. The main component reported 8.00 cm. Two false-positive components on the simulated flat surface reported 0 cm. A synchronized, calibrated ZED recording or live camera and its measured frame pose are required to validate physical accuracy. The local Pothole Mix still-image folders contain RGB and labels. The Pothole-600 source dataset mentions transformed disparity and the separate Pothole Mix video collection uses OAK-D. [Synthetic reconstruction](reconstruction_smoke/measurements.json) · [Pothole-600 source](https://sites.google.com/view/pothole-600/dataset) · [Pothole Mix paper](https://arxiv.org/html/2205.13326)

## Complete validation sweep

| Threshold | IoU | Dice | Precision | Recall | FPR | FNR | IoU change (pp) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.10 | 0.3975 | 0.5689 | 51.32% | 63.83% | 0.99% | 36.17% | -4.80 |
| 0.15 | 0.4115 | 0.5830 | 54.41% | 62.80% | 0.86% | 37.20% | -3.40 |
| 0.20 | 0.4205 | 0.5921 | 56.68% | 61.96% | 0.77% | 38.04% | -2.50 |
| 0.25 | 0.4272 | 0.5987 | 58.56% | 61.24% | 0.71% | 38.76% | -1.83 |
| 0.30 | 0.4325 | 0.6039 | 60.18% | 60.59% | 0.65% | 39.41% | -1.30 |
| 0.35 | 0.4366 | 0.6079 | 61.62% | 59.97% | 0.61% | 40.03% | -0.89 |
| 0.40 | 0.4403 | 0.6114 | 62.99% | 59.39% | 0.57% | 40.61% | -0.52 |
| 0.45 | 0.4431 | 0.6141 | 64.27% | 58.80% | 0.53% | 41.20% | -0.24 |
| 0.50 | 0.4455 | 0.6164 | 65.51% | 58.21% | 0.50% | 41.79% | +0.00 |
| 0.55 | 0.4475 | 0.6183 | 66.74% | 57.59% | 0.47% | 42.41% | +0.20 |
| 0.60 | 0.4490 | 0.6198 | 67.96% | 56.96% | 0.44% | 43.04% | +0.35 |
| 0.65 | 0.4502 | 0.6209 | 69.24% | 56.28% | 0.41% | 43.72% | +0.47 |
| 0.70 | 0.4505 | 0.6212 | 70.55% | 55.49% | 0.38% | 44.51% | +0.50 |
| 0.71 | 0.4506 | 0.6213 | 70.83% | 55.33% | 0.37% | 44.67% | +0.51 |
| 0.72 | 0.4507 | 0.6213 | 71.13% | 55.16% | 0.36% | 44.84% | +0.52 |
| 0.73 | 0.4507 | 0.6214 | 71.43% | 54.98% | 0.36% | 45.02% | +0.52 |
| 0.74 | 0.4506 | 0.6212 | 71.72% | 54.79% | 0.35% | 45.21% | +0.51 |
| 0.75 | 0.4506 | 0.6212 | 72.03% | 54.61% | 0.35% | 45.39% | +0.50 |
| 0.76 | 0.4504 | 0.6211 | 72.34% | 54.41% | 0.34% | 45.59% | +0.49 |
| 0.77 | 0.4502 | 0.6209 | 72.66% | 54.21% | 0.33% | 45.79% | +0.47 |
| 0.78 | 0.4501 | 0.6208 | 73.00% | 54.00% | 0.33% | 46.00% | +0.46 |
| 0.79 | 0.4498 | 0.6205 | 73.33% | 53.78% | 0.32% | 46.22% | +0.43 |
| 0.80 | 0.4495 | 0.6202 | 73.68% | 53.55% | 0.31% | 46.45% | +0.40 |
| 0.85 | 0.4473 | 0.6181 | 75.69% | 52.23% | 0.27% | 47.77% | +0.18 |
| 0.90 | 0.4419 | 0.6129 | 78.30% | 50.36% | 0.23% | 49.64% | -0.36 |

CSV files include all per-source thresholds, confusion counts, small-target results, negative-image false positives, area ratios, and percentage-point changes. [256-grid validation CSV](validation_thresholds.csv) · [Native validation CSV](validation_native_thresholds.csv) · [Test CSV](test_threshold_confirmation.csv) · [Native test CSV](test_native_confirmation.csv) · [Summary JSON](summary.json) · [Confidence JSON](confidence.json) · [Example frame IDs](visual_examples.json)

## Figures

- [IoU](figures/iou.png) · [Dice](figures/dice.png) · [Precision and recall by threshold](figures/precision_recall_by_threshold.png) · [Precision–recall curve](figures/precision_recall_curve.png)
- [False-positive and false-negative rates](figures/error_rates.png) · [Small-target recall](figures/small_pothole_recall.png) · [IoU by source](figures/dataset_iou.png)
- [Pothole and background distributions](figures/class_probabilities.png) · [Error category distributions](figures/error_probabilities.png) · [Probability heatmaps](figures/probability_heatmaps.png)
- [Mask comparison page 1](figures/mask_comparison_01.png) · [Page 2](figures/mask_comparison_02.png) · [Page 3](figures/mask_comparison_03.png)
