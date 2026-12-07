# PotNet issues and fixes

The published 256 × 256 checkpoint is the handoff baseline. Use its **0.73** cutoff for the initial ZED run and compare **0.50** on the same recording. The project has exercised segmentation and shared 3D reconstruction on real offline stereo frames. Physical measurement accuracy and live performance still need measured ZED recordings.

## Training stalled and masks collapsed

Early training produced zero gradients in encoder convolutions 2–7 on the diagnostic probe. Some runs predicted an empty pothole mask. A weighted-loss trial went in the other direction and marked 99.52% of validation pixels as potholes. Its 99.90% recall came with only 0.0161 IoU, exposing why recall alone was misleading.

The residual decoder restored a usable learning signal through all seven encoder convolutions. The corrected 20-epoch baseline reached **0.3624 IoU** on the 496-image validation split. A four-image check reached **0.9610 IoU** on its training examples and produced zero false-positive pixels on its two crack-only images.

## Small potholes and difficult backgrounds needed better supervision

Pooling Dice across the batch gave large pothole masks more influence. The published run used a Dice contribution per pothole-positive image, supervised background on every image, increased the sampling of positives from the difficult road-image source, and repeated **160 verified hard negatives from 18 road groups**.

Label review confirmed that the Pothole Mix red pixels matched the original binary pothole masks in 30 reviewed frames. The binary task treats cracks and generic road pixels as background. Some source pothole labels covered repair-like pavement, and the model still missed portions of visible potholes. The review prioritized checking difficult annotations and collecting verified small and shadowed openings on distinct roads.

The epoch-19 checkpoint reached **0.4123 validation IoU**. Recalculating its batch-normalization running statistics on all **3,340 original training images** raised that to **0.4455** at cutoff 0.50. False-positive pixels fell from 167,692 to 159,603, and missed pothole pixels fell from 236,886 to 217,640. [Published checkpoint metrics](checkpoints/potnet_potmix256_metrics.json)

## Evaluation needed consistent inputs and scoring

Earlier reports mixed subset and full-dataset counts, and a visual review misread white pixels in the displayed binary masks. Reports now identify the evaluated split and scoring grid, explain that white marks predicted foreground, and show IoU, precision, recall, predicted area and false positives together. IoU measures overlap between predicted and labeled masks.

| Published checkpoint at cutoff 0.50 | Images | Model input | Scoring grid | IoU |
| --- | ---: | --- | --- | ---: |
| Pothole Mix validation | 496 | 256 × 256 | 256 × 256 | 0.4455 |
| Pothole-600 validation subset | 180 | 256 × 256 | 256 × 256 | 0.5959 |
| Pothole-600 validation subset | 180 | 400 × 400 | 256 × 256 | 0.4888 |

Increasing the model input to 400 × 400 on those same Pothole-600 frames nearly doubled false-positive pixels. The handoff keeps the trained 256 × 256 input. PotMix validation selected **0.73** before official test scoring. It improved native PotMix test IoU from **0.1731 to 0.1950** and traded recall for precision. Many missed pixels already had very low probabilities, so lowering the cutoff alone recovered relatively few while increasing false positives. [Threshold results and error examples](reports/phase_15_threshold/REPORT.md)

## Offline stereo replay confirmed the geometry path and exposed remaining gaps

Fan supplies pixel-aligned XYZ points. ZED supplies synchronized left RGB, metric depth and camera intrinsics. Both routes now use the same reconstruction functions. The Fan loader verified registration and scale, and all **67 real stereo frames** passed ingestion. Direct XYZ and depth unprojection agreed on checked real frames.

On Fan, the published checkpoint gave **0.4172 native IoU at 0.50** and **0.3986 at 0.73**. At 0.73, precision was higher and spurious regions fell from **105 to 80**, with fewer labeled pixels recovered. At 0.50, IoU remained **0.4085** after excluding five possible overlap frames. The two RTX 4090 checkpoints scored **0.3822** and **0.3078** at 0.50. All settings missed the five small labeled components, and the **0.80 IoU target remains open**.

A bounding box's vertical span includes road slope. The shared reconstruction now also estimates depth perpendicular to the local road plane and gates experimental severity on measurement quality. At 0.73, 63 matched pairs passed the geometry checks and the mean absolute depth difference was **1.85 mm** between predicted-mask and labeled-mask estimates on the same stereo points. A controlled depth-bias test still changed the severity grade while passing the quality checks. The next field check needs independently measured openings, the intended forward-facing mount, and repeated captures to measure depth error and stability. [Fan benchmark and physical measurement limits](3D-reconstruction/FAN_2019.md)
