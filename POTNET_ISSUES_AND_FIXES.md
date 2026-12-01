# PotNet issues and fixes

## Interrupted learning signal

In the earlier 20-epoch run, the diagnostic inputs produced zero activations at two decoder stages. Encoder convolutions 2 through 7 had zero weight gradients on the probe, and 37 of 46 parameter tensors had identical values between epochs 19 and 20. Most encoder layers received no learning signal on those examples.

The checkpoint from the corrected 20-epoch run showed finite, nonzero gradients in all seven encoder convolutions on the training probe. The deepest convolution's gradient norm was 0.2607. A separate four-image check reached 0.9610 foreground IoU after 120 updates on the selected training images, with zero false-positive pixels on the two crack-only examples.

## Predictions collapsed to empty or nearly full masks

The earlier 20-epoch baseline reached a best validation IoU of 0.0338 and ended at 0.0067. In a separate five-epoch comparison, the original loss produced empty validation masks at threshold 0.5. The weighted loss marked 99.52% of validation pixels as potholes, giving 99.90% recall and only 0.0161 IoU.

After correction, the best 20-epoch checkpoint predicted potholes on 1.550% of validation pixels. The labeled potholes occupied 1.602%. Predicted area measures coverage, and the overlap metrics below measure how much of that coverage matched the labels.

| Corrected 20-epoch baseline at threshold 0.50 | Result across 496 images |
| --- | ---: |
| Foreground IoU | 0.3624 |
| Dice | 0.5320 |
| Precision | 0.5410 |
| Recall | 0.5233 |
| False-positive pixel rate on 208 negative images | 0.363% |

## Misleading evaluation reports

An earlier short trial listed full-dataset counts even though it used 128 training images and 70 validation images. The corrected reporting distinguishes that subset from the full experiment, which used 3,340 training images and 496 validation images.

An early visual review also misread white mask regions. The corrected interpretation identifies white as predicted pothole foreground. Subsequent reports include predicted foreground area, precision, IoU, and false positives alongside recall, making empty or nearly full masks easier to identify.

## Small potholes were missed and road texture produced false positives

Large masks contributed more to the pooled training overlap than small masks.
The published run gave each pothole-positive image an equal overlap
contribution and continued to supervise background pixels on every image.
Training repeated positives from Cracks and Potholes in Road Images and
included 160 verified negative frames from 18 road groups that an earlier
checkpoint had misclassified. The resulting epoch-19 checkpoint reached
0.4123 IoU on all 496 validation images before recalibration.

## Pothole mask alignment and label meaning needed verification

The road-image source supplies separate road, crack, and pothole annotations.
A pixel comparison of 30 reviewed frames found that the red Pothole Mix
pixels matched the source's binary pothole masks exactly. Cracks and generic
road pixels were treated as background for the binary task. The review still
found repair-like patches inside some source pothole labels and incomplete
predictions on visible potholes. The calibrated model's IoU on this source
was 0.1171, with 145,839 missed pothole pixels on the validation grid.

## Running statistics reflected the resampled training batches

Re-estimating the running statistics from all 3,340 original training images
raised global validation IoU from 0.4123 to 0.4455. False-positive pixels fell
from 167,692 to 159,603, and missed pothole pixels fell from 236,886 to 217,640.
The recalibrated checkpoint was reloaded and verified on the official
validation split at a probability cutoff of 0.50.

| Validation scope | Images | Input | IoU | Dice | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pothole Mix | 496 | 256 x 256 | 0.4455 | 0.6164 | 0.6551 | 0.5821 |
| Pothole-600 | 180 | 256 x 256 | 0.5959 | 0.7468 | 0.7025 | 0.7969 |
| Pothole-600 | 180 | 400 x 400 | 0.4888 | 0.6566 | 0.5503 | 0.8138 |

The Pothole-600 rows use the same weights and the same 256 x 256 ground-truth
masks. The 400 x 400 logits were resampled before thresholding. On those
frames, false-positive pixels rose from 114,160 to 224,959 at the larger
input, despite a small recall gain. The published checkpoint uses the
256 x 256 model input. Phase 1.5 froze the cutoff on validation before
scoring the official test split. [Phase 1.5 results](reports/phase_15_threshold/REPORT.md)

The training settings and validation commands are in the [checkpoint reproduction guide](training/README.md#reproduce-the-published-checkpoint).
The full validation counts are in the [metrics record](checkpoints/potnet_potmix256_metrics.json).
