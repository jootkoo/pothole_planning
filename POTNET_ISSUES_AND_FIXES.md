# PotNet training issue report

## Interrupted learning signal

In the earlier 20-epoch run, the diagnostic inputs produced zero activations at two decoder stages. Encoder convolutions 2 through 7 had zero weight gradients on the probe, and 37 of 46 parameter tensors had identical values between epochs 19 and 20. Most encoder layers received no learning signal on those examples.

The checkpoint from the corrected 20-epoch run showed finite, nonzero gradients in all seven encoder convolutions on the training probe. The deepest convolution's gradient norm was 0.2607. A separate four-image check reached 0.9610 foreground IoU after 120 updates on the selected training images, with zero false-positive pixels on the two crack-only examples.

## Predictions collapsed to empty or nearly full masks

The earlier 20-epoch baseline reached a best validation IoU of 0.0338 and ended at 0.0067. In a separate five-epoch comparison, the original loss produced empty validation masks at threshold 0.5. The weighted loss marked 99.52% of validation pixels as potholes, giving 99.90% recall and only 0.0161 IoU.

After correction, the best 20-epoch checkpoint predicted potholes on 1.550% of validation pixels. The labeled potholes occupied 1.602%. Predicted area measures coverage, and the overlap metrics below measure how much of that coverage matched the labels.

| Validation metric at threshold 0.5 | Result across 496 images |
| --- | ---: |
| Foreground IoU | 0.3624 |
| Dice | 0.5320 |
| Precision | 0.5410 |
| Recall | 0.5233 |
| False-positive pixel rate on 208 negative images | 0.363% |

## Misleading evaluation reports

An earlier short trial listed full-dataset counts even though it used 128 training images and 70 validation images. The corrected reporting distinguishes that subset from the full experiment, which used 3,340 training images and 496 validation images.

An early visual review also misread white mask regions. The corrected interpretation identifies white as predicted pothole foreground. Subsequent reports include predicted foreground area, precision, IoU, and false positives alongside recall, making empty or nearly full masks easier to identify.
