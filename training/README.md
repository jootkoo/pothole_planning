# Segmentation training

The trainer learns a binary pothole mask from RGB and paired labels. Read the [data contract](../README.md#data) and use the [command templates](../RUNBOOK.md#training) to select a run.

## Workflow

1. Load the official training and validation splits. Sample training examples, keeping validation fixed for checkpoint selection.
2. Resize RGB and masks together, using bilinear interpolation for RGB and nearest neighbor for the binary mask.
3. Run the model and compute binary cross-entropy plus Dice. Positive-image Dice calculates Dice separately per positive image, giving each positive image a contribution. Background-only examples still contribute to binary cross-entropy.
4. Select `best.pt` by validation IoU. A source-focused run can also save `best_source.pt` by the focused source's IoU. Run any BatchNorm calibration as a separate step on training images. Freeze the threshold using validation and reserve the test split for final scoring.

## Published recipe

The published residual run used 256 × 256 inputs, channels 128/96/64/48/32/16, dropout 0.20/0.30, Adam at 0.001, batch size 4, seed 0, 20 epochs and positive-image Dice at weight 1. Its sampler made 3,340 draws per epoch, retaining 710 unique positive examples and adding 453 positives from Cracks and Potholes in Road Images. The 2,177 negative draws included the 160 IDs in the published hard-negative list.

The published weights were selected at epoch 19. BatchNorm calibration replayed the original 3,340 training examples once in seeded shuffled order, with dropout disabled. The calibrated checkpoint and threshold config are the inference baseline. [Published metrics](../checkpoints/potnet_potmix256_metrics.json)

## Diagnostics and experiments

Use overfit mode to learn a tiny fixed set before a long run. A passing run meets its global and per-positive IoU target, keeps false-positive pixels within 0.1% on each negative, and reduces evaluation loss. This checks wiring and capacity on the selected examples.

The CLI exposes source boosting, hard-negative repetition and both Dice reductions. Use `--help` to inspect the supported flags. Compare one change at a time with matched data splits and settings. Check native-mask IoU, small-pothole recall and false positives together.

## Outputs

| File | Use |
| --- | --- |
| `config.json`, `history.csv`, `summary.json` | Review settings, loss, validation scores and selection |
| `best.pt`, optional `best_source.pt` | Evaluate selected weights |
| `last.pt` | Inspect latest weights and optimizer state |
| `before.png`, `after.png` | Inspect input, label and predicted masks |

The CLI starts a new run. Choose a fresh output folder for each run.
