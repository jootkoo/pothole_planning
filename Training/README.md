# Compact-car planner selector

This pipeline trains a neural network to predict the benchmark winner for a compact-car road scenario. The default dataset is `Benchmark/results_compact/training_dataset.csv`.

## Run training

From the repository root, use a Python environment with NumPy and Matplotlib installed. Both are listed in the repository's `requirements.txt`.

```bash
python3 Training/train.py
```

Use `--dataset` to supply another compatible compact-car CSV and `--output` to save a separate run. Run `python3 Training/train.py --help` for the seed, epoch limit, batch size, learning rate, and early-stopping options.

## Inputs and model

The seven numeric inputs are `road_area_m2`, `road_extent_x_m`, `road_extent_y_m`, `pothole_count`, `pothole_area_ratio`, `traffic_count`, and `start_goal_distance_m`. The pipeline standardizes them and one-hot encodes `road_type` and `traffic_density`. In the current dataset, the five road types and four traffic levels bring the input width to 16.

```text
Input(16) → Dense(64) → ReLU → Dense(32) → ReLU → Dense(2)
```

The model uses softmax probabilities and cross-entropy loss. Its output classes are `AStar` and `RRT`, taken from the `best_algorithm` target. The current compact export has no A*-guided DWA winners.

## Splits and evaluation

The pipeline groups rows by `scenario_id` and aims for a 70% training, 15% validation, and 15% test split while preserving the distribution of winner labels. It fits preprocessing on the training split, selects the epoch with the lowest validation loss, and evaluates the selected model on the test split.

The default run split 810 scenarios into 566 training, 122 validation, and 122 test examples. The MLP reached **62.3% test accuracy** and **0.595 macro-F1**. The majority-class baseline, which always picked A*, reached **58.2% accuracy** and **0.368 macro-F1** on the same test split.

## Saved outputs

By default, the run saves its outputs in `Benchmark/results/compact_model/`.

- `model.npz` stores the trained weights and biases, feature scaling statistics, categorical encoding, and output class order.
- `report.json` stores split membership, label counts, training and validation loss history, the selected epoch, test metrics, the confusion matrix, and baseline results.
- `plots/learning_curves.png` shows training and validation loss by epoch and marks the checkpoint selected for testing.
- `plots/confusion_matrix.png` shows how often the model predicts each planner for each benchmark winner on the test split.
- `plots/test_performance.png` compares the model and majority-class baseline on test accuracy and macro-F1.
