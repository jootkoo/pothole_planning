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

## Include scenarios where no planner found a valid path

From the repository root:

```bash
python3 Training/build_three_class_dataset.py
python3 Training/train.py --include-no-valid-path
```

The builder joins the saved compact benchmark outcomes with the original winner
dataset and the generator's feature export. It reconstructs geometry for the
`no_valid_path` rows from `generated/manifest.json` and checks the extracted
features against `generated/features.csv`. No planner runs are needed. Benchmark
errors and incomplete runs are excluded. The third class means that no planner
found a valid path under the benchmark settings.

These commands save the expanded dataset, three-output model, report, and plots
under `Benchmark/results/compact_three_class/`. The report includes precision,
recall, F1, and support for each class. The `false_no_path_predictions` count
measures how often the model predicted no path even though the benchmark found
one. The default `python3 Training/train.py` command continues to train the
two-output baseline in its original output directory.

## Add the direct-route blockage feature

`direct_blocked_fraction` is the fraction of sampled positions on the straight
start-to-goal segment where the padded vehicle footprint fails `Road.free()`.
The samples are at most 0.25 m apart. Road boundaries, potholes, and traffic can
all block a sample. New benchmark exports include this column automatically.

To backfill the saved A* and RRT winners and train a separate model:

```bash
python3 Training/build_three_class_dataset.py --winners-only
python3 Training/train.py --dataset Benchmark/results/compact_corridor/training_dataset.csv \
  --output Benchmark/results/compact_corridor
```

The builder reconstructs the scenario geometry from the saved generator
configuration and retains the benchmark labels. Training uses the extra feature
when the CSV contains it. The current compact dataset then has 17 encoded inputs.
The original compact CSV still trains the 16-input baseline. Both runs use the
same split with the default seed.

## Train with the 15-value route profile

```bash
python3 Training/build_three_class_dataset.py --winners-only --route-profile
python3 Training/train.py \
  --dataset Benchmark/results/compact_corridor_profile/training_dataset.csv \
  --output Benchmark/results/compact_corridor_profile
```

The profile splits the straight start-to-goal line into five equal-length
sections. It checks the center track and two parallel tracks offset left and
right by one vehicle width including both safety margins. Each column
`route_blocked_<track>_<section>` is a fraction from 0 to 1. Section numbers
run from start to goal, and samples are evenly spaced within each section
at intervals of at most 0.25 m.

The new run adds 15 inputs to the 17-input corridor model and reuses its winner
labels and default data split. On curved roads, these straight tracks can
leave the road. Positions outside the road count as blocked.

## Train the five-layer CNN on a CPU

```bash
python3 Training/train_cnn.py
```

The script uses NumPy, Shapely, and Matplotlib from `requirements.txt`. It
reconstructs the compact scenario geometry from the saved generator manifest,
checks it against the labeled feature export, and reuses the A* and RRT labels
and the default MLP split. It does not rerun the benchmark.

Each scenario has five binary channels in the order road, potholes, traffic,
start, and goal. All five use the same 48-row by 160-column grid at 0.5 m per
cell. The canvas is centered on the road's bounding box and keeps world-axis
orientation. A cell belongs to the road channel when its center lies inside
the boundary. The pothole and traffic channels mark cells that intersect the
corresponding footprint. The start and goal each mark one cell.

The CPU network pools each input channel by taking the maximum in 2-by-2
blocks, applies 12 learned 3-by-3 convolution filters with stride 2 and ReLU,
then averages the activations into 3-by-5 spatial regions before predicting
A* or RRT. It selects a checkpoint using validation loss.

The run writes `grids.npz`, `model.npz`, `report.json`, and plots to
`Benchmark/results/compact_cnn/`. Use `--output` to save a new run separately.
The `plots/example_channels.png` file shows the five actual masks for one road.
Use `--epochs 5` for a quick training check.
