# PotNet pothole perception

PotNet turns a road image into a pixel mask showing where it sees potholes. With aligned stereo data, it uses that mask to estimate each opening's position, width, length, area, depth and severity. The same measurement pipeline runs on saved frames, Fan 2019 stereo data and frames acquired through the ZED adapter.

## Start here

| If you want to | Open |
| --- | --- |
| Run a demo, train, replay a checkpoint or run tests | [PowerShell runbook](RUNBOOK.md) |
| Follow the system from training through 3D output | [Workflow](#workflow) |
| Trace the tensors, layers and skip connections | [Model architecture](models/README.md) |
| Understand sampling, losses and checkpoints | [Training workflow](training/README.md) |
| Inspect frame formats, measurement math or ZED acquisition | [3D reconstruction](3D-reconstruction/README.md) |
| Review what was fixed and which measurements still need field evidence | [Issues and fixes](POTNET_ISSUES_AND_FIXES.md) |

## Workflow

```mermaid
flowchart TD
    Labels["PotMix RGB images and pothole labels"] --> Train["Train and select the encoder and decoder"]
    Train --> Config["Calibrated checkpoint and cutoff"]
    Config --> Model["PotNet RGB segmentation"]
    Image["Road RGB image"] --> Prep["Resize RGB and scale pixel values"]
    Stereo["Fan stereo, saved NPZ or ZED"] --> Frame["Validated left RGB and aligned metric geometry"]
    Frame --> Prep
    Prep --> Model
    Model --> Mask["Sigmoid, restore to the original grid, apply cutoff"]
    Mask --> Regions["Connected pothole regions"]
    Regions --> Measure["Select stereo points and fit the road surface"]
    Frame --> Measure
    Measure --> Report["Position, opening size, depth, severity and quality"]
```

### 1. Train and select a checkpoint

The training loader pairs an RGB image with its labeled mask. The mask has one value per pixel. Pothole pixels are 1, and the remaining pixels are 0. The loader resizes images bilinearly and masks with nearest-neighbor interpolation so the target stays binary. Training and validation use the same input size. [Data layout and labels](#data)

The published run trained the encoder and residual decoder together at **256 × 256** for **20 epochs** with **batch size 4**, **Adam at 0.001** and **seed 0**. The sampler increases exposure to labeled potholes from the difficult Cracks and Potholes in Road Images source and repeats selected background examples with known false positives. Sampling operates on the training split. The official validation split stays fixed for checkpoint selection.

The objective adds **binary cross-entropy** and **positive-image Dice**, with Dice weight **1**. Binary cross-entropy checks every pixel, including background-only images. Positive-image Dice measures soft overlap per image containing potholes and averages across those images, so a large opening in one image has less influence over another image's contribution. Backpropagation updates the layers that produced the pixel scores.

The saved weights came from epoch **19**, selected by overall validation IoU. A separate pass over the original training images refreshed the encoder's BatchNorm running statistics with dropout disabled. The threshold evaluator then swept cutoffs on validation. Its selection rule requires the best model-grid cutoff to gain at least **0.005 IoU** over **0.50** and maintain or improve IoU on restored masks. This selected **0.73**, which is stored with the input size and checkpoint SHA-256 in the inference config. The official test split is used after selection. [Training recipe](training/README.md) · [Threshold report](reports/phase_15_threshold/REPORT.md)

### 2. Prepare the RGB input

For inference, use the [published checkpoint](checkpoints/potnet_potmix256.pt) with its [inference config](configs/potnet_potmix256_inference.json). The loader reconstructs the saved architecture, loads its learned tensors and checks that the config matches the checkpoint contents and training input size. The model runs in evaluation mode, with dropout disabled and the stored BatchNorm statistics in use.

The preprocessing function converts the image to RGB, resizes it bilinearly to 256 × 256, divides pixel values by 255 and arranges them in **batch, channels, height, width** order. For one frame the PyTorch tensor is **1 × 3 × 256 × 256**. A stereo frame also keeps its original rectified left image grid because the depth, points and camera calibration use that grid. The RGB tensor goes to the model. The geometry branch keeps the stereo measurements for later. [RGB preprocessing](data/potmix.py) · [Inference pipeline](inference/segmentation.py)

### 3. Extract features with the encoder

Each convolution learns a set of local patterns, represented as channels of a feature map. A larger grid preserves detail about where a pattern appears. Max pooling takes the largest value in each 2 × 2 window and halves the grid so successive layers can work with a wider area of the image.

Every encoder convolution uses stride 1 and padding that preserves its input grid, followed by ReLU. Batch normalization follows ReLU in **Conv4, Conv5 and Conv6**. The encoder saves feature maps after ReLU and any BatchNorm, before pooling and dropout. These saved maps feed the decoder.

| Block | Kernel | Output channels | Saved grid | Grid sent to next block |
| --- | --- | ---: | --- | --- |
| Conv1 | 5 × 5 | 250 | 256 × 256 | 128 × 128 |
| Conv2 | 5 × 5 | 250 | 128 × 128 | 64 × 64 |
| Conv3 | 5 × 5 | 200 | 64 × 64 | 32 × 32 |
| Conv4 | 3 × 3 | 200 | 32 × 32 | 16 × 16 |
| Conv5 | 3 × 3 | 150 | 16 × 16 | 8 × 8 |
| Conv6 | 3 × 3 | 150 | 8 × 8 | 8 × 8 |
| Conv7 | 3 × 3 | 100 | 8 × 8 | 4 × 4 |

The published recipe applies **0.20** dropout after the Conv3 pool and **0.30** after the Conv5 pool during training. Pooling after Conv7 produces the encoder's final **100 × 4 × 4** tensor per image. [Encoder source](models/potnet_encoder.py) · [Paper reproduction notes](PAPER_EXACT_VS_ASSUMED.md)

### 4. Recover pixel detail with the residual decoder

The decoder takes the final encoder tensor and rebuilds the image grid across six stages. At each stage it receives an encoder feature map at the target resolution, called a **skip connection**. The skip carries location and local detail that can help recover an opening's boundary.

| Stage | Encoder skip | Output grid | Output channels |
| --- | --- | --- | ---: |
| 1 | Conv7 | 8 × 8 | 128 |
| 2 | Conv5 | 16 × 16 | 96 |
| 3 | Conv4 | 32 × 32 | 64 |
| 4 | Conv3 | 64 × 64 | 48 |
| 5 | Conv2 | 128 × 128 | 32 |
| 6 | Conv1 | 256 × 256 | 16 |

A **1 × 1 convolution** on each input projects it to the stage's output channel count. The decoder branch is resized bilinearly to the skip's height and width. The stage adds the two aligned maps, then adds a learned correction made of **3 × 3 convolution → GroupNorm → ReLU → 3 × 3 convolution**. The direct sum provides a path for features and training gradients through each stage. Conv6 feeds Conv7 at the same 8 × 8 scale, so Conv7 supplies the skip at that scale.

A final **1 × 1 convolution** maps the 16 channels to **one logit per pixel**, giving a tensor of shape `(N, 1, 256, 256)`. Sigmoid converts logits to values between 0 and 1. Bilinear interpolation with `align_corners=False` restores those probabilities to the original image grid. Pixels at or above **0.73** form the operational mask. Restore probabilities before thresholding so the decision is made at the same pixels used by stereo. Use **0.50** as the fixed comparison cutoff on the same frames. [Detailed layer and tensor walkthrough](models/README.md)

### 5. Measure potholes from the aligned stereo frame

The input adapters produce a shared `Frame` with native left RGB, optical depth in meters and matching camera intrinsics. Optional fields add XYZ, confidence, poses and masks. Each mask pixel can be associated with the corresponding stereo pixel by its row and column.

| Input | How the geometry enters the pipeline |
| --- | --- |
| Fan 2019 | The adapter verifies the organized point cloud's scale and alignment, recovers camera intrinsics and supplies its optical XYZ in meters. |
| ZED SVO or live ZED | One SDK grab supplies rectified left RGB, optical depth, depth confidence and a timestamp. The shared geometry turns depth pixels into optical XYZ using the left calibration. The adapter can also read aligned SDK XYZ directly. |
| Saved frame | An NPZ supplies the aligned image, depth and intrinsics, with optional XYZ, labels or measured pose. |

1. **Find regions.** Pixels that touch horizontally, vertically or diagonally form a candidate. If a road mask is supplied, more than half of a candidate's pixels must overlap it. Each retained region is assessed separately.
2. **Select usable points.** Keep finite positive optical depth and valid XYZ when supplied. With only depth and calibration, a pixel `(u, v)` at depth `Z` becomes `((u - cx) × Z / fx, (v - cy) × Z / fy, Z)` in camera coordinates. With a ZED confidence map, accept values from **0 through 50**. The default requires at least **10 valid points** and **60% valid coverage** inside the region.
3. **Estimate the road around the region.** Take samples from a ring around the mask, with a **2-pixel** gap and **20-pixel** outer reach by default. Exclude all candidate pixels. RANSAC tests local planes and chooses one supported by the surrounding stereo points. The fit checks how many points agree and whether they cover enough of the road surface.
4. **Measure the opening.** Compute each valid point's perpendicular distance below the plane, using zero for points on or above it. The **95th percentile** is the depression depth. Project the mask's pixel corners onto the plane to estimate opening length, width and area. The selected stereo points also provide a centroid and axis-aligned 3D bounds. Measured transforms let the output express location in vehicle or world coordinates.
5. **Assign a severity grade.** Depth is **LOW** below 2 cm, **MODERATE** from 2 to 5 cm inclusive and **HIGH** above 5 cm. The size grade uses the largest of width divided by **0.40 m**, length divided by **0.60 m** and area divided by **0.20 m²**. A ratio of 1 starts MODERATE and a ratio of 2 starts HIGH. The higher grade becomes combined severity. Unreliable geometry and surfaces without a confirmed depression produce **UNKNOWN**. [Reconstruction architecture](3D-reconstruction/README.md#how-a-frame-becomes-a-measurement)

### 6. Export and evaluate the result

A processed frame produces `result.json`, `mask.png` and `point_cloud.npz`. The JSON records calibration, cutoff, valid-point coverage, timing and each candidate's measurements and severity. The mask records which pixels passed the cutoff. The point file attaches the valid optical XYZ samples to their component IDs. Optional figures show frame overlays and 3D geometry.

Evaluation uses two related checks. **Mask evaluation** counts correct pothole pixels, false positives and missed pixels on a specified grid. **Measurement comparison** applies predicted and labeled masks to the same stereo frame, then matches regions by mask overlap to quantify how changing the mask affects measurements. The Fan batch exports per-frame and aggregate results and records potential overlap with PotMix. [Output format and comparisons](3D-reconstruction/README.md#read-the-output) · [Fan benchmark](3D-reconstruction/FAN_2019.md)

### 7. Move from offline replay to ZED acquisition

The shared frame format lets the same mask, plane fitting and grading code process ZED frames. Start with a recorded SVO using the existing adapter's **NEURAL** depth, **meters** and **optical image coordinates**. Check that the rectified left image, depth and intrinsics align. Compare 0.73 and 0.50 on the same recording at the intended camera position. Use independently measured openings to check field error and repeatability. Then measure acquisition, processing and dropped frames on the live system. The offline timing and the live 60 FPS target are tracked in the 3D guide. [ZED replay and live setup](3D-reconstruction/README.md#zed-camera-and-svo-input)

## Published settings and results

Start from the published **256 × 256** residual checkpoint with **0.73** for the initial stereo demo or acquisition replay. The **0.50** comparison measures how many additional pothole pixels are recovered and how many extra regions appear.

| Evaluation | Published result |
| --- | --- |
| Pothole-600 validation subset at 0.50, common 256 × 256 scoring grid | **0.5959 IoU** with 256 × 256 input and **0.4888** with 400 × 400 input |
| Full PotMix validation at 0.50 on the model grid | **0.4455 IoU** |
| Official PotMix test, native masks at 0.73 | **0.1950 IoU** |
| Fan 2019, 67 real stereo frames on the native grid | **0.4172 IoU** at 0.50 and **0.3986** at 0.73. The 0.73 cutoff reduced spurious components from **105 to 80**. |

IoU is the intersection of the predicted and labeled pothole pixels divided by their union. Compare scores using the same dataset, split, grid and cutoff. The **0.80 IoU** goal and independent field accuracy remain open. [Published pixel counts](checkpoints/potnet_potmix256_metrics.json) · [Threshold report](reports/phase_15_threshold/REPORT.md) · [Fan benchmark](3D-reconstruction/FAN_2019.md)

## Data

Extract the Pothole Mix still images under `potmix-dataset/pothole-mix` or pass their actual split root with `--data-root`. Each of `training`, `validation` and `testing` contains source folders, each with `images` and `masks`. Pairs share a filename stem. The loader checks their dimensions and preserves stored orientation for both files. The official splits have **3,340 training**, **496 validation** and **504 test** pairs. Pothole-600 is included in PotMix. [Pothole Mix dataset](https://data.mendeley.com/datasets/kfth5g2xk3/2)

PotMix labels use **red** `(255,0,0)` for potholes, **green** `(0,255,0)` for cracks and **black** `(0,0,0)` for background. Red maps to 1. Green and black map to 0. The loader validates the palette before resizing the mask. [Dataset label mapping](https://gitlab.com/4ndr3aR/pothole-mix-segmentation/-/blob/main/shrec-22/evaluation/shrec-2022-evaluation.ipynb)

Fan 2019 is the published stereo replay dataset with **67 frames** across three subsets. Each sample has left RGB, a label, raw disparity and an organized point cloud. The Fan guide documents its separate label palette and scale checks. Keep local data under `fan2019_data/` and generated runs under `runs/`. [Fan dataset setup](RUNBOOK.md#fan-stereo)

## Project layout

| Folder | Responsibility |
| --- | --- |
| [`data/`](data/) | Image and label pairing, RGB preprocessing and binary target conversion |
| [`models/`](models/) | Seven-block encoder and six-stage segmentation decoder |
| [`training/`](training/) | Sampling, loss, optimization and training metrics |
| [`evaluation/`](evaluation/) | Pixel counts, threshold sweep and diagnostic figures |
| [`inference/`](inference/) | Checkpoint loading, native restoration, frame validation and stereo adapters |
| [`3D-reconstruction/`](3D-reconstruction/) | Road-plane fitting, opening measurements, severity and saved-frame or camera replay |
| [`scripts/`](scripts/) | Training, calibration and checkpoint evaluation command-line tools |
| [`tests/`](tests/) and [`3D-reconstruction/tests/`](3D-reconstruction/tests/) | Regression and geometry checks covered by the root test command |
# Pothole Avoidance: RRT and DWA

## Requirements
- Python 3.12 (recommended)
- `numpy`
- `matplotlib`

The code uses only Python standard-library modules beyond these two packages.

## Installation

From the project directory, optionally enter the Nix development shell:

```bash
nix develop
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

If you do not have a requirements file yet, install the current dependencies directly:

```bash
python -m pip install numpy matplotlib
```
Two runnable planners using the **same six static test scenarios** as the earlier A* demonstration:

- **RRT** (`rrt_pothole_simulator.py`): samples a geometric tree to find a collision-free route.
- **DWA** (`dwa_pothole_simulator.py`): samples short-horizon bicycle-model commands and follows an **A*-computed reference path**.

Read [README_RRT.md](README_RRT.md) and [README_DWA.md](README_DWA.md) for the algorithm steps, assumptions, metrics, and limitations.

## Setup (inside `nix develop` and your activated `.venv`)
```bash
python -m pip install -r requirements.txt
python rrt_pothole_simulator.py --scenario 6
python dwa_pothole_simulator.py --scenario 6
```

`common.py` contains road geometry, shared scenarios, collision checking, plotting, and the A* reference planner for DWA. All code uses NumPy and Matplotlib; Python's `heapq`, `random`, and `math` are standard-library modules.

## Research note
The two algorithms are **educational, independently specified implementations**, not the authors' original code. RRT is a global geometric planner; DWA is a local motion planner, so their time metrics and success criteria differ. These examples do not establish real-vehicle safety.

## Plan with stereo observations

Use a matched `scenario.json` and `grid.npz` from the same perception export:

```bash
python3 plan_observed.py --scenario /path/to/scenario.json \
  --grid /path/to/grid.npz --planner AStar
```

The scenario supplies the road geometry, ego footprint, and goal. The NPZ
supplies the occupancy cells in the scenario's local-world frame. The planner
accepts the entire padded ego footprint only over cells marked free. Unknown
cells, blocked cells, and positions outside the raster prevent a placement or
path segment. The output reports either a path in world coordinates, an
unavailable endpoint, or that the planner found no route in observed space.
Use `--planner RRT` to try RRT with the same checks.

For a compact-car scenario with road type and traffic-level metadata, the
saved two-class MLP can select a planner:

```bash
python3 plan_observed.py --scenario /path/to/scenario.json \
  --grid /path/to/grid.npz \
  --model Benchmark/results/compact_corridor_profile/model.npz
```

This checkpoint predicts from geometry features learned on synthetic data.
Observation coverage is enforced by the planner. Training a selector on
coverage features requires labels from partial-observation scenarios. Use a
grid and scenario from the same frame or fused map. Lattice checks catch
coordinate mismatches, but the NPZ format has no frame identifier to verify
the pairing automatically.

## Run perception, selection, and planning in one command

From the project root, activate a Python environment and install the project
dependencies if needed:

```bash
python3 -m pip install -r requirements.txt
```

Replace the example paths with your own files and run:

```bash
python3 run_perception_planning.py \
  --left-image /path/to/rectified_left.png \
  --stereo /path/to/calibrated_frame.npz \
  --context /path/to/compact_planner_context.json \
  --output runs/perception_planning_demo
```

| Argument | What to provide |
| --- | --- |
| `--left-image` | The rectified left RGB image for the same stereo frame. Omit this flag if the frame NPZ already contains `left_rgb`. |
| `--stereo` | A calibrated frame NPZ with depth aligned to the left image, camera intrinsics, and the camera-to-map pose. The depth can be metric or include explicit units. For a separate pose JSON, add `--world-from-camera /path/to/pose.json`. Use `plan_observed.py` if you already have an exported top-down occupancy grid. |
| `--context` | A starting scenario JSON with the road boundary, vehicle configuration, start, goal, and any known traffic. The coordinate frame must match the stereo pose. See the example below. |
| `--output` | A new directory for the perception files and planning result. Choose another name if it already exists. |

### Example compact-car context

Save this example as `compact_planner_context.json`. The boundary, start,
and goal below describe an illustrative 20 m by 8 m road. Replace those
coordinates and the scene categories with values for your replay.

```json
{
  "id": "compact_replay",
  "name": "Compact-car stereo replay",
  "source": "demo_context",
  "map": {
    "coordinate_frame": "local_world",
    "units": "meters",
    "origin": [0, 0],
    "resolution": 0.1
  },
  "road": {
    "boundary": [[0, 0], [20, 0], [20, 8], [0, 8]],
    "lane_boundaries": []
  },
  "vehicle": {
    "position": [3, 4],
    "heading": 0,
    "speed": 0,
    "length": 3.8,
    "width": 1.7,
    "safety_margin": 0.25
  },
  "goal": [17, 4],
  "potholes": [],
  "traffic": [],
  "experiment_metadata": {
    "vehicle_id": "compact",
    "road_type": "straight",
    "traffic_density": "none"
  }
}
```

The adapter rebuilds the pothole list from stereo-confirmed detections. It
updates vehicle position and heading if the frame provides a vehicle pose.
An empty traffic list means the context supplies no traffic footprints.

The default selector expects the compact vehicle dimensions shown above and
recognizes `straight`, `gentle_curve`, `sharp_curve`, `s_curve`, and
`variable_width` for `road_type`, and `none`, `low`, `medium`, and `high`
for `traffic_density`. To use another compatible checkpoint, pass
`--model /path/to/model.npz`. See the
[planner-selector guide](Training/Planner_Selection.md) to rebuild the default checkpoint.

### What the command does

1. PotNet segments potholes in the image. Stereo reconstruction estimates
   their footprints and depth and places them in the map frame.
2. The adapter writes `perception/scenario.json` with the measured potholes
   and `perception/grid.npz` with observed free, blocked, and unknown cells.
3. The selector extracts its geometry features from the scenario and picks A*
   or RRT. The chosen planner attempts a route using the observation grid.
   It requires the padded vehicle footprint to stay in observed free space.
4. `planning_result.json` records the selected planner, its scores, and
   either a route in world coordinates or the reason planning could not proceed.

The runner uses the local perception adapter when present. Otherwise it
reads the perception files and checkpoint from the locally available
`origin/PathPlanning` merge without changing the checkout. Use
`--perception-dir` to point to another checkout and `--perception-python` to
choose a Python environment with PotNet dependencies, including PyTorch
and Pillow. CPU is the default.

The segmentation preview is saved as `perception/mask.png`. If the route
fails because the start, goal, or connecting road lacks observed free space,
check the observation preview in `perception/grid.png`.
