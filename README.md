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

```bash
python3 run_perception_planning.py \
  --left-image /path/to/rectified_left.png \
  --stereo /path/to/calibrated_frame.npz \
  --context /path/to/compact_planner_context.json \
  --output runs/perception_planning_demo
```

The stereo input is a **calibrated, pixel-aligned frame**, with metric depth
(or depth with explicit units), camera intrinsics, and a camera-to-map pose.
Pass the pose separately with `--world-from-camera` if needed. Omit
`--left-image` when the stereo frame already contains `left_rgb`. A completed
top-down occupancy NPZ belongs to `plan_observed.py` instead.

The context JSON supplies the road boundary, traffic, vehicle configuration,
start or pose context, and goal in the same local-world frame. The adapter
replaces its potholes with stereo-confirmed detections. The default selector
checkpoint requires compact vehicle dimensions and known road-type and
traffic-level categories in the context metadata.

The runner uses the local perception adapter when present. Otherwise it
reads the perception files and checkpoint from the locally available
`origin/PathPlanning` merge without changing the checkout. Use
`--perception-dir` to point to another checkout and `--perception-python` to
choose a Python environment with PotNet dependencies, including PyTorch
and Pillow. CPU is the default.

Look under `perception/` in the run directory for `mask.png`,
`scenario.json`, `grid.npz`, and the perception reports. The top-level
`planning_result.json` records the predicted planner, its scores, and the
route or the reason planning could not proceed. The selector uses the
geometry features it was trained on. The selected planner separately
checks the stereo observation grid and may return no route if observation
coverage is insufficient.
