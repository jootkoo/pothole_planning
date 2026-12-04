# Stereo potholes to a planner grid

The adapter sends a rectified left image through the existing PotNet checkpoint, measures the predicted openings with the shared Phase 2 stereo reconstruction, and exports their footprints in a metric top-down map. Each run writes the teammate's scenario JSON format and a separate numerical grid.

## Planner input and coordinate conventions

Supply a scenario containing the road boundary, lane boundaries, vehicle dimensions and state, goal, traffic, and map settings. [The supplied scenario](examples/generated_000006_suv.json) is a complete example. A calibrated `world_from_camera` transform must register the stereo frame with the same **local_world** map. The transform maps optical XYZ to a Z-up world, and planner footprints use the resulting world XY. The goal and road geometry come from the scenario.

The demo scenario uses **0.10 m cells**, **593 columns**, and **131 rows**. Its `map.origin` is the lattice anchor at `[0, 0]`. The raster starts at `[-0.1, -7.1]` because the road extends into negative coordinates. Array rows increase along world Y and columns increase along world X, so a cell's center is

```text
x = grid_origin_x + (column + 0.5) * resolution
y = grid_origin_y + (row + 0.5) * resolution
```

## Frame processing

1. Run the published **epoch 19** checkpoint at **256 × 256**. Restore pixel scores to the native left image grid and apply the **0.50** cutoff.
2. Use aligned metric depth and intrinsics, or aligned XYZ, to measure each component against its local road plane. Project the mask outline to that plane. A convex hull of the projected outline supplies a conservative footprint for the planner.
3. Transform each measured opening to local world XY. Export the footprint, its centroid, the 95th-percentile road-relative depth in meters, and the mean model score inside the component. Component IDs apply to one frame. A component with unreliable geometry or without a measured depression is excluded from the scene's pothole list. Its projected footprint or available depth samples remain uncertain in the grid.
4. Rasterize the road and obstacle polygons. Cells touching a pothole or traffic footprint are blocked, including footprints narrower than one cell. The road border is also blocked. Static scenario rasterization treats the supplied road as mapped. Stereo export marks road cells free only where aligned road pixels or inliers of the reconstructed local road planes supply metric samples. All other on-road cells are unknown.

The adapter maps the reconstruction severity grades **LOW**, **MODERATE**, and **HIGH** to **0.25**, **0.50**, and **1.00**. This ordinal mapping is recorded in the scenario metadata. The teammate can use the measured depth and mean segmentation score separately when deciding costs. The grid preserves vehicle length, width, and safety margin in the scenario so the planner can apply its footprint and clearance once. Traffic polygons supplied by the caller are retained and rasterized.

## Run from the repository root

Rasterize the sample scenario directly. This preserves its three supplied potholes.

```powershell
& .\.venv\Scripts\python.exe -m segmentation2grid rasterize --scenario segmentation2grid/examples/generated_000006_suv.json --output runs/segmentation2grid_static
```

Run the full pipeline on the Fan example. Fan replay requires the SciPy dependency in the existing Phase 2 Fan requirements. The example pose aligns the local road plane for the close-up and places it on the supplied synthetic road for interface testing.

```powershell
$fanRoot = 'fan2019_data/stereo_pothole_datasets-a6cc8e7354da4503b0ee03d15058df131a645195'
& .\.venv\Scripts\python.exe -m segmentation2grid run --scenario segmentation2grid/examples/generated_000006_suv.json --fan-root $fanRoot --fan-frame dataset2/37 --world-from-camera segmentation2grid/examples/fan_dataset2_37_demo_pose.json --device cuda --warmup 2 --repeats 12 --output runs/segmentation2grid_fan
```

For a calibrated Phase 2 NPZ with RGB, depth, intrinsics and a world pose, pass the frame directly. If the pose lives in a separate 4 × 4 JSON matrix, pass it through `--world-from-camera`. Supply a rectified left road mask when available to support observation away from the local road fits.

```powershell
& .\.venv\Scripts\python.exe -m segmentation2grid run --scenario path/to/planner_context.json --input path/to/calibrated_frame.npz --device cuda --warmup 2 --repeats 12 --output runs/segmentation2grid_frame
```

Omit `--device` to select CUDA when available and CPU otherwise. The default uses the published checkpoint and the 0.50 cutoff. Use `--checkpoint` and its matching `--inference-config` to replay other settings.

## Outputs

| File | Contents |
|---|---|
| `scenario.json` | Planner fields including map, road, vehicle, goal, pothole footprints, and traffic |
| `grid.npz` | `occupancy` in row-column order and boolean layers for road, observed cells, potholes, traffic and uncertain geometry |
| `grid.json` | Origin, axis directions, dimensions, resolution, cell codes, and counts |
| `grid.png` | Top-down view and a detail view for a registered stereo observation |
| `image.png` and `mask.png` | Original left frame and the predicted mask on that same image grid |
| `reconstruction.json` | Geometry, measurement quality, and pose for each reconstructed component |
| `timing.json` | Cold model load, repeated frame timings, and artifact export time |

In `occupancy`, **−1** means unknown, **0** means observed and clear of exported obstacles, and **100** means blocked. Use the grid's cell codes when planning with a stereo snapshot. The scenario polygon can extend beyond the observed camera area.

## Live ZED integration

The existing `inference.zed.zed_frames` adapter produces the same `Frame` used by `segmentation2grid.adapter.process_frame`. Load PotNet once and call `process_frame` for each rectified left frame with its synchronized metric depth, intrinsics, camera pose, and planner context. Use the calibrated camera-to-vehicle and tracking-to-map transforms to locate the observation. When `Frame.world_from_vehicle` exists, export uses it for vehicle position and heading, with heading in radians from world +X. The caller supplies vehicle speed and the goal. A planner that needs a full route from partial observations must integrate observations in a common map over time.

Run the tests from the repository root.

```powershell
& .\.venv\Scripts\python.exe -m pytest tests 3D-reconstruction/tests segmentation2grid/tests -q
```

See the [validation and latency report](REPORT.md) for the measured replay results.
