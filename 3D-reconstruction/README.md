# Phase 2 pothole reconstruction

This project runs inside PotNet and uses its frozen 256 × 256 RGB checkpoint
and published **0.73** probability cutoff. It restores probabilities to the
rectified left grid before thresholding. Calibrated stereo measurements
enter at reconstruction. The output contains one entry per retained mask
component with geometry, uncertainty, and experimental severity.

[Source comparison](CHAABAN_COMPARISON.md) · [Executed tests and measurements](VALIDATION.md)

## Run offline without a dataset

Use the parent PotNet environment with its `requirements.txt` installed. The
offline commands run with CPU PyTorch and the checkpoint in the parent
`checkpoints` directory. Run the commands from `3D-reconstruction`.
If the environment needs its dependencies installed, run
`..\.venv\Scripts\python.exe -m pip install -r ..\requirements.txt`.

```powershell
$python = '..\.venv\Scripts\python.exe'
& $python -m pothole3d make-demo --output outputs/synthetic_frames
& $python -m pothole3d run --input outputs/synthetic_frames --mask ground-truth --no-figures --output outputs/batch_check
& $python -m pothole3d validate-geometry --output outputs/validation/synthetic_geometry.json
& $python -m pytest -q -ra tests
```

## Run the PotNet saved-frame comparison

This example needs local Pothole-600 validation RGB frame 0169 and its mask
under `potmix-dataset/pothole-mix/validation/pothole600/` in the parent
repository. See the [dataset setup](../data/README.md) for the dataset source.

```powershell
$python = '..\.venv\Scripts\python.exe'
& $python -m pothole3d make-demo --photo --output outputs/demo_input
& $python -m pothole3d run --input outputs/demo_input/photo_with_synthetic_depth.npz --mask both --device cpu --output outputs/demo
```

This example uses local Pothole-600 validation RGB frame 0169 and a separately
ray-cast depth map with a known opening. The two outputs use the synthetic
ground-truth mask and the actual PotNet prediction on the same depth map.
The measurements are simulated. Choose fresh output names for repeat runs.

For another NPZ file or directory, use `run --input`. The default mask source
is PotNet. Use `--mask both` with available labeled depth frames to get the
same-frame measurement comparison. The command matches components by mask
overlap and writes signed predicted-minus-reference deltas and unmatched
component IDs.

## Calibrated frame format

Supply each frame as one NPZ with numeric arrays. RGB, depth, confidence,
and masks use the same rectified left pixel coordinates.

| Key | Meaning |
| --- | --- |
| `left_rgb` | H × W × 3 uint8 RGB |
| `depth_m` | H × W optical Z in meters. NaN, infinity, zero, and negative values are invalid. |
| `depth`, `depth_unit` | Optional representation in place of `depth_m`. An H × W numeric metric array and a scalar `m`, `cm`, or `mm`. |
| `intrinsics` | `[fx, fy, cx, cy]` for the rectified left image in pixels |
| `calibration_size` | Optional `[H, W]` of the left intrinsics. Older exports imply the left image size. |
| `frame_id`, `timestamp_ns`, `depth_timestamp_ns` | Optional scalar ID and timestamps. Explicit depth timestamps must match the left timestamp. |
| `alignment` | Optional scalar `rectified_left` |
| `confidence` | Optional H × W metric-depth confidence map on the ZED 0–100 scale, lower is better |
| `xyz_m` | Optional H × W × 3 optical XYZ in meters, verified against depth and the calibrated pixel rays |
| `road_mask`, `ground_truth_mask` | Optional H × W boolean or 0/1 arrays. A road ROI should cover pothole openings within the road. |
| `vehicle_from_camera`, `world_from_vehicle`, `world_from_camera` | Optional rigid 4 × 4 transforms in meters. World Z points up. Vehicle axes are X forward, Y left, Z up. |

Optical axes are X right, Y down, Z forward. A pixel `(u, v)` unprojects to
`((u-cx)Z/fx, (v-cy)Z/fy, Z)`. A known transform maps optical points to the
vehicle. The world pose composes as `world_from_vehicle @ vehicle_from_camera`.
The payload includes every available coordinate basis and nulls for
unavailable distances or the world-frame span. Export metadata and frame
registration are part of the input contract. Same-shape arrays alone
cannot establish physical synchronization.

## ZED camera and SVO input

Install the ZED SDK's Python binding for the interpreter that will run the
camera commands. A single SDK grab supplies rectified left RGB, optical
metric depth, confidence, and timestamp. Add `--xyz` to use the aligned SDK
point cloud directly. The matching left calibration comes from the SDK.

```powershell
& $python -m pothole3d run --svo C:/recordings/road.svo2 --start 0 --limit 30 --device cuda --output outputs/zed_recording
& $python -m pothole3d run --live --limit 1 --device cuda --output outputs/zed_live
```

Supply a measured `--vehicle-from-camera` NPY transform for vehicle-relative
measurements. Optional `--world-from-tracking` is a measured transform from
the SDK's initial optical tracking basis to the Z-up world frame. It
enables SDK positional tracking. Only frames with tracking state OK receive
a world pose. Start anchored SVO playback at frame zero.
[ZED depth acquisition](https://docs.stereolabs.com/docs/development/zed-sdk/modules/depth-sensing/using-the-api) ·
[ZED positional tracking](https://docs.stereolabs.com/docs/development/zed-sdk/modules/positional-tracking/using-the-api)

## Measurements and severity

- Eight-connected components form the pothole candidates. Touching masks can
  merge physical openings. Fragmented masks can split one opening.
- A supplied road ROI retains components whose original mask is more than
  half inside the ROI. The original component is retained in full. With no
  road ROI, the payload marks this filter as unavailable. Local plane
  samples come from a surrounding ring, with all detected pothole pixels
  excluded regardless of whether a road ROI is available.
- The measured point cloud gives centroids and axis-aligned bounds. When
  world pose is available, `chaaban_vertical_span_m` records the Z extent.
  The opening estimate projects the mask corners onto a locally fitted
  road plane and sums projected pixel areas. Length and width use
  orthogonal tangent axes aligned to the available world or vehicle forward
  direction, with a camera-tangent fallback.
- Depression is the negative signed perpendicular distance below the
  local plane. Maximum, mean, median and 95th-percentile measurements
  are in meters. Severity uses the 95th percentile. The report includes
  road support count, fit inlier ratio and RMSE, depth coverage, and the
  local noise floor. These are diagnostics for measurement reliability.
- The default depth bands are LOW below 2 cm, MODERATE from 2 to 5 cm
  inclusive, and HIGH above 5 cm. Values are rounded to a micrometer for
  threshold comparisons. Flat or raised candidates and unreliable
  measurements receive UNKNOWN.
- Size is a separate monotonic grade. Take the largest ratio of width to
  0.40 m, length to 0.60 m, and opening area to 0.20 m². Size is LOW below 1,
  MODERATE from 1 to below 2, and HIGH at 2 or above. Combined severity is
  the higher of the depth and size grades. The reference opening is a
  decimeter-scale research assumption. The thresholds are experimental.

Use `--settings` with a JSON file for geometry and severity overrides. Any
fields you omit use the defaults in
[GeometryPolicy](pothole3d/road_surface.py) and [SeverityPolicy](pothole3d/severity.py).

```json
{
  "geometry": {"min_depth_fraction": 0.7},
  "severity": {"reference_width_m": 0.45, "reference_area_m2": 0.22}
}
```

Each numbered output contains `result.json`, a binary `mask.png`, and a
camera-optical `point_cloud.npz` with per-point IDs. The optional
`frame.png` and `geometry.png` show fitted surfaces, 3D bounds, severity,
and measurement reliability. The structured result is suitable for offline
planner integration. Field accuracy depends on stereo quality, camera pose,
visibility, segmentation coverage, and the local road-plane assumption.

## Real-data verification

Run `--mask both` on a synchronized, calibrated frame with an aligned
ground-truth mask. For absolute-error tests, set
`POTNET_PHASE2_REAL_FRAME` to that NPZ and
`POTNET_PHASE2_REAL_MEASUREMENTS` to a JSON list with each measured
`pothole_id`, `width_m`, `length_m`, `depth_m`, and `area_m2`. Each entry
also includes an `absolute_tolerance` mapping for those four keys.
`pytest -q -s` prints the PotNet-versus-label geometry comparison.
A calibrated recording and field measurements were unavailable for this run.

See the [validation report](VALIDATION.md) for benchmark commands and results.
