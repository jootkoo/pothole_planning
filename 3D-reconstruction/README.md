# Stereo reconstruction and severity

This part of PotNet takes a pothole mask and aligned stereo measurements and turns them into a 3D result. The mask says **which pixels belong to an opening**. Stereo says **where the visible surface at those pixels is in 3D**. The reconstruction uses both to estimate the local road surface, how far the opening drops below it and how much of the road it covers.

Use the [main architecture walkthrough](../README.md#workflow) for the complete system, the [model guide](../models/README.md) for the RGB network and the [command runbook](../RUNBOOK.md) to run the examples.

## Architecture at a glance

```mermaid
flowchart TD
    Fan["Fan RGB, label, raw disparity and aligned XYZ"] --> Contract["Shared validated Frame"]
    Zed["ZED SVO or live grab with left RGB, depth and calibration"] --> Contract
    Saved["Saved calibrated NPZ"] --> Contract
    Contract --> RGB["Left RGB through PotNet"]
    RGB --> Mask["Restore probabilities and threshold on native pixels"]
    Contract --> Labels["Labeled mask for offline comparison"]
    Mask --> Components["Find connected mask regions"]
    Labels --> Components
    Contract --> Points["Select valid optical XYZ or unproject depth"]
    Components --> Points
    Points --> Plane["Fit a road plane around each region"]
    Plane --> Geometry["Measure depression depth, opening footprint and 3D bounds"]
    Geometry --> Severity["Apply reliability checks and grade severity"]
    Severity --> Export["Write result JSON, native mask and optical points"]
```

`pothole3d run` loads one model and uses it across frames from a calibrated NPZ, SVO or live ZED. `pothole3d fan-evaluate` calls the same model and measurement functions and adds reference-mask comparisons and aggregate metrics. In a labeled offline run, the reference mask and predicted mask take separate passes through the same geometry using a shared frame.

## Choose an input

| Input | What it supplies | Where it fits |
| --- | --- | --- |
| Synthetic NPZ | Ray-cast geometry, calibration and a reference mask | Verify width, length and depth against a defined shape. The optional photo demo pairs a real road image with simulated depth. |
| Saved calibrated NPZ | Native left RGB, optical depth and camera intrinsics, with optional XYZ, label, road mask and pose | Reproduce a measurement on a known frame or folder. |
| Fan 2019 | Native left RGB, pothole labels, raw disparity and per-pixel XYZ | Replay the system on published stereo frames, evaluate masks and compare estimated geometry. |
| ZED SVO or live ZED | Rectified left RGB, optical depth, confidence, timestamp and matching calibration from the SDK | Check the camera installation and measure live performance. |

The [Fan benchmark](FAN_2019.md) gives results on real stereo data. The [geometry validation report](VALIDATION.md) records synthetic measurements and saved-frame timing.

## Calibrated frame format

Every adapter produces a [`Frame`](../inference/frames.py). Its spatial reference is the **original rectified left image grid**, with `H` rows and `W` columns. Rectification gives the stereo pair a consistent image geometry so the left pixel can be paired with its depth measurement. The same row and column identify the RGB pixel, depth sample and any aligned mask labels.

Saved frames use these NPZ fields. The input keeps the calibration for the delivered left image size, including its focal lengths and principal point.

| Field | Meaning |
| --- | --- |
| `left_rgb` | `H × W × 3` uint8 RGB |
| `depth_m` | `H × W` optical depth in meters. The reader converts it to float32. Use NaN or a nonpositive depth for missing samples. |
| `depth` and `depth_unit` | Alternate depth representation. Set the unit to `m`, `cm` or `mm`. Supply either this representation or `depth_m`. |
| `intrinsics` | Rectified left `[fx, fy, cx, cy]` in pixels. `fx, fy` are focal lengths and `cx, cy` are the principal point. |
| `calibration_size` | Optional `[H, W]` for the supplied calibration. When present it must match the left image size. |
| `frame_id`, `timestamp_ns`, `depth_timestamp_ns` | Optional scalar ID and timestamps. The ID defaults to the file stem. A supplied depth timestamp must match the left image timestamp. |
| `alignment` | Optional scalar with default `rectified_left` |
| `confidence` | Optional numeric `H × W` depth confidence map. Lower SDK values indicate more confident depth. |
| `xyz_m` | Optional floating-point `H × W × 3` optical point grid in meters. Its Z values and sampled XY rays must agree with the supplied depth and calibration. |
| `road_mask`, `ground_truth_mask` | Optional `H × W` boolean or integer 0/1 arrays. A road mask should include the openings that lie within the road. |
| `vehicle_from_camera`, `world_from_vehicle`, `world_from_camera` | Optional rigid 4 × 4 transforms with translations in meters. |

`Frame` checks array shapes, formats, calibration size, matching timestamps where provided and any per-pixel XYZ. The adapter or export is responsible for obtaining synchronized, registered images at acquisition.

### Coordinate systems and poses

Optical coordinates are **X right**, **Y down** and **Z forward**. Optical depth is the Z coordinate along the camera's forward axis. The Euclidean distance to an object depends on all three coordinates.

The vehicle frame uses **X forward, Y left and Z up**. A world frame also uses Z up. For an optical point, apply the camera-to-vehicle transform first, then the vehicle-to-world transform. The combined matrix is `world_from_vehicle @ vehicle_from_camera`. A direct world transform can also be supplied. When all three matrices are present the frame checks that the two ways of computing the world pose agree. Camera-coordinate measurements are available with or without pose. Pose-dependent values are `null` when their coordinate frame is unavailable.

### How Fan, ZED and saved frames supply geometry

**Fan 2019.** A frame ID pairs a PNG in `rgb/` and `label/` with MATLAB arrays in `disp/` and `ptcloud/`. The fields `disp` and `xyzPoints` contain raw disparity and an organized point at each left-image pixel. The label maps dark red `(153, 0, 0)` to pothole and black to background. The adapter fits the effective rectified projection from sampled pixel positions and the ratios `X/Z` and `Y/Z`. It then verifies that all usable points reproject within **0.1 pixel**. It uses the relation `Z × disparity = fx × baseline` and checks the recovered baseline against **120 mm** with **3% tolerance** to establish the millimeter scale. The adapter converts the cloud to meters, marks invalid points as NaN and supplies optical `Z` from the cloud's third channel. Fan replay reports geometry in the optical camera frame. [Fan adapter](../inference/fan_dataset.py) · [Fan registration evidence](FAN_2019.md#input-and-measurement-method)

**ZED.** The adapter opens the SDK with `NEURAL` depth, `METER` units and the `IMAGE` optical coordinate system. It reads the left camera intrinsics for the actual resolution. One successful grab provides the rectified left image, depth, confidence and image timestamp. The adapter converts the SDK image channels to RGB. The geometry reads optical depth by default. With `--xyz`, the adapter also retrieves aligned `MEASURE.XYZ` and supplies it through the same frame contract. [ZED adapter](../inference/zed.py)

**Saved NPZ.** The reader converts declared depth units to meters and assembles the frame using the stored inputs. Store the native left calibration with the export. Intrinsics are used even with a direct point cloud because the opening measurement projects pixel corners through camera rays. [NPZ frame reader](../inference/frames.py)

## Settings to use

Start from the [published 256 × 256 checkpoint](../checkpoints/potnet_potmix256.pt) and [its matching config](../configs/potnet_potmix256_inference.json). The initial camera run uses **0.73**. Compare **0.50** and **0.73** on the same frames. On Fan, 0.50 gave **0.4172 native-mask IoU**. At 0.73, IoU was **0.3986**, precision rose from **60.54% to 66.56%**, and spurious regions fell from **105 to 80**. Representative camera data is needed to choose the operating tradeoff for the live installation. [Fan segmentation results](FAN_2019.md#segmentation)

The shared geometry settings below define the first replay. Pixel distances apply to the native image grid.

| Setting | Default | Purpose |
| --- | --- | --- |
| Valid samples inside a candidate | At least **10** points and **60%** of mask pixels | Require stereo coverage across the opening |
| ZED confidence gate | From **0 through 50** when confidence is supplied | Keep the higher-confidence depth values |
| Surrounding road ring | **2 px** inner gap and **20 px** outer reach | Sample the road surrounding the mask |
| Plane support | At least **30** samples, at least **65%** inliers | Require a fit supported by the surrounding points |
| Plane tolerance and spread | **6 mm** perpendicular inlier tolerance, **6 mm** minimum two-dimensional spread | Limit scatter and require spatial support |
| RANSAC trials | **80** | Test local plane hypotheses |
| Depression noise floor | Larger of **3 mm** and **3 ×** plane fit RMSE | Separate depression depth from surface variation |
| Maximum road tilt | **35°** relative to world up, when a world pose is supplied | Check road-plane orientation against the measured world frame |

Use `--settings` to supply a JSON file with `geometry` and `severity` overrides. Omitted fields keep their defaults. [Geometry defaults](pothole3d/road_surface.py) · [Severity defaults](pothole3d/severity.py) · [Runbook template](../RUNBOOK.md#zed-svo-and-live-camera)

## How a frame becomes a measurement

### 1. Restore the mask and identify regions

PotNet receives resized RGB and produces pixel logits. The wrapper applies sigmoid, restores probabilities to the original left grid, then thresholds them. The output mask has the same height and width as depth. An offline reference run can supply the label at this point.

The component finder walks the true pixels with **eight-neighbor connectivity**, so pixels touching by a side or a corner belong to the same region. Separate detections can appear when a prediction is fragmented. Adjacent openings can share one region when their masks touch. With a road mask, the filter keeps the full region when **more than half** of its pixels overlap the road. A region that fails the road-coverage rule contributes to the rejected count. [Mask generation](pothole3d/segmentation.py) · [Component extraction](../inference/reconstruction.py)

### 2. Select valid stereo points

The shared code creates a validity grid from finite, positive optical Z. When supplied, depth confidence must be finite and fall within the configured range. Direct XYZ samples must also be finite and forward of the camera. For each retained region, the valid fraction is valid mask pixels divided by all pixels in that region.

When an aligned cloud is supplied, the code selects `xyz_m[v, u]` directly. Otherwise it turns the frame's axial depth at row `v`, column `u` into an optical point using the pinhole projection.

```text
Z = depth_m[v, u]
X = (u - cx) * Z / fx
Y = (v - cy) * Z / fy
point = (X, Y, Z)
```

The two routes yield the same representation in meters. The code computes a centroid and axis-aligned bounding box from the selected points in each available coordinate system. The report prefers world, then vehicle, then optical for its main coordinate fields and retains the centroid and box for every available coordinate system. When the component misses the minimum sample count or coverage, it keeps the diagnostics and leaves the depression and opening measurements unavailable. [Per-component measurements](pothole3d/reconstruction.py)

### 3. Estimate the surrounding road plane

The fitter works in a region around the candidate. It expands the component with a square dilation at the outer radius, removes the inner dilation and keeps valid stereo points in between. It excludes pixels in the full pothole mask. When a road mask is supplied, sampling is restricted to that road area.

RANSAC chooses three surrounding points at a time to propose a plane. The code tests candidates against up to **512** surrounding samples, prefers the most inliers and breaks ties by the smallest summed inlier residual. An inlier has perpendicular distance within the configured **6 mm** tolerance. The winning model is checked against all surrounding points and refined twice by fitting a least-squares plane to its inliers. In each refinement, the code centers the inliers and uses singular value decomposition to get the plane normal and check spread in two directions. Inlier count, inlier fraction and spread all contribute to the support check. [Road sampling and plane fitting](pothole3d/road_surface.py)

The fitted plane has a unit normal `n` and offset `d`. Its equation is `dot(n, p) + d = 0`. The normal is oriented so the camera origin is on the positive side. The reported road-plane RMSE measures the scatter of inlier distances in meters. If a measured world transform is available, the pipeline also checks the angle between the normal and world up.

### 4. Measure depth below the local surface

For each valid point inside the mask, calculate the signed distance `s = dot(n, p) + d`. A point below the road has a negative value. Its depression depth is `max(0, -s)`. The **95th percentile** of these per-point depths is the primary estimate in `depth_m`. The report also records the maximum, mean and median.

The fitter treats a region as a depression when its estimated depth exceeds the local noise floor. When the depression criterion is unmet, the 95th percentile of signed distances, floored at zero, can identify a raised surface. If both estimates are within the noise floor, it marks the surface flat. Surface state and measurement reliability are recorded separately. [Signed depth and surface state](pothole3d/reconstruction.py)

### 5. Project the opening onto the road plane

The opening footprint comes from the full native mask. For each mask pixel, the code builds camera rays through its four corners at offsets of half a pixel from the center. A ray with direction `r` intersects the fitted plane at `t * r`, where `t = -d / dot(n, r)`. Each usable intersection lies in front of the camera. The projected four corners form a quadrilateral. Summing its two triangle areas across mask pixels gives the opening area.

The code projects a forward direction onto the plane to define a length axis and uses the perpendicular tangent as the width axis. It uses the world X axis when available, then vehicle X, then optical Z. Length and width are the ranges of the projected corners along those axes. The 3D bounding box stored alongside them represents the valid stereo points inside the candidate.

A candidate touching the image boundary or with rays that cannot intersect the road in front of the camera remains flagged as unreliable. A depth diagnostic can still be present when the plane fit succeeded. Read `measurement_reliable`, `measurement_reason` and valid coverage alongside the estimates. [Footprint and reliability checks](pothole3d/road_surface.py)

### 6. Assign severity

The system grades reliable depressions by **depth** and **opening size**. The size ratio is the largest of `width_m / 0.40`, `length_m / 0.60` and `area_m2 / 0.20`. This lets a large opening contribute to the grade even when the measured depression is shallow.

| Grade | Road-relative depression depth | Opening-size ratio |
| --- | --- | --- |
| LOW | Below **2 cm** | Below **1** |
| MODERATE | **2 cm through 5 cm**, inclusive | **1** to below **2** |
| HIGH | Above **5 cm** | **2** or above |

Combined severity is the higher of the two grades. An unreliable region, flat surface or raised surface receives **UNKNOWN**. For example, an **18 mm** depression with a **0.52 m** opening width has LOW depth severity and a width ratio of **1.3**. If its other size ratios are below 2, its combined grade is MODERATE. The thresholds are experimental. [Severity rules](pothole3d/severity.py)

### Relationship to the Chaaban method

The reference pipeline reads ZED left RGB, per-pixel XYZ and left-eye pose. It filters segmented instances by road overlap and computes world-frame axis-aligned bounds. PotNet supplies connected components from its binary mask, uses the same majority-overlap rule when a road mask is supplied and applies measured transforms when available.

With a measured Z-up world pose, PotNet also logs the world bounding box's vertical extent as `chaaban_vertical_span_m`. The associated planner bands are **at or below 5 cm**, **above 5 cm through 30 cm** and **above 30 cm**. This field records vertical extent in world coordinates. The Phase 2 depression estimate measures perpendicular distance below the local road. In the synthetic incline test, a road without a depression gave **9.03 cm** world vertical span and **0 cm** road-relative depth. [Reference paper](https://doi.org/10.1109/IC2AI62984.2025.10932181) · [Synthetic geometry results](VALIDATION.md#geometry-accuracy)

The reference code was inspected at commit `d3470d61096cf3df5465675b20833bbd6c575015`. Upstream is MIT licensed, Copyright © 2023 AUB Vision & Robotics Lab. [Camera](https://github.com/AUBVRL/pothole-detection-avoidance-agv/blob/d3470d61096cf3df5465675b20833bbd6c575015/agv_ws/src/yolov8_zed/yolov8_zed/load_zed.py) · [Perception](https://github.com/AUBVRL/pothole-detection-avoidance-agv/blob/d3470d61096cf3df5465675b20833bbd6c575015/agv_ws/src/yolov8_zed/yolov8_zed/pothole_perception_node.py) · [Planner](https://github.com/AUBVRL/pothole-detection-avoidance-agv/blob/d3470d61096cf3df5465675b20833bbd6c575015/agv_ws/src/pothole_path_planner/pothole_path_planner/pothole_path_planner.py) · [License](https://github.com/AUBVRL/pothole-detection-avoidance-agv/blob/d3470d61096cf3df5465675b20833bbd6c575015/LICENSE)

## Read the output

| File | What it contains |
| --- | --- |
| `result.json` | Frame ID, timestamp, calibration, available poses, checkpoint hash and cutoff. Each retained component has size, depth, bounds, point coverage, plane support, quality reason and severity where available. Lengths use meters and areas use square meters. |
| `mask.png` | The full binary mask on the left image grid, saved as 0 or 255. |
| `point_cloud.npz` | Valid stereo points from retained components with their component IDs in camera-optical meters. |
| `frame.png` and `geometry.png` | Optional image, depth and severity overlays and 3D views of retained components. |
| `comparison.json` | For a labeled comparison, matched and unmatched component IDs, overlap scores and signed predicted-minus-reference measurement differences. |

Timing in the frame report covers acquisition, RGB preprocessing, inference, native restoration, reconstruction and severity. Figures and file export are outside those stage totals. CUDA can run the RGB network. The geometry and mask measurement routines use NumPy on the CPU. The saved-frame `benchmark` command repeats one NPZ, skips warm-up iterations in its statistics and reports mean, median and p95 latency. [Frame processing and output code](pothole3d/pipeline.py) · [Offline latency evidence](VALIDATION.md#offline-latency)

### Compare a prediction with a labeled mask

`--mask both` on a labeled NPZ measures the prediction and reference on the same available stereo points and calibration. The matcher orders pairs by mask IoU, accepts pairs with positive overlap and uses each component at most once. Unmatched predictions and labels remain visible in the report. This exposes misses and spurious detections alongside agreement for the matched regions.

The Fan evaluator applies the same comparison at a common **0.50** cutoff and each checkpoint's saved cutoff. It exports native and model-grid segmentation metrics, frame audits and per-component differences. Aggregate geometry differences use pairs where both measurements are reliable. Severity agreement counts the pairs with known grades. The labeled Fan mask and predicted mask share the same stereo measurements, so the difference measures the effect of the mask. At 0.73, the published model had **63 reliable matched pairs** with a **1.85 mm mean absolute depth difference**. Independently measured openings are needed to quantify physical measurement error. [Fan measurement agreement](FAN_2019.md#measurement-agreement)

## ZED camera and SVO input

The live transition happens in acquisition. The SDK adapter creates the same `Frame` that the offline adapters produce. The RGB model, native mask, point selection, plane fitting, measurement and grading all use the same interfaces.

1. **Set up the acquisition machine.** Install the ZED SDK and compatible Python binding. Mount the camera in its intended forward-facing position. Record the camera resolution, frame rate and mount so comparisons stay consistent.
2. **Replay a short SVO first.** Begin with the depth-plus-intrinsics route. The SDK opens SVO playback with real-time mode disabled for offline processing. Verify RGB and depth overlays on the native rectified left grid, including depths at mask boundaries and near occlusions. Replay both cutoffs on the same frames.
3. **Supply pose for vehicle or world outputs.** Use `--vehicle-from-camera` with a measured camera-to-vehicle matrix. Use `--world-from-tracking` to align the initial SDK tracking frame to a measured Z-up world frame and start anchored playback at frame zero. World poses are emitted for successful tracking states.
4. **Validate measured openings.** Capture several distances and lighting conditions, including empty roads and dark repairs. Compare predicted dimensions and depression depth with independently measured width, length and depth. Check repeated observations of the same opening for consistency.
5. **Measure live performance.** Run with the model resident on the device. Record acquisition, inference, reconstruction, total latency, dropped frames and UNKNOWN rates. Inspect steady-state timing separately from startup. The **60 FPS** target still requires a live benchmark at the intended resolution.

The field-error test reads the calibrated NPZ and aligned mask from `POTNET_PHASE2_REAL_FRAME`. The file named by `POTNET_PHASE2_REAL_MEASUREMENTS` supplies a JSON list of `pothole_id`, `width_m`, `length_m`, `depth_m` and `area_m2`, plus an `absolute_tolerance` mapping for the four dimensions. [Runbook camera commands](../RUNBOOK.md#zed-svo-and-live-camera) · [ZED depth SDK reference](https://docs.stereolabs.com/docs/development/zed-sdk/modules/depth-sensing/using-the-api) · [ZED tracking reference](https://docs.stereolabs.com/docs/development/zed-sdk/modules/positional-tracking/using-the-api)

## Code map

| File | Responsibility |
| --- | --- |
| [`inference/frames.py`](../inference/frames.py) | Validates the frame contract and loads saved NPZ exports |
| [`inference/zed.py`](../inference/zed.py) and [`inference/fan_dataset.py`](../inference/fan_dataset.py) | Convert camera or dataset inputs into that contract |
| [`pothole3d/segmentation.py`](pothole3d/segmentation.py) and [`pothole3d/pipeline.py`](pothole3d/pipeline.py) | Produce the native mask, run geometry and write frame outputs |
| [`pothole3d/reconstruction.py`](pothole3d/reconstruction.py) and [`pothole3d/road_surface.py`](pothole3d/road_surface.py) | Select points, fit the road, measure depression and project opening dimensions |
| [`pothole3d/severity.py`](pothole3d/severity.py) | Grades depth and size and handles UNKNOWN |
| [`pothole3d/fan_evaluation.py`](pothole3d/fan_evaluation.py) and [`pothole3d/fan_reporting.py`](pothole3d/fan_reporting.py) | Run the frozen checkpoint comparison and summarize segmentation and geometry |
