# Chaaban reference and Phase 2 implementation

The primary reference is Chaaban et al., *An End-to-End Pothole Detection and
Avoidance System for Autonomous Ground Vehicles* (IC2AI, 2025). We reviewed
the paper's perception and depth-based decision sections and inspected the
official ROS 2 camera, perception, and planner sources at commit
`d3470d61096cf3df5465675b20833bbd6c575015`. The reference repository is MIT
licensed and carries the notice Copyright (c) 2023 AUB Vision & Robotics Lab.
[Paper](https://doi.org/10.1109/IC2AI62984.2025.10932181) ·
[Upstream license](https://github.com/AUBVRL/pothole-detection-avoidance-agv/blob/d3470d61096cf3df5465675b20833bbd6c575015/LICENSE)

| Chaaban component | Our implementation | Differences | Validation status |
| --- | --- | --- | --- |
| ZED left image and per-pixel XYZRGBA from the same grab | The ZED adapter gets left RGB, optical Z, confidence, timing, calibration, and optional XYZ | The authors configure a forward, Z-up SDK convention. Phase 2 acquires in the optical convention and composes explicit metric transforms. Offline input follows the same optical grid. | SDK contract tested with a stub. Physical capture and SVO playback are blocked by unavailable hardware and recordings. |
| Segmented pothole instances on the left stream | The published PotNet checkpoint produces a binary mask at 0.73 after restoring aligned probabilities. Disconnected components provide IDs. | Phase 2 derives instances from a semantic mask. Touching or fragmented predictions affect instance counts. | Checkpoint, exact preprocessing, native shapes, and saved-frame integration passed. |
| Road contour mask and per-instance filter | The optional calibrated road ROI applies the authors' majority-overlap acceptance rule | The upstream code rasterizes the segmented road contour, counts intersection, and keeps the full original instance only above half overlap. Phase 2 takes an externally supplied road ROI. | Boundary condition and full retained extent tested. |
| Mask-indexed stereo points | Pinhole unprojection from optical Z or aligned SDK XYZ | Both paths select points at native left-mask coordinates. The offline path checks optional XYZ against intrinsics and optical Z. | Known-ray, coordinate orientation, registration, and XYZ tests passed. |
| Visual odometry and static camera mount calibration | Optional ZED positional tracking with a calibrated world anchor, or supplied per-frame poses and mount transforms | Pose validity is explicit. With a measured anchor, world coordinates are computed from the SDK pose. Offline pose chains are validated for consistency. | Transform composition and lost pose handling passed. Real tracking is unvalidated. |
| Global axis-aligned bounds and Z-span depth | World bounds take valid masked point minima and maxima on each axis. The Z span is retained in the result. | This reproduces the published geometry baseline. Bounds in camera and vehicle frames are also labeled where available. | Analytic boxes passed. An inclined flat surface gave a 9.03 cm Z span. |
| Road-relative depression and opening geometry | RANSAC fits a local surrounding-road plane. Signed perpendicular distances and projected opening corners give depression and size. | New measurement method. Z span includes the spatial extent of graded surfaces, while the fitted plane estimates local road height. We use the 95th-percentile depression for severity and still report the baseline. | All 12 ray-cast accuracy cases passed. |
| Depth-based maneuver criteria | Separate depth and size severity with structured geometry and validity | The paper uses 5 cm in its maneuver logic. The official planner checks lateral feasibility and contains deceleration logic for depths above 5 cm and below 30 cm and a stop branch above 30 cm. The experimental Phase 2 severity bands use 2 cm and 5 cm. The output provides measurements and severity for future planning. | Threshold boundaries, monotonic severity, and UNKNOWN handling passed. |

In the reference, `load_zed.py` configures the camera, reads `VIEW.LEFT` and
`MEASURE.XYZRGBA`, and queries the left-eye pose. The perception node filters
road overlap, indexes the point cloud with the surviving masks, and applies
the pose transform before it creates the boxes. The planner derives its
depth from the difference between the two box Z coordinates. These source
observations describe the actual implementation.
[Camera source](https://github.com/AUBVRL/pothole-detection-avoidance-agv/blob/d3470d61096cf3df5465675b20833bbd6c575015/agv_ws/src/yolov8_zed/yolov8_zed/load_zed.py) ·
[Perception source](https://github.com/AUBVRL/pothole-detection-avoidance-agv/blob/d3470d61096cf3df5465675b20833bbd6c575015/agv_ws/src/yolov8_zed/yolov8_zed/pothole_perception_node.py) ·
[Planner source](https://github.com/AUBVRL/pothole-detection-avoidance-agv/blob/d3470d61096cf3df5465675b20833bbd6c575015/agv_ws/src/pothole_path_planner/pothole_path_planner/pothole_path_planner.py)
