# Segmentation-to-grid validation and timing

## Results

The full stereo replay ran the published PotNet epoch 19 checkpoint on **Fan Dataset 2, frame 37**. The input was the real 1720 × 1030 left camera image. PotNet used 256 × 256 input and the 0.50 cutoff, then the shared reconstruction measured the predicted opening against a local road plane. The adapter transformed the footprint to local world XY and exported the planner JSON and occupancy grid.

| Run | Grid | Pothole footprints | Blocked pothole cells | Free road cells | Unknown road cells |
|---|---:|---:|---:|---:|---:|
| Supplied synthetic scenario | 593 × 131 | 3 | 393 | 69,546 | 0 |
| Fan aligned XYZ | 593 × 131 | 1 | 4 | 0 | 69,935 |
| Same Fan frame through depth and intrinsics with a road region | 593 × 131 | 1 | 4 | 21 | 69,914 |

The scene uses the requested 0.10 m cell size. The scenario origin is `[0, 0]` and the lower-left raster origin is `[-0.1, -7.1]`. The stereo result estimated a **9.53 mm** road-relative depth and a **0.158 × 0.125 m** opening based on the detected part of the pothole. The exported center was approximately **[5.897, −0.078] m**, with a mean segmentation score of **0.809**. The adapter withheld four other components from the pothole list because the stereo geometry lacked sufficient support.

The replay pose aligns the road-plane normal with world up and places the real close-up on the supplied synthetic corridor. The road, vehicle state and goal in the example belong to that corridor. For the depth-only check, the visible road surface in this close-up was supplied as a full-frame road region. The two stereo runs produced identical PotNet masks and blocked the same cells. The stereo depth estimates differed by less than **0.000001 m**. Almost the entire corridor remains unknown because the source is a close-up of a single pothole.

## Verification

- Rasterizing the supplied scenario preserved its three potholes, road, vehicle, goal, and metadata. All three supplied pothole centers landed in blocked cells.
- The full runs preserved the scenario's top-level fields and emitted potholes with the supplied `id`, `center`, `footprint`, `depth`, `confidence`, and `severity` fields.
- Both full-run masks matched the previously saved epoch 19 Fan mask pixel for pixel. The depth-plus-intrinsics test omitted the XYZ array, so it exercised the metric depth route used by the ZED adapter.
- The adapter tests covered negative map coordinates, a concave road, footprints smaller than a cell, uncertainties, pose handling, export, and a ray-cast opening with known 8 cm depth.
- The full test suite finished with **153 passed and 1 skipped**. The skipped test requires independently measured field dimensions. The team's planner executable and live ZED acquisition were outside these replays.

## Timing

Measured on an **AMD Ryzen 7 5800X** with an **NVIDIA GeForce RTX 3050**. Each run loaded PotNet once, warmed up twice, then reloaded and processed the same saved frame **12 times**. Times below are medians in milliseconds. Each stage has its own median.

| Stage | Fan aligned XYZ | Fan depth and intrinsics with road region |
|---|---:|---:|
| Load and validate the frame | 411.1 | 40.0 |
| Resize and preprocess RGB | 8.6 | 7.9 |
| Run PotNet | 17.2 | 16.4 |
| Restore scores and create the native mask | 10.8 | 10.8 |
| Reconstruct components and fit road planes | 416.9 | 417.7 |
| Assign severity | <0.1 | <0.1 |
| Project and rasterize the planner grid | 15.9 | 139.4 |
| **Processing after the frame is available** | **478.0** | **602.7** |
| **Full replay with frame load** | **890.0** | **644.3** |
| Full replay at the 95th percentile | 1,020.7 | 698.3 |

The repeated offline runs averaged about **1.10 frames/s** with Fan MAT-file acquisition and **1.55 frames/s** with the depth-only NPZ input. Processing alone averaged **2.01** and **1.66 frames/s**, respectively. Model startup took about **0.16 seconds** per run. Creating the PNGs and writing the JSON and raster files took about **0.99–1.23 seconds** in a separate one-time export. It was outside the per-frame timings. Live throughput needs a timed ZED recording with the intended camera resolution and mount.

## Optimization priorities

1. **Group the mask components more efficiently.** Reconstruction takes about 0.42 seconds per frame. On the saved mask, the current eight-connected Python traversal took **262.4 ms**. Compiled labeling plus recovery of each component's pixel indices took **9.8 ms** with identical membership on all five components. These are isolated timings. The pipeline benchmarks above use the existing reconstruction.
2. **Reduce the cost of projecting dense road observations.** With a road region supplied, the adapter processes most of the native depth grid. Removing a redundant coordinate conversion and reducing grid-index allocations brought this grid stage from about **228 ms to 139 ms** on the replay. Next, time projecting the required road observations in tiles or on the GPU and compare the resulting cell assignments.
3. **Keep export and offline decoding out of the live processing loop.** Publish scenario and grid data in memory, and save previews and logs asynchronously when needed. Measure capture, depth generation, pose, inference, and planning together. A 30 Hz update has a **33.3 ms** frame budget.

## Saved evidence

- [Supplied scenario](examples/generated_000006_suv.json) and [top-down preview](evidence/teammate_scenario_grid.png)
- [Fan stereo scenario](evidence/fan_dataset2_37/scenario.json), [numeric grid](evidence/fan_dataset2_37/grid.npz), [grid metadata](evidence/fan_dataset2_37/grid.json), and [localized grid preview](evidence/fan_dataset2_37/grid.png)
- [XYZ timing samples](evidence/fan_xyz_timing.json) and [depth-only timing samples](evidence/fan_dataset2_37/timing.json)

The [Fan replay command](README.md#run-from-the-repository-root) generates the original left image, the PotNet mask, and per-component reconstruction details alongside the exported grid.
