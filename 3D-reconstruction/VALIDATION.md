# Phase 2 validation and runtime

The published PotNet-256 checkpoint and 0.73 cutoff ran from the Phase 2 folder. Tests checked exact PotNet preprocessing, native 720 × 1280 mask alignment, frozen weights, camera geometry, and the severity output. The checkpoint digest is recorded in the [example result](evidence/hybrid_potnet_result.json).

## Test execution

| Suite | Passed | Failed | Skipped |
| --- | ---: | ---: | ---: |
| Phase 2 clean checkout | 37 | 0 | 2 |
| Phase 2 with the Pothole-600 demo image and mask | 38 | 0 | 1 |
| Published parent PotNet suite | 79 | 0 | 0 |

The clean checkout skips the optional Pothole-600 photo test until the image and mask are supplied. The optional real-frame test requires a synchronized, calibrated stereo frame, an aligned reference mask and independently measured opening dimensions. The offline geometry, simulated ZED API adapter and real-checkpoint saved-frame tests passed.

## Geometry accuracy

The generator ray-casts a planar road, a rectangular opening, its walls and bottom, or a raised box through known intrinsics. It uses optical-Z intersections. The 12 cases covered flat-road depths from zero through 15 cm, different sizes and viewing ranges, a 15° grade, a second camera pitch, noisy depth, and a raised object. Unit tests also covered disconnected regions, clipped and partial masks, missing depth, confidence rejection and insufficient road support.

Accuracy limits were 0.2 mm for ideal depth, 4 mm for noisy depth, 2.5 cm for width and length, and 0.012 m² for area. Per-case absolute and relative errors for depth, width, length, area and the Chaaban baseline are in the [geometry results](evidence/synthetic_geometry.json).

| Ray-cast case | True depression (cm) | Plane p95 (cm) | Absolute p95 error (mm) | Chaaban Z span (cm) | Depth grade |
| --- | ---: | ---: | ---: | ---: | --- |
| flat road 00cm | 0.00 | 0.000 | 0.000 | 0.000 | UNKNOWN |
| flat road 01cm | 1.00 | 1.000 | 0.000 | 0.955 | LOW |
| flat road 03cm | 3.00 | 3.000 | 0.000 | 2.955 | MODERATE |
| flat road 05cm | 5.00 | 5.000 | 0.000 | 4.955 | MODERATE |
| flat road 08cm | 8.00 | 8.000 | 0.000 | 7.955 | HIGH |
| flat road 15cm | 15.00 | 15.000 | 0.000 | 14.955 | HIGH |
| same cavity farther | 8.00 | 8.000 | 0.000 | 7.498 | HIGH |
| inclined flat | 0.00 | 0.000 | 0.000 | 9.033 | UNKNOWN |
| inclined cavity | 8.00 | 8.000 | 0.000 | 13.204 | HIGH |
| inclined noisy | 8.00 | 8.070 | 0.701 | 12.262 | HIGH |
| wider longer | 3.00 | 3.000 | 0.000 | 2.965 | MODERATE |
| raised object | 0.00 | 0.000 | 0.000 | 7.848 | UNKNOWN |

All 12 geometry cases passed. Across the level and graded openings, maximum width error was 1.03 cm (4.0% maximum relative error). Maximum length error was 1.89 cm (5.3%). Maximum opening-area error was 0.0051 m² (5.4%). The flat incline's 9.03 cm vertical span demonstrates why the retained bounding-box baseline is separate from the road-relative depth used for severity.

## Actual checkpoint on the saved hybrid frame

Pothole-600 frame 0169 supplied the original RGB. The aligned depth and reference opening mask came from a calibrated simulation of an 8 cm cavity. This run exercised the actual checkpoint, native-grid restoration, depth lookup, reconstruction, geometry, severity, point export and visualization.

| Matched detection | Width (cm) | Length (cm) | P95 depth (cm) | Opening area (m²) | Severity |
| --- | ---: | ---: | ---: | ---: | --- |
| Synthetic reference mask | 18.81 | 16.67 | 8.00 | 0.0313 | HIGH |
| Actual PotNet mask | 16.19 | 16.67 | 8.00 | 0.0200 | HIGH |

The matched masks had IoU 0.637. The PotNet opening estimate was 2.62 cm narrower. Two extra PotNet components were flat in the simulated depth and received UNKNOWN. [Per-component comparison](evidence/hybrid_comparison.json)

The saved-frame command generates RGB and depth diagnostics in `frame.png` and the 3D point cloud and bounds visualization in `geometry.png` under `outputs/demo/000000/potnet/`. [Structured severity result](evidence/hybrid_potnet_result.json)

The directory-input command also processed all three generated NPZ frames in one invocation using their supplied masks.

## Offline latency

Measured on an **AMD Ryzen 7 5800X 8-Core Processor** with two Torch threads and an **NVIDIA GeForce RTX 3050** for CUDA. Each benchmark reused the saved 400 × 400 hybrid frame for 25 measurements after three warm-up frames. The timing includes NPZ loading and computation. Visualization, file export, and physical ZED capture are outside this benchmark.

| Stage | CPU mean / median / p95 (ms) | CUDA mean / median / p95 (ms) |
| --- | ---: | ---: |
| Offline loading | 3.36 / 3.30 / 3.77 | 3.07 / 3.06 / 3.32 |
| RGB preprocessing | 1.27 / 1.25 / 1.33 | 1.24 / 1.20 / 1.39 |
| PotNet inference | 342.13 / 340.60 / 349.94 | 16.26 / 15.99 / 17.91 |
| Mask restoration | 0.58 / 0.56 / 0.63 | 0.69 / 0.67 / 0.83 |
| Reconstruction | 12.95 / 12.84 / 13.76 | 12.54 / 12.55 / 12.87 |
| Severity | 0.01 / 0.01 / 0.02 | 0.01 / 0.01 / 0.01 |
| Total | 360.33 / 358.51 / 369.34 | 33.83 / 33.69 / 35.57 |

Measured throughput was **2.78 FPS on CPU** and **29.56 FPS on CUDA**. The 60 FPS target remains open. [CPU benchmark](evidence/benchmark_cpu.json) · [CUDA benchmark](evidence/benchmark_cuda.json)

## Commands executed

From the Phase 2 directory.

~~~powershell
& ..\.venv\Scripts\python.exe -m pytest -q -ra tests
& ..\.venv\Scripts\python.exe -m pothole3d validate-geometry --output outputs/validation/synthetic_geometry.json
& ..\.venv\Scripts\python.exe -m pothole3d make-demo --photo --output outputs/demo_input
& ..\.venv\Scripts\python.exe -m pothole3d run --input outputs/demo_input/photo_with_synthetic_depth.npz --mask both --device cpu --output outputs/demo
& ..\.venv\Scripts\python.exe -m pothole3d make-demo --output outputs/synthetic_frames
& ..\.venv\Scripts\python.exe -m pothole3d run --input outputs/synthetic_frames --mask ground-truth --no-figures --output outputs/batch_check
& ..\.venv\Scripts\python.exe -m pothole3d benchmark --input outputs/demo_input/photo_with_synthetic_depth.npz --device cpu --warmup 3 --repeats 25 --output outputs/validation/benchmark_cpu.json
& ..\.venv\Scripts\python.exe -m pothole3d benchmark --input outputs/demo_input/photo_with_synthetic_depth.npz --device cuda --warmup 3 --repeats 25 --output outputs/validation/benchmark_cuda.json
~~~

From the parent PotNet directory.

~~~powershell
.\.venv\Scripts\python.exe -m pytest -q tests
~~~

## Field verification

The local Pothole Mix archive contains all 600 ZED-captured Pothole-600 RGB stills and their segmentation masks, with 240 training, 180 validation, and 180 test pairs. The archive carries RGB and labels. The original Pothole-600 paper describes a separate transformed-disparity release. The separately released Pothole Mix RGB-D clips were captured with a Luxonis OAK-D. [Pothole Mix paper](https://arxiv.org/html/2205.13326) · [Pothole-600 paper, §6.1](https://www.ruirangerfan.com/pdf/eccvw2020_fan.pdf#page=8)

The saved-frame demonstration paired one of those ZED RGB stills with simulated metric depth. Live ZED acquisition and real SVO playback remain untested. A rectified left frame with its aligned metric depth and matching calibration would support a real-data integration test. Independently measured pothole geometry is also needed to quantify physical measurement accuracy.

The opening estimates require a supported local road surface and are sensitive to occlusion, incomplete masks and depth errors. The observed precision of the ray-cast tests describes the simulator and cannot establish ZED field error. [Input and calibration contract](README.md#calibrated-frame-format)

In a separate synthetic stress test, a 6 cm depth bias on a contiguous patch spanning 8% of a 3 cm opening raised the p95 estimate to 9 cm. The quality checks passed and the depth grade changed from MODERATE to HIGH. Field testing should check for this failure with repeated measurements on synchronized ZED frames.
