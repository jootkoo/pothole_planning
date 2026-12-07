# PotNet command templates

Run these PowerShell examples from the repository root. Each scenario uses a new output directory. Run setup once per session.

## Environment

For a new checkout, create the environment with a Python version supported by your PyTorch build. On an NVIDIA machine, install the CUDA-enabled PyTorch wheel for your driver before installing the remaining requirements. Use the CPU build for CPU-only development.

```powershell
py -m venv .venv
$potnetPython = '.\.venv\Scripts\python.exe'
& $potnetPython -m pip install -r requirements.txt -r 3D-reconstruction/requirements-fan.txt
& $potnetPython -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

In each session, set paths and choose a unique run name.

```powershell
$potnetPython = '.\.venv\Scripts\python.exe'
$env:PYTHONPATH = (Resolve-Path '3D-reconstruction').Path
$dataRoot = 'potmix-dataset/pothole-mix'
$checkpoint = 'checkpoints/potnet_potmix256.pt'
$inferenceConfig = 'configs/potnet_potmix256_inference.json'
$device = 'cuda'
$run = "runs/potnet_$(Get-Date -Format yyyyMMdd_HHmmss_fff)"
New-Item -ItemType Directory -Path $run | Out-Null
```

Set `$device = 'cpu'` to run on CPU. Each child output folder in the examples must be fresh.

## Test

```powershell
& $potnetPython -m pytest -q -ra
& $potnetPython -m pothole3d validate-geometry --output "$run/synthetic_geometry.json"
& $potnetPython -m scripts.check_segmentation --data-root $dataRoot --dropout-after-conv3 0.2 --dropout-after-conv5 0.3 --preview "$run/loader_preview.png"
```

The real-pair checker writes an annotation preview and exercises a forward and backward pass. Use the field validation inputs in the [3D guide](3D-reconstruction/README.md) when calibrated stereo and independently measured dimensions are available.

```powershell
$env:POTNET_PHASE2_REAL_FRAME = 'C:/recordings/calibrated_frame.npz'
$env:POTNET_PHASE2_REAL_MEASUREMENTS = 'C:/recordings/measured_dimensions.json'
& $potnetPython -m pytest -q -s 3D-reconstruction/tests/test_potnet_end_to_end.py
```

## Replay the published scores

Use 0.50 by leaving the inference-config argument unset. The input comparison uses the same 180 Pothole-600 validation images and the same 256 × 256 scoring grid for both input sizes.

```powershell
& $potnetPython -m scripts.evaluate_checkpoint --checkpoint $checkpoint --data-root $dataRoot --device $device --validation-only --compare-pothole600-inputs --output "$run/published_verify"
& $potnetPython -m scripts.calibrate_threshold --checkpoint $checkpoint --data-root $dataRoot --device $device --evaluate-test --output "$run/published_threshold"
```

Expect Pothole-600 IoU near **0.5959** at 256 input and **0.4888** at 400 input. Threshold calibration checks the saved 0.50 validation counts exactly. When comparing across hardware, reuse the matching validation cache if small numerical differences affect the count check. Pass it with `--validation-cache PATH`. The cache must match the validation IDs and checkpoint digest.

## Training

First verify the model can learn a tiny positive/negative subset.

```powershell
& $potnetPython -m scripts.train_segmentation --mode overfit --data-root $dataRoot --device cpu --height 64 --width 64 --dropout-after-conv3 0 --dropout-after-conv5 0 --output "$run/overfit"
```

For the full published recipe, train first, recalibrate BatchNorm, then select and freeze a cutoff on validation before scoring the official test set.

```powershell
$trainArgs = @(
    '--mode', 'train', '--device', $device, '--data-root', $dataRoot,
    '--output', "$run/train",
    '--decoder-mode', 'residual', '--decoder-channels', '128', '96', '64', '48', '32', '16',
    '--height', '256', '--width', '256', '--batch-size', '4',
    '--dropout-after-conv3', '0.2', '--dropout-after-conv5', '0.3',
    '--lr', '0.001', '--dice-weight', '1', '--dice-reduction', 'positive-image',
    '--boost-positive-source', 'cracks-and-potholes-in-road',
    '--repeat-negative-ids-file', 'configs/potnet_potmix256_hard_negatives.txt',
    '--seed', '0', '--threads', '2', '--workers', '2', '--epochs', '20'
)
& $potnetPython -m scripts.train_segmentation @trainArgs
if ($LASTEXITCODE -ne 0) { throw 'Training failed.' }
& $potnetPython -m scripts.calibrate_batchnorm --checkpoint "$run/train/best.pt" --data-root $dataRoot --device $device --output "$run/batchnorm"
if ($LASTEXITCODE -ne 0) { throw 'BatchNorm calibration failed.' }
& $potnetPython -m scripts.calibrate_threshold --checkpoint "$run/batchnorm/calibrated.pt" --record-baseline --data-root $dataRoot --device $device --evaluate-test --output "$run/threshold"
```

Use the resulting calibrated checkpoint with the new `inference.json`. Compare scores before selecting experimental weights. See the [training workflow](training/README.md).

## Saved stereo and synthetic demo

```powershell
& $potnetPython -m pothole3d make-demo --photo --output "$run/demo_input"
& $potnetPython -m pothole3d run --input "$run/demo_input/photo_with_synthetic_depth.npz" --mask both --checkpoint $checkpoint --inference-config $inferenceConfig --device $device --output "$run/demo"
```

The photo comes from Pothole-600 validation frame 0169. Its depth is simulated. Use `make-demo` without `--photo` for fully synthetic inputs. For calibrated data, replace `--input` with your saved NPZ file or folder. Use `--mask both` when it includes aligned labels.

## Fan stereo

Set the dataset root to the directory containing `dataset1`, `dataset2` and `dataset3`. The author archive is several gigabytes.

```powershell
$fanRevision = 'a6cc8e7354da4503b0ee03d15058df131a645195'
$fanRoot = "fan2019_data/stereo_pothole_datasets-$fanRevision"
# If needed, download and extract the pinned author release.
if (-not (Test-Path "$fanRoot/dataset1")) {
    New-Item -ItemType Directory -Force -Path fan2019_data | Out-Null
    $fanArchive = "$run/fan2019.zip"
    curl.exe --fail --location --output $fanArchive "https://codeload.github.com/ruirangerfan/stereo_pothole_datasets/zip/$fanRevision"
    if ($LASTEXITCODE -ne 0) { throw 'Fan download failed.' }
    & $potnetPython -m zipfile -e $fanArchive fan2019_data
}
& $potnetPython -m pothole3d fan-evaluate --data-root $fanRoot --frame dataset1/01 --device $device --output "$run/fan_smoke"
& $potnetPython -m pothole3d fan-evaluate --data-root $fanRoot --potmix-root $dataRoot --device $device --output "$run/fan_published"
```

The Fan evaluator compares the frozen cutoff with 0.50, measures labeled and predicted masks with the same stereo points, and exports CSVs, JSON and figures. The second command includes all frames and audits possible PotMix overlap. Add `--no-figures` for a faster replay.

### Three-checkpoint Fan comparison

Use the full evidence ZIP for the two experimental weights. Calibrate both on PotMix and keep the configs bound to their own weights.

```powershell
& $potnetPython -m zipfile -e "$env:USERPROFILE/Downloads/pothole_codex_handoff_full.zip" "$run/transfer"
$evidence = "$run/transfer/pothole_codex_handoff/evidence/rtx4090"
& $potnetPython -m scripts.calibrate_threshold --checkpoint "$evidence/training/best.pt" --baseline "$evidence/new_checkpoint_metrics.json" --validation-cache "$evidence/validation_cache.npz" --data-root $dataRoot --device $device --evaluate-test --output "$run/epoch53"
& $potnetPython -m scripts.calibrate_threshold --checkpoint "$evidence/training/best_source.pt" --record-baseline --data-root $dataRoot --device $device --evaluate-test --output "$run/epoch41"
& $potnetPython -m pothole3d fan-evaluate --data-root $fanRoot --potmix-root $dataRoot --device $device `
  --model published $checkpoint $inferenceConfig `
  --model epoch53 "$evidence/training/best.pt" "$run/epoch53/inference.json" `
  --model epoch41 "$evidence/training/best_source.pt" "$run/epoch41/inference.json" `
  --output "$run/fan_comparison"
```

## ZED SVO and live camera

Install the SDK and its compatible Python binding for the selected interpreter. Replace the example recording path. Start with the existing depth-plus-intrinsics route. Add `--xyz` to use SDK point clouds.

```powershell
& $potnetPython -m pothole3d run --svo 'C:/recordings/road.svo2' --start 0 --limit 30 --device $device --output "$run/zed_svo"
& $potnetPython -m pothole3d run --live --limit 30 --device $device --output "$run/zed_live"
```

Both commands default to 0.73. To compare 0.50 on the same recording, copy the config while keeping its checkpoint hash, then pass the copy explicitly.

```powershell
$config = Get-Content -LiteralPath $inferenceConfig -Raw | ConvertFrom-Json
$config.threshold = 0.50
$config | ConvertTo-Json | Set-Content -LiteralPath "$run/threshold_050.json" -Encoding utf8NoBOM
& $potnetPython -m pothole3d run --svo 'C:/recordings/road.svo2' --start 0 --limit 30 --checkpoint $checkpoint --inference-config "$run/threshold_050.json" --device $device --output "$run/zed_svo_050"
```

Use `--no-figures` when timing replay. Use `--vehicle-from-camera PATH` or `--world-from-tracking PATH` when the corresponding measured transforms are available. For saved-frame stage timings, use `pothole3d benchmark --input FRAME.npz --device cuda --output NEW.json`.

For controlled geometry or severity experiments, save an override file. These example values match the defaults. Omitted fields retain their defaults.

```powershell
@{
    geometry = @{ min_depth_fraction = 0.60; max_confidence = 50 }
    severity = @{ low_boundary_m = 0.02; high_boundary_m = 0.05 }
} | ConvertTo-Json | Set-Content -LiteralPath "$run/settings.json" -Encoding utf8NoBOM
& $potnetPython -m pothole3d run --input "$run/demo_input/photo_with_synthetic_depth.npz" --settings "$run/settings.json" --device $device --output "$run/override_demo"
```
