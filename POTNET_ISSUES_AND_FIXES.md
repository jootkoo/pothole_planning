# PotNet issues and fixes

The residual decoder addressed a broken gradient path observed in earlier PotNet training. Its best 20-epoch checkpoint reached **0.3624 foreground IoU, 0.5410 precision, and 0.5233 recall** on all 496 validation images at threshold 0.5. Those results clear the provisional aggregate milestones. The main accuracy gap is the `cracks-and-potholes-in-road` source, where validation recall is 0.0126.

## Checkout and handoff

| Issue | Resolution |
| --- | --- |
| The PotNet workspace was empty, and Git initially found an unrelated parent repository. | Verified that `feature_extractor` on `jootkoo/pothole_planning` pointed to `571dff168c305968ebf00c69df5da9fe1de780a8`. Checked out that revision directly with detached HEAD to honor the request to use the existing branch and avoid creating branch refs. |
| The branch contained the earlier implementation. Later diagnostics and reports were in the handoff archive, which omitted datasets and checkpoint weights. | Used `PotNet_RTX3050_Handoff_Evidence.zip` and `Codex_RTX3050_Handoff_Prompt.txt` as historical reference. Preserved the branch source and acquired the original dataset separately. |
| The handoff proposed a separate decoder experiment implementation. | Followed the in-place request by adding a residual mode to the existing `PotNetDecoder`. The encoder, legacy decoder, dataset loader, and training objective are preserved. |
| The sandbox blocked outbound DNS for GitHub, PyTorch, and Mendeley. | Used approved network requests for the checkout, CUDA wheel, and official data archive. Verified the Git revision and archive hash. |

## Data and measurement checks

- **Segmentation settings needed a clear source.** The paper describes a classifier. The existing encoder follows its seven convolutions and six pools, including 150 output channels in convolution 5 as documented in [the paper comparison](PAPER_EXACT_VS_ASSUMED.md). The segmentation decoder, 256×256 input, batch size 4, dropout, and BCE plus soft Dice are project choices.
- **Cracks are easy to count as potholes by mistake.** The [existing loader](data/potmix.py) maps red to pothole foreground and green cracks and black to background. It rejects unexpected mask colors, pairs images and masks by source and stem, preserves their stored orientation, and uses bilinear resize for RGB and nearest-neighbor resize for labels. The historical pairing, alignment, shape, and label audits passed. The native-to-256-to-native mask-only IoU was 0.9746, and every positive image retained some foreground at 256. That check measures label resampling.
- **The dataset location differed from the original default.** The official Pothole Mix V2 archive extracted to `potmix-dataset/pothole-mix`. The runner passes that path explicitly. The archive `pothole-mix-v1.0-20220526.zip` matched the published SHA-256 `7b95ff42fcd00db1136bb6e1f8b81a9d436e489409655cdfff698fd5b988d74e`. The project uses the original 3,340 training and 496 validation images. The 504-image test split stays reserved. `pothole600` is a source within Pothole Mix. [Pothole Mix V2](https://data.mendeley.com/datasets/kfth5g2xk3/2)
- **Some earlier outputs were easy to misread.** White predicted masks mean foreground. An earlier short-trial checkpoint recorded full-split counts for a subset of 128 training and 70 validation images. The handoff records that the metadata was corrected and that later diagnostics evaluated all 496 validation images. Current summaries record the actual counts and whether the test split was used.
- **Imbalance made raw recall misleading.** Potholes occupy 0.856% of training pixels and 1.602% of validation pixels. An all-foreground prediction reaches 100% recall and 0.0160 validation IoU. The current reports use global foreground confusion counts, IoU, Dice, precision, recall, and false positives on negative images. Empty foreground unions have undefined IoU.
- **Poor IoU prompted implementation checks.** Target dimensions, loss arithmetic, optimizer registration, and global metric accumulation passed the earlier checks. The original optimizer held all 46 parameter tensors. Later tests probed trained gradients because a finite gradient can still be zero.

## Earlier training failure

| Observation in the handoff evidence | Decision |
| --- | --- |
| The original RTX 4090 baseline reached 0.0338 validation IoU at its best epoch and 0.0067 at epoch 20. On trained-state probes, decoder stages 2 and 5 had fully inactive ReLUs, encoder convolution weight gradients 2 through 7 were zero, and 37 of 46 parameter tensors were identical between epochs 19 and 20. Convolution 1 and the prediction head still received gradients. | Inspect gradients in trained checkpoints to locate where the learning signal stops. The initiating cause of the inactive activations remains open. |
| A matched LeakyReLU trial improved deep gradients, while both activation variants had zero IoU at threshold 0.5 after 200 updates. | Retain ReLU and give the coarse features a route around the refinement branch. |
| Class-weighted BCE reached 0.0223 best validation IoU. At the fifth epoch it predicted pothole on 99.52% of validation pixels. Stage 5 was fully inactive on the fixed probe, and encoder convolution gradients 2 through 7 were zero on that probe at epochs 2 through 5. Gradients on the output logits were still present. | Keep the original BCE plus soft Dice objective for the residual experiment and give the gradient a route past the inactive refinement. Measure precision, recall, and predicted area together. The archived weighted checkpoints are required for further input-sensitivity or fine threshold diagnostics on that historical run. |
| A four-image check fit the earlier model well at 64×64 with dropout disabled, while full-data masks remained poor. | Use the four-image experiment as a learning check. Use all 496 validation images and report source-level metrics to measure generalization. |

## Decoder and training changes

1. Each of the six residual stages projects the coarse decoder features and encoder skip with learned `1×1` convolutions. It bilinearly resizes the coarse features to the skip's actual spatial dimensions and adds them. This also preserves alignment for odd image sizes.
2. A `3×3` convolution, GroupNorm, ReLU, and a second `3×3` convolution produce a correction. The stage returns `fused + refine(fused)`. The `fused` term gives activations and gradients a path past the refinement ReLU when it is inactive. The decoder now has 697,777 trainable parameters in residual mode, down from 1,181,873 in legacy mode.
3. The [existing trainer](scripts/train_segmentation.py) selects the new implementation via `--decoder-mode residual` and records that mode in new checkpoint metadata. Legacy mode remains the default and retains its original weight keys and model configuration format. The seven encoder convolutions stay trainable. The model returns raw pixel logits for BCE plus soft Dice.
4. Tests cover odd-sized raw logits, each of the six skip connections, gradient flow with refinement ReLUs deliberately disabled, and checkpoint reload. The [decoder source](models/potnet_decoder.py) and [model documentation](models/README.md) describe the stage design.

## Windows and RTX 3050 setup

| Issue | Resolution |
| --- | --- |
| The `python` command initially resolved to an unusable Windows Store alias. The RTX 3050 environment lacked PyTorch. | Used the installed Python 3.14.6 runtime to create the workspace `.venv` and installed PyTorch `2.14.1+cu130` plus the project requirements. CUDA detected the 8 GiB RTX 3050 with NVIDIA driver 610.74. The PyTorch CUDA runtime was 13.0. |
| Virtual environment setup initially failed during `ensurepip`. The environment could run by explicit Python path after dependencies were installed, but its activation scripts were missing. | Installed dependencies into `.venv` using the base Python's pip, then restored the standard activation scripts with Python's `venv` builder. PowerShell activation resolved Python to `.venv`, imported the CUDA build of PyTorch, and returned `True` for `torch.cuda.is_available()`. |
| Pytest's default temporary directory blocked fixture writes under the sandbox. | Used a workspace `--basetemp=.pytest_cache/rtx3050_base`. All 65 tests passed, including the CUDA regression. |
| The target batch and resolution needed a memory and gradient check on the new GPU. | Three synthetic CUDA updates at batch 4 and 256×256 peaked at 1.26 GiB allocated and 1.44 GiB reserved. Every weight tensor received a finite, nonzero gradient on each update. Reloaded logits matched exactly. Training used FP32 tensors and cuDNN's default TF32 convolution precision, with AMP disabled. |
| Reproducing training and the checkpoint audit required separate commands and output paths. | The [PowerShell runner](scripts/train_residual_rtx3050.ps1) uses the installed `.venv`, creates a new timestamped output path, trains with CUDA, and audits `best.pt`. A one-epoch synthetic run verified the complete runner, including a path with spaces. The audit helper is source code that needs to be included in Git with the runner. The rest of `reports/`, the dataset, environment, runs, and weights remain local under the ignore rules. |

To activate the verified environment and launch a fresh full run from the project root, use PowerShell.

```powershell
. .\.venv\Scripts\Activate.ps1
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
.\scripts\train_residual_rtx3050.ps1 -Epochs 20
```

The full experiment used the official train and validation splits, batch 4, 256×256 RGB, Adam at 0.001, BCE plus soft Dice, dropout 0.2 and 0.3, seed 0, and two loader workers.

## Results after the fix

- **Four-image real-data check.** At update 120 the residual model reached 0.9610 IoU, with both positive images above 0.90 IoU and zero predicted foreground on the two crack-only negatives. This measured fitting on selected training examples.
- **Five-epoch run.** The best checkpoint reached 0.2815 validation IoU, 0.5811 precision, and 0.3531 recall. Recall fell below the provisional 0.40 goal. The four-image backward probe showed nonzero gradients in all seven encoder convolutions after reload. Replacing, scrambling, and blanking the images changed the output logits.
- **Separate 20-epoch run.** Epoch 20 had the best validation metrics. Its learning curve differed from the shorter run despite the same recorded seed, so the two runs are reported separately. The checkpoint audit reproduced the full validation confusion counts. All seven encoder convolutions had nonzero gradients on the reloaded checkpoint probe. The last convolution's gradient L2 norm was 0.2607.

| Split, epoch 20 at threshold 0.5 | Images | Foreground IoU | Dice | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 3,340 | 0.3373 | 0.5044 | 0.5210 | 0.4888 |
| Validation | 496 | 0.3624 | 0.5320 | 0.5410 | 0.5233 |

The false-positive pixel rate on the 208 negative validation images was 0.363%, with any false positives in 32 images. The run meets the provisional aggregate milestones of 0.25 IoU, 0.40 precision, 0.40 recall, and at most 1% false-positive pixels on negatives. The test split remains reserved for evaluation after model and threshold selection.

The local run directories are `runs/residual_overfit_256`, `runs/residual_full_256`, and `runs/residual_full_256_20261125_102630_040`. The 20-epoch directory contains the learning curve, best and final checkpoints, per-source and per-image audit, and mask previews.

## Remaining accuracy issue and next experiment

The 20-epoch checkpoint reached 0.5237 IoU on `pothole600` and 0.0112 on `cracks-and-potholes-in-road`. Five of 106 positive validation images from the latter had any true-positive pixels. That source accounted for 166,526 of 248,217 missed validation pothole pixels, or 67%. Its training recall was also low at 0.1288, and misses persisted on larger masks. A coarse threshold scan using the stored score histograms gained about 0.005 overall IoU while reducing recall.

The next experiment is a validation comparison between whole-image inference and overlapping crops from the original-resolution images, using the same checkpoint. This measures whether retaining more image detail helps that source while keeping the model fixed. If crops improve the weak-source results, test them as a training change alongside full images and crack-only negatives. Compare per-source IoU, recall, and negative-image false positives against the 20-epoch checkpoint.
