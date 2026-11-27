# PotNet encoder and project segmentation decoder

`potnet_encoder.py` is the existing paper-based encoder.
`potnet_decoder.py` adds `PotNetDecoder` and the complete
`PotNetSegmentation` model. All weights start from scratch.

The decoder source begins with the requested triple-single-quoted explanation
and now has beginner comments throughout. The [training guide](../training/README.md)
covers real weight updates, checkpoints, the completed four-image diagnostic,
and desktop CUDA setup.

## Legacy decoder

The decoder is **our baseline design**, not part of the PotNet paper.
The encoder's seven convolutions, six pools, operation order, and feature
interface are preserved.

Each decoder stage bilinearly upsamples to the actual skip map dimensions
(`align_corners=False`), concatenates channels, and applies two bias-enabled
3×3 convolutions with padding 1, each followed by ReLU.

| Stage | Encoder skip | Nominal stride | Default decoder channels |
| --- | --- | ---: | ---: |
| 1 | `conv7` | 32 | 128 |
| 2 | `conv5` | 16 | 96 |
| 3 | `conv4` | 8 | 64 |
| 4 | `conv3` | 4 | 48 |
| 5 | `conv2` | 2 | 32 |
| 6 | `conv1` | 1 | 16 |

The starting tensor is the final encoder output at stride64. Conv6 already
feeds conv7 and shares its size; it is not an extra upsampling scale.
A final 1×1 convolution returns one channel of **raw logits**, `(N,1,H,W)`.
Actual skip dimensions ensure alignment for odd or rectangular inputs.

Widths are configurable with a six-element `decoder_channels` tuple.
No BN, dropout, attention, or residual blocks are added in the decoder.
PyTorch defaults initialize all modules. These are project choices requiring
evaluation, not paper-reported settings or demonstrated improvements.

## Residual decoder

The handoff's five-epoch weighted-loss run measured an inactive stage 5 ReLU
and zero gradients in encoder convolutions 2 through 7 on the fixed training
probe. The residual decoder gives deep features a route around the refinement
ReLU at every scale. It uses the same skip maps, output widths, and interpolation
as the legacy decoder.

- A learned 1×1 projection maps the coarse tensor to the stage width before
  bilinear resizing. A separate 1×1 projection maps the encoder skip to the same
  width. The decoder adds the two tensors elementwise, avoiding a wide
  concatenation at image resolution. This adapts the top-down and lateral
  fusion in [Feature Pyramid Networks](https://arxiv.org/abs/1612.03144).
- Two 3×3 convolutions learn a correction to the fused tensor. GroupNorm and
  ReLU sit between them, and the decoder adds the correction to the fused
  tensor without an activation after the addition. The identity route within
  each refinement follows [Identity Mappings in Deep Residual Networks](https://arxiv.org/abs/1603.05027).
  [Group Normalization](https://arxiv.org/abs/1803.08494) explains the choice of
  normalization independent of batch size. Up to eight channel groups are
  used, chosen by the greatest common divisor of eight and the stage width.

Use `decoder_mode="residual"` when constructing `PotNetSegmentation`, or pass
`--decoder-mode residual` to the existing trainer. Residual checkpoints record
that choice in `model_config`. Earlier `feature_extractor` checkpoints load
into the legacy decoder through the same
`PotNetSegmentation(**checkpoint["model_config"])` constructor. All layers use
PyTorch's fresh initialization for a new run.

The production-size, four-image learning check uses training samples only.
Run it from the project root with the official Pothole Mix dataset present.
Set `--data-root` to the directory containing the split folders.

```powershell
.\.venv\Scripts\python.exe -m scripts.train_segmentation --mode overfit --decoder-mode residual --device cuda --data-root potmix-dataset/pothole-mix --height 256 --width 256 --batch-size 4 --dropout-after-conv3 0.2 --dropout-after-conv5 0.3 --lr 0.001 --seed 0 --steps 400 --output runs/residual_overfit_256
```

## Use the complete model

```python
import torch
from models import PotNetSegmentation

# Explicit experiment choices, not dropout rates reported in the paper.
model = PotNetSegmentation(dropout_after_conv3=0.2, dropout_after_conv5=0.3)
images = torch.randn(1, 3, 128, 128)
targets = torch.zeros(1, 1, 128, 128)
logits = model(images)
loss = torch.nn.BCEWithLogitsLoss()(logits, targets)
loss.backward()  # Gradients reach the encoder and decoder.
```

For later inference, use `model.eval()`, disable gradient tracking, and apply
sigmoid to the logits to obtain probabilities, then a chosen threshold for a
mask. Do not apply sigmoid before `BCEWithLogitsLoss`. Predictions need a
trained model to be useful.

## Verify the baseline

From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.check_segmentation --dropout-after-conv3 0.2 --dropout-after-conv5 0.3
```

The real-pair checker defaults to 128×128, batch1, two CPU threads and seed0.
Override `--data-root`, `--height`, `--width`, `--batch-size`, `--threads`,
`--seed`, or `--preview` as needed; both dropout arguments are required.
It prints split counts, shapes, and a BCE sanity-check loss and verifies
finite gradients for every parameter. It performs no optimizer update,
checkpoint saving, training epoch, or accuracy evaluation.

The first run passed **50 tests**. A real training pair produced
`(1,1,128,128)` logits with finite loss and gradients. This verifies the
implementation, not segmentation quality.

See [data/README.md](../data/README.md) for labeling/loading and
[PAPER_EXACT_VS_ASSUMED.md](../PAPER_EXACT_VS_ASSUMED.md) for encoder provenance.
Training, checkpoints, pixel metrics, and the small-subset overfit check are
now implemented. The four-image diagnostic reached IoU0.918848 at update160;
this is memorization, not held-out performance. See the training guide for
commands and artifacts. Full training is planned for the desktop after its
graphics card and CUDA availability have been checked.
