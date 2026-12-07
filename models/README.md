# PotNet model architecture

`PotNetSegmentation` connects a seven-block RGB encoder to a six-stage decoder. The encoder extracts features at several spatial scales. The decoder combines the deepest features with earlier, higher-resolution features and produces one pothole score per pixel. The published checkpoint uses the **residual decoder**.

Use the [main workflow](../README.md#workflow) for training and stereo integration and the [runbook](../RUNBOOK.md) for runnable commands.

## Input and output

PyTorch tensors use **`(N, C, H, W)`** order, where `N` is the number of images, `C` is channels and `H × W` is the pixel grid. A feature map is a grid of learned responses. One map occupies one channel.

| Point in the pipeline | Shape for a batch of `N` images | What the tensor holds |
| --- | --- | --- |
| Preprocessed image | `(N, 3, 256, 256)` | RGB pixels converted to float32 and divided by 255 |
| Deepest encoder feature | `(N, 100, 4, 4)` | Features after all six max pools |
| Final decoder feature | `(N, 16, 256, 256)` | Full-resolution features before the prediction head |
| Model output | `(N, 1, 256, 256)` | Raw scores called logits |
| Mask for one stereo frame | `(H_native, W_native)` | Boolean decisions on the original rectified left image |

The data or inference layer converts the image to RGB, resizes it bilinearly and scales the values to **0–1** before calling the model. Training also provides a label tensor of shape `(N, 1, 256, 256)`. It uses nearest-neighbor resizing for the labels. The saved checkpoint expects **256 × 256**. The original left image and its stereo measurements keep their native dimensions. [Preprocessing and dataset loader](../data/potmix.py)

## Encoder

The encoder follows the PotNet paper's seven convolution blocks and six pooling operations. The project uses those features for a segmentation decoder. The paper's classifier and the adopted numerical settings are documented in the [paper reproduction notes](../PAPER_EXACT_VS_ASSUMED.md).

### Operations inside a block

1. **Convolution.** Each learned filter combines nearby values across the input channels to produce one output channel. The convolution uses stride 1 and a trainable bias. A 5 × 5 filter uses padding 2, and a 3 × 3 filter uses padding 1, so the grid stays the same size through convolution.
2. **ReLU, then optional BatchNorm.** ReLU sets negative activations to zero. Conv4, Conv5 and Conv6 then apply BatchNorm, with default epsilon `1e-5` and momentum `0.1`. In evaluation mode those layers use their stored running statistics with the learned channel scale and offset.
3. **Save the skip.** The feature map after ReLU and any BatchNorm is saved for the decoder before the block reduces its resolution.
4. **Pool and apply any training dropout.** A 2 × 2 max pool with stride 2 keeps the strongest response in each window and halves the grid. Conv6 retains its grid. Blocks 3 and 5 apply elementwise dropout after pooling during training, at **0.20** and **0.30** respectively. [Encoder implementation](potnet_encoder.py)

### Layer dimensions

The grid shown under **Skip** is the resolution saved before pooling. **Next block** shows the size of the feature passed forward, including the final output size on the last row.

| Block | Channels in → out | Kernel | BatchNorm | Skip grid | Next block grid | Training dropout after pool |
| --- | --- | --- | --- | --- | --- | --- |
| Conv1 | 3 → 250 | 5 × 5 | — | 256 × 256 | 128 × 128 | — |
| Conv2 | 250 → 250 | 5 × 5 | — | 128 × 128 | 64 × 64 | — |
| Conv3 | 250 → 200 | 5 × 5 | — | 64 × 64 | 32 × 32 | 0.20 |
| Conv4 | 200 → 200 | 3 × 3 | Yes | 32 × 32 | 16 × 16 | — |
| Conv5 | 200 → 150 | 3 × 3 | Yes | 16 × 16 | 8 × 8 | 0.30 |
| Conv6 | 150 → 150 | 3 × 3 | Yes | 8 × 8 | 8 × 8 | — |
| Conv7 | 150 → 100 | 3 × 3 | — | 8 × 8 | 4 × 4 | — |

The first blocks retain more detail about image position. Later blocks work on a coarser grid and combine information from a larger area of the image. The encoder returns `PotNetFeatures` when called with `return_features=True`. Its `output` is the final pooled tensor, `blocks` holds outputs after each complete block, and `skips` holds the pre-pool maps keyed by `conv1` through `conv7`. During training these maps stay attached to autograd, so the segmentation loss can update the encoder through both the deepest path and the skip connections.

The layer interface supports rectangular inputs with both sides at least 64 pixels. Six max pools give a final grid of `H // 64` by `W // 64`. Use the input dimensions stored in the checkpoint's config for a calibrated inference run.

## Decoder

The decoder starts with `(N, 100, 4, 4)`. Each stage receives the previous decoder map and a saved encoder map. It aligns the decoder to the skip's exact dimensions, which also handles pooling on odd-sized inputs. Conv6 already feeds Conv7 at the same resolution. The 8 × 8 skip comes from Conv7.

| Stage | Decoder input channels | Encoder skip | Skip channels | Output channel count and grid |
| --- | ---: | --- | ---: | --- |
| 1 | 100 | Conv7 | 100 | 128 at 8 × 8 |
| 2 | 128 | Conv5 | 150 | 96 at 16 × 16 |
| 3 | 96 | Conv4 | 200 | 64 at 32 × 32 |
| 4 | 64 | Conv3 | 200 | 48 at 64 × 64 |
| 5 | 48 | Conv2 | 250 | 32 at 128 × 128 |
| 6 | 32 | Conv1 | 250 | 16 at 256 × 256 |

### How one residual stage combines its inputs

```mermaid
flowchart LR
    Deep["Decoder input"] --> Proj["1 x 1 projection"]
    Proj --> Resize["Bilinear resize to the skip grid"]
    Skip["Encoder skip"] --> SkipProj["1 x 1 projection"]
    Resize --> Fused["Add the aligned maps"]
    SkipProj --> Fused
    Fused --> Refine["3 x 3 convolution, GroupNorm, ReLU, 3 x 3 convolution"]
    Fused --> Out["Add the correction to the fused map"]
    Refine --> Out
```

Both 1 × 1 convolutions change the channel count while preserving the grid of their input. The decoder projection runs at its smaller input size before resizing. The two aligned tensors then have the same shape and are added element by element. A correction branch uses two 3 × 3 convolutions, with GroupNorm and ReLU between them. The output is `fused + correction(fused)`. This direct addition gives features and gradients a route through the stage even when a refinement ReLU is inactive.

GroupNorm divides the stage channels into groups and normalizes within each example. The code uses `gcd(8, output_channels)` groups, which gives eight at each published width. The correction convolutions preserve the grid. For example, stage 1 projects the `100 × 4 × 4` decoder map and the `100 × 8 × 8` Conv7 skip to 128 channels. The decoder map is resized to 8 × 8, then fusion and refinement both operate on **128 × 8 × 8**. [Decoder implementation](potnet_decoder.py)

The design draws on lateral fusion from [Feature Pyramid Networks](https://arxiv.org/abs/1612.03144), an identity path from [Identity Mappings in Deep Residual Networks](https://arxiv.org/abs/1603.05027), and per-example [Group Normalization](https://arxiv.org/abs/1803.08494).

### Legacy checkpoints

The checkpoint's saved `model_config` determines how to build its model. The published residual checkpoint uses the six stages above and a single final head. Earlier checkpoints use `decoder_mode="legacy"`. Each legacy stage upsamples the decoder map, stacks it with the saved encoder map along the channel axis and applies two 3 × 3 convolution and ReLU pairs.

The published network has **3,801,050 trainable encoder parameters** and **697,777 trainable decoder parameters**, for **4,498,827** total. The count includes the final head in the decoder and counts parameters separately from BatchNorm running buffers.

## From logits to a mask

The final 1 × 1 head combines the stage 6 channels at each position to produce one logit. During training, `BCEWithLogitsLoss` uses these raw values against the binary targets. Dice uses sigmoid probabilities to measure soft overlap. In the published objective it is calculated per image with a labeled pothole and averaged across those images. Both terms contribute gradients to the encoder and decoder. [Training workflow and objective](../training/README.md)

During inference, the checkpoint loader rebuilds the architecture from its metadata, loads its tensors strictly and switches to evaluation mode. The inference config checks the checkpoint's SHA-256, the input height and width and the probability restoration method. The model runs without gradient tracking. The inference layer checks its output shape and that all logits are finite.

1. Apply **sigmoid** to the logits to obtain the 256 × 256 pothole probability grid.
2. Restore the probabilities to the **original image height and width** with bilinear interpolation and `align_corners=False`. If the grids already match, use the existing values.
3. Compare each restored value with the cutoff using **greater than or equal to**. The published config uses **0.73**. This produces the boolean mask the reconstruction code indexes against stereo pixels.

For a 720 × 1280 example, the network input is still 256 × 256. The last step returns a **720 × 1280** mask to match the original frame. On stereo inputs, the mask enters the [shared measurement pipeline](../3D-reconstruction/README.md#how-a-frame-becomes-a-measurement). [Checkpoint and restoration code](../inference/segmentation.py) · [Published inference settings](../configs/potnet_potmix256_inference.json)
