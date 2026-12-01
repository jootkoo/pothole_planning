"""Reuse the parent project's checkpoint, preprocessing and geometry helpers."""

from pathlib import Path
import sys


POTNET_ROOT = Path(__file__).resolve().parents[2]
if str(POTNET_ROOT) not in sys.path:
    sys.path.insert(0, str(POTNET_ROOT))

from data.potmix import rgb_tensor
from inference.reconstruction import Intrinsics, camera_transform, components, world_points
from inference.segmentation import (
    InferenceConfig, binary_mask, infer_probabilities, load_checkpoint_model, restore_probabilities,
)


CHECKPOINT = POTNET_ROOT / "checkpoints/potnet_potmix256.pt"
INFERENCE_CONFIG = POTNET_ROOT / "configs/potnet_potmix256_inference.json"
