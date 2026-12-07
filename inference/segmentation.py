"""Load the frozen RGB checkpoint and apply its separately calibrated cutoff."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch
from torch.nn.functional import interpolate

from data.potmix import rgb_tensor
from models import PotNetSegmentation


BASELINE_THRESHOLD = 0.50
RESTORATION = "bilinear_probabilities_align_corners_false"


def check_threshold(threshold):
    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool) or not 0 < threshold < 1:
        raise ValueError("The probability threshold must be between 0 and 1.")


def checkpoint_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class InferenceConfig:
    threshold: float
    input_size: tuple[int, int]
    checkpoint_sha256: str

    @classmethod
    def load(cls, path):
        config = json.loads(Path(path).read_text(encoding="utf-8"))
        check_threshold(config["threshold"])
        if config["restoration"] != RESTORATION:
            raise ValueError("Unsupported mask restoration method.")
        size = tuple(config["input_size"])
        if len(size) != 2 or any(type(dim) is not int or dim < 64 for dim in size):
            raise ValueError("The inference input size must be [height, width], both at least 64.")
        return cls(config["threshold"], size, config["checkpoint_sha256"])

    def verify(self, checkpoint, run_config):
        # A calibrated cutoff applies to the exact weights and input size used during evaluation.
        if self.checkpoint_sha256 != checkpoint_sha256(checkpoint):
            raise ValueError("The inference config was calibrated for a different checkpoint.")
        if self.input_size != (run_config["height"], run_config["width"]):
            raise ValueError("The inference config and checkpoint input sizes differ.")


def load_checkpoint_model(checkpoint, device):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    # Rebuild the saved architecture before loading its tensors and enabling inference mode.
    model = PotNetSegmentation(**payload["model_config"])
    model.load_state_dict(payload["model_state"], strict=True)
    metadata = {key: payload[key] for key in ("model_config", "run_config", "position")}
    return model.to(device).eval(), metadata


@torch.inference_mode()
def infer_probabilities(model, images, device):
    logits = model(images.to(device, non_blocking=True))
    expected = (len(images), 1, *images.shape[-2:])
    if logits.shape != expected:
        raise ValueError(f"Expected aligned logits of shape {expected}, got {tuple(logits.shape)}.")
    if not torch.isfinite(logits).all():
        raise FloatingPointError("The segmentation model produced non-finite logits.")
    return logits.float().sigmoid()


def restore_probabilities(probabilities, image_size):
    """Map one HW probability map back to the rectified RGB/depth pixel grid."""
    if probabilities.ndim != 2:
        raise ValueError("Expected one height-by-width probability map.")
    if probabilities.shape == image_size:
        return probabilities
    return interpolate(
        probabilities[None, None], size=image_size, mode="bilinear", align_corners=False,
    )[0, 0]


def binary_mask(probabilities, threshold):
    check_threshold(threshold)
    return probabilities >= threshold


def segment_rgb(model, image, config, device):
    """Return probabilities and the binary mask in the original RGB coordinates."""
    tensor = rgb_tensor(image, config.input_size).unsqueeze(0)
    scores = infer_probabilities(model, tensor, device)[0, 0].cpu()
    restored = restore_probabilities(scores, (image.height, image.width))
    return restored, binary_mask(restored, config.threshold)
