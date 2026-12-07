"""Predict on left RGB and restore probabilities before applying the cutoff."""

from time import perf_counter

import numpy as np
from PIL import Image
import torch

from ._potnet import (
    CHECKPOINT, INFERENCE_CONFIG, InferenceConfig, binary_mask, infer_probabilities,
    load_checkpoint_model, restore_probabilities, rgb_tensor,
)


class PotNet:
    def __init__(self, checkpoint=CHECKPOINT, config=INFERENCE_CONFIG, *, device="cpu"):
        self.device = torch.device(device)
        self.config = InferenceConfig.load(config)
        self.model, metadata = load_checkpoint_model(checkpoint, self.device)
        self.config.verify(checkpoint, metadata["run_config"])
        torch.set_num_threads(metadata["run_config"]["threads"])

    def preprocess(self, rgb):
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("PotNet expects a left RGB uint8 image of shape H×W×3.")
        return rgb_tensor(Image.fromarray(rgb), self.config.input_size).unsqueeze(0)

    def predict_probabilities(self, rgb):
        start = perf_counter()
        inputs = self.preprocess(rgb)
        preprocessed = perf_counter()
        probabilities = infer_probabilities(self.model, inputs, self.device)[0, 0].cpu()
        inferred = perf_counter()
        # Keep the training-grid probabilities for metrics and restore a copy for stereo alignment.
        restored = restore_probabilities(probabilities, rgb.shape[:2])
        finished = perf_counter()
        return probabilities, restored, {
            "preprocessing_ms": (preprocessed - start) * 1000,
            "inference_ms": (inferred - preprocessed) * 1000,
            "restoration_ms": (finished - inferred) * 1000,
        }

    def predict(self, rgb):
        _, restored, timing = self.predict_probabilities(rgb)
        started = perf_counter()
        mask = binary_mask(restored, self.config.threshold)
        timing["restoration_ms"] += (perf_counter() - started) * 1000
        return mask.numpy(), restored.numpy(), timing
