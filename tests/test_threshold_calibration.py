import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from evaluation.thresholds import aggregate, cache_predictions, count_frames, pixel_counts
from inference.segmentation import (
    RESTORATION, InferenceConfig, binary_mask, checkpoint_sha256, infer_probabilities,
    restore_probabilities, segment_rgb,
)


class FixedLogits(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(2.0))
        self.calls = 0

    def forward(self, images):
        self.calls += 1
        return images[:, :1] * self.scale - 1


def test_sigmoid_and_inclusive_probability_cutoffs():
    model = FixedLogits().eval()
    images = torch.tensor([[[[0.0, 0.5, 1.0]]]]).expand(1, 3, 1, 3)
    probabilities = infer_probabilities(model, images, "cpu")
    expected = torch.sigmoid(torch.tensor([-1.0, 0.0, 1.0]))
    torch.testing.assert_close(probabilities[0, 0, 0], expected)
    assert binary_mask(probabilities, 0.50).tolist() == [[[[False, True, True]]]]
    assert binary_mask(probabilities, 0.75).sum() == 0
    assert binary_mask(probabilities, 0.25).sum() == 3
    for invalid in (0, 1, -0.1, float("nan"), True):
        with pytest.raises(ValueError, match="between 0 and 1"):
            binary_mask(probabilities, invalid)


def test_cached_threshold_counts_match_known_confusion_matrix():
    scores = np.array([[0.1, 0.2, 0.5], [0.5, 0.8, 0.9]], dtype=np.float32)
    truth = np.array([[False, True, True], [False, True, False]])
    cutoffs = (0.10, 0.50, 0.90)
    counts = pixel_counts(scores, truth, cutoffs)
    assert counts.tolist() == [[3, 3, 0, 0], [2, 2, 1, 1], [0, 1, 3, 2]]
    assert (np.diff(counts[:, 0] + counts[:, 1]) <= 0).all()
    result = aggregate(counts[1:2], np.array([True]))
    assert result["iou"] == pytest.approx(2 / 5)
    assert result["dice"] == pytest.approx(4 / 7)
    assert result["precision"] == pytest.approx(1 / 2)
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["fpr"] == pytest.approx(2 / 3)
    assert result["fnr"] == pytest.approx(1 / 3)
    assert result["small_recall"] == result["recall"]
    assert result["small_images_detected"] == 0
    with pytest.raises(ValueError, match="matching shapes"):
        pixel_counts(scores, truth[:, :2], cutoffs)


def test_empty_targets_and_pothole_free_image_false_positives():
    scores = np.array([[0.5, 0.1], [0.1, 0.1]], dtype=np.float32)
    counts = pixel_counts(scores, np.zeros(scores.shape, dtype=bool), (0.5, 0.9))
    missed = aggregate(counts[0:1], np.array([False]))
    assert missed["iou"] == 0
    assert missed["recall"] is None
    assert missed["negative_images_with_fp"] == 1
    assert missed["negative_pixel_fpr"] == 0.25
    correct = aggregate(counts[1:2], np.array([False]))
    assert correct["iou"] is None
    assert correct["small_recall"] is None
    assert correct["negative_images_with_fp"] == 0


def test_cache_uses_one_model_pass_and_matches_direct_inference():
    class Rows:
        image_size = (2, 2)
        samples = tuple(SimpleNamespace(sample_id=f"validation/example/{index}") for index in range(2))

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, index):
            image = torch.tensor([[[0.0, 0.5], [0.6, 1.0]]]).expand(3, 2, 2)
            mask = (image[:1] > 0.5).float() if index == 0 else torch.zeros(1, 2, 2)
            return {"image": image, "mask": mask, "id": self.samples[index].sample_id}

    model = FixedLogits().eval()
    original_state = {name: value.clone() for name, value in model.state_dict().items()}
    dataset = Rows()
    cache = cache_predictions(model, dataset, torch.device("cpu"), batch_size=2, workers=0)
    thresholds = (0.25, 0.50, 0.75)
    counts = count_frames(cache, thresholds)
    assert model.calls == 1
    assert all(torch.equal(model.state_dict()[name], value) for name, value in original_state.items())
    for index in range(len(dataset)):
        sample = dataset[index]
        direct = infer_probabilities(model, sample["image"][None], "cpu")[0, 0]
        truth = sample["mask"][0].bool()
        for column, cutoff in enumerate(thresholds):
            mask = binary_mask(direct, cutoff)
            expected = [int((mask & truth).sum()), int((mask & ~truth).sum()),
                        int((~mask & truth).sum()), int((~mask & ~truth).sum())]
            assert counts[index, column].tolist() == expected


def test_pipeline_loads_threshold_and_restores_aligned_probabilities(tmp_path):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    config_path = tmp_path / "inference.json"
    config_path.write_text(json.dumps({
        "threshold": 0.72, "input_size": [64, 64], "restoration": RESTORATION,
        "checkpoint_sha256": checkpoint_sha256(checkpoint),
    }))
    config = InferenceConfig.load(config_path)
    config.verify(checkpoint, {"height": 64, "width": 64})
    rgb = Image.new("RGB", (21, 13), (245, 0, 0))
    scores, mask = segment_rgb(FixedLogits().eval(), rgb, config, "cpu")
    assert mask.shape == scores.shape == (13, 21)
    assert torch.all(scores >= 0.5)
    assert not mask.any()
    values = restore_probabilities(torch.tensor([[0.0, 1.0]]), (1, 3))
    torch.testing.assert_close(values, torch.tensor([[0.0, 0.50, 1.0]]))
    assert binary_mask(values, 0.50).tolist() == [[False, True, True]]
    checkpoint.write_bytes(b"other weights")
    with pytest.raises(ValueError, match="different checkpoint"):
        config.verify(checkpoint, {"height": 64, "width": 64})
