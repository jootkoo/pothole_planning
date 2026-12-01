import json
import os

import numpy as np
from PIL import Image
import pytest
import torch

from pothole3d._potnet import CHECKPOINT
from pothole3d.frames import load_frame
from pothole3d.pipeline import compare_regions, process_frame, save_result
from pothole3d.road_surface import GeometryPolicy
from pothole3d.segmentation import PotNet
from pothole3d.severity import SeverityPolicy
from pothole3d.synthetic import photo_demo
from data.potmix import PotMixDataset
from inference.segmentation import checkpoint_sha256


@pytest.fixture(scope="module")
def segmenter():
    return PotNet(device="cpu")


def test_existing_preprocessing_matches_potnet_dataset(tmp_path, segmenter):
    root = tmp_path / "validation" / "road"
    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir()
    rgb = np.random.default_rng(1).integers(0, 256, size=(81, 177, 3), dtype=np.uint8)
    Image.fromarray(rgb).save(root / "images/frame.png")
    Image.new("RGB", (177, 81)).save(root / "masks/frame.png")
    expected = PotMixDataset(tmp_path, "validation", (256, 256))[0]["image"][None]
    actual = segmenter.preprocess(rgb)
    assert actual.shape == (1, 3, 256, 256)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_checkpoint_logits_mask_alignment_and_frozen_weights(segmenter):
    digest = checkpoint_sha256(CHECKPOINT)
    state = {key: tensor.clone() for key, tensor in segmenter.model.state_dict().items()}
    shapes = []
    def capture(_module, inputs, output):
        shapes.append((tuple(inputs[0].shape), tuple(output.shape), torch.is_grad_enabled()))

    handle = segmenter.model.register_forward_hook(capture)
    try:
        rgb = np.zeros((720, 1280, 3), dtype=np.uint8)
        mask, probability, stats = segmenter.predict(rgb)
    finally:
        handle.remove()
    assert segmenter.config.threshold == 0.73 and not segmenter.model.training
    assert shapes == [((1, 3, 256, 256), (1, 1, 256, 256), False)]
    assert mask.shape == probability.shape == (720, 1280)
    assert np.isfinite(probability).all() and 0 <= probability.min() <= probability.max() <= 1
    np.testing.assert_array_equal(mask, probability >= 0.73)
    assert all(torch.equal(tensor, segmenter.model.state_dict()[key]) for key, tensor in state.items())
    assert digest == checkpoint_sha256(CHECKPOINT)
    assert all(value >= 0 for value in stats.values())


def test_actual_checkpoint_saved_frame_through_geometry_and_outputs(tmp_path, segmenter):
    path = tmp_path / "hybrid.npz"
    try:
        cavity = photo_demo(path)
    except FileNotFoundError:
        pytest.skip("Local Pothole-600 RGB frame 0169 is needed for the hybrid saved-frame integration test.")
    frame = load_frame(path)
    policies = (GeometryPolicy(), SeverityPolicy())
    _, _, truth = process_frame(frame, None, *policies, ground_truth=True)
    result, mask, regions = process_frame(frame, segmenter, *policies)
    match = compare_regions(regions, truth, frame.depth_m.shape)["matches"][0]
    assert match["mask_iou"] > 0.60
    assert match["predicted_severity"] == match["ground_truth_severity"] == "HIGH"
    assert abs(match["predicted_minus_ground_truth"]["depth_m"]) < .002
    assert truth[0].result["depth_m"] == pytest.approx(cavity.depth, abs=.0002)
    save_result(tmp_path / "result", frame, result, mask, regions)
    output = tmp_path / "result"
    serialized = json.loads((output / "result.json").read_text())
    assert serialized["segmentation"]["threshold"] == 0.73
    with Image.open(output / "mask.png") as rendered, np.load(output / "point_cloud.npz") as cloud:
        assert rendered.size == (frame.rgb.shape[1], frame.rgb.shape[0])
        assert cloud["xyz_m"].shape == (sum(r["valid_depth_points"] for r in serialized["potholes"]), 3)
    for file in ("frame.png", "geometry.png"):
        with Image.open(output / file) as figure:
            figure.verify()


def test_optional_calibrated_real_frame_and_measured_reference(segmenter):
    path = os.environ.get("POTNET_PHASE2_REAL_FRAME")
    reference = os.environ.get("POTNET_PHASE2_REAL_MEASUREMENTS")
    if not path or not reference:
        pytest.skip("Calibrated real stereo frame and field-measured dimensions were not supplied.")
    frame = load_frame(path)
    with open(reference, encoding="utf-8") as file:
        measured = json.load(file)
    assert measured, "Include at least one physically measured reference opening."
    policies = (GeometryPolicy(), SeverityPolicy())
    _, mask, truth = process_frame(frame, None, *policies, ground_truth=True)
    _, _, predicted = process_frame(frame, segmenter, *policies)
    matches = compare_regions(predicted, truth, mask.shape)
    by_id = {r.result["pothole_id"]: r.result for r in truth}
    for item in measured:
        result = by_id[item["pothole_id"]]
        assert result["measurement_reliable"] and result["surface_state"] == "depression"
        for key in ("width_m", "length_m", "depth_m", "area_m2"):
            assert result[key] == pytest.approx(item[key], abs=item["absolute_tolerance"][key])
    print(json.dumps(matches, indent=2))
