import json

import numpy as np
from PIL import Image
import pytest
import torch

from inference.reconstruction import Intrinsics, camera_transform, depth_band, reconstruct
from inference.segmentation import RESTORATION, checkpoint_sha256
from scripts import measure_potholes


TOP_DOWN = np.diag([1.0, -1.0, -1.0, 1.0])


def test_reconstructs_world_extent_from_metric_depth():
    mask = np.zeros((4, 5), dtype=bool)
    mask[1:3, 1:4] = True
    depth = np.ones(mask.shape)
    depth[2, 2] = 1.08
    pose = TOP_DOWN.copy()
    pose[:3, 3] = [2.0, -3.0, 1.5]
    regions, clouds, valid = reconstruct(mask, depth, Intrinsics(10, 10, 2, 1), pose)

    assert valid == 1.0
    assert len(regions) == 1 and len(clouds[0]) == 6
    measurement = regions[0]
    assert measurement["status"] == "measured"
    assert measurement["bounds_min_m"] == pytest.approx([1.9, -3.108, 0.42])
    assert measurement["bounds_max_m"] == pytest.approx([2.1, -3.0, 0.50])
    assert measurement["length_x_m"] == pytest.approx(0.20)
    assert measurement["width_y_m"] == pytest.approx(0.108)
    assert measurement["vertical_span_m"] == pytest.approx(0.08)
    assert measurement["depth_band"] == "over_5_through_30_cm"
    assert depth_band(0.05) == "at_or_below_5_cm"
    assert depth_band(0.30) == "over_5_through_30_cm"
    assert depth_band(0.31) == "over_30_cm"


def test_invalid_depth_and_confidence_do_not_create_measurements():
    mask = np.zeros((5, 8), dtype=bool)
    mask[0:2, 0:2] = mask[3:5, 6:8] = True
    depth = np.ones(mask.shape)
    depth[3, 6] = np.nan
    depth[4, 7] = np.inf
    confidence = np.zeros(mask.shape)
    confidence[4, 6] = 90
    regions, clouds, fraction = reconstruct(
        mask, depth, Intrinsics(10, 10, 4, 2), TOP_DOWN, confidence=confidence,
    )
    assert fraction == pytest.approx(37 / 40)
    assert [item["status"] for item in regions] == ["measured", "insufficient_depth"]
    assert [len(cloud) for cloud in clouds] == [4, 1]
    assert regions[1]["valid_depth_fraction"] == 0.25
    assert "vertical_span_m" not in regions[1]


def test_requires_aligned_inputs_and_rigid_calibration():
    with pytest.raises(ValueError, match="positive focal lengths"):
        Intrinsics(0, 100, 10, 12)
    with pytest.raises(ValueError, match="proper rigid rotation"):
        camera_transform(np.diag([1, 1, -1, 1]))
    with pytest.raises(ValueError, match="original left-image grid"):
        reconstruct(np.ones((4, 5), dtype=bool), np.ones((5, 4)), Intrinsics(2, 2, 1, 1), TOP_DOWN)


@pytest.mark.parametrize("foreground", [True, False])
def test_offline_cli_loads_cutoff_and_writes_aligned_artifacts(tmp_path, monkeypatch, foreground):
    class SyntheticLogits(torch.nn.Module):
        def forward(self, images):
            return 20 * images[:, :1] - 10

    def load_model(_path, _device):
        return SyntheticLogits().eval(), {"run_config": {"height": 64, "width": 64, "threads": 2}}

    monkeypatch.setattr(measure_potholes, "load_checkpoint_model", load_model)
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"example")
    config = tmp_path / "inference.json"
    config.write_text(json.dumps({
        "checkpoint_sha256": checkpoint_sha256(checkpoint), "threshold": 0.73,
        "input_size": [64, 64], "restoration": RESTORATION,
    }))
    rgb = np.zeros((20, 30, 3), dtype=np.uint8)
    depth = np.ones(rgb.shape[:2], dtype=np.float32)
    if foreground:
        rgb[4:16, 7:23, 0] = 255
        depth[8:12, 13:17] = 1.08
    frame = tmp_path / "synthetic.npz"
    np.savez(frame, left_rgb=rgb, depth_m=depth, world_from_camera=TOP_DOWN, intrinsics=[30, 30, 15, 10])
    output = tmp_path / "output"
    measure_potholes.main([
        "--checkpoint", str(checkpoint), "--inference-config", str(config),
        "--frame-npz", str(frame), "--output", str(output), "--device", "cpu",
    ])
    results = json.loads((output / "measurements.json").read_text())
    assert results["threshold"] == 0.73 and results["left_image_size"] == [20, 30]
    with Image.open(output / "mask.png") as image, np.load(output / "points.npz") as cloud:
        assert (image.height, image.width) == depth.shape
        assert len(cloud["xyz_m"]) == np.count_nonzero(np.asarray(image))
        if foreground:
            assert len(results["measurements"]) == 1
            assert results["measurements"][0]["vertical_span_m"] == pytest.approx(0.08, abs=1e-6)
            assert all(cloud["component_id"] == 1)
        else:
            assert results["measurements"] == []
            assert cloud["xyz_m"].shape == (0, 3)
