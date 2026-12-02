import shutil

import numpy as np
from PIL import Image
import pytest

from inference.fan_dataset import FanSample
from pothole3d.fan_overlap import audit_overlap
from pothole3d.fan_reporting import summarize_records


def test_overlap_flags_identical_rgb_across_file_encodings(tmp_path):
    pytest.importorskip("scipy")
    sample = FanSample(tmp_path / "fan", "dataset1", 1)
    sample.path("rgb").parent.mkdir(parents=True)
    pattern = np.random.default_rng(5).integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    Image.fromarray(pattern).save(sample.path("rgb"))
    potmix = tmp_path / "potmix"
    for index, split in enumerate(("training", "validation", "testing")):
        images = potmix / split / "pothole600" / "images"
        labels = images.parent / "masks"
        images.mkdir(parents=True)
        labels.mkdir()
        if split == "training":
            Image.fromarray(pattern).save(images / "0001.png", compress_level=0)
        elif split == "validation":
            shutil.copyfile(sample.path("rgb"), images / "0001.png")
        else:
            other = np.random.default_rng(index).integers(0, 256, size=pattern.shape, dtype=np.uint8)
            Image.fromarray(other).save(images / "0001.png")
        Image.fromarray(np.zeros_like(pattern)).save(labels / "0001.png")
    audit = audit_overlap([sample], potmix, tmp_path / "overlap.png")
    assert audit["pothole600_images"] == 3
    matches = {row["potmix_id"]: row["type"] for row in audit["frames"][sample.frame_id]["matches"]}
    assert matches == {"training/pothole600/0001": "exact_pixels", "validation/pothole600/0001": "exact_file"}
    assert (tmp_path / "overlap.png").is_file()


def test_summary_keeps_unreliable_matches_and_audited_overlap_visible():
    match = {
        "both_measurements_reliable": True, "predicted_severity": "LOW", "ground_truth_severity": "MODERATE",
        "predicted_depth_severity": "LOW", "ground_truth_depth_severity": "LOW",
        "predicted_minus_ground_truth": {"width_m": 0.01, "length_m": 0.02, "depth_m": -0.03, "area_m2": 0.01},
    }
    common = {
        "model": "published", "threshold": 0.5, "policy": "fixed", "subset": "dataset1",
        "native": [5, 2, 3, 990], "model_grid": [5, 1, 3, 991],
        "valid_xyz_fraction": 0.9, "reference_reliable": 1, "predicted_reliable": 1,
        "timings_ms": {"total_ms": 30},
    }
    records = [
        {**common, "overlap_flagged": False,
         "comparison": {"matches": [match], "unmatched_ground_truth_ids": [2], "unmatched_predicted_ids": []}},
        {**common, "overlap_flagged": True,
         "comparison": {"matches": [{**match, "both_measurements_reliable": False, "predicted_severity": "UNKNOWN"}],
                        "unmatched_ground_truth_ids": [], "unmatched_predicted_ids": [2]}},
    ]
    rows = {row["scope"]: row for row in summarize_records(records) if row["source"] == "overall"}
    baseline = rows["all"]
    assert baseline["native"]["images"] == 2 and rows["no_flagged_overlap"]["native"]["images"] == 1
    assert baseline["native"]["iou"] == pytest.approx(0.5)
    geometry = baseline["geometry"]
    assert geometry["matched_components"] == 2 and geometry["both_measurements_reliable"] == 1
    assert geometry["missed_components"] == 1 and geometry["spurious_components"] == 1
    assert geometry["combined_severity"] == {"known_pairs": 1, "unknown_pairs": 1, "agreement": 0.0}
    assert geometry["predicted_minus_reference"]["depth_m"]["absolute"]["mean"] == pytest.approx(0.03)
