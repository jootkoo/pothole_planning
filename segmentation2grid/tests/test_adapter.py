import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from segmentation2grid.adapter import process_frame
from segmentation2grid.grid import BLOCKED, FREE, UNKNOWN, rasterize
from segmentation2grid.outputs import save_frame_result
from pothole3d.synthetic import Cavity, render


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def rectangle(xmin, ymin, xmax, ymax):
    return [[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]]


def scene():
    return {
        "id": "test_suv", "name": "test road", "source": "synthetic", "metadata": {},
        "map": {"coordinate_frame": "local_world", "origin": [0, 0], "resolution": 0.1, "units": "meters"},
        "road": {"boundary": rectangle(-0.3, -1, 4, 1), "lane_boundaries": []},
        "vehicle": {"position": [0, 0], "heading": 0, "speed": 0,
                    "length": 4.9, "width": 2, "safety_margin": 0.25},
        "goal": [3, 0], "potholes": [], "traffic": [],
        "experiment_metadata": {"scenario_id": "test", "vehicle_id": "suv"},
    }


def mask_predictor(mask):
    return SimpleNamespace(
        predict=lambda rgb: (mask, np.where(mask, 0.8, 0.1),
                             {"preprocessing_ms": 0, "inference_ms": 0, "restoration_ms": 0}),
        config=SimpleNamespace(threshold=0.5, checkpoint_sha256="test-mask"),
    )


def test_supplied_scenario_has_expected_extent_and_marks_each_hole():
    context = json.loads((EXAMPLES / "generated_000006_suv.json").read_text())
    result = rasterize(context)
    assert result.spec.shape == (131, 593)
    assert result.spec.origin == pytest.approx((-0.1, -7.1))
    assert result.spec.anchor == (0, 0)
    centers = [item["center"] for item in context["potholes"]]
    cells = result.spec.point_cells(centers)
    assert result.potholes[cells].all()
    assert np.all(result.occupancy[cells] == BLOCKED)
    assert not np.any(result.occupancy == UNKNOWN)
    assert result.occupancy[result.spec.point_cells([context["goal"]])].item() == FREE


def test_subcell_hole_blocks_crossings_and_unobserved_road_stays_unknown():
    context = scene()
    context["potholes"] = [{"footprint": [[0.191, 0.194], [0.227, 0.217], [0.224, 0.220]]}]
    context["traffic"] = [{"footprint": rectangle(2.04, 0.11, 2.08, 0.16)}]
    observed = [[-0.05, 0.05], [0.15, 0.15], [0.25, 0.25], [0.45, 0.45], [2.05, 0.15]]
    result = rasterize(context, observed_xy=observed, uncertain_xy=[[0.45, 0.45]])
    assert result.occupancy[result.spec.point_cells(observed)].tolist() == [FREE, BLOCKED, BLOCKED, UNKNOWN, BLOCKED]
    assert result.occupancy[result.spec.point_cells([[0.55, 0.55]])].item() == UNKNOWN


def test_concave_road_leaves_cutout_blocked():
    context = scene()
    context["road"]["boundary"] = [[0, 0], [3, 0], [3, 1], [1, 1], [1, 3], [0, 3]]
    grid = rasterize(context)
    points = [[0.55, 2.55], [2.55, 0.55], [2.55, 2.55], [1.05, 1.05]]
    assert grid.occupancy[grid.spec.point_cells(points)].tolist() == [FREE, FREE, BLOCKED, BLOCKED]


def test_depth_projection_exports_metric_opening_and_schema(tmp_path):
    cavity = Cavity(1.8, 0.15, 0.36, 0.26, 0.08)
    frame = render([cavity], frame_id="known")
    context = scene()
    result = process_frame(frame, mask_predictor(frame.ground_truth_mask), context)
    assert result.scenario.keys() == context.keys() and context["potholes"] == []
    [hole] = result.scenario["potholes"]
    assert hole.keys() == {"id", "center", "footprint", "depth", "confidence", "severity"}
    assert hole["center"] == pytest.approx([cavity.x, cavity.y], abs=0.012)
    assert hole["depth"] == pytest.approx(cavity.depth, abs=0.001)
    assert hole["confidence"] == pytest.approx(0.8)
    assert hole["severity"] == 1.0
    footprint = np.asarray(hole["footprint"])
    assert np.ptp(footprint, axis=0) == pytest.approx([cavity.length, cavity.width], abs=0.018)
    assert result.grid.occupancy[result.grid.spec.point_cells([hole["center"]])].item() == BLOCKED
    assert np.any(result.grid.occupancy == FREE) and np.any(result.grid.occupancy == UNKNOWN)

    path = tmp_path / "export"
    save_frame_result(path, result, frame)
    assert json.loads((path / "scenario.json").read_text()) == result.scenario
    with np.load(path / "grid.npz", allow_pickle=False) as output:
        np.testing.assert_array_equal(output["occupancy"], result.grid.occupancy)
    assert (path / "grid.png").is_file() and (path / "image.png").is_file() and (path / "mask.png").is_file()


def test_empty_frame_and_unreliable_detection_do_not_invent_hazards():
    frame = render([Cavity(1.8, 0, 0.36, 0.26, 0.0)], frame_id="flat")
    result = process_frame(frame, mask_predictor(frame.ground_truth_mask), scene())
    assert result.scenario["potholes"] == []
    assert result.grid.uncertain.any()
    assert not np.any(result.grid.uncertain & (result.grid.occupancy == FREE))
    assert result.scenario["metadata"]["segmentation2grid"]["withheld_components"][0]["has_metric_support"]

    no_mask = np.zeros_like(frame.ground_truth_mask)
    from_road_mask = replace(frame, road_mask=np.ones_like(no_mask))
    empty = process_frame(from_road_mask, mask_predictor(no_mask), scene())
    assert empty.scenario["potholes"] == [] and np.any(empty.grid.occupancy == FREE)


def test_local_world_pose_required_and_vehicle_pose_used():
    frame = render([], frame_id="test")
    empty = mask_predictor(np.zeros_like(frame.ground_truth_mask))
    unlocalized = replace(frame, vehicle_from_camera=None, world_from_vehicle=None, world_from_camera=None)
    with pytest.raises(ValueError, match="local_world"):
        process_frame(unlocalized, empty, scene())
    vehicle_pose = np.array([[0, -1, 0, 1.0], [1, 0, 0, 0.4], [0, 0, 1, 0], [0, 0, 0, 1]])
    posed = replace(frame, world_from_vehicle=vehicle_pose, world_from_camera=None)
    result = process_frame(posed, empty, scene())
    assert result.scenario["vehicle"]["position"] == [1, 0.4]
    assert result.scenario["vehicle"]["heading"] == pytest.approx(np.pi / 2)
