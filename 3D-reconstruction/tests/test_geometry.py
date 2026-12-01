from dataclasses import replace

import numpy as np
import pytest

from pothole3d.reconstruction import reconstruct
from pothole3d.road_surface import GeometryPolicy
from pothole3d.severity import SeverityPolicy, assess
from pothole3d.synthetic import Cavity, render
from pothole3d.validation import (
    IDEAL_DEPTH_TOLERANCE_M, OPENING_AREA_TOLERANCE_M2, OPENING_DIMENSION_TOLERANCE_M,
    evaluate_geometry,
)


GEOMETRY = GeometryPolicy()
SEVERITY = SeverityPolicy()
CAVITY = Cavity(1.8, 0, .36, .26, .08)


def one(frame, mask=None):
    result, _ = reconstruct(frame, frame.ground_truth_mask if mask is None else mask, GEOMETRY)
    assert len(result) == 1
    return result[0].result


def test_synthetic_metric_benchmark_and_comparison_to_chaaban():
    summary = evaluate_geometry()
    assert summary["cases_passed"] == len(summary["results"]) == 12
    scenarios = {item["case"]: item for item in summary["results"]}
    for cm, label in ((0, "UNKNOWN"), (1, "LOW"), (3, "MODERATE"), (5, "MODERATE"), (8, "HIGH"), (15, "HIGH")):
        assert scenarios[f"flat_road_{cm:02}cm"]["depth_severity"] == label
    tilted_flat = scenarios["inclined_flat"]["comparison"]
    assert tilted_flat["depth_m"]["estimate"] < IDEAL_DEPTH_TOLERANCE_M
    assert tilted_flat["chaaban_vertical_span_m"]["estimate"] > .05
    tilted_pit = scenarios["inclined_cavity"]["comparison"]
    assert tilted_pit["chaaban_vertical_span_m"]["absolute_error"] > .04
    assert tilted_pit["depth_m"]["absolute_error"] < IDEAL_DEPTH_TOLERANCE_M
    assert scenarios["raised_object"]["surface_state"] == "raised"
    assert scenarios["raised_object"]["severity"] == "UNKNOWN"
    assert scenarios["same_cavity_farther"]["severity"] == scenarios["flat_road_08cm"]["severity"]


def test_disconnected_potholes_are_measured_independently():
    cavities = [Cavity(1.6, -.32, .30, .22, .03), Cavity(2.3, .36, .36, .29, .08)]
    frame = render(cavities)
    regions, _ = reconstruct(frame, frame.ground_truth_mask, GEOMETRY)
    assert len(regions) == 2
    ordered = sorted((item.result for item in regions), key=lambda item: item["centroids_xyz_m"]["vehicle"][0])
    for result, cavity, level in zip(ordered, cavities, ("MODERATE", "HIGH"), strict=True):
        assert result["width_m"] == pytest.approx(cavity.width, abs=OPENING_DIMENSION_TOLERANCE_M)
        assert result["length_m"] == pytest.approx(cavity.length, abs=OPENING_DIMENSION_TOLERANCE_M)
        assert result["area_m2"] == pytest.approx(cavity.length * cavity.width, abs=OPENING_AREA_TOLERANCE_M2)
        assert result["depth_m"] == pytest.approx(cavity.depth, abs=IDEAL_DEPTH_TOLERANCE_M)
        assert assess(result, SEVERITY)["depth_severity"] == level


def test_road_filter_keeps_original_component_only_above_half_overlap():
    frame = render([CAVITY])
    region = frame.ground_truth_mask
    coords = np.flatnonzero(region)
    road = np.ones_like(region)
    road.flat[coords[len(coords) // 2:]] = False
    detected, info = reconstruct(replace(frame, road_mask=road), region, GEOMETRY)
    assert detected == [] and info["road_rejected_components"] == 1
    road.flat[coords[len(coords) // 2:len(coords) // 2 + 2]] = True
    detected, info = reconstruct(replace(frame, road_mask=road), region, GEOMETRY)
    assert len(detected) == 1 and info["road_filter"] == "majority_overlap"
    assert detected[0].result["mask_pixels"] == len(coords)
    _, info = reconstruct(frame, region, GEOMETRY)
    assert info["road_filter"] == "unavailable"


def test_invalid_depth_pixels_and_inadequate_road_support_produce_unknown():
    frame = render([CAVITY])
    invalid = frame.depth_m.copy()
    mask = frame.ground_truth_mask
    invalid[mask] = np.resize([np.nan, np.inf, 0, 0], mask.sum())
    empty_depth = one(replace(frame, depth_m=invalid))
    assert empty_depth["valid_depth_points"] == 0
    assert empty_depth["depth_m"] is None and assess(empty_depth, SEVERITY)["severity"] == "UNKNOWN"

    high_error = np.zeros_like(frame.depth_m)
    high_error[mask] = 100
    assert one(replace(frame, confidence=high_error))["valid_depth_fraction"] == 0
    sparse = np.where(mask, frame.depth_m, np.nan)
    missing_road = one(replace(frame, depth_m=sparse))
    assert missing_road["uncertainty"]["road_sample_count"] == 0
    assert not missing_road["measurement_reliable"]
    assert "surrounding" in assess(missing_road, SEVERITY)["severity_reason"]


def test_partial_mask_only_measures_the_visible_opening():
    frame = render([CAVITY])
    cols = np.nonzero(frame.ground_truth_mask)[1]
    partial = frame.ground_truth_mask & (np.arange(frame.depth_m.shape[1])[None] <= np.median(cols))
    measurement = one(frame, partial)
    assert measurement["measurement_reliable"]
    assert measurement["area_m2"] < 0.7 * CAVITY.length * CAVITY.width
    assert measurement["width_m"] < 0.7 * CAVITY.width
    assert measurement["depth_m"] == pytest.approx(CAVITY.depth, abs=IDEAL_DEPTH_TOLERANCE_M)


def test_near_edge_and_clipped_openings_are_handled():
    frame = render([Cavity(1.8, .50, .36, .25, .08)])
    result = one(frame)
    assert not result["touches_image_boundary"] and result["measurement_reliable"]
    clipped = one(render([Cavity(1.8, .79, .36, .60, .08)]))
    assert clipped["touches_image_boundary"] and not clipped["measurement_reliable"]
    assert clipped["width_m"] is None and assess(clipped, SEVERITY)["severity"] == "UNKNOWN"


def test_empty_mask_has_no_regions_and_mismatched_dimensions_are_rejected():
    frame = render([CAVITY])
    assert reconstruct(frame, np.zeros_like(frame.ground_truth_mask), GEOMETRY)[0] == []
    with pytest.raises(ValueError, match="aligned"):
        reconstruct(frame, frame.ground_truth_mask[:, :-1], GEOMETRY)
