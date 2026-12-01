import pytest

from pothole3d.severity import SeverityPolicy, assess


def sample(depth, **changes):
    return {
        "measurement_reliable": True, "measurement_reason": "Known surface and depth.",
        "surface_state": "depression", "depth_m": depth,
        "width_m": 0.1, "length_m": 0.2, "area_m2": 0.02, **changes,
    }


@pytest.mark.parametrize("depth,expected", [
    (0.01, "LOW"), (0.0199, "LOW"), (0.02, "MODERATE"), (0.03, "MODERATE"),
    (0.05, "MODERATE"), (0.0501, "HIGH"), (0.08, "HIGH"), (0.15, "HIGH"),
])
def test_depth_categories_and_boundaries(depth, expected):
    result = assess(sample(depth), SeverityPolicy())
    assert result["depth_severity"] == expected
    assert expected in result["severity_reason"]


@pytest.mark.parametrize("dimension,values", [
    ("width_m", [0.1, 0.4, 0.8]),
    ("length_m", [0.2, 0.6, 1.2]),
    ("area_m2", [0.02, 0.20, 0.40]),
])
def test_combined_severity_cannot_decrease_as_size_increases(dimension, values):
    scores = [assess(sample(.01, **{dimension: value}), SeverityPolicy()) for value in values]
    assert [item["severity"] for item in scores] == ["LOW", "MODERATE", "HIGH"]
    assert [item["depth_severity"] for item in scores] == ["LOW"] * 3
    assert [item["size_ratio"] for item in scores] == sorted(item["size_ratio"] for item in scores)


def test_greater_depth_keeps_or_increases_geometric_severity():
    policy = SeverityPolicy(reference_area_m2=.04)
    values = [assess(sample(dep, area_m2=.05), policy)["severity"] for dep in (.01, .03, .08)]
    assert values == ["MODERATE", "MODERATE", "HIGH"]


@pytest.mark.parametrize("reliable,state", [(False, "depression"), (True, "flat"), (True, "raised")])
def test_insufficient_or_non_depressed_candidates_are_unknown(reliable, state):
    result = assess(sample(None, measurement_reliable=reliable, surface_state=state), SeverityPolicy())
    assert result["depth_severity"] == result["severity"] == "UNKNOWN"


def test_policy_validates_overrides():
    with pytest.raises(ValueError):
        SeverityPolicy(low_boundary_m=.08)
