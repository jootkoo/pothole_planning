"""Quantify geometric measurement error on known projected road scenes."""

import numpy as np

from .reconstruction import reconstruct
from .road_surface import GeometryPolicy
from .severity import SeverityPolicy, assess
from .synthetic import Cavity, render


# Measurement acceptance tolerances, declared before the validation run.
IDEAL_DEPTH_TOLERANCE_M = 0.0002
NOISY_DEPTH_TOLERANCE_M = 0.004
OPENING_DIMENSION_TOLERANCE_M = 0.025
OPENING_AREA_TOLERANCE_M2 = 0.012


def cases():
    for depth in (0.0, 0.01, 0.03, 0.05, 0.08, 0.15):
        yield f"flat_road_{int(100 * depth):02d}cm", Cavity(1.8, 0, 0.36, 0.26, depth), {}
    yield "same_cavity_farther", Cavity(3.6, 0, 0.36, 0.26, 0.08), {"pitch_deg": 24}
    yield "inclined_flat", Cavity(1.8, 0, 0.36, 0.26, 0), {"grade_deg": 15}
    yield "inclined_cavity", Cavity(1.8, 0, 0.36, 0.26, 0.08), {"grade_deg": 15}
    yield "inclined_noisy", Cavity(1.8, 0, 0.36, 0.26, 0.08), {"grade_deg": 12, "noise_m": 0.001}
    yield "wider_longer", Cavity(2.3, 0, 0.54, 0.40, 0.03), {"pitch_deg": 31}
    yield "raised_object", Cavity(1.8, 0, 0.36, 0.26, -0.08), {}


def errors(truth, estimated):
    return {
        "ground_truth": truth, "estimate": estimated,
        "absolute_error": abs(truth - estimated) if estimated is not None else None,
        "relative_error": abs(truth - estimated) / truth if truth > 0 and estimated is not None else None,
    }


def evaluate_geometry():
    results = []
    geometry, severity = GeometryPolicy(), SeverityPolicy()
    for name, cavity, options in cases():
        frame = render([cavity], frame_id=name, **options)
        regions, _ = reconstruct(frame, frame.ground_truth_mask, geometry)
        if len(regions) != 1:
            raise RuntimeError(f"{name} should produce exactly one projected region.")
        measurement = regions[0].result
        measured = max(cavity.depth, 0)
        comparison = {
            "depth_m": errors(measured, measurement["depth_m"]),
            "maximum_depth_m": errors(measured, measurement["maximum_depth_m"]),
            "chaaban_vertical_span_m": errors(measured, measurement["chaaban_vertical_span_m"]),
        }
        tolerances = {"depth_m": NOISY_DEPTH_TOLERANCE_M if options.get("noise_m") else IDEAL_DEPTH_TOLERANCE_M}
        tolerances["maximum_depth_m"] = tolerances["depth_m"]
        if cavity.depth >= 0:
            for key, truth, tol in (
                ("width_m", cavity.width, OPENING_DIMENSION_TOLERANCE_M),
                ("length_m", cavity.length, OPENING_DIMENSION_TOLERANCE_M),
                ("area_m2", cavity.width * cavity.length, OPENING_AREA_TOLERANCE_M2),
            ):
                comparison[key] = errors(truth, measurement[key])
                tolerances[key] = tol
        expected_state = "raised" if cavity.depth < 0 else "depression" if cavity.depth > 0 else "flat"
        passed = (
            measurement["measurement_reliable"] and measurement["surface_state"] == expected_state
            and all(comparison[key]["absolute_error"] is not None and
                    comparison[key]["absolute_error"] <= tolerance for key, tolerance in tolerances.items())
        )
        results.append({
            "case": name, "scene": options, "measurement_reliable": measurement["measurement_reliable"],
            "surface_state": measurement["surface_state"], **assess(measurement, severity),
            "comparison": comparison, "tolerances": tolerances, "passed": passed,
        })
    return {"cases_passed": sum(item["passed"] for item in results), "results": results}
