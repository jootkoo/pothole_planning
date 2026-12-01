"""Experimental depth and opening-size severity, expressed independently."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SeverityPolicy:
    low_boundary_m: float = 0.02
    high_boundary_m: float = 0.05
    reference_width_m: float = 0.40
    reference_length_m: float = 0.60
    reference_area_m2: float = 0.20
    high_size_ratio: float = 2.0

    def __post_init__(self):
        values = tuple(vars(self).values())
        if not all(math.isfinite(value) and value > 0 for value in values):
            raise ValueError("Severity settings must be finite and positive.")
        if self.high_boundary_m <= self.low_boundary_m or self.high_size_ratio <= 1:
            raise ValueError("Severity boundaries must be ordered.")


LABELS = ("LOW", "MODERATE", "HIGH")


def assess(geometry, policy):
    if not geometry["measurement_reliable"] or geometry["surface_state"] != "depression":
        return {
            "depth_severity": "UNKNOWN", "severity": "UNKNOWN", "size_severity": "UNKNOWN",
            "size_ratio": None, "severity_reason": geometry["measurement_reason"],
        }

    # Micrometer rounding keeps exact synthetic threshold boundaries stable.
    depth = round(geometry["depth_m"], 6)
    depth_rank = int(depth >= policy.low_boundary_m) + int(depth > policy.high_boundary_m)
    size = max(
        geometry["width_m"] / policy.reference_width_m,
        geometry["length_m"] / policy.reference_length_m,
        geometry["area_m2"] / policy.reference_area_m2,
    )
    size_rank = int(size >= 1.0) + int(size >= policy.high_size_ratio)
    combined = LABELS[max(depth_rank, size_rank)]
    return {
        "depth_severity": LABELS[depth_rank], "size_severity": LABELS[size_rank],
        "severity": combined, "size_ratio": float(size),
        "severity_reason": (
            f"95th-percentile depression {depth * 100:.2f} cm gives {LABELS[depth_rank]} depth. "
            f"Opening size ratio {size:.2f} gives {LABELS[size_rank]} size. "
            f"The higher category is {combined}."
        ),
    }
