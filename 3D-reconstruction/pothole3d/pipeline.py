"""Combine a 2D mask with one frame's calibrated measurements."""

import json
from time import perf_counter

import numpy as np
from PIL import Image

from ._potnet import OPTICAL
from .reconstruction import reconstruct
from .road_surface import GeometryPolicy
from .severity import SeverityPolicy, assess


def process_frame(frame, segmenter, geometry_policy, severity_policy, *, acquisition_ms=0, ground_truth=False):
    start = perf_counter()
    if ground_truth:
        if frame.ground_truth_mask is None:
            raise ValueError(f"{frame.frame_id} has no aligned ground_truth_mask.")
        mask = frame.ground_truth_mask
        timing = {"preprocessing_ms": 0.0, "inference_ms": 0.0, "restoration_ms": 0.0}
    else:
        mask, _probabilities, timing = segmenter.predict(frame.rgb)

    before_geometry = perf_counter()
    regions, quality = reconstruct(frame, mask, geometry_policy)
    before_severity = perf_counter()
    for region in regions:
        region.result.update(assess(region.result, severity_policy))
    finished = perf_counter()
    report = {
        "schema_version": 1, "frame_id": frame.frame_id, "timestamp_ns": frame.timestamp_ns,
        "image_size_hw": list(frame.depth_m.shape), "alignment": frame.alignment,
        "units": {"length": "m", "area": "m²"}, "intrinsics": vars(frame.intrinsics),
        "transforms": {name: value.tolist() if value is not None else None for name, value in frame.transforms.items()},
        "segmentation": {
            "source": "provided_ground_truth" if ground_truth else "potnet_rgb",
            "threshold": None if ground_truth else segmenter.config.threshold,
            "checkpoint_sha256": None if ground_truth else segmenter.config.checkpoint_sha256,
        },
        **quality,
        "potholes": [region.result for region in regions],
        "timings_ms": {
            "acquisition_ms": acquisition_ms, **timing,
            "reconstruction_ms": (before_severity - before_geometry) * 1000,
            "severity_ms": (finished - before_severity) * 1000,
            "total_ms": acquisition_ms + (finished - start) * 1000,
        },
    }
    return report, mask, regions


def compare_regions(predicted, truth, shape):
    """Match components greedily by pixel IoU and report physical differences."""
    label_grid = np.zeros(shape, dtype=np.int32)
    truth_by_id = {}
    for region in truth:
        index = region.result["pothole_id"]
        label_grid[region.rows, region.cols] = index
        truth_by_id[index] = region
    overlaps = []
    for predicted_region in predicted:
        labels, counts = np.unique(label_grid[predicted_region.rows, predicted_region.cols], return_counts=True)
        for label, intersection in zip(labels, counts, strict=True):
            if label:
                reference = truth_by_id[label]
                union = len(predicted_region.rows) + len(reference.rows) - intersection
                overlaps.append((float(intersection / union), predicted_region, reference))
    matched_predictions, matched_truth = set(), set()
    matches = []
    for iou, predicted_region, reference in sorted(overlaps, key=lambda item: item[0], reverse=True):
        a, b = predicted_region.result, reference.result
        if a["pothole_id"] in matched_predictions or b["pothole_id"] in matched_truth:
            continue
        matched_predictions.add(a["pothole_id"])
        matched_truth.add(b["pothole_id"])
        matches.append({
            "predicted_id": a["pothole_id"], "ground_truth_id": b["pothole_id"], "mask_iou": iou,
            "predicted_severity": a["severity"], "ground_truth_severity": b["severity"],
            "predicted_minus_ground_truth": {
                key: a[key] - b[key] if a[key] is not None and b[key] is not None else None
                for key in ("width_m", "length_m", "depth_m", "area_m2")
            },
        })
    return {
        "matches": matches,
        "unmatched_predicted_ids": [r.result["pothole_id"] for r in predicted if r.result["pothole_id"] not in matched_predictions],
        "unmatched_ground_truth_ids": [index for index in truth_by_id if index not in matched_truth],
    }


def load_policies(path):
    settings = json.loads(path.read_text(encoding="utf-8")) if path else {}
    if set(settings) - {"geometry", "severity"}:
        raise ValueError("Use geometry and severity groups in the settings JSON.")
    return GeometryPolicy(**settings.get("geometry", {})), SeverityPolicy(**settings.get("severity", {}))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_result(directory, frame, report, mask, regions, *, figures=True):
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "result.json", report)
    Image.fromarray(mask.astype(np.uint8) * 255).save(directory / "mask.png")
    clouds = [region.camera_points for region in regions]
    points = np.concatenate(clouds) if clouds else np.empty((0, 3))
    ids = np.array([region.result["pothole_id"] for region in regions], dtype=np.int32)
    index = np.repeat(ids, np.array([len(cloud) for cloud in clouds], dtype=np.intp))
    np.savez_compressed(directory / "point_cloud.npz", xyz_m=points, pothole_id=index, coordinate_frame=OPTICAL)
    if figures:
        from .visualize import save_figures

        save_figures(directory, frame, mask, regions)
