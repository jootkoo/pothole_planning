"""Metrics and visual outputs for the native-grid Fan benchmark."""

from collections import defaultdict
import csv

import numpy as np

from evaluation.thresholds import SMALL_AREA_FRACTION, aggregate, ratio


MEASUREMENTS = ("width_m", "length_m", "depth_m", "area_m2")
FRAME_KEYS = ("frame_id", "subset", "model", "threshold", "policy", "checkpoint_sha256")


def write_csv(path, rows, fields=None):
    fields = fields if fields is not None else list(rows[0])
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def mask_metrics(records, grid):
    counts = np.asarray([record[grid] for record in records])
    positives = counts[:, 0] + counts[:, 2]
    small = (positives > 0) & (positives <= SMALL_AREA_FRACTION * counts.sum(axis=1))
    return aggregate(counts, small)


def distribution(values):
    return {
        "mean": float(np.mean(values)), "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
    }


def known_grades(matches, field):
    grades = [(match[f"predicted_{field}"], match[f"ground_truth_{field}"]) for match in matches]
    known = [(a, b) for a, b in grades if "UNKNOWN" not in (a, b)]
    return {
        "known_pairs": len(known), "unknown_pairs": len(grades) - len(known),
        "agreement": ratio(sum(a == b for a, b in known), len(known)),
    }


def geometry_metrics(records):
    comparisons = [record["comparison"] for record in records]
    matches = [match for item in comparisons for match in item["matches"]]
    reliable = [match for match in matches if match["both_measurements_reliable"]]
    deltas = {}
    for name in MEASUREMENTS:
        values = [match["predicted_minus_ground_truth"][name] for match in reliable
                  if match["predicted_minus_ground_truth"][name] is not None]
        deltas[name] = {"pairs": len(values), "signed": distribution(values) if values else None,
                        "absolute": distribution(np.abs(values)) if values else None}
    return {
        "valid_xyz_fraction": distribution([row["valid_xyz_fraction"] for row in records]),
        "matched_components": len(matches),
        "missed_components": sum(len(item["unmatched_ground_truth_ids"]) for item in comparisons),
        "spurious_components": sum(len(item["unmatched_predicted_ids"]) for item in comparisons),
        "both_measurements_reliable": len(reliable),
        "reference_reliable_components": sum(row["reference_reliable"] for row in records),
        "predicted_reliable_components": sum(row["predicted_reliable"] for row in records),
        "combined_severity": known_grades(matches, "severity"),
        "depth_severity": known_grades(matches, "depth_severity"),
        "predicted_minus_reference": deltas,
    }


def summarize_records(records):
    groups = defaultdict(list)
    for row in records:
        key = row["model"], row["threshold"], row["policy"]
        for source in ("overall", row["subset"]):
            groups[(*key, "all", source)].append(row)
            if row["overlap_flagged"] is False:
                groups[(*key, "no_flagged_overlap", source)].append(row)
    return [{
        "model": model, "threshold": threshold, "policy": policy, "scope": scope, "source": source,
        "native": mask_metrics(group, "native"), "model_grid": mask_metrics(group, "model_grid"),
        "geometry": geometry_metrics(group),
        "latency_ms": {key: distribution([row["timings_ms"][key] for row in group])
                       for key in group[0]["timings_ms"]},
    } for (model, threshold, policy, scope, source), group in sorted(groups.items())]


def export_csv(output, records, summaries):
    measurements = []
    frames = []
    for row in records:
        identity = {key: row[key] for key in FRAME_KEYS}
        frames.append({
            **identity, "overlap_flagged": row["overlap_flagged"], "valid_xyz_fraction": row["valid_xyz_fraction"],
            **{f"{grid}_{key}": value for grid in ("native", "model_grid")
               for key, value in mask_metrics([row], grid).items()},
            **{key: value for key, value in geometry_metrics([row]).items() if not isinstance(value, dict)},
            **row["timings_ms"],
        })
        for match in row["comparison"]["matches"]:
            measurements.append({**identity, **{key: value for key, value in match.items()
                                                 if key != "predicted_minus_ground_truth"},
                                 **{f"delta_{key}": value for key, value in match["predicted_minus_ground_truth"].items()}})
    write_csv(output / "per_frame.csv", frames)
    match_keys = ("predicted_id", "ground_truth_id", "mask_iou", "predicted_severity", "ground_truth_severity",
                  "predicted_depth_severity", "ground_truth_depth_severity", "both_measurements_reliable")
    write_csv(output / "matched_components.csv", measurements,
              [*FRAME_KEYS, *match_keys, *(f"delta_{name}" for name in MEASUREMENTS)])
    rows = []
    for row in summaries:
        identity = {key: row[key] for key in ("model", "threshold", "policy", "scope", "source")}
        for grid in ("native", "model_grid"):
            rows.append({**identity, "grid": grid, **row[grid]})
    write_csv(output / "metrics.csv", rows)


def save_segmentation_figure(path, frame, predicted, probabilities, title):
    from evaluation.figures import error_overlay, plt, save_plot

    target = frame.ground_truth_mask
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.4), layout="constrained")
    fig.suptitle(title, fontsize=10)
    for axis, values, label in zip(
        axes.flat, (target, predicted, probabilities, error_overlay(predicted, target)),
        ("Labeled mask", "Predicted mask", "Pothole probability", "Errors · red missed · yellow false positive"),
        strict=True,
    ):
        axis.imshow(values, cmap="magma" if label == "Pothole probability" else "gray", vmin=0, vmax=1)
        axis.set_title(label, fontsize=9)
        axis.axis("off")
    save_plot(fig, path)


def save_aggregate_figure(path, summaries):
    from evaluation.figures import plt, save_plot

    rows = [row for row in summaries if row["source"] == "overall" and row["scope"] == "all"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    names = [f"{row['model']} · {row['threshold']:.2f}" for row in rows]
    for axis, key, title in zip(axes, ("iou", "recall"), ("Native-mask IoU", "Native-mask pothole recall"), strict=True):
        values = [row["native"][key] for row in rows]
        axis.barh(names, [value or 0 for value in values])
        axis.set(xlim=(0, 1), title=title)
        for index, value in enumerate(values):
            axis.text((value or 0) + 0.02, index, "n/a" if value is None else f"{value:.3f}", va="center")
    save_plot(fig, path)
