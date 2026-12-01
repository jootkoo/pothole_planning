"""Export threshold plots and aligned RGB/mask comparisons for the audit."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from PIL import Image

from evaluation.thresholds import native_prediction, ratio
from inference.segmentation import BASELINE_THRESHOLD


BLUE = "#146d9b"
ORANGE = "#b65127"
GREEN = "#25974b"
RED = "#cd3449"
YELLOW = "#f5cb38"


def save_plot(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def cutoff_markers(axis, selected):
    axis.axvline(BASELINE_THRESHOLD, color="#555c66", linestyle="--", linewidth=1.2, label="Original 0.50")
    if selected != BASELINE_THRESHOLD:
        axis.axvline(selected, color=ORANGE, linestyle=":", linewidth=1.7, label=f"Selected {selected:.2f}")


def plot_sweep(rows, selected, directory):
    overall = [row for row in rows if row["source"] == "overall"]
    thresholds = [row["threshold"] for row in overall]
    plots = (
        ("iou", "Foreground IoU", (("iou", "IoU"),)),
        ("dice", "Foreground Dice", (("dice", "Dice"),)),
        ("precision_recall_by_threshold", "Pixel precision and recall", (("precision", "Precision"), ("recall", "Recall"))),
        ("error_rates", "Pixel error rates", (("fpr", "False-positive rate"), ("fnr", "False-negative rate"))),
        ("small_pothole_recall", "Small-pothole recall", (("small_recall", "Pixel recall"), ("small_detection_recall", "Images at IoU ≥ 0.50"))),
    )
    for filename, title, series in plots:
        fig, axis = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
        for color, (key, label) in zip((BLUE, GREEN), series):
            axis.plot(thresholds, [100 * row[key] if row[key] is not None else np.nan for row in overall],
                      color=color, linewidth=2, label=label)
        cutoff_markers(axis, selected)
        axis.set(xlabel="Probability threshold", ylabel="Percent", title=title)
        axis.grid(alpha=0.2)
        axis.legend()
        save_plot(fig, directory / f"{filename}.png")

    fig, axis = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    points = [row for row in overall if row["precision"] is not None]
    axis.plot([100 * row["recall"] for row in points], [100 * row["precision"] for row in points], color=BLUE)
    for cutoff, marker, color in ((BASELINE_THRESHOLD, "o", "#555c66"), (selected, "s", ORANGE)):
        if cutoff == BASELINE_THRESHOLD and marker == "s":
            continue
        point = next(row for row in points if row["threshold"] == cutoff)
        axis.scatter(100 * point["recall"], 100 * point["precision"], marker=marker, color=color, label=f"{cutoff:.2f}")
    axis.set(xlabel="Recall (%)", ylabel="Precision (%)", title="Precision–recall over swept thresholds")
    axis.legend(title="Cutoff")
    axis.grid(alpha=0.2)
    save_plot(fig, directory / "precision_recall_curve.png")

    fig, axis = plt.subplots(figsize=(9, 5.2), layout="constrained")
    for source in dict.fromkeys(row["source"] for row in rows):
        if source == "overall":
            continue
        subset = [row for row in rows if row["source"] == source]
        label = source if subset[0]["recall"] is not None else f"{source} (no positive labels)"
        axis.plot(thresholds, [100 * row["iou"] if row["iou"] is not None else np.nan for row in subset], label=label)
    cutoff_markers(axis, selected)
    axis.set(xlabel="Probability threshold", ylabel="IoU (%)", title="Validation IoU by dataset source")
    axis.legend(loc="best", fontsize=8)
    axis.grid(alpha=0.2)
    save_plot(fig, directory / "dataset_iou.png")


def plot_distributions(distributions, selected, directory):
    groups = distributions["groups_by_source"]["overall"]
    edges = np.array(distributions["bin_edges"])
    centers = (edges[1:] + edges[:-1]) / 2
    for filename, title, series in (
        ("class_probabilities", "Pre-threshold probability by true class",
         (("ground_truth_pothole", "Pothole", ORANGE), ("ground_truth_background", "Background", BLUE))),
        ("error_probabilities", "Confidence within 0.50 error categories",
         (("correct_pothole", "Correct pothole", GREEN), ("missing_interior", "Missed interior", RED),
          ("missing_boundary", "Missed edge", ORANGE), ("correct_background", "Correct background", BLUE),
          ("false_positive", "False positive", "#8062a3"))),
    ):
        fig, axis = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
        for key, label, color in series:
            if not groups[key]["pixels"]:
                continue
            counts = np.array(groups[key]["counts"])
            percent = 100 * counts / groups[key]["pixels"]
            axis.semilogy(centers, np.where(percent > 0, percent, np.nan), color=color, label=label)
        cutoff_markers(axis, selected)
        axis.set(xlabel="Pothole probability", ylabel="Percent of category per 0.01 bin", title=title, xlim=(0, 1))
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
        save_plot(fig, directory / f"{filename}.png")


def select_examples(cache, thresholds, counts, missing):
    baseline = counts[:, thresholds.index(BASELINE_THRESHOLD)]
    lower = counts[:, thresholds.index(0.30)]
    area = baseline[:, 0] + baseline[:, 2]
    positive = area > 0
    change = np.array([(ratio(tp, tp + fp + fn) or 0.0) for tp, fp, fn, _ in lower]) - np.array(
        [(ratio(tp, tp + fp + fn) or 0.0) for tp, fp, fn, _ in baseline]
    )
    examples = {}

    def select(label, eligible, rank):
        choices = [index for index in np.flatnonzero(eligible) if index not in examples]
        if choices:
            examples[max(choices, key=rank)] = label

    select("Lower cutoff improved", positive & (change > 0), lambda index: change[index])
    select("Lower cutoff worsened", positive & (change < 0), lambda index: -change[index])
    select("Small pothole", cache.small_images, lambda index: baseline[index, 0])
    select("Large pothole", positive, lambda index: area[index])
    select("Irregular boundary", area >= 128, lambda index: missing[index]["boundary"] / np.sqrt(area[index]))
    select("Missing interior", positive, lambda index: missing[index]["missing_interior"])
    select("Missing boundary", positive, lambda index: missing[index]["missing_boundary"])
    sources = np.array([sample.split("/")[1] for sample in cache.ids])
    select("Crack-only image", ~positive & (sources == "crack500"), lambda index: lower[index, 1])
    select("Pothole-free false detection", ~positive, lambda index: lower[index, 1] - baseline[index, 1])
    for sample, label in (
        ("validation/pothole600/0032", "Dark pavement and shadow"),
        ("validation/cracks-and-potholes-in-road/941611_RS_290_290RS070691_00960", "Repair-like labeled region"),
    ):
        if sample in cache.ids:
            examples.setdefault(cache.ids.index(sample), label)
    for source in ("pothole600", "cracks-and-potholes-in-road"):
        eligible = np.flatnonzero(positive & (sources == source))
        ordered = sorted(eligible, key=lambda index: ratio(baseline[index, 0], sum(baseline[index, :3])))
        if ordered:
            examples.setdefault(ordered[len(ordered) // 2], f"{source} median IoU")
    return [{"index": int(index), "id": cache.ids[index], "reason": label, "iou_delta_at_0_30": float(change[index])}
            for index, label in examples.items()]


def error_overlay(mask, target):
    overlay = np.zeros((*target.shape, 3), dtype=np.uint8)
    overlay[mask & target] = (37, 151, 75)
    overlay[~mask & target] = (205, 52, 73)
    overlay[mask & ~target] = (245, 203, 56)
    return overlay


def plot_examples(cache, samples, examples, selected, directory):
    masks_at = (BASELINE_THRESHOLD, 0.40, 0.30, 0.20, selected)
    columns = ("Original RGB", "Ground truth", "Probability", "Mask 0.50", "Mask 0.40", "Mask 0.30",
               "Mask 0.20", f"Selected {selected:.2f}", "Selected errors")
    colors = [Patch(color=color, label=label) for color, label in (
        (GREEN, "True pothole"), (RED, "Missed pothole"), (YELLOW, "False positive"), ("black", "Correct background"),
    )]
    records = []
    for item in examples:
        pair = samples[item["index"]]
        score, truth = native_prediction(cache.probabilities[item["index"]], pair)
        with Image.open(pair.image) as image:
            rgb = np.asarray(image.convert("RGB"))
        masks = [score >= threshold for threshold in masks_at]
        records.append((item, rgb, truth, score, masks))
    fig, axes = plt.subplots((len(records) + 3) // 4, 4, figsize=(13, 2.9 * ((len(records) + 3) // 4)),
                             squeeze=False, layout="constrained")
    for axis in axes.flat:
        axis.axis("off")
    for axis, (item, _, _, score, _) in zip(axes.flat, records):
        heatmap = axis.imshow(score, cmap="magma", vmin=0, vmax=1)
        axis.set_title(f"{item['reason']}\n{item['id'].split('/')[-1]}", fontsize=8)
    fig.colorbar(heatmap, ax=axes, label="Pothole probability", shrink=0.8)
    save_plot(fig, directory / "probability_heatmaps.png")

    for page, start in enumerate(range(0, len(records), 5), start=1):
        group = records[start:start + 5]
        fig, axes = plt.subplots(len(group), len(columns), figsize=(18, 2.27 * len(group) + 0.8),
                                 squeeze=False)
        fig.subplots_adjust(left=0.03, right=0.99, top=0.91, bottom=0.08, hspace=0.55, wspace=0.07)
        for axis, column in zip(axes[0], columns, strict=True):
            axis.set_title(column, fontsize=10, pad=17)
        for axes_row, (item, rgb, truth, score, masks) in zip(axes, group, strict=True):
            panels = (rgb, truth, score, *masks, error_overlay(masks[-1], truth))
            axes_row[0].text(0, 1.02, f"{item['reason']} · {item['id']}", transform=axes_row[0].transAxes, fontsize=8)
            for index, (axis, panel) in enumerate(zip(axes_row, panels, strict=True)):
                axis.imshow(panel, cmap="magma" if index == 2 else "gray", vmin=0, vmax=1)
                axis.axis("off")
        fig.legend(handles=colors, loc="lower center", ncol=4, frameon=False)
        save_plot(fig, directory / f"mask_comparison_{page:02d}.png")
