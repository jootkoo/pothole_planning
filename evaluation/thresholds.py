"""Compute threshold metrics from one frozen model pass over each image."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from data.potmix import binary_pothole_mask
from inference.segmentation import BASELINE_THRESHOLD, infer_probabilities, restore_probabilities
from training.segmentation import BinaryMetrics


COARSE_THRESHOLDS = tuple(tick / 100 for tick in range(10, 91, 5))
SMALL_AREA_FRACTION = 0.01
SMALL_DETECTION_IOU = 0.50
COUNT_KEYS = ("tp", "fp", "fn", "tn")
RATE_KEYS = (
    "iou", "dice", "precision", "recall", "fpr", "fnr", "small_recall",
    "small_detection_recall", "negative_image_fp_rate", "negative_pixel_fpr",
    "predicted_area_fraction",
)


@dataclass(frozen=True)
class Predictions:
    ids: tuple[str, ...]
    probabilities: np.ndarray
    targets: np.ndarray

    @property
    def small_images(self):
        area = self.targets.sum(axis=(1, 2))
        return (area > 0) & (area <= SMALL_AREA_FRACTION * self.targets[0].size)


def cache_predictions(model, dataset, device, batch_size, workers):
    loader = DataLoader(
        dataset, batch_size=batch_size, num_workers=workers,
        shuffle=False, pin_memory=device.type == "cuda",
    )
    shape = (len(dataset), *dataset.image_size)
    scores = np.empty(shape, dtype=np.float32)
    targets = np.empty(shape, dtype=bool)
    ids = []
    for batch in loader:
        probabilities = infer_probabilities(model, batch["image"], device).cpu()
        if probabilities.shape != batch["mask"].shape:
            raise ValueError("Probability maps and ground-truth masks must have matching shapes.")
        start = len(ids)
        ids.extend(batch["id"])
        scores[start:len(ids)] = probabilities[:, 0].numpy()
        targets[start:len(ids)] = batch["mask"][:, 0].numpy()
    if tuple(ids) != tuple(pair.sample_id for pair in dataset.samples):
        raise ValueError("The cached predictions do not match the dataset's sample order.")
    return Predictions(tuple(ids), scores, targets)


def native_prediction(score, pair):
    with Image.open(pair.mask) as mask:
        target = binary_pothole_mask(mask).astype(bool)
    restored = restore_probabilities(torch.from_numpy(score), target.shape)
    return restored.numpy(), target


def pixel_counts(probabilities, targets, thresholds):
    """Return T rows of TP, FP, FN, TN using inclusive probability cutoffs."""
    if probabilities.shape != targets.shape:
        raise ValueError("Probability maps and ground-truth masks must have matching shapes.")
    cutoffs = np.asarray(thresholds, dtype=probabilities.dtype)
    if cutoffs.ndim != 1 or not len(cutoffs) or not np.all((cutoffs > 0) & (cutoffs < 1)):
        raise ValueError("Expected at least one probability threshold between 0 and 1.")
    if np.any(np.diff(cutoffs) <= 0):
        raise ValueError("Probability thresholds must be in strictly increasing order.")

    # A bin index counts how many thresholds a score meets. Reverse cumulative
    # counts evaluate all thresholds without repeated model passes or masks.
    bins = np.searchsorted(cutoffs, probabilities, side="right")
    all_bins = np.bincount(bins.ravel(), minlength=len(cutoffs) + 1)
    positive_bins = np.bincount(bins[targets.astype(bool, copy=False)], minlength=len(cutoffs) + 1)
    predicted = all_bins[::-1].cumsum()[::-1][1:]
    tp = positive_bins[::-1].cumsum()[::-1][1:]
    fp = predicted - tp
    return np.stack((tp, fp, positive_bins.sum() - tp, all_bins.sum() - positive_bins.sum() - fp), axis=1)


def count_frames(cache, thresholds, *, native_pairs=None):
    # Native scoring uses each original label and restores the matching cached probabilities.
    if native_pairs is not None and tuple(pair.sample_id for pair in native_pairs) != cache.ids:
        raise ValueError("Native frames must match the prediction cache.")
    counts = np.empty((len(cache.ids), len(thresholds), len(COUNT_KEYS)), dtype=np.int64)
    for index, (score, truth) in enumerate(zip(cache.probabilities, cache.targets, strict=True)):
        if native_pairs is not None:
            score, truth = native_prediction(score, native_pairs[index])
        counts[index] = pixel_counts(score, truth, thresholds)
    return counts


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def aggregate(frame_counts, small_images):
    tp, fp, fn, tn = frame_counts.T
    meter = BinaryMetrics()
    meter.tp, meter.fp, meter.fn, meter.tn = map(int, frame_counts.sum(axis=0))
    negatives = (tp + fn) == 0
    negative_images = int(negatives.sum())
    negative_fp = int(fp[negatives].sum())
    negative_hits = int(np.count_nonzero(fp[negatives]))
    small_tp = int(tp[small_images].sum())
    small_gt = int((tp[small_images] + fn[small_images]).sum())
    small_count = int(small_images.sum())
    small_union = (tp + fp + fn)[small_images]
    small_hits = int(np.count_nonzero((small_union > 0) & (tp[small_images] >= SMALL_DETECTION_IOU * small_union)))
    return {
        **meter.compute(),
        "images": len(frame_counts),
        "fpr": ratio(meter.fp, meter.fp + meter.tn),
        "fnr": ratio(meter.fn, meter.fn + meter.tp),
        "negative_images": negative_images,
        "negative_images_with_fp": negative_hits,
        "negative_image_fp_rate": ratio(negative_hits, negative_images),
        "negative_fp_pixels": negative_fp,
        "negative_pixel_fpr": ratio(negative_fp, int((fp[negatives] + tn[negatives]).sum())),
        "small_images": small_count,
        "small_recall": ratio(small_tp, small_gt),
        "small_images_detected": small_hits,
        "small_detection_recall": ratio(small_hits, small_count),
        "predicted_area_fraction": ratio(meter.tp + meter.fp, int(frame_counts.sum())),
        "target_area_fraction": ratio(meter.tp + meter.fn, int(frame_counts.sum())),
        "predicted_to_target_area_ratio": ratio(meter.tp + meter.fp, meter.tp + meter.fn),
    }


def summarize(cache, thresholds, frame_counts):
    groups = defaultdict(list)
    for index, sample_id in enumerate(cache.ids):
        groups[sample_id.split("/")[1]].append(index)
    masks = {"overall": np.arange(len(cache.ids)), **dict(sorted(groups.items()))}
    small = cache.small_images
    rows = []
    for column, cutoff in enumerate(thresholds):
        for source, indices in masks.items():
            metrics = aggregate(frame_counts[indices, column], small[indices])
            rows.append({"threshold": cutoff, "source": source, **metrics})
    references = {row["source"]: row for row in rows if row["threshold"] == BASELINE_THRESHOLD}
    if references:
        for row in rows:
            for key in RATE_KEYS:
                original = references[row["source"]][key]
                row[f"{key}_delta_pp"] = (
                    100 * (row[key] - original) if original is not None and row[key] is not None else None
                )
    return rows


def verify_baseline(rows, reference):
    measured = {row["source"]: row for row in rows}
    for source, expected in {"overall": reference["overall"], **reference["by_source"]}.items():
        actual = measured.get(source)
        if actual is None or any(actual[key] != expected[key] for key in COUNT_KEYS):
            raise ValueError(f"0.50 baseline mismatch for {source}. Expected {expected}; measured {actual}.")
        if "images" in expected and actual["images"] != expected["images"]:
            raise ValueError(f"0.50 baseline image count mismatch for {source}.")
    if set(measured) != {"overall", *reference["by_source"]}:
        raise ValueError("The validation sources differ from the published baseline.")


def candidates(rows):
    overall = [row for row in rows if row["source"] == "overall"]
    baseline = next(row for row in overall if row["threshold"] == BASELINE_THRESHOLD)

    def by_iou(row):
        return row["iou"], -abs(row["threshold"] - BASELINE_THRESHOLD)

    precision_ok = [row for row in overall if row["precision"] is not None and row["precision"] >= baseline["precision"]]
    balanced = [row for row in overall if row["precision"] is not None and row["recall"] is not None]
    return {
        "baseline": baseline,
        "highest_iou": max(overall, key=by_iou),
        "highest_dice": max(overall, key=lambda row: (row["dice"], *by_iou(row))),
        "precision_recall_balance": max(balanced, key=lambda row: (min(row["precision"], row["recall"]), *by_iou(row))),
        "highest_recall_at_baseline_precision": max(precision_ok, key=lambda row: (row["recall"], *by_iou(row))),
        "best_small_detection": max(
            overall, key=lambda row: (row["small_detection_recall"] or 0, row["small_recall"] or 0, *by_iou(row)),
        ),
    }


def choose_threshold(options, native_rows):
    """Require a material validation IoU gain and confirm the restored-mask grid."""
    baseline = options["baseline"]
    best = options["highest_iou"]
    if best["threshold"] == BASELINE_THRESHOLD:
        return BASELINE_THRESHOLD, "0.50 had the highest validation IoU."
    if best["iou"] - baseline["iou"] < 0.005:
        return BASELINE_THRESHOLD, "The validation IoU gain was below 0.5 percentage points."
    native = {row["threshold"]: row for row in native_rows if row["source"] == "overall"}
    if native[best["threshold"]]["iou"] < native[BASELINE_THRESHOLD]["iou"]:
        return BASELINE_THRESHOLD, "The top 256-grid threshold reduced IoU after restoring masks to the native grid."
    return best["threshold"], "The highest-IoU validation threshold gained at least 0.5 percentage points and held up on restored masks."
