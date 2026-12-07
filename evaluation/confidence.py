"""Describe foreground and background probabilities, including missed edges."""

from collections import defaultdict

import numpy as np

from inference.segmentation import BASELINE_THRESHOLD


SCORE_EDGES = np.arange(101, dtype=np.float32) / 100
GROUPS = (
    "ground_truth_pothole", "ground_truth_background", "correct_pothole",
    "missing_interior", "missing_boundary", "correct_background", "false_positive",
)


def pothole_interior(target):
    """A pixel is interior when all nine pixels in its 3x3 window are pothole."""
    padded = np.pad(target, 1, constant_values=False)
    height, width = target.shape
    interior = target.copy()
    for row in range(3):
        for col in range(3):
            interior &= padded[row:row + height, col:col + width]
    return interior


def confidence_distributions(cache):
    histograms = defaultdict(lambda: {name: np.zeros(100, dtype=np.int64) for name in GROUPS})
    missing_by_frame = []
    for sample_id, score, truth in zip(cache.ids, cache.probabilities, cache.targets, strict=True):
        interior = pothole_interior(truth)
        predicted = score >= BASELINE_THRESHOLD
        missed_inside = interior & ~predicted
        missed_edge = truth & ~interior & ~predicted
        masks = (truth, ~truth, truth & predicted, missed_inside, missed_edge,
                 ~truth & ~predicted, ~truth & predicted)
        source = sample_id.split("/")[1]
        for group, mask in zip(GROUPS, masks, strict=True):
            counts = np.histogram(score[mask], bins=SCORE_EDGES)[0]
            histograms["overall"][group] += counts
            histograms[source][group] += counts
        missing_by_frame.append({
            "boundary": int((truth & ~interior).sum()),
            "missing_interior": int(missed_inside.sum()),
            "missing_boundary": int(missed_edge.sum()),
        })

    def describe(counts):
        pixels = int(counts.sum())
        return {
            "pixels": pixels,
            "counts": counts.tolist(),
            "fraction_below_0_10": float(counts[:10].sum() / pixels) if pixels else None,
            "fraction_below_0_25": float(counts[:25].sum() / pixels) if pixels else None,
            "fraction_0_25_to_0_50": float(counts[25:50].sum() / pixels) if pixels else None,
        }

    return {
        "baseline_threshold": BASELINE_THRESHOLD,
        "bin_edges": [tick / 100 for tick in range(101)],
        "groups_by_source": {
            source: {name: describe(counts) for name, counts in groups.items()}
            for source, groups in histograms.items()
        },
    }, missing_by_frame
