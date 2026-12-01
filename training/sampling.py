"""Allocate positive and negative repeats within the existing epoch budget."""

from PIL import Image
import torch
from torch.utils.data import Sampler

from data.potmix import binary_pothole_mask


def _contains_pothole(mask_path, image_size):
    height, width = image_size
    with Image.open(mask_path) as mask:
        # Nearest-neighbor resizing matches the training loader's label grid.
        resized = mask.resize((width, height), Image.Resampling.NEAREST)
        return bool(binary_pothole_mask(resized).any())


class SourcePositiveSampler(Sampler[int]):
    """Keep all positives and reserve draws for source positives and hard negatives."""

    def __init__(self, samples, image_size, source, generator, *, repeat_negative_ids=()):
        self.source = source
        self.generator = generator
        self.positives, self.negatives, self.repeats = [], [], []
        for index, pair in enumerate(samples):
            if _contains_pothole(pair.mask, image_size):
                self.positives.append(index)
                if pair.sample_id.split("/")[1] == source:
                    self.repeats.append(index)
            else:
                self.negatives.append(index)
        if not self.repeats:
            raise ValueError(f"No positive training masks for source {source!r} at the requested size.")
        self.negative_draws = len(self.negatives) - len(self.repeats)
        if self.negative_draws <= 0:
            raise ValueError("Source boosting needs enough negative images to retain a negative draw.")
        self.negative_repeats = []
        if repeat_negative_ids:
            if len(repeat_negative_ids) != len(set(repeat_negative_ids)):
                raise ValueError("Repeated negative IDs must be unique.")
            if len(repeat_negative_ids) >= self.negative_draws:
                raise ValueError("Repeated negatives must leave room for random negative draws.")
            available = {samples[index].sample_id: index for index in self.negatives}
            for sample_id in repeat_negative_ids:
                if sample_id not in available:
                    raise ValueError(f"Repeated negative ID is not a pothole-negative training sample: {sample_id}")
                self.negative_repeats.append(available[sample_id])

    def __len__(self):
        return len(self.positives) + len(self.negatives)

    def __iter__(self):
        negative_order = torch.randperm(len(self.negatives), generator=self.generator).tolist()
        random_draws = self.negative_draws - len(self.negative_repeats)
        negatives = [self.negatives[index] for index in negative_order[:random_draws]]
        negatives.extend(self.negative_repeats)
        epoch = self.positives + self.repeats + negatives
        order = torch.randperm(len(epoch), generator=self.generator).tolist()
        return iter(epoch[index] for index in order)
