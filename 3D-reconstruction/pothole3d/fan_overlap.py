"""Audit Fan image overlap against the official PotMix splits, including Pothole-600."""

import hashlib

import numpy as np
from PIL import Image, ImageDraw

from data.potmix import PotMixDataset


MAX_HASH_DISTANCE = 8


def signature(path):
    from scipy.fft import dctn

    with path.open("rb") as stream:
        file_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        pixels = hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode())
        pixels.update(rgb.tobytes())
        small = rgb.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    spectrum = dctn(np.asarray(small, dtype=np.float32), norm="ortho")[:8, :8].ravel()[1:]
    perceptual = int.from_bytes(np.packbits(spectrum > np.median(spectrum)).tobytes(), "big")
    return file_hash, pixels.hexdigest(), perceptual


def audit_overlap(samples, potmix_root, output):
    references = {}
    for split in ("training", "validation", "testing"):
        for pair in PotMixDataset(potmix_root, split, (256, 256)).samples:
            references[pair.sample_id] = (pair.image, signature(pair.image))
    print(f"Indexed {len(references)} PotMix images for exact and perceptual overlap.", flush=True)
    records = {}
    previews = []
    for sample in samples:
        path = sample.path("rgb")
        file_hash, pixel_hash, perceptual = signature(path)
        matches = []
        nearest = min(references, key=lambda item: (perceptual ^ references[item][1][2]).bit_count())
        nearest_distance = (perceptual ^ references[nearest][1][2]).bit_count()
        for sample_id, (_, (other_file, other_pixels, other_hash)) in references.items():
            distance = (perceptual ^ other_hash).bit_count()
            if file_hash == other_file:
                kind = "exact_file"
            elif pixel_hash == other_pixels:
                kind = "exact_pixels"
            elif distance <= MAX_HASH_DISTANCE:
                kind = "visual_candidate"
            else:
                continue
            matches.append({"potmix_id": sample_id, "type": kind, "hash_distance": distance})
        records[sample.frame_id] = {
            "rgb_sha256": file_hash, "flagged": bool(matches), "matches": matches,
            "nearest_potmix_id": nearest, "nearest_hash_distance": nearest_distance,
        }
        previews.extend((sample.frame_id, path, match["potmix_id"], references[match["potmix_id"]][0],
                         match["hash_distance"]) for match in matches)
    if not previews:
        closest = sorted(samples, key=lambda sample: records[sample.frame_id]["nearest_hash_distance"])[:6]
        for sample in closest:
            result = records[sample.frame_id]
            nearest = result["nearest_potmix_id"]
            previews.append((sample.frame_id, sample.path("rgb"), nearest, references[nearest][0],
                             result["nearest_hash_distance"]))
    if previews:
        save_overlap_previews(output, previews[:24])
    return {
        "potmix_root": str(potmix_root), "reference_images": len(references),
        "pothole600_images": sum(item.split("/")[1] == "pothole600" for item in references),
        "hash_distance_cutoff": MAX_HASH_DISTANCE,
        "method": "File SHA-256, decoded RGB SHA-256, and 63-bit low-frequency DCT perceptual hash.",
        "frames": records,
    }


def save_overlap_previews(output, pairs):
    canvas = Image.new("RGB", (840, 150 * len(pairs)), "white")
    draw = ImageDraw.Draw(canvas)
    for row, (frame_id, path, other_id, other_path, distance) in enumerate(pairs):
        y = 150 * row
        draw.text((8, y + 4), f"Fan {frame_id}   distance {distance}", fill="black")
        draw.text((300, y + 4), other_id, fill="black")
        for x, image_path in ((8, path), (300, other_path)):
            with Image.open(image_path) as image:
                preview = image.convert("RGB")
                preview.thumbnail((270, 125), Image.Resampling.LANCZOS)
                canvas.paste(preview, (x, y + 21))
    canvas.save(output)
