"""Manifest loading, image decoding and sampling utilities for SRCNet."""

from collections import defaultdict
import csv
from pathlib import Path
import random

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import yaml

MANIPULATIONS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")


def read_config(path):
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def read_manifest(path, root, *, evaluation=False):
    """Load relative image paths and labels from a training or evaluation CSV."""
    expected = {"path", "sample_id", "label", "video_id", "mechanism"}
    if evaluation:
        expected |= {"group", "unit_id", "unit_type"}
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if expected - set(reader.fieldnames or ()):
            raise ValueError(f"Missing manifest columns: {sorted(expected - set(reader.fieldnames or ()))}")
        rows = list(reader)
    if not rows:
        raise ValueError("Manifest is empty")
    identities = set()
    pixels = {}
    for row in rows:
        member = Path(row["path"])
        if member.is_absolute() or ".." in member.parts:
            raise ValueError("Manifest image paths must be relative to the data root")
        row["file"] = Path(root) / member
        row["label"] = int(row["label"])
        if row["label"] not in (0, 1) or not row["sample_id"]:
            raise ValueError("Expected a valid sample ID and binary label")
        key = row["sample_id"]
        if evaluation:
            if row["unit_type"] not in ("image", "video") or not row["unit_id"] or not row["group"]:
                raise ValueError("Expected group, unit_id and image/video unit_type")
            key = (row["group"], row["unit_id"], key)
        elif not row["video_id"]:
            raise ValueError("Training rows require a video_id")
        if key in identities:
            raise ValueError(f"Duplicate manifest entry {key!r}")
        identities.add(key)
        signature = (row["path"], row["label"])
        if pixels.setdefault(row["sample_id"], signature) != signature:
            raise ValueError(f"Inconsistent metadata for sample_id {row['sample_id']!r}")
    return rows


def write_csv(path, rows):
    if not rows:
        raise ValueError("Cannot write an empty table")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    with pending.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def canonical_rgb(path, processor):
    """Decode an image and apply CLIP resize/crop before normalization."""
    with Image.open(path) as image:
        pixels = processor(
            images=image.convert("RGB"), do_rescale=False, do_normalize=False,
            return_tensors="np",
        )["pixel_values"][0]
    if pixels.shape != (3, 224, 224) or not np.isfinite(pixels).all():
        raise ValueError(f"Invalid RGB224 image: {path}")
    return np.rint(pixels).astype(np.uint8)


class FrameDataset(Dataset):
    """Decode one RGB image per manifest row and return its numeric label."""

    def __init__(self, records, processor, augmentation=None):
        self.records = records
        self.processor = processor
        self.augmentation = augmentation

    def __getitem__(self, index):
        row = self.records[index]
        with Image.open(row["file"]) as image:
            image = image.convert("RGB")
            if self.augmentation is not None:
                image = self.augmentation(image)
            tensor = self.processor(images=image, return_tensors="pt")["pixel_values"][0]
        return tensor, row["label"]

    def __len__(self):
        return len(self.records)


def source_augmentation():
    """Construct geometric, blur, color and JPEG augmentations for Stage 1 training."""
    from torchvision.transforms import v2 as T

    return T.Compose([
        T.RandomHorizontalFlip(p=0.5),
        T.RandomAffine(10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        T.RandomApply([T.GaussianBlur(7, sigma=(0.1, 2.0))], p=0.1),
        T.ColorJitter(brightness=0.1, contrast=0.1),
        T.JPEG((40, 100)),
    ])


class VideoStream:
    """Draw balanced samples by cycling through shuffled videos and frames."""

    def __init__(self, records):
        self.by_video = defaultdict(list)
        for row in sorted(records, key=lambda row: row["path"]):
            self.by_video[row["video_id"]].append(row)
        if not self.by_video:
            raise ValueError("Each stream must contain at least one video")
        self.videos = sorted(self.by_video)
        self.video_queue = []
        self.frame_queues = {}

    def take(self, count):
        result = []
        for _ in range(count):
            if not self.video_queue:
                self.video_queue = self.videos.copy()
                random.shuffle(self.video_queue)
            video = self.video_queue.pop()
            if not self.frame_queues.get(video):
                self.frame_queues[video] = self.by_video[video].copy()
                random.shuffle(self.frame_queues[video])
            result.append(self.frame_queues[video].pop())
        return result


def choose_pool_parents(records, count):
    """Select authentic source frames via round-robin sampling (up to 4 per video)."""
    by_video = defaultdict(list)
    for row in records:
        if row["label"] == 0:
            by_video[row["video_id"]].append(row)
    videos = sorted(by_video)
    for frames in by_video.values():
        frames.sort(key=lambda row: row["sample_id"])
    ordered = [by_video[video][i] for i in range(4) for video in videos if i < len(by_video[video])]
    if len(ordered) < count:
        raise ValueError(f"Only {len(ordered)} eligible real frames for a pool of {count}")
    return ordered[:count]
