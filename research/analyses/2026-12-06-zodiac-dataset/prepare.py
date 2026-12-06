import argparse
import csv
import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


SPLITS = {"test": "test", "valid": "val", "train": "train"}
SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
THRESHOLD = 0.99
TRAIN_PER_CLASS = 300
SEED = 42


@dataclass
class Sample:
    path: Path
    source_hash: str
    pixel_id: tuple | None = None
    thumbnail: np.ndarray | None = None
    error: str | None = None

    @property
    def label(self):
        return self.path.parent.name

    @property
    def split(self):
        return self.path.parent.parent.name


def inspect(path):
    data = path.read_bytes()
    sample = Sample(path, hashlib.sha256(data).hexdigest())
    try:
        with Image.open(io.BytesIO(data)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            sample.pixel_id = image.size, hashlib.sha256(image.tobytes()).digest()
            thumb = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS),
                               dtype=np.float32).ravel()
            thumb -= thumb.mean()
            sample.thumbnail = thumb / (np.linalg.norm(thumb) or 1)
    except UnidentifiedImageError:
        sample.error = "Unidentified image format"
    except (OSError, ValueError) as error:
        sample.error = str(error)
    return sample


def find_groups(samples):
    parent = list(range(len(samples)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    pixels = {}
    duplicate_pairs = []
    for index, sample in enumerate(samples):
        prior = pixels.setdefault(sample.pixel_id, index)
        if prior != index:
            parent[index] = prior
            duplicate_pairs.append((prior, index, "pixels", None))

    thumbs = np.stack([sample.thumbnail for sample in samples])
    for start in range(0, len(samples), 256):
        scores = thumbs[start:start + 256] @ thumbs.T
        rows, columns = np.where(scores >= THRESHOLD)
        for row, right in zip(rows, columns):
            left = start + row
            if left >= right or samples[left].pixel_id == samples[right].pixel_id:
                continue
            parent[root(right)] = root(left)
            duplicate_pairs.append((left, right, "thumbnail", round(float(scores[row, right]), 7)))

    groups = defaultdict(list)
    for index, sample in enumerate(samples):
        groups[root(index)].append(sample)
    return groups.values(), duplicate_pairs


def prepare(source, destination):
    paths = sorted(path for path in source.glob("*/*/*")
                   if path.is_file() and not path.name.startswith("."))
    image_paths = [path for path in paths if path.suffix.lower() in SUFFIXES]
    with ThreadPoolExecutor(max_workers=8) as executor:
        inspected = list(executor.map(inspect, image_paths))
    samples = [sample for sample in inspected if sample.error is None]
    invalid = {str(sample.path.relative_to(source)): sample.error
               for sample in inspected if sample.error is not None}
    categories = {label: index for index, label in enumerate(sorted({s.label for s in samples}))}
    if len(categories) != 12 or {s.split for s in samples} != set(SPLITS):
        raise ValueError("Expected 12 classes and train, valid, test directories")

    groups, pairs = find_groups(samples)
    selected = []
    train = defaultdict(list)
    for group in groups:
        if len({sample.label for sample in group}) > 1:
            continue
        representative = min(group, key=lambda sample: (tuple(SPLITS).index(sample.split), sample.path))
        if representative.split == "train":
            train[representative.label].append(representative)
        else:
            selected.append(representative)
    for label, category in categories.items():
        eligible = sorted(train[label], key=lambda sample: sample.path)
        if len(eligible) < TRAIN_PER_CLASS:
            raise ValueError(f"Not enough deduplicated training images for {label}")
        selected.extend(random.Random(SEED + category).sample(eligible, TRAIN_PER_CLASS))
    selected.sort(key=lambda sample: sample.path)

    splits = {name: [] for name in ("train", "val", "test")}
    annotations = io.StringIO(newline="")
    writer = csv.writer(annotations)
    writer.writerow(("file_name", "category"))
    counts = {split: Counter() for split in splits}
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / "zodiac_300.zip"
    with TemporaryDirectory(dir=destination) as temp:
        pending = Path(temp) / archive.name
        with ZipFile(pending, "w") as zipped:
            for index, sample in enumerate(selected):
                name = f"{index:05d}{sample.path.suffix.lower()}"
                split = SPLITS[sample.split]
                data = sample.path.read_bytes()
                if hashlib.sha256(data).hexdigest() != sample.source_hash:
                    raise ValueError(f"Image changed during export: {sample.path}")
                writer.writerow((name, categories[sample.label]))
                splits[split].append(name)
                counts[split][sample.label] += 1
                zipped.writestr(ZipInfo(f"images/{name}"), data)
            if any(set(count) != set(categories) for count in counts.values()):
                raise ValueError("A final split lacks one or more classes")
            zipped.writestr(ZipInfo("annotations.csv"), annotations.getvalue())
            zipped.writestr(ZipInfo("splits.json"), json.dumps(splits, sort_keys=True))
            zipped.writestr(ZipInfo("categories.json"), json.dumps(categories, sort_keys=True))
        pending.replace(archive)

    selected_index = {sample.path: f"{index:05d}{sample.path.suffix.lower()}"
                      for index, sample in enumerate(selected)}
    with (destination / "selection.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source", "source_sha256", "archive_name"))
        writer.writerows((sample.path.relative_to(source), sample.source_hash,
                          selected_index.get(sample.path, "")) for sample in inspected)
    audit = {
        "input_image_counts": dict(Counter(sample.split for sample in inspected)),
        "excluded_non_images": [str(path.relative_to(source)) for path in paths
                               if path.suffix.lower() not in SUFFIXES],
        "decode_errors": invalid,
        "categories": categories,
        "final_counts": counts,
        "groups_with_mixed_labels": sum(len({sample.label for sample in group}) > 1 for group in groups),
        "cross_split_pairs": [
            [str(samples[left].path.relative_to(source)), str(samples[right].path.relative_to(source)), kind, score]
            for left, right, kind, score in pairs if samples[left].split != samples[right].split
        ],
    }
    (destination / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({split: sum(count.values()) for split, count in counts.items()}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare a deduplicated zodiac train/validation/test ZIP")
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.destination)
