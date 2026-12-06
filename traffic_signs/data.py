import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from typing import Dict, List, Tuple
from zipfile import ZipFile


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_AISTUDIO_ARCHIVE = Path("/home/aistudio/data/data107275/archive(5).zip")
_AISTUDIO_WORK = Path("/home/aistudio/work")

ARCHIVE = _AISTUDIO_ARCHIVE if _AISTUDIO_ARCHIVE.is_file() else _PROJECT_ROOT / "archive(5).zip"
OUTPUT = _AISTUDIO_WORK / "traffic_signs" if _AISTUDIO_WORK.is_dir() else _PROJECT_ROOT / "outputs"
SPLIT_SEED = 42
SPLIT_VERSION = 1
SPLIT_NAMES = ("train", "val", "test")


@dataclass
class DataIndex:
    archive: Path
    split_id: str
    labels: List[int]
    samples: Dict[str, List[Tuple[str, int]]]
    annotation_rows: int


def read_annotations(contents):
    lines = contents.decode("utf-8-sig").splitlines()
    if not lines:
        raise ValueError("Empty annotations.csv")
    delimiter = "\t" if "\t" in lines[0] else ","
    reader = csv.DictReader(lines, delimiter=delimiter)
    if not {"file_name", "category"}.issubset(reader.fieldnames or ()):
        raise ValueError("annotations.csv must contain file_name and category")

    labels = {}
    rows = 0
    for row in reader:
        file_name = (row["file_name"] or "").strip()
        if not file_name or file_name in (".", "..") or "/" in file_name or "\\" in file_name:
            raise ValueError(f"Expected a plain image file name on CSV line {reader.line_num}")
        try:
            label = int(row["category"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid category on CSV line {reader.line_num}") from error
        if file_name in labels and labels[file_name] != label:
            raise ValueError(f"Conflicting single-label annotations for {file_name}")
        labels[file_name] = label
        rows += 1
    if not labels:
        raise ValueError("annotations.csv contains no images")
    return labels, rows


def stratified_split(labels):
    by_category = defaultdict(list)
    for name, category in sorted(labels.items()):
        by_category[category].append(name)

    splits = {name: [] for name in SPLIT_NAMES}
    for category, names in sorted(by_category.items()):
        random.Random(SPLIT_SEED + category).shuffle(names)
        total = len(names)
        held_out = max(1, (total + 5) // 10)
        val_count = held_out if total >= 2 else 0
        test_count = held_out if total >= 3 else 0
        splits["val"].extend(names[:val_count])
        splits["test"].extend(names[val_count:val_count + test_count])
        splits["train"].extend(names[val_count + test_count:])
    return splits


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary_path = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.close()
            temporary_path.replace(path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()


def load_index(archive=ARCHIVE, output=OUTPUT):
    archive, output = Path(archive), Path(output)
    if not archive.is_file():
        raise FileNotFoundError(f"Dataset ZIP not found: {archive}")
    with ZipFile(archive) as zipped:
        files = [info for info in zipped.infolist() if not info.is_dir()]
        candidates = [info for info in files if PurePosixPath(info.filename).name == "annotations.csv"]
        if len(candidates) != 1:
            raise ValueError(f"Expected one annotations.csv in {archive}, found {len(candidates)}")
        annotation = candidates[0]
        labels, rows = read_annotations(zipped.read(annotation))
        dataset_dir = PurePosixPath(annotation.filename).parent
        split_member = str(dataset_dir / "splits.json")
        supplied_splits = split_member in zipped.namelist()
        splits = json.loads(zipped.read(split_member)) if supplied_splits else stratified_split(labels)
        if supplied_splits:
            if not isinstance(splits, dict) or set(splits) != set(SPLIT_NAMES):
                raise ValueError("splits.json must define train, val and test")
            if any(not isinstance(names, list) or not names
                   or any(not isinstance(name, str) for name in names) for names in splits.values()):
                raise ValueError("Each supplied split must be a nonempty list of image names")
            assigned = [name for names in splits.values() for name in names]
            if len(assigned) != len(labels) or set(assigned) != set(labels):
                raise ValueError("splits.json must assign every annotated image exactly once")
        image_dir = dataset_dir / "images"
        members = {}
        for info in files:
            path = PurePosixPath(info.filename)
            if path.parent == image_dir and path.name in labels:
                if path.name in members:
                    raise ValueError(f"Duplicate ZIP member for {path.name}")
                members[path.name] = info

    missing = sorted(labels.keys() - members.keys())
    if missing:
        raise ValueError(f"Missing {len(missing)} annotated images in {image_dir}: {missing[:5]}")
    digest = hashlib.sha256()
    for name, label in sorted(labels.items()):
        info = members[name]
        digest.update(json.dumps([name, label, info.CRC, info.file_size]).encode("ascii"))

    categories = sorted(set(labels.values()))
    manifest = {
        "version": SPLIT_VERSION,
        "seed": None if supplied_splits else SPLIT_SEED,
        "data_id": digest.hexdigest(),
        "categories": categories,
        "splits": {split: [[name, labels[name]] for name in names] for split, names in splits.items()},
    }
    manifest_path = output / f"split_v{SPLIT_VERSION}.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"Dataset or split does not match {manifest_path}; use a separate output directory")
    else:
        write_json(manifest_path, manifest)

    split_id = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode("ascii")).hexdigest()
    class_index = {category: index for index, category in enumerate(categories)}
    samples = {
        split: [(members[name].filename, class_index[labels[name]]) for name in names]
        for split, names in splits.items()
    }
    return DataIndex(archive, split_id, categories, samples, rows)


def prepare(archive=ARCHIVE, output=OUTPUT):
    index = load_index(archive, output)
    all_labels = Counter(label for samples in index.samples.values() for _, label in samples)
    image_count = sum(all_labels.values())
    print(f"{index.annotation_rows} annotation rows, {image_count} images, {len(index.labels)} categories")
    for split, samples in index.samples.items():
        covered = {label for _, label in samples}
        missing = [category for label, category in enumerate(index.labels) if label not in covered]
        print(f"{split}: {len(samples)} images, {len(covered)} categories; missing: {missing}")
    print("Categories with fewer than 10 images:", {
        index.labels[label]: count for label, count in sorted(all_labels.items()) if count < 10
    })
    print(f"Split: {Path(output) / f'split_v{SPLIT_VERSION}.json'} ({index.split_id[:12]})")
