"""Screen thumbnail similarity and optionally export the filtered dataset."""

import argparse
import csv
from collections import Counter, defaultdict
from filecmp import cmp
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image, ImageOps


EXPORT_THRESHOLD = 0.97
MIN_PER_CATEGORY = 30


def load_thumbnails(archive_path):
    labels = {}
    file_contents = {}
    pixel_contents = {}
    thumbnails = []
    with ZipFile(archive_path) as archive:
        annotations = archive.read("annotations.csv").decode("utf-8-sig")
        for row in csv.DictReader(annotations.splitlines()):
            name, category = row["file_name"], int(row["category"])
            if labels.setdefault(name, category) != category:
                raise ValueError(f"Conflicting annotations for {name}")

        names, categories = [], []
        for name, category in sorted(labels.items()):
            contents = archive.read(f"images/{name}")
            digest = sha256(contents).digest()
            if digest in file_contents:
                if file_contents[digest] != category:
                    raise ValueError(f"Conflicting labels for identical files, including {name}")
                continue
            file_contents[digest] = category

            with Image.open(BytesIO(contents)) as source:
                rgb = ImageOps.exif_transpose(source).convert("RGB")
            key = (rgb.size, sha256(rgb.tobytes()).digest())
            if key in pixel_contents:
                if pixel_contents[key] != category:
                    raise ValueError(f"Conflicting labels for identical images, including {name}")
                continue
            pixel_contents[key] = category

            gray = rgb.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
            pixels = np.asarray(gray, dtype=np.float32).ravel()
            pixels -= pixels.mean()
            magnitude = np.linalg.norm(pixels)
            thumbnails.append(pixels / magnitude if magnitude else pixels)
            names.append(name)
            categories.append(category)
    print("Files, distinct files, distinct decoded images:", len(labels), len(file_contents), len(names))
    return names, categories, np.stack(thumbnails), Counter(labels.values())


def report_threshold(similarity, names, categories, threshold):
    parents = list(range(len(names)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    pairs = np.argwhere(np.triu(similarity >= threshold, k=1))
    for left, right in pairs:
        parents[root(int(right))] = root(int(left))

    groups = defaultdict(list)
    for index in range(len(names)):
        groups[root(index)].append(index)
    representatives = {}
    for group in groups.values():
        if len({categories[index] for index in group}) == 1:
            first = group[0]
            representatives[names[first]] = categories[first]
    support = Counter(representatives.values())

    counted = sum(support.values())
    print(f"rho >= {threshold}: {len(pairs)} pairs, {len(groups)} groups,"
          f" {len(groups) - counted} mixed-label groups, {max(map(len, groups.values()))} max group size")
    for minimum in (20, 30, 40, 50):
        enough = [count for count in support.values() if count >= minimum]
        print(f"  at least {minimum} groups: {len(enough)} classes, {sum(enough)} representatives")
    ranked = sorted(pairs, key=lambda pair: similarity[tuple(pair)], reverse=True)
    for left, right in ranked[:5]:
        print(f"  {names[left]} / {names[right]}: {similarity[left, right]:.6f}")
    return representatives, support


def export_dataset(source, output, representatives, original, exact, grouped):
    from traffic_signs.data import load_index

    retained = {name for name, category in representatives.items() if grouped[category] >= MIN_PER_CATEGORY}
    output.mkdir(parents=True, exist_ok=True)
    archive_path = output / "tsrd_clean.zip"
    if source.resolve() == archive_path.resolve():
        raise ValueError("The cleaned archive must differ from the source archive")
    with NamedTemporaryFile(dir=output, delete=False) as stream:
        temporary_path = Path(stream.name)
    try:
        with ZipFile(source) as archive, ZipFile(temporary_path, "w") as cleaned:
            rows = csv.DictReader(archive.read("annotations.csv").decode("utf-8-sig").splitlines())
            annotations = StringIO(newline="")
            writer = csv.DictWriter(annotations, fieldnames=rows.fieldnames)
            writer.writeheader()
            writer.writerows(row for row in rows if row["file_name"] in retained)
            cleaned.writestr(ZipInfo("annotations.csv"), annotations.getvalue())
            for name in sorted(retained):
                member = f"images/{name}"
                cleaned.writestr(ZipInfo(member), archive.read(member))
        if archive_path.exists():
            if not cmp(temporary_path, archive_path, shallow=False):
                raise ValueError(f"Different cleaned archive already exists in {output}; use a separate directory")
        else:
            temporary_path.replace(archive_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    index = load_index(archive_path, output)
    splits = {
        split: Counter(index.labels[label] for _, label in samples)
        for split, samples in index.samples.items()
    }
    stats_path = output / "class_counts.csv"
    with stats_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ("category", "original_files", "exact_unique", "candidate_groups", "train", "val", "test", "total")
        )
        for category in sorted(original):
            counts = [splits[split][category] for split in ("train", "val", "test")]
            writer.writerow((category, original[category], exact[category], grouped[category], *counts, sum(counts)))
    counts = {split: len(samples) for split, samples in index.samples.items()}
    print(f"Exported {len(retained)} images in {len(index.labels)} classes to {archive_path}")
    print(f"Split {index.split_id[:12]}: {counts}")
    print(f"Category counts: {stats_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--export", type=Path, metavar="DIR", help="Write the cleaned ZIP, split, and class counts")
    args = parser.parse_args()
    names, categories, thumbnails, original = load_thumbnails(args.archive)
    similarity = thumbnails @ thumbnails.T
    for threshold in (0.995, 0.99, 0.98, EXPORT_THRESHOLD):
        representatives, grouped = report_threshold(similarity, names, categories, threshold)
    if args.export is not None:
        export_dataset(args.archive, args.export, representatives, original, Counter(categories), grouped)


if __name__ == "__main__":
    main()
