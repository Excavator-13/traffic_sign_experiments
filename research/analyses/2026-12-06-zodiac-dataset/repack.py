import argparse
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo


SELECTION = Path(__file__).with_name("selected_images.csv")
ARCHIVE_SHA256 = "d2af50994583ba5261fe48b3e7daa3ccc66d6e281d996d7fa5fc2b720d83685c"
SPLIT_NAMES = {"test": "test", "valid": "val", "train": "train"}


def write_member(archive, name, data):
    info = ZipInfo(name)
    # Match the original ZIP's Unix metadata on every platform.
    info.create_system = 3
    archive.writestr(info, data)


def repack(source, destination):
    with SELECTION.open(encoding="utf-8", newline="") as stream:
        images = list(csv.DictReader(stream))
    labels = sorted({PurePosixPath(row["source"]).parts[1] for row in images})
    categories = {label: number for number, label in enumerate(labels)}
    splits = {split: [] for split in SPLIT_NAMES.values()}
    annotations = io.StringIO(newline="")
    writer = csv.writer(annotations)
    writer.writerow(("file_name", "category"))

    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / "zodiac_300.zip"
    with TemporaryDirectory(dir=destination) as temporary:
        pending = Path(temporary) / archive.name
        with ZipFile(pending, "w") as zipped:
            for row in images:
                relative = PurePosixPath(row["source"])
                src_split, label, _ = relative.parts
                path = source.joinpath(*relative.parts)
                data = path.read_bytes()
                digest = hashlib.sha256(data).hexdigest()
                if digest != row["source_sha256"]:
                    raise ValueError(f"Image SHA-256 does not match the frozen selection: {path}")
                name = row["archive_name"]
                writer.writerow((name, categories[label]))
                splits[SPLIT_NAMES[src_split]].append(name)
                write_member(zipped, f"images/{name}", data)
            write_member(zipped, "annotations.csv", annotations.getvalue())
            write_member(zipped, "splits.json", json.dumps(splits, sort_keys=True))
            write_member(zipped, "categories.json", json.dumps(categories, sort_keys=True))

        digest = hashlib.sha256()
        with pending.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != ARCHIVE_SHA256:
            raise ValueError(f"Packed ZIP SHA-256 does not match the frozen archive: {digest.hexdigest()}")
        pending.replace(archive)

    print(f"{archive} | SHA-256 {ARCHIVE_SHA256}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild the frozen zodiac ZIP from the original images")
    parser.add_argument("source", type=Path, help="Extracted signs directory with train, valid and test")
    parser.add_argument("destination", type=Path, help="Directory for zodiac_300.zip")
    args = parser.parse_args()
    repack(args.source, args.destination)
