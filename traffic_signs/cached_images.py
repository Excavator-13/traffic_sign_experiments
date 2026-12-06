import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from PIL import Image, ImageOps, __version__ as pillow_version

from .data import load_index


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_training_images(index, output, max_side):
    if not isinstance(max_side, int) or max_side < 1:
        raise ValueError("The training image long edge must be a positive integer")
    identity = {
        "version": 1, "split_id": index.split_id, "max_side": max_side,
        "resize": "lanczos", "format": "png", "pillow": pillow_version,
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("ascii")).hexdigest()
    cache = Path(output) / "input_cache"
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / f"train_{max_side}_{key}.zip"
    if not archive.exists():
        resized = 0
        with TemporaryDirectory(dir=cache) as temporary:
            pending = Path(temporary) / archive.name
            with ZipFile(index.archive) as source, ZipFile(pending, "w") as target:
                for member, _ in index.samples["train"]:
                    raw = source.read(member)
                    with Image.open(io.BytesIO(raw)) as image:
                        if max(image.size) > max_side:
                            image = ImageOps.exif_transpose(image).convert("RGB")
                            image.thumbnail((max_side, max_side), getattr(Image, "Resampling", Image).LANCZOS)
                            buffer = io.BytesIO()
                            image.save(buffer, format="PNG", compress_level=1)
                            raw = buffer.getvalue()
                            resized += 1
                    target.writestr(ZipInfo(member), raw)
                manifest = {**identity, "images": len(index.samples["train"]), "resized": resized}
                target.writestr(ZipInfo("manifest.json"), json.dumps(manifest, sort_keys=True))
            pending.replace(archive)
    with ZipFile(archive) as zipped:
        manifest = json.loads(zipped.read("manifest.json"))
        if any(manifest.get(key) != value for key, value in identity.items()):
            raise ValueError(f"Training image cache identity does not match: {archive}")
    return archive, {**manifest, "sha256": sha256(archive)}


def main():
    parser = argparse.ArgumentParser(description="Prepare an offline training image cache")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-side", type=int, default=448)
    args = parser.parse_args()
    index = load_index(args.archive, args.output)
    archive, manifest = prepare_training_images(index, args.output, args.max_side)
    print(json.dumps({"archive": str(archive), **manifest}, indent=2))


if __name__ == "__main__":
    main()
