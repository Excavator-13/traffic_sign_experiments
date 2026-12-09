"""Notebook entry points for the shared preflight and first-round experiments."""

from pathlib import Path

import paddle

from .cached_images import prepare_training_images, sha256
from .data import load_index, write_json
from .training import run, select_device

ARCHIVE = Path("outputs/zodiac/zodiac_300.zip")
OUTPUT = Path("outputs/zodiac_cap448")
TRAIN_MAX_SIDE = 448
SEED = 42
SPLIT_ID = "b1e1326f54b34bc686ab21d4a0d350b763afd12976ab34c1b928931e3c5f4ccf"
ARCHIVE_SHA256 = "d2af50994583ba5261fe48b3e7daa3ccc66d6e281d996d7fa5fc2b720d83685c"


def preflight(device=None):
    """Check the data pack, split, Paddle runtime and 448 training cache."""

    assert paddle.__version__ == "2.4.0", paddle.__version__
    assert sha256(ARCHIVE) == ARCHIVE_SHA256, ARCHIVE
    index = load_index(ARCHIVE, OUTPUT)
    counts = {split: len(samples) for split, samples in index.samples.items()}
    assert counts == {"train": 3600, "val": 650, "test": 660}, counts
    assert index.split_id == SPLIT_ID, index.split_id

    selected = select_device(device)
    assert (paddle.ones([1]) + 1).numpy().item() == 2
    _, train_inputs = prepare_training_images(index, OUTPUT, TRAIN_MAX_SIDE)
    assert train_inputs["images"] == 3600 and train_inputs["resized"] == 3135, train_inputs
    write_json(OUTPUT / "preflight.json", {
        "status": "pass",
        "split_id": index.split_id,
        "counts": counts,
        "paddle": paddle.__version__,
        "device": selected,
        "train_inputs": train_inputs,
    })
    print(f"预检通过 | {selected} | {index.split_id[:12]}")
    return {"index": index, "device": selected, "counts": counts, "train_inputs": train_inputs}


def run_assigned(*experiments, seed=SEED):
    """Run one or more first-round configurations with the shared settings."""

    device = select_device(None)
    return [
        run(experiment, ARCHIVE, OUTPUT, device, seed=seed, adaptive_budget=True,
            train_max_side=TRAIN_MAX_SIDE, cache_validation=True)
        for experiment in experiments
    ]
