import csv
import hashlib
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import paddle
from PIL import __version__ as pillow_version

from traffic_signs.configs import EXPERIMENTS
from traffic_signs.data import load_index, write_json
from traffic_signs.metrics import budget_decision
from traffic_signs.training import (
    build_model, loader, make_optimizer, run, seed_all, set_train_mode, training_step,
)


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs" / "zodiac"
ARCHIVE = ROOT / "zodiac_300.zip"
DEVICE = "gpu:0"
EXPERIMENTS_TO_RUN = ("resnet_baseline", "resnet_freeze_backbone")
SOURCE = "c92f53b15057b8d9aca171c50087bd93fa8c1a0b"
DATA_SHA = "d2af50994583ba5261fe48b3e7daa3ccc66d6e281d996d7fa5fc2b720d83685c"
SPLIT_ID = "b1e1326f54b34bc686ab21d4a0d350b763afd12976ab34c1b928931e3c5f4ccf"


def moment():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def preflight():
    assert paddle.__version__ == "2.4.0", paddle.__version__
    assert paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() == 1
    paddle.set_device(DEVICE)
    digest = sha256(ARCHIVE)
    assert digest == DATA_SHA, digest
    index = load_index(ARCHIVE, OUTPUT)
    counts = {name: len(samples) for name, samples in index.samples.items()}
    assert counts == {"train": 3600, "val": 650, "test": 660}, counts
    assert index.split_id == SPLIT_ID and len(index.labels) == 12, index.split_id
    checks = {}
    with ZipFile(index.archive) as zipped:
        for experiment in EXPERIMENTS_TO_RUN:
            config = EXPERIMENTS[experiment]
            seed_all(config.seed)
            model = build_model(config, len(index.labels))
            optimizer, _ = make_optimizer(config, model)
            selected = index.samples["train"][::len(index.samples["train"]) // config.batch_size][:config.batch_size]
            images, labels = next(iter(loader(zipped, selected, config, train=True)))
            before = {key: value.numpy().copy() for key, value in model.state_dict().items()}
            set_train_mode(config, model)
            loss = training_step(model, optimizer, images, labels, config.aux_weight)
            changed = {key for key, value in model.state_dict().items()
                       if not np.array_equal(value.numpy(), before[key])}
            assert np.isfinite(loss), loss
            with paddle.no_grad():
                model.eval()
                assert list(model(images).shape) == [config.batch_size, len(index.labels)]
            if config.freeze_backbone:
                assert changed == {"fc.weight", "fc.bias"}, changed
            else:
                assert {"fc.weight", "fc.bias"} < changed, changed
            checks[experiment] = {"loss": loss, "changed_tensor_count": len(changed),
                                  "frozen_check": sorted(changed) if config.freeze_backbone else None}
    weights = Path.home() / ".cache/paddle/hapi/weights/resnet50.pdparams"
    return {
        "status": "pass", "checked_at": moment(), "source": SOURCE,
        "archive_sha256": digest, "split_id": index.split_id, "counts": counts,
        "paddle": paddle.__version__, "numpy": np.__version__, "pillow": pillow_version,
        "device": DEVICE, "omp_num_threads": os.getenv("OMP_NUM_THREADS"),
        "gpu": subprocess.check_output([
            "nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader",
        ], text=True).strip(),
        "resnet50_weights_sha256": sha256(weights), "checks": checks,
    }


def main():
    status_path = ROOT / "status_fixed20.json"
    preflight_path = ROOT / "preflight_fixed20.json"
    status = {"status": "running", "started_at": moment(), "epochs": 20, "runs": {}}
    try:
        try:
            evidence = preflight()
        except Exception as error:
            write_json(preflight_path, {"status": "fail", "error": repr(error), "checked_at": moment()})
            raise
        write_json(preflight_path, evidence)
        for name in EXPERIMENTS_TO_RUN:
            assert EXPERIMENTS[name].epochs == 20, EXPERIMENTS[name].epochs
            attempt = {"started_at": moment(), "status": "running"}
            status["runs"][name] = attempt
            write_json(status_path, status)
            try:
                directory = run(name, ARCHIVE, OUTPUT, DEVICE, seed=42, progress=True)
                with (directory / "history.csv").open(newline="") as stream:
                    history = [{"macro_f1": float(row["macro_f1"])} for row in csv.DictReader(stream)]
                assert len(history) == 20, len(history)
                improvement = budget_decision(history)
                improvement["continued"] = False
                write_json(directory / "budget_at_20.json", improvement)
            except Exception:
                attempt.update(status="failed", ended_at=moment(), exit_code=1)
                raise
            attempt.update(status="succeeded", ended_at=moment(), exit_code=0, directory=str(directory))
            write_json(status_path, status)
    except Exception:
        status.update(status="failed", ended_at=moment(), exit_code=1)
        raise
    else:
        status.update(status="succeeded", ended_at=moment(), exit_code=0)
    finally:
        write_json(status_path, status)


if __name__ == "__main__":
    main()
