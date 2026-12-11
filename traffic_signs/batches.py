"""One-call batch runners used by the experiment notebook."""

import sys
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic

from .cached_images import prepare_training_images, sha256
from .configs import EXPERIMENTS
from .data import load_index, write_json
from .notebook import ARCHIVE, ARCHIVE_SHA256, OUTPUT, SEED, SPLIT_ID
from .training import run, select_device

PAIRED_SEEDS = [
    ("resnet_baseline", 43),
    ("resnet_baseline", 44),
    ("resnet_no_aug", 43),
    ("resnet_framing_aug", 43),
    ("resnet_no_aug", 44),
    ("resnet_framing_aug", 44),
]
GOOGLENET_JOBS = [
    ("googlenet_baseline", 42),
    ("googlenet_no_aug", 42),
    ("googlenet_framing_aug", 42),
]
FRAMING_ONLY_JOBS = [("resnet_framing_only", 42), ("resnet_framing_only", 44)]
FREEZE_BACKBONE_JOBS = [("resnet_freeze_backbone", 42)]


def run_batch(name, jobs, *, adaptive_budget=True, train_max_side=448,
              cache_validation=True, device="gpu:0"):
    """Run a list of (experiment, seed) jobs in a fresh batch directory."""

    output = OUTPUT / name
    output.mkdir(parents=True, exist_ok=True)
    batch = Path(mkdtemp(prefix="batch.", dir=output))
    print(f"批次目录 {batch}", flush=True)

    started = monotonic()
    preflight = {"status": "fail", "python": sys.version, "jobs": jobs}
    batch_state = {"status": "running", "current": None, "completed": []}
    try:
        import paddle

        preflight["paddle"] = paddle.__version__
        assert paddle.__version__ == "2.4.0", paddle.__version__
        preflight["archive_sha256"] = sha256(ARCHIVE)
        assert preflight["archive_sha256"] == ARCHIVE_SHA256, ARCHIVE

        index = load_index(ARCHIVE, batch)
        counts = {split: len(samples) for split, samples in index.samples.items()}
        preflight.update(split_id=index.split_id, counts=counts)
        assert counts == {"train": 3600, "val": 650, "test": 660}, counts
        assert index.split_id == SPLIT_ID, index.split_id

        selected = select_device(device)
        preflight["device"] = selected
        assert (paddle.ones([1]) + 1).numpy().item() == 2
        _, train_inputs = prepare_training_images(index, batch, train_max_side)
        preflight["train_inputs"] = train_inputs
        assert train_inputs["images"] == 3600, train_inputs
        preflight["configs"] = {experiment: vars(EXPERIMENTS[experiment]) for experiment, _ in jobs}
        preflight["source_sha256"] = {
            str(path): sha256(path) for path in sorted(Path("traffic_signs").glob("*.py"))
        }
        preflight["status"] = "pass"
        write_json(batch / "preflight.json", preflight)
        print(f"预检通过 | {selected} | {index.split_id[:12]}", flush=True)

        for experiment, seed in jobs:
            batch_state["current"] = {"experiment": experiment, "seed": seed}
            print(f"开始 {experiment} | seed={seed}", flush=True)
            directory = run(
                experiment, ARCHIVE, batch, selected, seed=seed,
                adaptive_budget=adaptive_budget,
                train_max_side=train_max_side,
                cache_validation=cache_validation,
            )
            batch_state["completed"].append({**batch_state["current"], "run_id": directory.name})
            batch_state["current"] = None
            print(f"完成 {experiment} | seed={seed} | {directory}", flush=True)

        batch_state["status"] = "succeeded"
    except (Exception, KeyboardInterrupt) as error:
        batch_state["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        batch_state["error"] = repr(error)
        if preflight["status"] == "fail":
            write_json(batch / "preflight.json", {**preflight, "error": repr(error)})
        raise
    finally:
        batch_state["elapsed_seconds"] = monotonic() - started
        write_json(batch / "batch_status.json", batch_state)

    print(f"回传目录 {batch}", flush=True)
    return batch


def run_paired_seeds(jobs=None):
    """Seeds 43/44 baselines plus the two augmentation candidates."""

    return run_batch("p03-t002", jobs or PAIRED_SEEDS)


def run_googlenet_verification(jobs=None):
    """GoogLeNet baseline plus the two augmentation candidates (seed 42)."""

    return run_batch("p03-t003", jobs or GOOGLENET_JOBS)


def run_framing_only(jobs=None):
    """ResNet-50 framing-only check on seeds 42 and 44."""

    return run_batch("p03-t004", jobs or FRAMING_ONLY_JOBS)


def run_freeze_backbone_check(jobs=None):
    """ResNet-50 frozen-backbone check with a fixed 20-epoch budget."""

    return run_batch("p03-t005", jobs or FREEZE_BACKBONE_JOBS, adaptive_budget=False)


def run_densenet_exploration(seed=SEED, *, device="gpu:0"):
    """Compare DenseNet-121 with the matching no-augmentation ResNet-50 run."""

    return run_batch(
        "densenet-exploration", [("densenet_no_aug", seed)], adaptive_budget=False, device=device,
    )
