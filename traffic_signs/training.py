import csv
import json
import random
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic
from zipfile import ZipFile

import numpy as np
import paddle
import paddle.nn.functional as functional
from PIL import Image, ImageEnhance, ImageOps

from .cached_images import prepare_training_images
from .configs import BASELINES, EXPERIMENTS, Config, reference_for
from .data import ARCHIVE, OUTPUT, load_index, write_json
from .metrics import (
    BUDGET_GATES, BUDGET_LIMIT, BUDGET_THRESHOLD, BUDGET_WINDOW,
    budget_decision, classification_report, selection_key,
)


MEAN = np.array([0.485, 0.456, 0.406], dtype="float32")
STD = np.array([0.229, 0.224, 0.225], dtype="float32")
PADDING = (124, 116, 104)
CLASSIFIER_HEADS = {
    "resnet": ("fc",),
    "googlenet": ("_fc_out", "_out1", "_out2"),
    "densenet": ("out",),
}


def frame_image(width, height, size, jitter):
    scale = size / max(width, height)
    if jitter:
        scale *= random.uniform(0.85, 1.0)
    width, height = (max(1, round(side * scale)) for side in (width, height))
    offsets = []
    for side in (width, height):
        slack = size - side
        center = slack // 2
        if jitter:
            shift = round(size * 0.05)
            center = random.randint(max(0, center - shift), min(slack, center + shift))
        offsets.append(center)
    return (width, height), tuple(offsets)


def preprocess(image, size, augment=False, framing=False):
    image = ImageOps.exif_transpose(image).convert("RGB")
    if augment:
        image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
        image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.15))
    resampling = getattr(Image, "Resampling", Image)
    shape, offset = frame_image(*image.size, size, framing)
    if image.size != shape:
        image = image.resize(shape, resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), PADDING)
    canvas.paste(image, offset)
    array = np.asarray(canvas, dtype="float32") / 255.0
    return np.ascontiguousarray(((array - MEAN) / STD).transpose(2, 0, 1))


class WholeImageDataset(paddle.io.Dataset):
    def __init__(self, zipped, samples, size, augment=False, framing=False):
        super().__init__()
        self.zipped = zipped
        self.samples = samples
        self.size = size
        self.augment = augment
        self.framing = framing
        self.cached_pixels = None

    def read_pixels(self, member):
        with self.zipped.open(member) as stream, Image.open(stream) as image:
            return preprocess(image, self.size, self.augment, self.framing)

    def cache_pixels(self):
        if self.augment or self.framing:
            raise ValueError("Cannot cache randomly augmented images")
        pixels = np.empty((len(self.samples), 3, self.size, self.size), dtype=np.float32)
        for index, (member, _) in enumerate(self.samples):
            pixels[index] = self.read_pixels(member)
        self.cached_pixels = pixels

    def __getitem__(self, index):
        member, label = self.samples[index]
        pixels = self.read_pixels(member) if self.cached_pixels is None else self.cached_pixels[index]
        return pixels, np.int64(label)

    def __len__(self):
        return len(self.samples)


def loader(zipped, samples, config, train=False, cache=False):
    dataset = WholeImageDataset(
        zipped, samples, config.image_size,
        augment=train and config.augmentation, framing=train and config.framing_augmentation,
    )
    if cache:
        dataset.cache_pixels()
    return paddle.io.DataLoader(
        dataset, batch_size=config.batch_size, shuffle=train, drop_last=False,
        num_workers=0, return_list=True,
    )


def build_model(config, category_count, load_pretrained=True):
    pretrained = config.pretrained and load_pretrained
    if config.model == "resnet":
        factory = getattr(paddle.vision.models, f"resnet{config.depth}")
        model = factory(pretrained=pretrained, width=config.width)
        pool_name = "avgpool"
    elif config.model == "googlenet":
        model = paddle.vision.models.googlenet(pretrained=pretrained)
        pool_name = "_pool_5"
    elif config.model == "densenet":
        factory = getattr(paddle.vision.models, f"densenet{config.depth}")
        model = factory(pretrained=pretrained)
        pool_name = "pool2d_avg"
    else:
        raise ValueError(f"Unknown model: {config.model}")

    for name in CLASSIFIER_HEADS[config.model]:
        head = getattr(model, name, None)
        if not isinstance(head, paddle.nn.Linear):
            raise RuntimeError(f"Paddle {paddle.__version__}: expected {config.model}.{name} to be Linear")
        classifier = paddle.nn.Linear(head.weight.shape[0], category_count)
        if config.model in ("resnet", "densenet") and config.head_dropout is not None:
            classifier = paddle.nn.Sequential(paddle.nn.Dropout(p=config.head_dropout), classifier)
        setattr(model, name, classifier)
    model.num_classes = category_count
    if config.model == "googlenet" and config.head_dropout is not None:
        dropout = getattr(model, "_drop", None)
        if not isinstance(dropout, paddle.nn.Dropout) or not hasattr(dropout, "p"):
            raise RuntimeError(f"Paddle {paddle.__version__}: expected googlenet._drop.p")
        dropout.p = config.head_dropout
    if config.pool == "max":
        if not hasattr(model, pool_name):
            raise RuntimeError(f"Paddle {paddle.__version__}: no {config.model}.{pool_name}")
        setattr(model, pool_name, paddle.nn.AdaptiveMaxPool2D(1))
    elif config.pool != "avg":
        raise ValueError(f"Unknown pooling: {config.pool}")
    return model


def optimizer_parameters(config, model):
    if not config.freeze_backbone and config.backbone_lr_scale == 1.0:
        return model.parameters()
    heads = [parameter for name in CLASSIFIER_HEADS[config.model] for parameter in getattr(model, name).parameters()]
    head_ids = {id(parameter) for parameter in heads}
    backbone = [parameter for parameter in model.parameters() if id(parameter) not in head_ids]
    if config.freeze_backbone:
        for parameter in backbone:
            parameter.stop_gradient = True
        return heads
    return [{"params": backbone, "learning_rate": config.backbone_lr_scale}, {"params": heads}]


def set_train_mode(config, model):
    model.train()
    if config.freeze_backbone:
        for layer in model.sublayers():
            if isinstance(layer, paddle.nn.BatchNorm2D):
                layer.training = False


def make_optimizer(config, model):
    scheduler = None
    if config.lr_schedule == "cosine":
        scheduler = paddle.optimizer.lr.CosineAnnealingDecay(
            learning_rate=config.learning_rate, T_max=config.epochs,
        )
    elif config.lr_schedule != "constant":
        raise ValueError(f"Unknown learning rate schedule: {config.lr_schedule}")
    options = {
        "learning_rate": scheduler if scheduler is not None else config.learning_rate,
        "parameters": optimizer_parameters(config, model),
        "weight_decay": paddle.regularizer.L2Decay(config.weight_decay),
    }
    if config.optimizer == "momentum":
        return paddle.optimizer.Momentum(momentum=config.momentum, **options), scheduler
    if config.optimizer == "adam":
        return paddle.optimizer.Adam(**options), scheduler
    raise ValueError(f"Unknown optimizer: {config.optimizer}")


def check_backbone_lr_scale():
    model = paddle.nn.Layer()
    model.backbone = paddle.nn.Linear(1, 1, bias_attr=False)
    model.fc = paddle.nn.Linear(1, 1, bias_attr=False)
    config = replace(EXPERIMENTS["resnet_backbone_lr_0_1"], weight_decay=0.0)
    optimizer, _ = make_optimizer(config, model)
    before = [float(layer.weight.item()) for layer in (model.backbone, model.fc)]
    (model.backbone.weight.sum() + model.fc.weight.sum()).backward()
    optimizer.step()
    updates = [value - float(layer.weight.item()) for value, layer in zip(before, (model.backbone, model.fc))]
    if updates[1] <= 0 or not np.isclose(updates[0] / updates[1], config.backbone_lr_scale, atol=1e-3):
        raise RuntimeError(f"Paddle {paddle.__version__}: unexpected backbone/head learning rate ratio: {updates}")


def training_class_weights(samples, category_count, power):
    if not power:
        return None
    counts = Counter(label for _, label in samples)
    if len(counts) != category_count or any(index not in counts for index in range(category_count)):
        raise ValueError("Every category must have at least one training image for class weighting")
    weights = [counts[index] ** -power for index in range(category_count)]
    mean_weight = sum(counts[index] * weight for index, weight in enumerate(weights)) / len(samples)
    return paddle.to_tensor([weight / mean_weight for weight in weights], dtype="float32")


def select_device(device):
    if device is None:
        available = paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
        device = "gpu:0" if available else "cpu"
        if not available:
            print("No GPU detected; using CPU. Select a GPU instance for full runs.", flush=True)
    paddle.set_device(device)
    return device


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    paddle.seed(seed)


def main_logits(outputs):
    return outputs[0] if isinstance(outputs, (tuple, list)) else outputs


def training_step(model, optimizer, images, labels, aux_weight, class_weights=None):
    outputs = model(images)
    labels = labels.reshape([-1, 1])
    loss = functional.cross_entropy(main_logits(outputs), labels, weight=class_weights)
    if aux_weight and isinstance(outputs, (tuple, list)):
        for auxiliary in outputs[1:]:
            loss = loss + aux_weight * functional.cross_entropy(auxiliary, labels, weight=class_weights)
    loss_value = float(loss.item())
    if not np.isfinite(loss_value):
        raise FloatingPointError(f"Non-finite training loss: {loss_value}")
    loss.backward()
    optimizer.step()
    optimizer.clear_grad()
    return loss_value


def evaluate(model, batches, categories):
    model.eval()
    truth = []
    predictions = []
    loss_sum = 0.0
    with paddle.no_grad():
        for images, labels in batches:
            logits = main_logits(model(images))
            loss_value = functional.cross_entropy(logits, labels.reshape([-1, 1]), reduction="sum")
            loss_sum += float(loss_value.item())
            truth.extend(labels.numpy().reshape(-1).tolist())
            predictions.extend(paddle.argmax(logits, axis=1).numpy().tolist())
    scores, per_class = classification_report(truth, predictions, categories)
    scores["loss"] = loss_sum / len(truth)
    if not np.isfinite(scores["loss"]):
        raise FloatingPointError(f"Non-finite evaluation loss: {scores['loss']}")
    return scores, per_class


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def smoke(archive=ARCHIVE, output=OUTPUT, device=None, check_ablations=False):
    index = load_index(archive, output)
    select_device(device)
    print(f"Paddle {paddle.__version__}, device {paddle.device.get_device()}", flush=True)
    cases = [(f"{name}_baseline", config) for name, config in BASELINES.items()]
    if check_ablations:
        check_backbone_lr_scale()
        for name, config in BASELINES.items():
            cases.append((f"{name}_ablations", replace(
                config, lr_schedule="cosine", class_weight_power=0.5,
                framing_augmentation=True, backbone_lr_scale=0.1,
            )))
            frozen = f"{name}_freeze_backbone"
            cases.append((frozen, EXPERIMENTS[frozen]))
    with ZipFile(index.archive) as zipped:
        for name, config in cases:
            seed_all(config.seed)
            model = build_model(config, len(index.labels))
            optimizer, scheduler = make_optimizer(config, model)
            weights = training_class_weights(index.samples["train"], len(index.labels), config.class_weight_power)
            first, second = index.samples["train"][0], index.samples["train"][-1]
            images, labels = next(iter(loader(zipped, [first, second], config, train=True)))
            set_train_mode(config, model)
            loss = training_step(model, optimizer, images, labels, config.aux_weight, weights)
            if scheduler is not None:
                scheduler.step()
            model.eval()
            with paddle.no_grad():
                outputs = model(images)
            heads = outputs if isinstance(outputs, (tuple, list)) else (outputs,)
            expected_heads = 3 if config.model == "googlenet" else 1
            if len(heads) != expected_heads or any(list(head.shape) != [2, len(index.labels)] for head in heads):
                raise RuntimeError(f"Unexpected output for {name}: {[head.shape for head in heads]}")
            print(f"{name}: {expected_heads} head(s), loss={loss:.4f}", flush=True)
            del model, optimizer, scheduler


def run(name, archive=ARCHIVE, output=OUTPUT, device=None, *, seed=None, progress=True,
        adaptive_budget=False, train_max_side=None, cache_validation=False):
    config = EXPERIMENTS[name]
    if seed is not None:
        config = replace(config, seed=seed)
    if adaptive_budget:
        config = replace(config, epochs=BUDGET_LIMIT)
    index = load_index(archive, output)
    train_archive = index.archive
    if train_max_side is not None:
        started = monotonic()
        print(f"Preparing training images with long edge <= {train_max_side}", flush=True)
        train_archive, train_inputs = prepare_training_images(index, output, train_max_side)
        train_inputs["preparation_seconds"] = monotonic() - started
    device = select_device(device)
    seed_all(config.seed)
    model = build_model(config, len(index.labels))
    optimizer, scheduler = make_optimizer(config, model)
    weights = training_class_weights(index.samples["train"], len(index.labels), config.class_weight_power)

    parent = Path(output) / "runs" / name
    parent.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ-")
    directory = Path(mkdtemp(prefix=prefix, dir=parent))
    metadata = {
        "experiment": name,
        "reference": reference_for(name),
        "config": asdict(config),
        "split_id": index.split_id,
        "categories": index.labels,
        "paddle": paddle.__version__,
        "device": device,
    }
    budget_checks = []
    if train_max_side is not None:
        metadata["train_inputs"] = train_inputs
    if cache_validation:
        metadata["validation_inputs"] = {"cache": "memory", "source": "original"}
    if adaptive_budget:
        metadata["adaptive_budget"] = {
            "gates": list(BUDGET_GATES), "limit": BUDGET_LIMIT, "window": BUDGET_WINDOW,
            "metric": "macro_f1", "threshold": BUDGET_THRESHOLD,
        }
    write_json(directory / "config.json", metadata)
    print(f"{name}: {device}, outputs in {directory}", flush=True)
    best, best_classes, history = None, None, []

    with ExitStack() as archives:
        zipped = archives.enter_context(ZipFile(index.archive))
        train_zip = zipped if train_max_side is None else archives.enter_context(ZipFile(train_archive))
        train_batches = loader(train_zip, index.samples["train"], config, train=True)
        cache_started = monotonic()
        val_batches = loader(zipped, index.samples["val"], config, cache=cache_validation)
        if cache_validation:
            metadata["validation_inputs"]["preparation_seconds"] = monotonic() - cache_started
            write_json(directory / "config.json", metadata)
        if progress:
            total_batches = len(train_batches)
        for epoch in range(1, config.epochs + 1):
            epoch_label = f"{epoch:02d}/{config.epochs}"
            set_train_mode(config, model)
            learning_rate = float(optimizer.get_lr())
            backbone_rate = 0.0 if config.freeze_backbone else learning_rate * config.backbone_lr_scale
            loss_sum, sample_count = 0.0, 0
            started = last_update = monotonic()
            if progress:
                print(f"{epoch_label}  train  0/{total_batches} batches", flush=True)
            for batch_index, (images, labels) in enumerate(train_batches, start=1):
                size = images.shape[0]
                loss = training_step(model, optimizer, images, labels, config.aux_weight, weights)
                loss_sum += loss * size
                sample_count += size
                if progress:
                    now = monotonic()
                    if batch_index in (1, total_batches) or now - last_update >= 10:
                        fraction = batch_index / total_batches
                        remaining = (now - started) * (total_batches - batch_index) / batch_index
                        print(f"{epoch_label}  train  {batch_index}/{total_batches} batches ({fraction:.0%})  "
                              f"train_loss={loss_sum / sample_count:.4f}  ETA~{remaining:.0f}s", flush=True)
                        last_update = now
            validation_started = monotonic()
            if progress:
                print(f"{epoch_label}  validating...", flush=True)
            scores, per_class = evaluate(model, val_batches, index.labels)
            result = {
                "epoch": epoch, "learning_rate": learning_rate, "backbone_learning_rate": backbone_rate,
                "train_loss": loss_sum / sample_count, **scores,
                "train_seconds": validation_started - started,
                "validation_seconds": monotonic() - validation_started,
            }
            history.append(result)
            write_csv(directory / "history.csv", history)
            if best is None or selection_key(result) > selection_key(best):
                best, best_classes = result, per_class
                paddle.save(model.state_dict(), str(directory / "best.pdparams"))
            print(f"{epoch_label}  lr={learning_rate:.3g}  train_loss={result['train_loss']:.4f}  "
                  f"val_top1={result['top1']:.4f}  val_macro_f1={result['macro_f1']:.4f}  "
                  f"val_macro_p={result['macro_precision']:.4f}  val_macro_r={result['macro_recall']:.4f}", flush=True)
            if scheduler is not None:
                scheduler.step()

            if adaptive_budget and epoch in BUDGET_GATES:
                decision = budget_decision(history)
                budget_checks.append(decision)
                write_json(directory / "budget_checks.json", budget_checks)
                if not decision["continue"]:
                    break

    write_csv(directory / "validation_per_class.csv", best_classes)
    write_json(directory / "summary.json", {
        **metadata, "best": best, "epochs_ran": len(history),
        **({"budget_checks": budget_checks} if adaptive_budget else {}),
        "epoch_20": history[19] if len(history) >= 20 else None,
        "best_first_20": max(history[:20], key=selection_key) if len(history) >= 20 else None,
    })
    print(f"Best epoch: {best['epoch']}; {directory / 'best.pdparams'}", flush=True)
    return directory


def restore(run_dir, device):
    directory = Path(run_dir)
    metadata = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    config = Config(**metadata["config"])
    select_device(device)
    model = build_model(config, len(metadata["categories"]), load_pretrained=False)
    model.set_state_dict(paddle.load(str(directory / "best.pdparams")))
    model.eval()
    return directory, metadata, config, model


def evaluate_test(run_dir, archive=ARCHIVE, output=OUTPUT, device=None):
    index = load_index(archive, output)
    directory, metadata, config, model = restore(run_dir, device)
    if metadata["split_id"] != index.split_id:
        raise ValueError("Checkpoint and dataset use different data splits")
    with ZipFile(index.archive) as zipped:
        batches = loader(zipped, index.samples["test"], config)
        scores, per_class = evaluate(model, batches, index.labels)
    write_csv(directory / "test_per_class.csv", per_class)
    write_json(directory / "test.json", scores)
    return scores


def predict_image(run_dir, image_path, device=None):
    _, metadata, config, model = restore(run_dir, device)
    with Image.open(image_path) as image:
        pixels = preprocess(image, config.image_size)
    with paddle.no_grad():
        logits = main_logits(model(paddle.to_tensor(pixels[None, ...])))
        probabilities = functional.softmax(logits, axis=1).numpy()[0]
    winner = int(probabilities.argmax())
    return {"category": metadata["categories"][winner], "score": float(probabilities[winner])}
