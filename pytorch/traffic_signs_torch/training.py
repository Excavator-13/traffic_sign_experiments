import csv
import json
import random
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic
from zipfile import ZipFile

import numpy as np
import torch
import torchvision
from PIL import Image
from torch import nn
from torch.nn import functional as functional

from .configs import BASELINES, EXPERIMENTS, Config, reference_for
from .data import OUTPUT, load_index, write_json
from .images import loader, preprocess
from .metrics import (
    BUDGET_GATES, BUDGET_LIMIT, BUDGET_THRESHOLD, BUDGET_WINDOW,
    budget_decision, classification_report, selection_key,
)
from .models import build_model, classifier_modules, pretrained_weights, set_train_mode


CHECKPOINT = "best.pt"


def select_device(device):
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_optimizer(config, model):
    heads = [parameter for head in classifier_modules(config, model) for parameter in head.parameters()]
    head_ids = {id(parameter) for parameter in heads}
    backbone = [parameter for parameter in model.parameters() if id(parameter) not in head_ids]
    parameter_groups = [{"name": "head", "params": heads, "lr": config.learning_rate}]
    if config.freeze_backbone:
        for parameter in backbone:
            parameter.requires_grad_(False)
    else:
        parameter_groups.append({"name": "backbone", "params": backbone,
                                 "lr": config.learning_rate * config.backbone_lr_scale})

    if config.optimizer == "momentum":
        optimizer = torch.optim.SGD(parameter_groups, momentum=config.momentum, weight_decay=config.weight_decay)
    elif config.optimizer == "adam":
        optimizer = torch.optim.Adam(parameter_groups, weight_decay=config.weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {config.optimizer}")

    if config.lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    elif config.lr_schedule == "constant":
        scheduler = None
    else:
        raise ValueError(f"Unknown LR schedule: {config.lr_schedule}")
    return optimizer, scheduler


def check_backbone_lr_scale():
    model = nn.Module()
    model.backbone = nn.Linear(1, 1, bias=False)
    model.fc = nn.Linear(1, 1, bias=False)
    config = replace(EXPERIMENTS["resnet_backbone_lr_0_1"], weight_decay=0.0)
    optimizer, _ = make_optimizer(config, model)
    weights = (model.backbone.weight, model.fc.weight)
    before = [weight.item() for weight in weights]
    sum(weight.sum() for weight in weights).backward()
    optimizer.step()
    backbone_update, head_update = [value - weight.item() for value, weight in zip(before, weights)]
    if head_update <= 0 or not np.isclose(backbone_update / head_update, config.backbone_lr_scale, atol=1e-3):
        raise RuntimeError("Unexpected backbone/head learning-rate ratio")


def training_class_weights(samples, category_count, power, device):
    if not power:
        return None
    counts = Counter(label for _, label in samples)
    if set(counts) != set(range(category_count)):
        raise ValueError("Every category must have at least one training image for class weighting")
    weights = [counts[index] ** -power for index in range(category_count)]
    mean_weight = sum(counts[index] * weight for index, weight in enumerate(weights)) / len(samples)
    return torch.tensor([weight / mean_weight for weight in weights], dtype=torch.float32, device=device)


def logits_tuple(outputs):
    if isinstance(outputs, tuple):
        return tuple(logits for logits in outputs if logits is not None)
    return (outputs,)


def training_step(model, optimizer, images, labels, aux_weight, class_weights):
    optimizer.zero_grad(set_to_none=True)
    main, *auxiliary = logits_tuple(model(images))
    loss = functional.cross_entropy(main, labels, weight=class_weights)
    if aux_weight:
        for logits in auxiliary:
            loss = loss + aux_weight * functional.cross_entropy(logits, labels, weight=class_weights)
    loss_value = loss.item()
    if not np.isfinite(loss_value):
        raise FloatingPointError(f"Non-finite training loss: {loss_value}")
    loss.backward()
    optimizer.step()
    return loss_value


@torch.inference_mode()
def evaluate(model, batches, categories, device):
    model.eval()
    truth, predictions = [], []
    loss_sum = 0.0
    for images, labels in batches:
        logits = logits_tuple(model(images.to(device)))[0]
        loss_sum += functional.cross_entropy(logits, labels.to(device), reduction="sum").item()
        truth.extend(labels.tolist())
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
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


def smoke(archive, output=OUTPUT, device=None, *, check_ablations=False, pretrained=False):
    index = load_index(archive, output)
    device = select_device(device)
    print(f"PyTorch {torch.__version__}, torchvision {torchvision.__version__}, device {device}", flush=True)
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
        cases.append(("googlenet_no_aux", EXPERIMENTS["googlenet_no_aux"]))
    samples = index.samples["train"]
    category_count = len(index.labels)
    if len(samples) < 2:
        raise ValueError("Smoke requires at least two training images")
    with ZipFile(index.archive) as zipped:
        for name, config in cases:
            seed_all(config.seed)
            config = replace(config, pretrained=pretrained)
            model = build_model(config, category_count).to(device)
            optimizer, scheduler = make_optimizer(config, model)
            weights = training_class_weights(samples, category_count, config.class_weight_power, device)
            images, labels = next(iter(loader(zipped, [samples[0], samples[-1]], config, train=True)))
            images, labels = images.to(device), labels.to(device)
            set_train_mode(config, model)
            with torch.no_grad():
                train_heads = logits_tuple(model(images))
            expected = 3 if config.model == "googlenet" and config.aux_weight else 1
            if len(train_heads) != expected or any(head.shape != (2, category_count) for head in train_heads):
                raise RuntimeError(f"Unexpected training output for {name}: {[head.shape for head in train_heads]}")
            loss = training_step(model, optimizer, images, labels, config.aux_weight, weights)
            if scheduler is not None:
                scheduler.step()
            model.eval()
            with torch.inference_mode():
                output_logits = model(images)
            if not isinstance(output_logits, torch.Tensor) or output_logits.shape != (2, category_count):
                raise RuntimeError(f"Unexpected evaluation output for {name}")
            print(f"{name}: {expected} train head(s), 1 eval head, loss={loss:.4f}", flush=True)
            del model, optimizer, scheduler


def train_epoch(model, optimizer, batches, config, weights, device, epoch_label, progress):
    set_train_mode(config, model)
    loss_sum, sample_count = 0.0, 0
    total = len(batches)
    started = last_update = monotonic()
    if progress:
        print(f"{epoch_label}  train  0/{total} batches", flush=True)
    for batch, (images, labels) in enumerate(batches, start=1):
        loss = training_step(model, optimizer, images.to(device), labels.to(device), config.aux_weight, weights)
        loss_sum += loss * labels.numel()
        sample_count += labels.numel()
        if progress and (batch in (1, total) or monotonic() - last_update >= 10):
            last_update = monotonic()
            remaining = (last_update - started) * (total - batch) / batch
            print(f"{epoch_label}  train  {batch}/{total} batches ({batch / total:.0%})  "
                  f"train_loss={loss_sum / sample_count:.4f}  ETA~{remaining:.0f}s", flush=True)
    return loss_sum / sample_count


def run(name, archive, output=OUTPUT, device=None, *, seed=None, progress=True, adaptive_budget=False):
    config = EXPERIMENTS[name]
    if seed is not None:
        config = replace(config, seed=seed)
    if adaptive_budget:
        config = replace(config, epochs=BUDGET_LIMIT)
    index = load_index(archive, output)
    if not index.samples["val"]:
        raise ValueError("Training requires a nonempty validation split")
    device = select_device(device)
    seed_all(config.seed)
    model = build_model(config, len(index.labels)).to(device)
    optimizer, scheduler = make_optimizer(config, model)
    weights = training_class_weights(index.samples["train"], len(index.labels), config.class_weight_power, device)

    parent = Path(output) / "runs" / name
    parent.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ-")
    directory = Path(mkdtemp(prefix=prefix, dir=parent))
    weights_id = pretrained_weights(config)
    metadata = {
        "backend": "pytorch", "torch": str(torch.__version__), "torchvision": torchvision.__version__,
        "weights": str(weights_id) if weights_id is not None else None,
        "device": str(device), "experiment": name, "reference": reference_for(name),
        "config": asdict(config), "split_id": index.split_id, "categories": index.labels,
    }
    budget_checks = []
    if adaptive_budget:
        metadata["adaptive_budget"] = {
            "gates": list(BUDGET_GATES), "limit": BUDGET_LIMIT, "window": BUDGET_WINDOW,
            "metric": "macro_f1", "threshold": BUDGET_THRESHOLD,
        }
    write_json(directory / "config.json", metadata)
    print(f"{name}: {device}, outputs in {directory}", flush=True)
    best, best_classes, history = None, None, []

    with ZipFile(index.archive) as zipped:
        train_batches = loader(zipped, index.samples["train"], config, train=True)
        val_batches = loader(zipped, index.samples["val"], config)
        for epoch in range(1, config.epochs + 1):
            label = f"{epoch:02d}/{config.epochs}"
            rates = {group["name"]: group["lr"] for group in optimizer.param_groups}
            train_loss = train_epoch(model, optimizer, train_batches, config, weights, device, label, progress)
            if progress:
                print(f"{label}  validating...", flush=True)
            scores, per_class = evaluate(model, val_batches, index.labels, device)
            result = {"epoch": epoch, "learning_rate": rates["head"],
                      "backbone_learning_rate": rates.get("backbone", 0.0), "train_loss": train_loss, **scores}
            history.append(result)
            write_csv(directory / "history.csv", history)
            if best is None or selection_key(result) > selection_key(best):
                best, best_classes = result, per_class
                torch.save(model.state_dict(), directory / CHECKPOINT)
            print(f"{label}  lr={rates['head']:.3g}  train_loss={train_loss:.4f}  "
                  f"val_top1={scores['top1']:.4f}  val_macro_f1={scores['macro_f1']:.4f}  "
                  f"val_macro_p={scores['macro_precision']:.4f}  val_macro_r={scores['macro_recall']:.4f}", flush=True)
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
    print(f"Best epoch: {best['epoch']}; {directory / CHECKPOINT}", flush=True)
    return directory


def restore(run_dir, device=None):
    directory = Path(run_dir)
    metadata = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if metadata.get("backend") != "pytorch":
        raise ValueError("Expected a PyTorch run directory")
    config = Config(**metadata["config"])
    model = build_model(config, len(metadata["categories"]), load_pretrained=False)
    model.load_state_dict(torch.load(directory / CHECKPOINT, map_location="cpu", weights_only=True))
    return directory, metadata, config, model.to(select_device(device)).eval()


def evaluate_test(run_dir, archive, output=OUTPUT, device=None):
    index = load_index(archive, output)
    device = select_device(device)
    directory, metadata, config, model = restore(run_dir, device)
    if metadata["split_id"] != index.split_id or metadata["categories"] != index.labels:
        raise ValueError("Checkpoint and dataset use different data splits or categories")
    if not index.samples["test"]:
        raise ValueError("The dataset has no test samples")
    with ZipFile(index.archive) as zipped:
        batches = loader(zipped, index.samples["test"], config)
        scores, per_class = evaluate(model, batches, index.labels, device)
    write_csv(directory / "test_per_class.csv", per_class)
    write_json(directory / "test.json", scores)
    return scores


@torch.inference_mode()
def predict_image(run_dir, image_path, device=None):
    device = select_device(device)
    _, metadata, config, model = restore(run_dir, device)
    with Image.open(image_path) as image:
        pixels = preprocess(image, config.image_size)
    logits = logits_tuple(model(pixels.unsqueeze(0).to(device)))[0]
    score, winner = logits.softmax(dim=1).max(dim=1)
    return {"category": metadata["categories"][winner.item()], "score": score.item()}
