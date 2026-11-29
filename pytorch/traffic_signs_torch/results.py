import csv
import json
from pathlib import Path

from .data import OUTPUT
from .metrics import class_precision_recall, macro_precision_recall, selection_key


def reported_precision_recall(best, directory):
    precision = best.get("macro_precision")
    recall = best.get("macro_recall")
    if precision is not None and recall is not None:
        return precision, recall
    legacy_report = directory / "validation_per_class.csv"
    if legacy_report.is_file():
        with legacy_report.open(encoding="utf-8", newline="") as stream:
            metrics = macro_precision_recall([
                class_precision_recall(int(row["support"]), int(row["predicted"]), int(row["correct"]))
                for row in csv.DictReader(stream)
            ])
        return metrics["macro_precision"], metrics["macro_recall"]
    return precision, recall


def latest_runs(output):
    latest = {}
    for path in sorted(output.glob("runs/*/*/summary.json")):
        entry = json.loads(path.read_text(encoding="utf-8"))
        if entry.get("backend") != "pytorch":
            continue
        group = (entry["split_id"], entry["torch"], entry["torchvision"], entry["config"]["seed"])
        latest[(group, entry["experiment"])] = (entry, path.parent)
    return latest


def budget_runs(latest):
    for (group, name), (entry, directory) in sorted(latest.items()):
        config = entry["config"]
        if name not in ("resnet_epochs_40", "googlenet_epochs_40"):
            continue
        if (config.get("lr_schedule", "constant") == "constant" and not config.get("early_stop_patience")
                and entry.get("epochs_ran", config.get("epochs")) == 40):
            yield group, entry, directory


def read_budget_history(directory):
    history_path = directory / "history.csv"
    if not history_path.is_file():
        return None
    with history_path.open(encoding="utf-8", newline="") as stream:
        history = [
            {"epoch": int(row["epoch"]), "top1": float(row["top1"]), "macro_f1": float(row["macro_f1"]),
             **{key: float(row[key]) for key in ("macro_precision", "macro_recall") if row.get(key)}}
            for row in csv.DictReader(stream)
        ]
    return history if [row["epoch"] for row in history] == list(range(1, 41)) else None


def add_baseline_prefixes(latest):
    for group, entry, directory in budget_runs(latest):
        name = entry["reference"]
        if (group, name) in latest:
            continue
        best = entry.get("best_first_20")
        if best is None:
            history = read_budget_history(directory)
            if history is None:
                continue
            best = max(history[:20], key=selection_key)
        latest[(group, name)] = ({
            **entry, "experiment": name, "best": best, "epochs_ran": 20,
            "derived_from": entry["experiment"],
        }, directory)


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(output=OUTPUT):
    output = Path(output)
    latest = latest_runs(output)
    if not latest:
        print(f"No completed runs found under {output / 'runs'}")
        return
    add_baseline_prefixes(latest)

    rows = []
    for (group, experiment), (entry, directory) in sorted(latest.items()):
        best = entry["best"]
        reference = entry["reference"]
        match = latest.get((group, reference))
        delta = best["macro_f1"] - match[0]["best"]["macro_f1"] if match else None
        source = entry.get("derived_from")
        precision, recall = ((best.get("macro_precision"), best.get("macro_recall")) if source
                             else reported_precision_recall(best, directory))
        rows.append({
            "experiment": experiment,
            "top1": best["top1"],
            "macro_f1": best["macro_f1"],
            "macro_precision": precision,
            "macro_recall": recall,
            "delta_macro_f1": delta,
            "best_epoch": best["epoch"],
            "epochs_ran": entry.get("epochs_ran", entry["config"].get("epochs")),
            "epoch_20_macro_f1": (entry.get("epoch_20") or {}).get("macro_f1"),
            "reference": reference,
            "split_id": group[0],
            "torch": group[1], "torchvision": group[2],
            "seed": group[3],
            "device": entry["device"],
            "derived_from": source,
            "run_dir": str(directory),
        })

    destination = output / "comparison.csv"
    write_table(destination, rows)
    previous_group = None
    for row in rows:
        group = (row["split_id"][:12], row["torch"], row["torchvision"], row["seed"])
        if group != previous_group:
            print(f"Split: {group[0]} | PyTorch: {group[1]} | torchvision: {group[2]} | seed: {group[3]}")
            print(f"{'Experiment':28} {'Top-1':>8} {'Macro-F1':>8} {'Macro-P':>8} {'Macro-R':>8} "
                  f"{'Delta F1':>9} {'Best/Ran':>9}")
            previous_group = group
        delta = row["delta_macro_f1"]
        delta_text = f"{delta:+.4f}" if delta is not None else "-"
        precision = f"{row['macro_precision']:.4f}" if row["macro_precision"] is not None else "-"
        recall = f"{row['macro_recall']:.4f}" if row["macro_recall"] is not None else "-"
        epochs = f"{row['best_epoch']}/{row['epochs_ran'] or '-'}"
        source = f"  (first 20 of {row['derived_from']})" if row["derived_from"] else ""
        print(f"{row['experiment']:28} {row['top1']:8.4f} {row['macro_f1']:8.4f} "
              f"{precision:>8} {recall:>8} {delta_text:>9} {epochs:>9}{source}")
    print(destination)


def replay_epoch_budget(output=OUTPUT, patience=6):
    if patience < 1:
        raise ValueError("Early-stop patience must be positive")
    output = Path(output)
    rows = []
    for group, entry, directory in budget_runs(latest_runs(output)):
        history = read_budget_history(directory)
        if history is None:
            print(f"Skipping {directory}: need a complete 40-epoch history.csv")
            continue
        best = history[0]
        for row in history:
            if selection_key(row) > selection_key(best):
                best = row
            if row["epoch"] - best["epoch"] >= patience:
                break
        first_20, all_40 = max(history[:20], key=selection_key), max(history, key=selection_key)
        rows.append({
            "experiment": entry["experiment"], "split_id": group[0], "torch": group[1], "torchvision": group[2], "seed": group[3],
            "first_20_best_epoch": first_20["epoch"], "first_20_macro_f1": first_20["macro_f1"],
            "first_20_top1": first_20["top1"], "all_40_best_epoch": all_40["epoch"],
            "all_40_macro_f1": all_40["macro_f1"], "all_40_top1": all_40["top1"],
            "patience": patience, "replayed_stop_epoch": row["epoch"], "replayed_best_epoch": best["epoch"],
            "replayed_macro_f1": best["macro_f1"], "replayed_top1": best["top1"],
            "replayed_checkpoint_available": best["epoch"] == entry["best"]["epoch"] and (directory / "best.pt").is_file(),
            "run_dir": str(directory),
        })
        print(f"{entry['experiment']} (seed {group[3]}, split {group[0][:12]}): "
              f"first 20 F1={first_20['macro_f1']:.4f}, full 40 F1={all_40['macro_f1']:.4f}, "
              f"early-stop replay at epoch {row['epoch']} (best {best['epoch']}, F1={best['macro_f1']:.4f})")
    if not rows:
        print("No complete constant-LR 40-epoch histories found for replay.")
        return
    destination = output / "epoch_budget.csv"
    write_table(destination, rows)
    print(destination)
