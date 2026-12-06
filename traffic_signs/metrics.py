from collections import Counter
from statistics import mean


BUDGET_LIMIT = 60
BUDGET_GATES = (20, 40)
BUDGET_WINDOW = 5
BUDGET_THRESHOLD = 0.01


def budget_decision(history):
    epoch = len(history)
    previous = mean(row["macro_f1"] for row in history[-2 * BUDGET_WINDOW:-BUDGET_WINDOW])
    recent = mean(row["macro_f1"] for row in history[-BUDGET_WINDOW:])
    improvement = round(recent - previous, 12)
    return {"epoch": epoch, "previous_mean": previous, "recent_mean": recent,
            "improvement": improvement, "continue": improvement > BUDGET_THRESHOLD}


def selection_key(scores):
    return scores["macro_f1"], scores["top1"]


def class_precision_recall(support, predicted, correct):
    precision = correct / predicted if predicted else (0.0 if support else None)
    recall = correct / support if support else None
    return {"precision": precision, "recall": recall}


def macro_precision_recall(per_class):
    covered = [row for row in per_class if row["recall"] is not None]
    if not covered:
        raise ValueError("Expected at least one category with positive support")
    return {
        f"macro_{metric}": sum(row[metric] for row in covered) / len(covered)
        for metric in ("precision", "recall")
    }


def classification_report(truth, predictions, categories):
    if len(truth) != len(predictions) or not len(truth):
        raise ValueError("Expected nonempty and equally sized labels and predictions")

    support = Counter(truth)
    predicted = Counter(predictions)
    correct = Counter(label for label, guess in zip(truth, predictions) if label == guess)
    per_class = []
    for index, category in enumerate(categories):
        count = support[index]
        hits = correct[index]
        per_class.append({
            "category": category,
            "support": count,
            "predicted": predicted[index],
            "correct": hits,
            **class_precision_recall(count, predicted[index], hits),
            "f1": 2 * hits / (count + predicted[index]) if count else None,
        })
    scores = {
        "top1": sum(correct.values()) / len(truth),
        **macro_precision_recall(per_class),
        "macro_f1": sum(row["f1"] for row in per_class if row["support"]) / len(support),
        "covered_categories": len(support),
    }
    return scores, per_class
