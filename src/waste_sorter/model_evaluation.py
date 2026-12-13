"""Evaluate aligned predictions and compare models by resampling candidate groups."""

from collections.abc import Mapping, Sequence

import numpy as np

BOOTSTRAP_RESAMPLES = 2000


def _per_class(confusion: np.ndarray) -> tuple[np.ndarray, ...]:
    correct = np.diag(confusion).astype(float)
    predicted = confusion.sum(axis=0)
    support = confusion.sum(axis=1)
    precision = np.divide(correct, predicted, out=np.zeros_like(correct), where=predicted != 0)
    recall = np.divide(correct, support, out=np.zeros_like(correct), where=support != 0)
    denominator = predicted + support
    f1 = np.divide(2 * correct, denominator, out=np.zeros_like(correct), where=denominator != 0)
    return precision, recall, f1, support


def evaluate(
    y_true: np.ndarray,
    groups: Sequence[str] | np.ndarray,
    probabilities: Mapping[str, np.ndarray],
    class_names: Sequence[str],
    seed: int,
) -> dict:
    """Return metrics with confusion matrix rows true and columns predicted.

    All models must use the same examples and class ordering. The comparison
    draws entire groups with replacement, using the same draw for B1 and M1.
    """
    class_names = list(class_names)
    class_count = len(class_names)
    if class_count == 0 or len(set(class_names)) != class_count:
        raise ValueError("Class names must be nonempty and unique")
    y_true = np.asarray(y_true)
    if y_true.ndim != 1 or y_true.size == 0 or not np.issubdtype(y_true.dtype, np.integer):
        raise ValueError("Expected a nonempty vector of integer labels")
    if np.any((y_true < 0) | (y_true >= class_count)):
        raise ValueError("Label index outside class list")
    groups = np.asarray(groups)
    if groups.shape != y_true.shape:
        raise ValueError("Expected one candidate group per label")
    if not {"B1", "M1"} <= probabilities.keys():
        raise ValueError("Model predictions must include B1 and M1")

    group_names, group_indices = np.unique(groups, return_inverse=True)
    group_count = group_names.size
    if group_count < 2:
        raise ValueError("Paired bootstrap requires at least two groups")

    models = {}
    grouped_confusions = {}
    for model, scores in probabilities.items():
        scores = np.asarray(scores)
        if scores.shape != (y_true.size, class_count):
            raise ValueError(f"{model}: expected one probability per example and class")
        if (
            not np.isfinite(scores).all()
            or (scores < 0).any()
            or not np.allclose(scores.sum(axis=1), 1.0, atol=1e-6)
        ):
            raise ValueError(f"{model}: expected normalized, finite probabilities")
        predicted = scores.argmax(axis=1)
        by_group = np.zeros((group_count, class_count, class_count), dtype=np.int64)
        np.add.at(by_group, (group_indices, y_true, predicted), 1)
        confusion = by_group.sum(axis=0)
        grouped_confusions[model] = by_group
        precision, recall, f1, support = _per_class(confusion)
        models[model] = {
            "macro_f1": float(f1.mean()),
            "accuracy": float(np.trace(confusion) / y_true.size),
            "per_class": {
                name: {
                    "precision": float(precision[index]),
                    "recall": float(recall[index]),
                    "f1": float(f1[index]),
                    "support": int(support[index]),
                }
                for index, name in enumerate(class_names)
            },
            "confusion_matrix": confusion.tolist(),
        }

    rng = np.random.default_rng(seed)
    deltas = np.empty(BOOTSTRAP_RESAMPLES)
    for index in range(BOOTSTRAP_RESAMPLES):
        sampled = rng.integers(group_count, size=group_count)
        b1 = grouped_confusions["B1"][sampled].sum(axis=0)
        m1 = grouped_confusions["M1"][sampled].sum(axis=0)
        deltas[index] = _per_class(m1)[2].mean() - _per_class(b1)[2].mean()
    return {
        "classes": class_names,
        "images": int(y_true.size),
        "groups": int(group_count),
        "models": models,
        "paired_group_bootstrap": {
            "reference": "B1",
            "candidate": "M1",
            "delta_macro_f1": models["M1"]["macro_f1"] - models["B1"]["macro_f1"],
            "ci95": np.quantile(deltas, [0.025, 0.975]).tolist(),
            "resamples": BOOTSTRAP_RESAMPLES,
        },
    }
