"""Threat-detection metrics beyond accuracy."""

from time import perf_counter

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, inference_seconds: float) -> dict[str, object]:
    labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    per_class = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    false_positive_rate: dict[str, float] = {}
    total = matrix.sum()
    for index, label in enumerate(labels):
        false_positives = matrix[:, index].sum() - matrix[index, index]
        true_negatives = total - matrix[index, :].sum() - matrix[:, index].sum() + matrix[index, index]
        false_positive_rate[str(label)] = float(false_positives / (false_positives + true_negatives)) if false_positives + true_negatives else 0.0
    return {"accuracy": float(accuracy_score(y_true, y_pred)), "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)), "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)), "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)), "false_positive_rate": false_positive_rate, "per_class": per_class, "labels": labels, "confusion_matrix": matrix.tolist(), "inference_seconds": inference_seconds, "inference_rows_per_second": float(len(y_true) / inference_seconds) if inference_seconds else None}

