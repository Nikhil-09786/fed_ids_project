"""Evaluation metrics shared by every experiment."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)


def evaluate(y_true: np.ndarray, scores: np.ndarray, class_names: list, threshold: float = 0.5) -> dict:
    """scores: positive-class probability (binary) or (n, C) probabilities (multiclass)."""
    y_true = np.asarray(y_true)
    if scores.ndim == 1:  # binary
        y_pred = (scores >= threshold).astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        out = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "roc_auc": roc_auc_score(y_true, scores) if len(np.unique(y_true)) > 1 else float("nan"),
            "false_alarm_rate": fp / (fp + tn) if (fp + tn) else 0.0,
            "miss_rate": fn / (fn + tp) if (fn + tp) else 0.0,
        }
    else:
        y_pred = scores.argmax(1)
        labels = list(range(len(class_names)))
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        try:
            auc = roc_auc_score(y_true, scores, multi_class="ovr", average="macro", labels=labels)
        except ValueError:
            auc = float("nan")
        out = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
            "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
            "f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
            "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "roc_auc": auc,
        }
        per_class = f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
        out["per_class_f1"] = {c: float(v) for c, v in zip(class_names, per_class)}
    out = {k: (float(v) if not isinstance(v, dict) else v) for k, v in out.items()}
    out["confusion_matrix"] = cm.tolist()
    out["report"] = classification_report(
        y_true, y_pred, labels=list(range(len(class_names))), target_names=class_names, zero_division=0
    )
    return out


HEADLINE = ["accuracy", "precision", "recall", "f1", "macro_f1", "roc_auc", "false_alarm_rate"]


def headline(m: dict) -> dict:
    return {k: m[k] for k in HEADLINE if k in m}
