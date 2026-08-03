"""
Evaluation metrics: accuracy, precision, recall, F1, confusion matrix,
and inference-latency measurement (critical for the "real-time" claim).
"""

import time
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
)


def compute_classification_metrics(y_true, y_pred, class_names=None):
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, target_names=class_names, zero_division=0
    )
    return {
        "accuracy": acc,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "confusion_matrix": cm,
        "report": report,
    }


def measure_inference_latency(model, X_sample, device="cpu", n_repeats=100):
    """
    Measures average per-sample inference latency in milliseconds — the key
    metric for validating "real-time" suitability on IoT/edge hardware.
    """
    import torch
    model.eval()
    x = torch.tensor(X_sample, dtype=torch.float32, device=device)
    if x.dim() == 1:
        x = x.unsqueeze(0)

    # warm-up
    with torch.no_grad():
        for _ in range(5):
            _ = model(x)

    timings = []
    with torch.no_grad():
        for _ in range(n_repeats):
            start = time.perf_counter()
            _ = model(x)
            end = time.perf_counter()
            timings.append((end - start) * 1000.0)

    timings = np.array(timings)
    return {
        "mean_ms": float(timings.mean()),
        "p50_ms": float(np.percentile(timings, 50)),
        "p95_ms": float(np.percentile(timings, 95)),
        "p99_ms": float(np.percentile(timings, 99)),
    }
