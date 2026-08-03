"""
Simulates real-time IoT traffic streaming through the trained (federated)
lightweight model, producing a detection + a per-alert SHAP/LIME
explanation for any flagged intrusion, and logging per-packet latency —
demonstrating the "real-time" + "explainable" claims of the framework end
to end.
"""

import os
import csv
import time
import numpy as np
import torch

import config
from data.dataset_loader import load_dataset
from models.lightweight_cnn import get_model
from utils.metrics import compute_classification_metrics


def load_trained_model(checkpoint_path, num_features=None, num_classes=None):
    """
    num_features/num_classes are passed straight through to get_model() as
    explicit overrides. Previously this function accepted them but never
    used them, silently relying on config.NUM_FEATURES/config.NUM_CLASSES
    already being correct from an earlier load_dataset() call — which
    happened to work here because main() always calls load_dataset() first,
    but made the function misleading (and fragile for any other caller) by
    accepting parameters it then ignored.
    """
    model = get_model(num_features=num_features, num_classes=num_classes)
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=config.DEVICE))
        print(f"Loaded weights from {checkpoint_path}")
    else:
        print(f"WARNING: checkpoint {checkpoint_path} not found — using randomly initialized "
              f"model. Run train_centralized.py or train_federated.py first.")
    model.eval()
    return model


def stream_and_detect(model, X_stream, y_stream, class_names,
                       explain_fn=None, explain_every_alert=True,
                       delay=config.STREAM_DELAY_SECONDS):
    """
    Iterates over X_stream row-by-row (simulating packets/flows arriving in
    real time), runs inference, logs latency, and (optionally) explains any
    non-"Normal" prediction immediately.

    explain_fn: callable(model, x_row) -> explanation object/string. If None,
    explanation is skipped (useful for pure-speed benchmarking).
    """
    os.makedirs(os.path.dirname(config.LATENCY_LOG_PATH), exist_ok=True)
    log_rows = []
    normal_idx = class_names.index("Normal") if "Normal" in class_names else 0

    for i in range(len(X_stream)):
        x_row = X_stream[i:i + 1]
        x_t = torch.tensor(x_row, dtype=torch.float32, device=config.DEVICE)

        start = time.perf_counter()
        with torch.no_grad():
            logits = model(x_t)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            pred = int(np.argmax(probs))
        latency_ms = (time.perf_counter() - start) * 1000.0

        is_alert = pred != normal_idx
        explanation_summary = ""
        if is_alert and explain_fn is not None and explain_every_alert:
            explanation_summary = explain_fn(model, x_row[0])

        log_rows.append({
            "packet_idx": i,
            "true_label": class_names[y_stream[i]],
            "predicted_label": class_names[pred],
            "confidence": round(float(probs[pred]), 4),
            "alert": is_alert,
            "latency_ms": round(latency_ms, 4),
            "explanation": explanation_summary,
        })

        if is_alert:
            print(f"[ALERT] packet={i} predicted={class_names[pred]} "
                  f"confidence={probs[pred]:.3f} latency={latency_ms:.3f}ms "
                  f"{('| top features: ' + str(explanation_summary)) if explanation_summary else ''}")

        if delay > 0:
            time.sleep(delay)

    with open(config.LATENCY_LOG_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
        writer.writeheader()
        writer.writerows(log_rows)

    latencies = [r["latency_ms"] for r in log_rows]
    print(f"\nStreamed {len(log_rows)} packets. "
          f"Mean latency={np.mean(latencies):.3f}ms, p95={np.percentile(latencies, 95):.3f}ms")
    print(f"Detailed log written to {config.LATENCY_LOG_PATH}")

    y_pred = [class_names.index(r["predicted_label"]) for r in log_rows]
    metrics = compute_classification_metrics(y_stream[:len(y_pred)], y_pred, class_names)
    print("\nStreaming-run classification report:\n", metrics["report"])
    return log_rows, metrics


def default_lime_explainer_factory(X_train, feature_names, class_names):
    """
    Builds a fast per-packet LIME explain_fn suitable for the real-time loop
    (SHAP KernelExplainer is generally too slow for true per-packet use, so
    LIME is the default here; SHAP remains available for offline/batch audit
    explanations via explainability/shap_explain.py).
    """
    from explainability.lime_explain import build_lime_explainer, explain_instance_with_lime

    explainer = build_lime_explainer(X_train, feature_names, class_names)

    def explain_fn(model, x_row):
        exp = explain_instance_with_lime(explainer, model, x_row,
                                          num_features=5, num_samples=100)  # small=fast
        # Formatted as a clean string (not the raw list of tuples) since
        # this feeds directly into a CSV log column in stream_and_detect() —
        # a raw list would just get str()-repr'd into an unreadable cell.
        # Matches the formatting dashboard/app.py uses for the same data.
        return "; ".join(f"{feat}: {weight:+.3f}" for feat, weight in exp.as_list())

    return explain_fn


def main():
    X_train, X_test, y_train, y_test, n_classes, class_names, scaler = load_dataset()
    # config.NUM_FEATURES/NUM_CLASSES are auto-updated by load_dataset() above.
    feature_names = [f"feature_{i}" for i in range(X_train.shape[1])]

    ckpt = os.path.join(config.CHECKPOINT_DIR, "federated_global_model_final.pt")
    if not os.path.exists(ckpt):
        ckpt = os.path.join(config.CHECKPOINT_DIR, "centralized_model.pt")
    model = load_trained_model(ckpt, X_train.shape[1], n_classes)

    try:
        explain_fn = default_lime_explainer_factory(X_train, feature_names, class_names)
    except ImportError:
        print("lime not installed — running without live explanations (pip install lime).")
        explain_fn = None

    # simulate a short real-time stream (first 100 test packets)
    n_stream = min(100, len(X_test))
    stream_and_detect(model, X_test[:n_stream], y_test[:n_stream], class_names,
                       explain_fn=explain_fn)


if __name__ == "__main__":
    main()
