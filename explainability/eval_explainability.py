"""
Quantitative Explainability Benchmark: Compares LIME, SHAP, and Integrated Gradients.

Metrics evaluated:
1. Computation Latency (ms / sample): speed of generating an explanation.
2. Explanation Sparsity (Gini coefficient): measures how focused/interpretable the feature weights are.
3. Fidelity / Deletion Score: drop in model confidence when top 20% attributed features are zeroed out.
"""

import os, sys
import time
import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from models.lightweight_cnn import get_model
from explainability.integrated_gradients import IntegratedGradientsExplainer
from explainability.lime_explain import LIMEExplainer
from explainability.shap_explain import SHAPExplainer


def compute_gini_sparsity(attributions):
    """Computes Gini coefficient of absolute attribution values (0 = uniform, 1 = sparse)."""
    abs_attr = np.abs(attributions)
    if np.sum(abs_attr) == 0:
        return 0.0
    sorted_attr = np.sort(abs_attr)
    n = len(sorted_attr)
    index = np.arange(1, n + 1)
    return float((np.sum((2 * index - n - 1) * sorted_attr)) / (n * np.sum(sorted_attr)))


def compute_fidelity_deletion(model, sample, attributions, top_k_ratio=0.2):
    """
    Measures prediction confidence drop when masking top k% attributed features.
    Higher deletion score = higher explanation fidelity.
    """
    model.eval()
    x = torch.tensor(sample, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        orig_probs = torch.softmax(model(x), dim=1)[0].numpy()
        pred_class = np.argmax(orig_probs)
        orig_conf = orig_probs[pred_class]

    # Mask top k% features
    k = max(1, int(len(sample) * top_k_ratio))
    top_indices = np.argsort(np.abs(attributions))[::-1][:k]

    masked_sample = sample.copy()
    masked_sample[top_indices] = 0.0

    x_masked = torch.tensor(masked_sample, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        masked_probs = torch.softmax(model(x_masked), dim=1)[0].numpy()
        masked_conf = masked_probs[pred_class]

    fidelity_drop = max(0.0, float(orig_conf - masked_conf))
    return fidelity_drop


def benchmark_explainability_methods(model, X_background, test_samples, num_eval_samples=5):
    """
    Runs benchmark comparing Integrated Gradients, LIME, and SHAP.
    """
    results = {}

    # 1. Integrated Gradients
    ig_explainer = IntegratedGradientsExplainer(model, steps=20)
    ig_latencies, ig_sparsities, ig_fidelities = [], [], []

    for i in range(min(num_eval_samples, len(test_samples))):
        s = test_samples[i]
        t0 = time.perf_counter()
        res = ig_explainer.explain_instance(s)
        t1 = time.perf_counter()

        ig_latencies.append((t1 - t0) * 1000.0)
        ig_sparsities.append(compute_gini_sparsity(res["attributions"]))
        ig_fidelities.append(compute_fidelity_deletion(model, s, res["attributions"]))

    results["Integrated Gradients"] = {
        "avg_latency_ms": round(float(np.mean(ig_latencies)), 2),
        "avg_sparsity": round(float(np.mean(ig_sparsities)), 4),
        "avg_fidelity_deletion": round(float(np.mean(ig_fidelities)), 4)
    }

    # 2. LIME Explainer
    try:
        lime_explainer = LIMEExplainer(model, X_background)
        lime_latencies, lime_sparsities, lime_fidelities = [], [], []

        for i in range(min(num_eval_samples, len(test_samples))):
            s = test_samples[i]
            t0 = time.perf_counter()
            exp = lime_explainer.explain_instance(s, num_features=config.NUM_FEATURES, num_samples=150)
            t1 = time.perf_counter()

            # Map tuples back to full vector for metrics
            full_attr = np.zeros(len(s))
            for f_idx, val in exp.as_map()[exp.top_labels[0]]:
                full_attr[f_idx] = val

            lime_latencies.append((t1 - t0) * 1000.0)
            lime_sparsities.append(compute_gini_sparsity(full_attr))
            lime_fidelities.append(compute_fidelity_deletion(model, s, full_attr))

        results["LIME"] = {
            "avg_latency_ms": round(float(np.mean(lime_latencies)), 2),
            "avg_sparsity": round(float(np.mean(lime_sparsities)), 4),
            "avg_fidelity_deletion": round(float(np.mean(lime_fidelities)), 4)
        }
    except Exception as e:
        results["LIME"] = {"error": str(e)}

    # 3. SHAP Explainer
    try:
        shap_explainer = SHAPExplainer(model, X_background[:20])
        shap_latencies, shap_sparsities, shap_fidelities = [], [], []

        for i in range(min(num_eval_samples, len(test_samples))):
            s = test_samples[i]
            t0 = time.perf_counter()
            shap_vals, pred_cls = shap_explainer.explain_sample(s)
            t1 = time.perf_counter()

            full_attr = shap_vals[pred_cls] if isinstance(shap_vals, list) else shap_vals

            shap_latencies.append((t1 - t0) * 1000.0)
            shap_sparsities.append(compute_gini_sparsity(full_attr))
            shap_fidelities.append(compute_fidelity_deletion(model, s, full_attr))

        results["SHAP"] = {
            "avg_latency_ms": round(float(np.mean(shap_latencies)), 2),
            "avg_sparsity": round(float(np.mean(shap_sparsities)), 4),
            "avg_fidelity_deletion": round(float(np.mean(shap_fidelities)), 4)
        }
    except Exception as e:
        results["SHAP"] = {"error": str(e)}

    return results


if __name__ == "__main__":
    from data.dataset_loader import load_dataset
    X_train, X_test, y_train, y_test, n_classes, class_names, scaler = load_dataset()
    model = get_model()
    res = benchmark_explainability_methods(model, X_train, X_test, num_eval_samples=3)
    print("Explainability Benchmark Results:")
    print(res)
