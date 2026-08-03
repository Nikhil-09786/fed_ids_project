"""
SHAP-based explainability for the trained federated IDS model.

Uses shap.KernelExplainer / DeepExplainer-compatible wrapper around the
PyTorch model so security analysts can see WHICH network-traffic features
drove a given intrusion-detection decision (critical for trust + compliance
in real IoT security deployments).
"""

import os, sys
import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class TorchModelWrapper:
    """Wraps a torch model so SHAP (numpy-based) can call it like a sklearn predict_proba."""

    def __init__(self, model, device=config.DEVICE):
        self.model = model
        self.device = device
        self.model.eval()

    def __call__(self, X):
        with torch.no_grad():
            x_t = torch.tensor(np.asarray(X), dtype=torch.float32, device=self.device)
            logits = self.model(x_t)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
        return probs


def explain_with_shap(model, X_background, X_explain, feature_names=None,
                       n_background=config.SHAP_BACKGROUND_SAMPLES):
    """
    Returns SHAP values for X_explain using a KernelExplainer built on a
    representative background sample (kept small for speed/lightweightness).
    """
    try:
        import shap
    except ImportError:
        raise ImportError("Install shap: pip install shap")

    wrapped = TorchModelWrapper(model)

    if len(X_background) > n_background:
        idx = np.random.default_rng(config.RANDOM_SEED).choice(
            len(X_background), size=n_background, replace=False
        )
        background = X_background[idx]
    else:
        background = X_background

    explainer = shap.KernelExplainer(wrapped, background)
    shap_values = explainer.shap_values(X_explain, nsamples="auto")
    return shap_values, explainer


def top_k_features_for_sample(shap_values, predicted_class, feature_names, k=10,
                               sample_index=0):
    """
    Given SHAP values (for possibly multiple explained samples), return the
    top-k most influential features for `predicted_class`, for the sample at
    `sample_index`, as a list of (feature_name, shap_value) tuples sorted by
    importance.

    Handles both return conventions SHAP has used across versions, since
    this project's sandbox has no network access to pin/verify which one
    the installed `shap` version produces:
      - list of arrays, one per class, each shaped (n_samples, n_features)
        — the long-standing convention for shap.KernelExplainer specifically
        (the class this module uses), still current as of the shap versions
        this was tested against.
      - a single array shaped (n_samples, n_features, n_classes) — the
        newer unified Explanation-style convention used by some other
        SHAP explainer classes.
    If you hit a shap version that returns something other than these two
    shapes, please open an issue / update this function — see PROGRESS.md.
    """
    if isinstance(shap_values, list):
        values = shap_values[predicted_class]
        values = values[sample_index] if values.ndim > 1 else values
    else:
        values = np.asarray(shap_values)
        if values.ndim == 3:
            values = values[sample_index, :, predicted_class]
        elif values.ndim == 2:
            values = values[sample_index]
        # else: already a flat (n_features,) array — use as-is

    order = np.argsort(-np.abs(values))[:k]
    return [(feature_names[i], float(values[i])) for i in order]


if __name__ == "__main__":
    print("SHAP explainability module — import and call explain_with_shap(model, X_bg, X_explain).")
