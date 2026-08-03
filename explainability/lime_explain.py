"""
LIME-based explainability (alternative/complement to SHAP) — faster
per-sample local explanations, useful for the real-time inference pipeline
where SHAP's KernelExplainer may be too slow per packet.
"""

import os, sys
import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from explainability.shap_explain import TorchModelWrapper


def build_lime_explainer(X_train, feature_names, class_names, seed=config.RANDOM_SEED):
    try:
        from lime.lime_tabular import LimeTabularExplainer
    except ImportError:
        raise ImportError("Install lime: pip install lime")

    explainer = LimeTabularExplainer(
        training_data=np.asarray(X_train),
        feature_names=feature_names,
        class_names=class_names,
        mode="classification",
        random_state=seed,
        discretize_continuous=True,
    )
    return explainer


def explain_instance_with_lime(explainer, model, x_instance,
                                num_features=config.LIME_NUM_FEATURES,
                                num_samples=config.LIME_NUM_SAMPLES):
    """
    Returns a LIME explanation object for a single sample. Use
    `.as_list()` on the result for a human-readable (feature, weight) list,
    ideal for real-time SOC dashboards / alerts.
    """
    wrapped = TorchModelWrapper(model)
    exp = explainer.explain_instance(
        data_row=np.asarray(x_instance),
        predict_fn=wrapped,
        num_features=num_features,
        num_samples=num_samples,
    )
    return exp


if __name__ == "__main__":
    print("LIME explainability module — import and call build_lime_explainer(...) then "
          "explain_instance_with_lime(...).")
