"""Explainability: SHAP (GradientExplainer) with an Integrated-Gradients fallback.

Background and explained samples are drawn from the *training* split, so feature selection
never looks at the test set.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

log = logging.getLogger(__name__)


def _integrated_gradients(model, X, baseline, steps: int = 32) -> np.ndarray:
    Xt = tf.convert_to_tensor(X, tf.float32)
    bt = tf.convert_to_tensor(baseline[None, :], tf.float32)
    alphas = tf.linspace(0.0, 1.0, steps + 1)[:, None, None]
    path = bt[None] + alphas * (Xt[None] - bt[None])          # (steps+1, n, f)
    flat = tf.reshape(path, (-1, X.shape[1]))
    with tf.GradientTape() as tape:
        tape.watch(flat)
        out = model(flat, training=False)
        target = out[:, 0] if out.shape[-1] == 1 else tf.reduce_max(out, axis=-1)
    g = tf.reshape(tape.gradient(target, flat), path.shape)
    avg = (g[:-1] + g[1:]) / 2.0
    return ((Xt - bt) * tf.reduce_mean(avg, axis=0)).numpy()


def attributions(model, X_background, X_explain, method: str = "shap") -> tuple[np.ndarray, str]:
    """Return (n_explain, n_features) attributions and the method actually used."""
    if method == "shap":
        try:
            import shap
            explainer = shap.GradientExplainer(model, X_background)
            vals = explainer.shap_values(X_explain)
            vals = np.asarray(vals)
            if vals.ndim == 3 and vals.shape[0] == len(X_explain):      # (n, f, outputs)
                vals = np.abs(vals).mean(-1) if vals.shape[-1] > 1 else vals[..., 0]
            elif vals.ndim == 3:                                         # (outputs, n, f)
                vals = np.abs(vals).mean(0) if vals.shape[0] > 1 else vals[0]
            return vals, "shap_gradient"
        except Exception as e:  # pragma: no cover - depends on shap/keras versions
            log.warning("SHAP GradientExplainer failed (%s); using Integrated Gradients", e)
    return _integrated_gradients(model, X_explain, X_background.mean(0)), "integrated_gradients"


def importance(model, data, n_background: int, n_explain: int, seed: int, out_dir=None):
    rng = np.random.default_rng(seed)
    bg = data.X_train[rng.choice(len(data.X_train), size=min(n_background, len(data.X_train)), replace=False)]
    ex = data.X_train[rng.choice(len(data.X_train), size=min(n_explain, len(data.X_train)), replace=False)]
    vals, method = attributions(model, bg, ex)
    imp = pd.DataFrame({"feature": data.feature_names, "mean_abs_attr": np.abs(vals).mean(0)})
    imp = imp.sort_values("mean_abs_attr", ascending=False).reset_index(drop=True)
    imp["rank"] = np.arange(1, len(imp) + 1)
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        imp.to_csv(out_dir / "feature_importance.csv", index=False)
        _plots(vals, ex, data.feature_names, imp, method, out_dir)
    return imp, method


def _plots(vals, ex, names, imp, method, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top = imp.head(20).iloc[::-1]
    plt.figure(figsize=(7, 6))
    plt.barh(top["feature"], top["mean_abs_attr"], color="#2b6cb0")
    plt.xlabel(f"mean |attribution| ({method})")
    plt.title("Global feature importance (top 20)")
    plt.tight_layout()
    plt.savefig(out_dir / "importance_bar.png", dpi=150)
    plt.close()
    if method == "shap_gradient":
        try:
            import shap
            shap.summary_plot(vals, ex, feature_names=names, show=False, max_display=20)
            plt.tight_layout()
            plt.savefig(out_dir / "shap_beeswarm.png", dpi=150)
            plt.close()
        except Exception as e:  # pragma: no cover
            log.warning("beeswarm plot failed: %s", e)


def rank_stability(importances: list[pd.DataFrame], k: int) -> dict:
    """Mean pairwise Jaccard overlap of the top-k sets across seeds (1.0 = identical)."""
    sets = [set(df.head(k)["feature"]) for df in importances]
    pairs = [(a, b) for i, a in enumerate(sets) for b in sets[i + 1:]]
    jac = [len(a & b) / len(a | b) for a, b in pairs] if pairs else [1.0]
    return {"top_k": k, "mean_jaccard": float(np.mean(jac)), "min_jaccard": float(np.min(jac))}


def consensus_top_k(importances: list[pd.DataFrame], k: int) -> list:
    """Features ranked by mean rank across seeds; returns the best k."""
    ranks = pd.concat([df.set_index("feature")["rank"] for df in importances], axis=1).mean(1)
    return ranks.sort_values().head(k).index.tolist()
