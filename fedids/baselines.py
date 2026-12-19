"""Classical baselines a reviewer will always ask for."""

from __future__ import annotations

import logging
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .metrics import evaluate

log = logging.getLogger(__name__)


def _models(n_classes: int, seed: int, quick: bool):
    out = {
        "logistic_regression": LogisticRegression(max_iter=300 if quick else 2000),
        "random_forest": RandomForestClassifier(n_estimators=20 if quick else 200, n_jobs=-1, random_state=seed),
    }
    try:
        from xgboost import XGBClassifier
        out["xgboost"] = XGBClassifier(
            n_estimators=30 if quick else 300, max_depth=8, learning_rate=0.1, n_jobs=-1,
            random_state=seed, tree_method="hist", eval_metric="logloss" if n_classes == 2 else "mlogloss",
        )
    except ImportError:
        log.warning("xgboost not installed; skipping")
    return out


def run(data, seed: int, quick: bool = False) -> list[dict]:
    rows = []
    for name, clf in _models(data.n_classes, seed, quick).items():
        t0 = time.time()
        clf.fit(data.X_train, data.y_train)
        p = clf.predict_proba(data.X_test)
        scores = p[:, 1] if data.n_classes == 2 else p
        m = evaluate(data.y_test, scores, data.class_names)
        rows.append({"model": name, "train_time_s": time.time() - t0, "test": m})
        log.info("baseline %s: acc=%.4f macroF1=%.4f", name, m["accuracy"], m["macro_f1"])
    return rows
