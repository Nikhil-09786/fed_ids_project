"""Centralized training (the upper-bound reference for federated runs)."""

from __future__ import annotations

import logging
import time

import keras
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

from . import models
from .config import Config
from .data import DataBundle
from .metrics import evaluate

log = logging.getLogger(__name__)


def train(cfg: Config, data: DataBundle, model_name: str | None = None):
    name = model_name or cfg.model
    model = models.build(name, data.X_train.shape[1], data.n_classes, cfg.learning_rate)
    cw = None
    if cfg.class_weight:
        w = compute_class_weight("balanced", classes=np.unique(data.y_train), y=data.y_train)
        cw = dict(enumerate(w))
    t0 = time.time()
    hist = model.fit(
        data.X_train, data.y_train,
        validation_data=(data.X_val, data.y_val),
        epochs=cfg.epochs, batch_size=cfg.batch_size, class_weight=cw, verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg.patience, restore_best_weights=True)],
    )
    train_time = time.time() - t0
    test = evaluate(data.y_test, models.predict_scores(model, data.X_test), data.class_names)
    log.info("centralized %s (%d feats): acc=%.4f macroF1=%.4f auc=%.4f in %.1fs",
             name, data.X_train.shape[1], test["accuracy"], test["macro_f1"], test["roc_auc"], train_time)
    return model, {
        "model": name,
        "n_features": data.X_train.shape[1],
        "params": model.count_params(),
        "epochs_run": len(hist.history["loss"]),
        "train_time_s": train_time,
        "history": {k: [float(v) for v in vals] for k, vals in hist.history.items()},
        "test": test,
    }
