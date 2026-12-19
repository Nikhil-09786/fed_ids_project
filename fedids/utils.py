"""Small helpers: seeding, logging, JSON output."""

from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path

import numpy as np


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("FLWR_TELEMETRY_ENABLED", "0")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import keras
        keras.utils.set_random_seed(seed)
    except Exception:  # pragma: no cover
        pass


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_default)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def count_params(model) -> int:
    return int(model.count_params())


def keras_size_mb(model, path) -> float:
    """Size of the saved .keras file *without* optimizer state (the v1 report mixed the two)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    import keras
    bare = keras.models.clone_model(model)  # uncompiled copy -> no optimizer slots in the file
    bare.set_weights(model.get_weights())
    bare.save(path)
    return path.stat().st_size / 1e6
