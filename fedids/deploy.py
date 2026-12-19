"""Edge deployment: TFLite export (float32 / dynamic-range int8 / full int8) and CPU latency.

This is what backs the words "lightweight" and "real-time": parameter count, on-disk size and
single-sample latency are all measured instead of assumed.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from .metrics import evaluate
from .utils import keras_size_mb

log = logging.getLogger(__name__)


def _convert(model, mode: str, rep_data: np.ndarray) -> bytes:
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    if mode in ("int8_dynamic", "int8_full"):
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
    if mode == "int8_full":
        def rep():
            for i in range(min(200, len(rep_data))):
                yield [rep_data[i:i + 1].astype(np.float32)]
        conv.representative_dataset = rep
    try:
        return conv.convert()
    except Exception:
        # some ops (e.g. attention einsums) may need TF Select ops on older converters
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS, tf.lite.OpsSet.SELECT_TF_OPS]
        return conv.convert()


def _tflite_predict(blob: bytes, X: np.ndarray) -> tuple[np.ndarray, float]:
    interp = tf.lite.Interpreter(model_content=blob, num_threads=1)
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    interp.resize_tensor_input(inp["index"], [1, X.shape[1]])
    interp.allocate_tensors()
    preds, times = [], []
    for row in X:
        interp.set_tensor(inp["index"], row[None].astype(np.float32))
        t0 = time.perf_counter()
        interp.invoke()
        times.append(time.perf_counter() - t0)
        preds.append(interp.get_tensor(out["index"])[0])
    preds = np.array(preds)
    return (preds[:, 0] if preds.shape[1] == 1 else preds), float(np.median(times) * 1e3)


def _keras_latency_ms(model, X: np.ndarray, runs: int) -> float:
    f = tf.function(lambda x: model(x, training=False))
    x0 = tf.constant(X[:1])
    for _ in range(10):
        f(x0)
    times = []
    for i in range(runs):
        x = tf.constant(X[i % len(X)][None])
        t0 = time.perf_counter()
        f(x)
        times.append(time.perf_counter() - t0)
    return float(np.median(times) * 1e3)


def profile(model, data, out_dir, runs: int = 500, name: str = "model") -> list[dict]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Xs = data.X_test[:runs]  # latency sample; accuracy uses the full test set
    rows = [{
        "variant": f"{name}/keras_fp32", "params": model.count_params(),
        "size_mb": keras_size_mb(model, out_dir / f"{name}.keras"),
        "latency_ms_per_sample": _keras_latency_ms(model, Xs, runs),
    }]
    for mode in ("fp32", "int8_dynamic", "int8_full"):
        try:
            blob = _convert(model, mode, data.X_train)
            (out_dir / f"{name}_{mode}.tflite").write_bytes(blob)
            _, lat = _tflite_predict(blob, Xs)
            scores, _ = _tflite_predict(blob, data.X_test)
            m = evaluate(data.y_test, scores, data.class_names)
            rows.append({"variant": f"{name}/tflite_{mode}", "params": model.count_params(),
                         "size_mb": len(blob) / 1e6, "latency_ms_per_sample": lat,
                         "test_accuracy": m["accuracy"], "test_macro_f1": m["macro_f1"]})
        except Exception as e:  # pragma: no cover - converter support varies
            log.warning("TFLite %s export failed for %s: %s", mode, name, e)
            rows.append({"variant": f"{name}/tflite_{mode}", "error": str(e)[:200]})
    for r in rows:
        log.info("deploy %s", r)
    return rows
