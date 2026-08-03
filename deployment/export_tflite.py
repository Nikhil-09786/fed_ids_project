"""
TFLite export for microcontroller-class / Android IoT-edge targets, where
ONNX Runtime isn't available but TensorFlow Lite is the standard.

Path: PyTorch -> ONNX (reuses export_onnx.py) -> TensorFlow SavedModel
(via onnx-tf) -> TFLite (with optional dynamic-range or full-int8
post-training quantization for the smallest possible footprint).

This is an optional, heavier dependency chain (tensorflow + onnx-tf), so
it is kept as a separate script rather than bundled into the core
requirements — install with:
    pip install tensorflow onnx-tf
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from deployment.export_onnx import export_to_onnx


def onnx_to_saved_model(onnx_path, saved_model_dir):
    try:
        import onnx
        from onnx_tf.backend import prepare
    except ImportError:
        raise ImportError(
            "TFLite export needs `onnx-tf` and `tensorflow`: "
            "pip install tensorflow onnx-tf"
        )
    onnx_model = onnx.load(onnx_path)
    tf_rep = prepare(onnx_model)
    tf_rep.export_graph(saved_model_dir)
    print(f"Exported TensorFlow SavedModel to {saved_model_dir}")


def saved_model_to_tflite(saved_model_dir, tflite_path, quantize=True,
                           representative_data=None):
    try:
        import tensorflow as tf
    except ImportError:
        raise ImportError("pip install tensorflow")

    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)

    if quantize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        if representative_data is not None:
            # full-integer quantization needs a representative dataset generator
            def rep_gen():
                for row in representative_data:
                    yield [row.reshape(1, -1).astype("float32")]
            converter.representative_dataset = rep_gen
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.int8
            converter.inference_output_type = tf.int8
        # else: dynamic-range quantization (weights only, no rep. dataset needed)

    tflite_model = converter.convert()
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)
    print(f"Exported TFLite model to {tflite_path} "
          f"({os.path.getsize(tflite_path) / 1024:.1f} KB)")
    return tflite_path


def full_export_pipeline(checkpoint_path=None, representative_X=None):
    """
    Runs the full PyTorch -> ONNX -> SavedModel -> TFLite chain. Each stage
    fails loudly with an install hint if its optional dependency is missing,
    so this can be run incrementally as dependencies are added.
    """
    onnx_path = export_to_onnx(checkpoint_path=checkpoint_path)
    saved_model_dir = os.path.join(config.EXPORT_DIR, "saved_model")
    onnx_to_saved_model(onnx_path, saved_model_dir)
    tflite_path = os.path.join(config.EXPORT_DIR, "ids_model.tflite")
    saved_model_to_tflite(saved_model_dir, tflite_path,
                           quantize=True, representative_data=representative_X)
    return tflite_path


if __name__ == "__main__":
    ckpt = os.path.join(config.CHECKPOINT_DIR, "federated_global_model_final.pt")
    if not os.path.exists(ckpt):
        ckpt = os.path.join(config.CHECKPOINT_DIR, "centralized_model.pt")

    rep_X = None
    try:
        from data.dataset_loader import load_dataset
        # load_dataset() also sets config.NUM_FEATURES/NUM_CLASSES to match
        # the real data as a side effect (see its docstring) — the earlier
        # version of this block discarded those return values with `_`,
        # which meant this export path never confirmed the model shape
        # matched the checkpoint being exported.
        _, X_test, _, _, n_classes, class_names, _ = load_dataset()
        rep_X = X_test[:100]
        print(f"Using real dataset shape for export: "
              f"{config.NUM_FEATURES} features, {n_classes} classes ({class_names}).")
    except Exception as e:
        print(f"Could not load dataset ({e}) — falling back to config.py defaults "
              f"(NUM_FEATURES={config.NUM_FEATURES}, NUM_CLASSES={config.NUM_CLASSES}) "
              f"and skipping the int8 representative dataset.")

    try:
        full_export_pipeline(checkpoint_path=ckpt, representative_X=rep_X)
    except ImportError as e:
        print(f"TFLite export skipped: {e}")
