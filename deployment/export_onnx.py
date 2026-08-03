"""
Exports the trained lightweight IDS model to ONNX format for deployment on
IoT edge runtimes (ONNX Runtime Mobile, NVIDIA Jetson, embedded Linux
gateways, etc.) that don't want a full PyTorch dependency.
"""

import os
import sys
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from models.lightweight_cnn import get_model


def export_to_onnx(checkpoint_path=None, output_path=None,
                    num_features=None, opset=config.ONNX_OPSET):
    # Resolved fresh at call time — see get_model()'s docstring in
    # models/lightweight_cnn.py for why a literal `=config.NUM_FEATURES`
    # default here would silently stay wrong for real (non-synthetic) data.
    num_features = config.NUM_FEATURES if num_features is None else num_features

    model = get_model()
    if checkpoint_path and os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
        print(f"Loaded weights from {checkpoint_path}")
    else:
        print("WARNING: exporting a randomly-initialized model (no checkpoint found).")
    model.eval()

    dummy_input = torch.randn(1, num_features)
    output_path = output_path or os.path.join(config.EXPORT_DIR, "ids_model.onnx")

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=["network_flow_features"],
        output_names=["class_logits"],
        dynamic_axes={
            "network_flow_features": {0: "batch_size"},
            "class_logits": {0: "batch_size"},
        },
        opset_version=opset,
    )
    print(f"Exported ONNX model to {output_path}")
    return output_path


def verify_onnx_model(onnx_path, num_features=None):
    """Sanity-checks the exported graph and runs one dummy inference via onnxruntime."""
    num_features = config.NUM_FEATURES if num_features is None else num_features
    try:
        import onnx
        import onnxruntime as ort
    except ImportError:
        print("Install `onnx` and `onnxruntime` to verify the export "
              "(pip install onnx onnxruntime). Skipping verification.")
        return

    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)

    sess = ort.InferenceSession(onnx_path)
    dummy = torch.randn(1, num_features).numpy()
    outputs = sess.run(None, {"network_flow_features": dummy})
    print(f"ONNX model verified. Output shape: {outputs[0].shape}")


if __name__ == "__main__":
    # Load the dataset first — this sets config.NUM_FEATURES/NUM_CLASSES to
    # match the actual trained model's shape (see load_dataset()'s
    # docstring). Skipping this step was previously a real bug: exporting
    # would silently use config.py's static synthetic-data defaults
    # (41 features / 5 classes) even if the checkpoint being loaded was
    # trained on a real dataset with a different shape, causing either an
    # export/state_dict mismatch or a wrong-shaped ONNX graph.
    from data.dataset_loader import load_dataset
    try:
        load_dataset()
    except Exception as e:
        print(f"Could not load dataset to confirm model shape ({e}) — "
              f"falling back to config.py defaults (NUM_FEATURES="
              f"{config.NUM_FEATURES}, NUM_CLASSES={config.NUM_CLASSES}).")

    ckpt = os.path.join(config.CHECKPOINT_DIR, "federated_global_model_final.pt")
    if not os.path.exists(ckpt):
        ckpt = os.path.join(config.CHECKPOINT_DIR, "centralized_model.pt")
    path = export_to_onnx(checkpoint_path=ckpt)
    verify_onnx_model(path)
