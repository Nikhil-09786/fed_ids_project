"""
Model compression for edge/IoT-gateway deployment of the trained global
federated model: magnitude-based pruning + dynamic quantization, plus a
before/after size and latency comparison so the "lightweight" claim is
quantitatively backed.
"""

import os
import sys
import copy
import torch
import torch.nn.utils.prune as prune

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from models.lightweight_cnn import get_model
from utils.metrics import measure_inference_latency, compute_classification_metrics


def get_model_size_kb(model):
    """Serializes state_dict to a temp buffer and reports size in KB."""
    import io
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return len(buf.getvalue()) / 1024.0


def prune_model(model, amount=config.PRUNE_AMOUNT):
    """
    Applies global unstructured L1 magnitude pruning to all Conv1d/Linear
    weight tensors, then makes the pruning permanent (removes the reparam
    hooks) so the pruned model serializes/exports cleanly.
    """
    model = copy.deepcopy(model)
    params_to_prune = []
    for module in model.modules():
        if isinstance(module, (torch.nn.Conv1d, torch.nn.Linear)):
            params_to_prune.append((module, "weight"))

    prune.global_unstructured(
        params_to_prune, pruning_method=prune.L1Unstructured, amount=amount
    )
    for module, param_name in params_to_prune:
        prune.remove(module, param_name)

    sparsity = _compute_sparsity(model)
    print(f"Pruned model to amount={amount} -> overall weight sparsity={sparsity:.2%}")
    return model


def _compute_sparsity(model):
    zeros, total = 0, 0
    for module in model.modules():
        if isinstance(module, (torch.nn.Conv1d, torch.nn.Linear)):
            zeros += (module.weight == 0).sum().item()
            total += module.weight.numel()
    return zeros / max(1, total)


def quantize_model(model):
    """
    Dynamic int8 quantization of the Linear (classifier-head) layers only.

    torch.quantization.quantize_dynamic doesn't support Conv1d — dynamic
    quantization is only implemented for Linear/LSTM/GRU/RNN in vanilla
    PyTorch; quantizing the depthwise-separable Conv1d feature extractor
    would need STATIC quantization instead (fuse conv+BN+ReLU, insert
    observers, calibrate on representative data, convert — a materially
    bigger pipeline, not implemented here). So the conv stack stays fp32
    (or fp32-but-sparse, if this runs after prune_model()) after this step.

    This still moves the needle for THIS architecture, though: with the
    default CONV_CHANNELS=[16,32,64], the classifier head's first Linear
    layer (flat_dim -> 64) alone typically holds a non-trivial share of the
    model's total parameters, because the depthwise-separable conv stack is
    so much cheaper per layer than a dense Linear layer of comparable
    width. Best supported on CPU, which matches typical IoT-gateway
    deployment targets, and requires no calibration data (unlike static
    quantization).
    """
    model = copy.deepcopy(model).cpu().eval()
    quantized = torch.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8
    )
    return quantized


def compress_and_report(model, X_test, y_test, class_names):
    """
    Runs the full compression pipeline (prune -> quantize) and prints a
    size/latency/accuracy comparison table against the original model.
    """
    results = {}

    def _eval(m, label):
        m.eval()
        with torch.no_grad():
            x_t = torch.tensor(X_test, dtype=torch.float32)
            preds = torch.argmax(m(x_t), dim=1).numpy()
        metrics = compute_classification_metrics(y_test, preds, class_names)
        latency = measure_inference_latency(m, X_test[0], device="cpu", n_repeats=50)
        size_kb = get_model_size_kb(m)
        results[label] = {
            "accuracy": metrics["accuracy"],
            "f1_macro": metrics["f1_macro"],
            "size_kb": size_kb,
            "latency_mean_ms": latency["mean_ms"],
        }
        print(f"[{label}] acc={metrics['accuracy']:.4f} f1={metrics['f1_macro']:.4f} "
              f"size={size_kb:.1f}KB latency_mean={latency['mean_ms']:.3f}ms")

    _eval(model, "original")

    pruned = prune_model(model)
    _eval(pruned, "pruned")

    quantized = quantize_model(pruned)
    _eval(quantized, "pruned+quantized")

    return results, pruned, quantized


if __name__ == "__main__":
    from data.dataset_loader import load_dataset

    X_train, X_test, y_train, y_test, n_classes, class_names, scaler = load_dataset()
    model = get_model()
    ckpt = os.path.join(config.CHECKPOINT_DIR, "federated_global_model_final.pt")
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    else:
        print("No trained checkpoint found — compressing a randomly-initialized model "
              "(train first for meaningful accuracy numbers).")

    results, pruned, quantized = compress_and_report(model, X_test, y_test, class_names)

    out_path = os.path.join(config.CHECKPOINT_DIR, "pruned_quantized_model.pt")
    torch.save(quantized.state_dict(), out_path)
    print(f"Saved compressed model to {out_path}")
