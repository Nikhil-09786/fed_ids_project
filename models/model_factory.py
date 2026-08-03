"""
Central Model Factory for the Lightweight IoT Intrusion Detection System.

Supports selecting model architecture dynamically via config.MODEL_NAME:
- "lightweight_cnn": Depthwise-separable Conv1D (MobileNet-style)
- "lightweight_mlp": Compact Tabular Residual MLP
- "efficient_ids": 1D GhostNet (Cheap operations)
"""

import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from models.lightweight_cnn import LightweightIDSNet
from models.lightweight_mlp import LightweightTabularMLP
from models.efficient_ids import EfficientGhostIDSNet


def build_model(model_name=None, num_features=None, num_classes=None, **kwargs):
    """
    Constructs and returns the requested model architecture.
    Handles None arguments gracefully by resolving from config defaults.
    """
    model_name = getattr(config, "MODEL_NAME", "lightweight_cnn") if model_name is None else model_name
    num_features = config.NUM_FEATURES if num_features is None else num_features
    num_classes = config.NUM_CLASSES if num_classes is None else num_classes

    dropout = kwargs.get("dropout")
    dropout = config.DROPOUT if dropout is None else dropout

    channels = kwargs.get("channels")
    channels = config.CONV_CHANNELS if channels is None else channels

    kernel_size = kwargs.get("kernel_size")
    kernel_size = config.KERNEL_SIZE if kernel_size is None else kernel_size

    if model_name == "lightweight_mlp":
        return LightweightTabularMLP(
            num_features=num_features,
            num_classes=num_classes,
            dropout=dropout
        )
    elif model_name == "efficient_ids":
        return EfficientGhostIDSNet(
            num_features=num_features,
            num_classes=num_classes,
            dropout=dropout
        )
    else:
        # Default to lightweight_cnn
        return LightweightIDSNet(
            num_features=num_features,
            num_classes=num_classes,
            channels=channels,
            kernel_size=kernel_size,
            dropout=dropout
        )


def benchmark_model_efficiency(model, num_features=None):
    """
    Calculates parameter count, model memory size (KB), and single-sample inference time.
    """
    import time
    import torch

    num_features = config.NUM_FEATURES if num_features is None else num_features
    model.eval()
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Estimate state dict size in KB
    param_size_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    size_kb = param_size_bytes / 1024.0

    # Benchmark CPU inference latency over 100 runs
    dummy_input = torch.randn(1, num_features)
    with torch.no_grad():
        # Warmup
        for _ in range(10):
            _ = model(dummy_input)

        start_t = time.perf_counter()
        for _ in range(100):
            _ = model(dummy_input)
        end_t = time.perf_counter()

    avg_latency_ms = ((end_t - start_t) / 100.0) * 1000.0

    return {
        "parameters": params,
        "size_kb": round(size_kb, 2),
        "avg_latency_ms": round(avg_latency_ms, 4)
    }
