"""
Unit tests for new modules: Integrated Gradients, Robust Aggregation, FedProx,
Model Factory, and Intrusion Mitigation Engine.
"""

import os, sys
import numpy as np
import pytest
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from models.model_factory import build_model, benchmark_model_efficiency
from explainability.integrated_gradients import compute_integrated_gradients, IntegratedGradientsExplainer
from federated.robust_aggregation import (
    trimmed_mean_aggregate, median_aggregate, krum_aggregate
)
from federated.client import FederatedClient
from realtime_alerting import IntrusionMitigationEngine


def test_model_factory_builds_all_architectures():
    for name in ["lightweight_cnn", "lightweight_mlp", "efficient_ids"]:
        model = build_model(model_name=name, num_features=20, num_classes=3)
        assert model is not None
        x = torch.randn(4, 20)
        out = model(x)
        assert out.shape == (4, 3)


def test_model_efficiency_benchmark():
    model = build_model(model_name="lightweight_mlp", num_features=10, num_classes=2)
    stats = benchmark_model_efficiency(model, num_features=10)
    assert "parameters" in stats
    assert "size_kb" in stats
    assert "avg_latency_ms" in stats
    assert stats["parameters"] > 0


def test_integrated_gradients_computation():
    model = build_model(model_name="lightweight_mlp", num_features=10, num_classes=2)
    sample = np.random.randn(10).astype(np.float32)
    explainer = IntegratedGradientsExplainer(model, steps=10)
    res = explainer.explain_instance(sample, num_features=5)

    assert "predicted_class" in res
    assert "top_features" in res
    assert len(res["top_features"]) == 5
    assert len(res["attributions"]) == 10


def test_robust_aggregation_operators():
    # Construct 5 synthetic client state dicts
    state_dicts = []
    for i in range(5):
        sd = {
            "weight": torch.ones(2, 2) * (i + 1),  # values: 1, 2, 3, 4, 5
            "bias": torch.tensor([float(i)], dtype=torch.float32)
        }
        state_dicts.append(sd)

    # 1. Median
    med_state = median_aggregate(state_dicts)
    assert torch.allclose(med_state["weight"], torch.ones(2, 2) * 3.0)

    # 2. Trimmed mean (beta=0.2 trims min (1) and max (5) -> mean of [2,3,4] = 3.0)
    tm_state = trimmed_mean_aggregate(state_dicts, beta=0.2)
    assert torch.allclose(tm_state["weight"], torch.ones(2, 2) * 3.0)

    # 3. Krum
    krum_state = krum_aggregate(state_dicts, num_byzantine=1)
    assert krum_state is not None
    assert "weight" in krum_state


def test_fedprox_client_training():
    X = np.random.randn(20, 10).astype(np.float32)
    y = np.random.randint(0, 2, size=20)
    client = FederatedClient(client_id=0, X=X, y=y, use_augmentation=False)

    model_fn = lambda: build_model(model_name="lightweight_mlp", num_features=10, num_classes=2)
    global_model = model_fn()

    state, n_samples, losses = client.local_train(
        global_state_dict=global_model.state_dict(),
        model_fn=model_fn,
        local_epochs=2,
        fedprox_mu=0.1
    )
    assert state is not None
    assert n_samples == 20
    assert len(losses) == 2


def test_intrusion_mitigation_engine():
    engine = IntrusionMitigationEngine(log_path=os.path.join(config.LOG_DIR, "test_mitigations.json"))
    event = engine.evaluate_and_respond(
        prediction_class_name="DoS",
        confidence=0.95,
        top_features=[("feature_0", 0.45), ("feature_1", 0.25)],
        sample_metadata={"src_ip": "192.168.1.50"}
    )
    assert event["action"] == "BLOCK_SOURCE_IP"
    assert event["risk_level"] == "CRITICAL"
    assert "iptables" in event["firewall_rule"]
