import os
import sys
import numpy as np
import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

torch = pytest.importorskip("torch", reason="torch not installed in this environment")

from models.lightweight_cnn import get_model
from federated.fed_avg import fed_avg_aggregate, compute_update, clip_update_, apply_dp_update
from federated.client import FederatedClient


def test_model_forward_shape():
    model = get_model()
    x = torch.randn(4, config.NUM_FEATURES)
    out = model(x)
    assert out.shape == (4, config.NUM_CLASSES)


def test_model_param_count_is_lightweight():
    model = get_model()
    n_params = model.count_parameters()
    assert n_params < 200_000, f"Model has {n_params} params — expected a lightweight model"


def test_fed_avg_aggregate_is_weighted_mean():
    m1, m2 = get_model(), get_model()
    agg = fed_avg_aggregate([m1.state_dict(), m2.state_dict()], [1, 1])
    key = next(iter(agg.keys()))
    if agg[key].dtype.is_floating_point:
        expected = (m1.state_dict()[key].float() + m2.state_dict()[key].float()) / 2
        assert torch.allclose(agg[key].float(), expected, atol=1e-5)


def test_dp_clip_reduces_update_norm():
    global_model = get_model()
    local_model = get_model()
    delta = compute_update(local_model.state_dict(), global_model.state_dict())
    clipped = clip_update_(dict(delta), clip_norm=0.01)
    norm_before = torch.sqrt(sum((v ** 2).sum() for v in delta.values()))
    norm_after = torch.sqrt(sum((v ** 2).sum() for v in clipped.values()))
    assert norm_after <= norm_before + 1e-6
    assert norm_after <= 0.01 + 1e-4


def test_apply_dp_update_runs():
    global_model = get_model()
    local_model = get_model()
    sanitized = apply_dp_update(
        global_model.state_dict(), local_model.state_dict(),
        clip_norm=1.0, noise_multiplier=0.05
    )
    assert set(sanitized.keys()) == set(local_model.state_dict().keys())


def test_federated_client_local_train_runs():
    X = np.random.rand(40, config.NUM_FEATURES).astype(np.float32)
    y = np.random.randint(0, config.NUM_CLASSES, size=40)
    client = FederatedClient(client_id=0, X=X, y=y, use_augmentation=False)
    model = get_model()
    state, n_samples, losses = client.local_train(
        model.state_dict(), get_model, local_epochs=1
    )
    assert n_samples == 40
    assert len(losses) == 1


def test_get_model_respects_runtime_config_change():
    """
    Regression test for a real bug: get_model() used to build
    LightweightIDSNet() with no explicit args, relying on __init__'s own
    `num_features=config.NUM_FEATURES` default — which Python binds ONCE at
    import time. Mutating config.NUM_FEATURES/NUM_CLASSES later (exactly
    what data.dataset_loader.load_dataset() now does for real datasets) had
    no effect on later get_model() calls, so a real dataset with a
    different shape than the synthetic default (41 features / 5 classes)
    would silently build a wrong-shaped model. get_model() now reads config
    fresh at call time instead.
    """
    orig_features, orig_classes = config.NUM_FEATURES, config.NUM_CLASSES
    try:
        config.NUM_FEATURES = 17
        config.NUM_CLASSES = 3
        model = get_model()
        x = torch.randn(2, 17)
        out = model(x)
        assert out.shape == (2, 3), (
            f"get_model() built a model for the OLD config "
            f"({orig_features} features / {orig_classes} classes) instead of "
            f"the current one (17 / 3) — the import-time-frozen-default bug "
            f"has regressed."
        )
    finally:
        config.NUM_FEATURES, config.NUM_CLASSES = orig_features, orig_classes


def test_get_model_channels_and_dropout_overrides_are_respected():
    """
    Regression test for a sibling bug: experiments/hparam_sweep.py used to
    mutate config.CONV_CHANNELS/config.DROPOUT and then call get_model()
    with no arguments, expecting it to pick up the mutation. It silently
    didn't (same import-time-frozen-default trap as the test above), so
    every combination in the hyperparameter grid search was training the
    IDENTICAL architecture regardless of what the results table claimed.
    get_model() now accepts channels/dropout overrides directly.
    """
    small = get_model(channels=[4, 8], dropout=0.1)
    large = get_model(channels=[64, 128, 256], dropout=0.1)
    assert large.count_parameters() > small.count_parameters() * 5, (
        "get_model(channels=...) doesn't appear to change the built "
        "architecture — the override is being silently ignored."
    )
    # Dropout module should carry the requested probability.
    dropout_layer = [m for m in small.classifier if isinstance(m, torch.nn.Dropout)][0]
    assert abs(dropout_layer.p - 0.1) < 1e-9


def test_local_train_respects_runtime_local_epochs_change():
    """
    Regression test for a real bug: FederatedClient.local_train's
    `local_epochs=config.LOCAL_EPOCHS` default was bound once at import
    time, so experiments/hparam_sweep.py's federated grid search — which
    mutates config.LOCAL_EPOCHS between runs and calls local_train() via
    FederatedServer.run() without passing local_epochs explicitly — was
    silently sweeping a no-op. local_train() now resolves local_epochs from
    config inside the function body so runtime mutations take effect.
    """
    X = np.random.rand(30, config.NUM_FEATURES).astype(np.float32)
    y = np.random.randint(0, config.NUM_CLASSES, size=30)
    client = FederatedClient(client_id=0, X=X, y=y, use_augmentation=False)
    model = get_model()

    orig_local_epochs = config.LOCAL_EPOCHS
    try:
        config.LOCAL_EPOCHS = 4
        # local_epochs intentionally NOT passed — must pick up the config
        # mutation above, the exact call pattern federated/server.py uses.
        _, _, losses = client.local_train(model.state_dict(), get_model)
        assert len(losses) == 4, (
            f"expected 4 epoch losses (config.LOCAL_EPOCHS=4), got "
            f"{len(losses)} — local_train() is ignoring the runtime config "
            f"change."
        )
    finally:
        config.LOCAL_EPOCHS = orig_local_epochs
