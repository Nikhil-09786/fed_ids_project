import os
import sys
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from data.dataset_loader import load_dataset, partition_for_federated, generate_synthetic_iot_data
from data.augmentation import jitter, mixup, smote_oversample, time_warp, augment_dataset


def test_synthetic_data_shape():
    df = generate_synthetic_iot_data(n_samples=500, n_features=20, n_classes=3)
    assert df.shape == (500, 21)
    assert set(df["label"].unique()).issubset({"Normal", "DoS", "Probe"})


def test_load_dataset_splits():
    X_train, X_test, y_train, y_test, n_classes, class_names, scaler = load_dataset()
    assert X_train.shape[1] == X_test.shape[1]
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert n_classes == len(class_names)
    assert X_train.min() >= 0.0 and X_train.max() <= 1.0  # MinMaxScaler range


def test_federated_partition_covers_all_samples():
    X_train, X_test, y_train, y_test, n_classes, class_names, scaler = load_dataset()
    clients = partition_for_federated(X_train, y_train, num_clients=6)
    total = sum(len(Xc) for Xc, _ in clients)
    assert total == len(X_train)
    assert len(clients) == 6


def test_load_dataset_updates_config_shape_for_differently_shaped_data():
    """
    Regression test: load_dataset() must update config.NUM_FEATURES /
    config.NUM_CLASSES to match whatever data was ACTUALLY loaded, not
    leave them frozen at config.py's static synthetic-data defaults
    (41 features / 5 classes). models.lightweight_cnn.get_model() reads
    those two values fresh at call time specifically so that pointing
    config.DATASET_CSV_PATH at a real dataset (NSL-KDD, CICIDS2017, ...)
    with a different shape builds a correctly-shaped model instead of
    crashing or silently mismatching. See load_dataset()'s docstring.
    """
    import tempfile
    import pandas as pd

    orig_csv_path = config.DATASET_CSV_PATH
    orig_num_features = config.NUM_FEATURES
    orig_num_classes = config.NUM_CLASSES
    try:
        rng = np.random.default_rng(0)
        n_features_fake = 17
        class_labels = ["Normal", "Attack", "Scan"]  # 3 classes, deliberately != 5
        df = pd.DataFrame(
            rng.random((200, n_features_fake)),
            columns=[f"f{i}" for i in range(n_features_fake)],
        )
        df["label"] = rng.choice(class_labels, size=200)

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w") as f:
            df.to_csv(f.name, index=False)
            config.DATASET_CSV_PATH = f.name

            X_train, X_test, y_train, y_test, n_classes, class_names, scaler = load_dataset()

            assert config.NUM_FEATURES == n_features_fake
            assert config.NUM_CLASSES == 3
            assert X_train.shape[1] == n_features_fake
    finally:
        config.DATASET_CSV_PATH = orig_csv_path
        config.NUM_FEATURES = orig_num_features
        config.NUM_CLASSES = orig_num_classes


def test_jitter_changes_values_but_keeps_shape():
    X = np.random.rand(10, 5).astype(np.float32)
    Xj = jitter(X, sigma=0.05, seed=0)
    assert Xj.shape == X.shape
    assert not np.allclose(X, Xj)


def test_mixup_shapes():
    X = np.random.rand(10, 5).astype(np.float32)
    y = np.random.randint(0, 3, size=10)
    X_mix, y_mix = mixup(X, y, alpha=0.2, seed=0)
    assert X_mix.shape == X.shape
    assert y_mix.shape == (10, 3)
    np.testing.assert_allclose(y_mix.sum(axis=1), np.ones(10), atol=1e-5)


def test_smote_increases_minority_samples():
    rng = np.random.default_rng(0)
    X_major = rng.random((100, 4)).astype(np.float32)
    X_minor = rng.random((5, 4)).astype(np.float32)
    X = np.vstack([X_major, X_minor])
    y = np.array([0] * 100 + [1] * 5)
    X_aug, y_aug = smote_oversample(X, y, k_neighbors=3, target_multiplier=3, seed=0)
    assert (y_aug == 1).sum() > (y == 1).sum()


def test_time_warp_shape_preserved():
    X = np.random.rand(8, 12).astype(np.float32)
    Xw = time_warp(X, sigma=0.05, seed=0)
    assert Xw.shape == X.shape


def test_full_augment_pipeline_runs():
    X = np.random.rand(50, config.NUM_FEATURES).astype(np.float32)
    y = np.random.randint(0, config.NUM_CLASSES, size=50)
    X_aug, y_aug, soft = augment_dataset(X, y)
    assert len(X_aug) == len(y_aug)
    assert len(X_aug) >= len(X)  # augmentation should expand the dataset
