"""
Dataset loading utilities.

Supports:
  1) A real intrusion-detection CSV (NSL-KDD / CICIDS2017 / TON_IoT / BoT-IoT style)
     where the last column is the label.
  2) A synthetic IoT network-traffic generator (used automatically when no
     real CSV path is configured) so the whole pipeline runs out-of-the-box.
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def generate_synthetic_iot_data(n_samples=20000, n_features=config.NUM_FEATURES,
                                 n_classes=config.NUM_CLASSES, seed=config.RANDOM_SEED):
    """
    Generates synthetic IoT network traffic features + attack-class labels.
    Mimics heterogeneous, non-Gaussian, correlated sensor/traffic features so the
    downstream pipeline (augmentation, FL non-IID split, explainability) has
    realistic structure to work with.
    """
    rng = np.random.default_rng(seed)

    # class prevalence: heavy "Normal" class + rarer attack classes (realistic imbalance)
    class_priors = np.array([0.55, 0.18, 0.15, 0.08, 0.04])[:n_classes]
    class_priors = class_priors / class_priors.sum()
    labels = rng.choice(n_classes, size=n_samples, p=class_priors)

    X = np.zeros((n_samples, n_features), dtype=np.float32)
    # give each class a distinct mean/covariance-ish signature
    for c in range(n_classes):
        idx = np.where(labels == c)[0]
        base_mean = rng.normal(loc=c * 0.7, scale=1.0, size=n_features)
        noise = rng.normal(loc=0.0, scale=0.6 + 0.1 * c, size=(len(idx), n_features))
        # inject bursty/periodic patterns typical of network traffic
        burst = rng.exponential(scale=1.0 + 0.3 * c, size=(len(idx), n_features // 4))
        X[idx, :n_features // 4] += burst
        X[idx] += base_mean + noise

    df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(n_features)])
    label_names = ["Normal", "DoS", "Probe", "R2L", "U2R"][:n_classes]
    df["label"] = [label_names[l] for l in labels]
    return df


def load_real_csv(path):
    df = pd.read_csv(path)
    df = df.dropna()
    return df


def load_dataset():
    """
    Returns:
        X_train, X_test, y_train, y_test, num_classes, class_names, scaler

    SIDE EFFECT: updates config.NUM_FEATURES and config.NUM_CLASSES to match
    the ACTUAL loaded data (real CSV or synthetic). This matters because
    every model is built via models.lightweight_cnn.get_model(), which reads
    those two config values fresh at call time — so as soon as this function
    returns, the rest of the pipeline (federated clients/server, dashboard,
    deployment/export scripts, etc.) automatically builds a model with the
    correct input/output shape, even for a real dataset whose feature count
    or class count differs from config.py's static synthetic-data defaults
    (41 features / 5 classes). Without this, pointing DATASET_CSV_PATH at a
    real dataset would silently build a wrong-shaped model (crash or
    garbage predictions) — see PROGRESS.md for the full writeup.
    """
    if config.DATASET_CSV_PATH and os.path.exists(config.DATASET_CSV_PATH):
        df = load_real_csv(config.DATASET_CSV_PATH)
    else:
        cache_path = os.path.join(config.DATA_DIR, "synthetic_iot.csv")
        if os.path.exists(cache_path):
            df = pd.read_csv(cache_path)
        else:
            df = generate_synthetic_iot_data()
            df.to_csv(cache_path, index=False)

    label_col = df.columns[-1]
    X = df.drop(columns=[label_col]).values.astype(np.float32)
    y_raw = df[label_col].values

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    class_names = list(le.classes_)

    scaler = MinMaxScaler()
    X = scaler.fit_transform(X).astype(np.float32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SPLIT, random_state=config.RANDOM_SEED, stratify=y
    )

    # Keep the model factory in sync with whatever data actually got loaded.
    config.NUM_FEATURES = X.shape[1]
    config.NUM_CLASSES = len(class_names)

    return X_train, X_test, y_train, y_test, len(class_names), class_names, scaler



def partition_for_federated(X, y, num_clients=config.NUM_CLIENTS,
                             non_iid=config.NON_IID, alpha=config.DIRICHLET_ALPHA,
                             seed=config.RANDOM_SEED):
    """
    Splits (X, y) across `num_clients` simulated IoT devices.
    - IID: random equal split.
    - Non-IID: Dirichlet-distribution label skew (standard FL benchmark technique),
      simulating that each IoT device mostly sees its own traffic pattern
      (e.g. a camera mostly sees Normal + Probe, a gateway sees more DoS).
    Returns: list of (X_client, y_client) tuples, length num_clients.
    """
    rng = np.random.default_rng(seed)
    n_classes = len(np.unique(y))
    client_indices = [[] for _ in range(num_clients)]

    if not non_iid:
        idx = rng.permutation(len(y))
        splits = np.array_split(idx, num_clients)
        for i, s in enumerate(splits):
            client_indices[i] = s.tolist()
    else:
        for c in range(n_classes):
            idx_c = np.where(y == c)[0]
            rng.shuffle(idx_c)
            proportions = rng.dirichlet(alpha=np.repeat(alpha, num_clients))
            proportions = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
            splits = np.split(idx_c, proportions)
            for i, s in enumerate(splits):
                client_indices[i].extend(s.tolist())

    clients = []
    for i in range(num_clients):
        idx = np.array(client_indices[i])
        rng.shuffle(idx)
        clients.append((X[idx], y[idx]))
    return clients


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, n_classes, class_names, scaler = load_dataset()
    print(f"Train: {X_train.shape}, Test: {X_test.shape}, Classes: {class_names}")
    clients = partition_for_federated(X_train, y_train)
    for i, (Xc, yc) in enumerate(clients):
        print(f"Client {i}: {Xc.shape[0]} samples, label dist={np.bincount(yc, minlength=n_classes)}")
