"""
Lightweight grid-search experiment runner for the centralized baseline
(fast to iterate on) — sweeps key hyperparameters and writes a results
table (CSV + printed markdown) suitable for dropping straight into a
paper/report. Federated-specific sweeps (rounds, clients-per-round,
local epochs, non-IID alpha) are covered by run_federated_sweep().
"""

import os
import sys
import itertools
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from data.dataset_loader import load_dataset, partition_for_federated
from data.augmentation import augment_dataset
from models.lightweight_cnn import get_model
from utils.metrics import compute_classification_metrics, measure_inference_latency


def _train_once(X_train, y_train, X_test, y_test, class_names,
                 lr, dropout, channels, epochs, batch_size, device="cpu"):
    # Pass overrides directly — get_model() resolves them fresh per call.
    # (Previously this mutated config.CONV_CHANNELS/config.DROPOUT and
    # called get_model() with no args, expecting it to pick them up; it
    # silently didn't, so every combination in the grid below was training
    # the identical architecture. See get_model()'s docstring.)
    model = get_model(channels=channels, dropout=dropout).to(device)

    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.long)
    loader = DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()

    start = time.time()
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
    train_time = time.time() - start

    model.eval()
    with torch.no_grad():
        preds = torch.argmax(model(torch.tensor(X_test, dtype=torch.float32)), dim=1).numpy()
    metrics = compute_classification_metrics(y_test, preds, class_names)
    latency = measure_inference_latency(model, X_test[0], device=device, n_repeats=30)

    return {
        "lr": lr, "dropout": dropout, "channels": str(channels),
        "epochs": epochs, "batch_size": batch_size,
        "accuracy": round(metrics["accuracy"], 4),
        "f1_macro": round(metrics["f1_macro"], 4),
        "train_time_s": round(train_time, 2),
        "latency_mean_ms": round(latency["mean_ms"], 4),
        "n_params": model.count_parameters(),
    }


def run_centralized_sweep(output_csv=None):
    """
    Small, deliberately cheap grid so it finishes quickly on CPU:
    3 learning rates x 2 dropouts x 2 channel configs = 12 runs, 5 epochs each.
    Widen the grids below for a more thorough sweep once compute allows.
    """
    X_train, X_test, y_train, y_test, n_classes, class_names, scaler = load_dataset()
    # config.NUM_FEATURES/NUM_CLASSES are auto-updated by load_dataset() above.
    X_train, y_train, _ = augment_dataset(X_train, y_train)

    grid = {
        "lr": [1e-2, 1e-3, 1e-4],
        "dropout": [0.2, 0.4],
        "channels": [[16, 32, 64], [8, 16, 32]],
    }
    results = []
    combos = list(itertools.product(grid["lr"], grid["dropout"], grid["channels"]))
    print(f"Running {len(combos)} hyperparameter combinations...")

    for i, (lr, dropout, channels) in enumerate(combos, 1):
        print(f"[{i}/{len(combos)}] lr={lr} dropout={dropout} channels={channels}")
        res = _train_once(X_train, y_train, X_test, y_test, class_names,
                           lr=lr, dropout=dropout, channels=channels,
                           epochs=5, batch_size=config.BATCH_SIZE)
        results.append(res)

    df = pd.DataFrame(results).sort_values("f1_macro", ascending=False)
    output_csv = output_csv or os.path.join(config.LOG_DIR, "hparam_sweep_centralized.csv")
    df.to_csv(output_csv, index=False)
    print(f"\nSaved sweep results to {output_csv}\n")
    print(df.to_markdown(index=False) if hasattr(df, "to_markdown") else df.to_string(index=False))
    return df


def run_federated_sweep(output_csv=None):
    """
    Sweeps federated-specific knobs: non-IID severity (Dirichlet alpha),
    local epochs, and clients-per-round — the parameters that most affect
    the accuracy/communication tradeoff in FL.
    """
    from federated.client import FederatedClient
    from federated.server import FederatedServer

    X_train, X_test, y_train, y_test, n_classes, class_names, scaler = load_dataset()
    # config.NUM_FEATURES/NUM_CLASSES are auto-updated by load_dataset() above.

    grid = {
        "alpha": [0.1, 0.5, 5.0],       # lower = more non-IID
        "local_epochs": [1, 3],
        "clients_per_round": [3, 6],
    }
    results = []
    combos = list(itertools.product(grid["alpha"], grid["local_epochs"], grid["clients_per_round"]))
    print(f"Running {len(combos)} federated hyperparameter combinations (short: 8 rounds each)...")

    for i, (alpha, local_epochs, cpr) in enumerate(combos, 1):
        print(f"[{i}/{len(combos)}] alpha={alpha} local_epochs={local_epochs} clients_per_round={cpr}")
        shards = partition_for_federated(X_train, y_train, num_clients=config.NUM_CLIENTS,
                                          non_iid=True, alpha=alpha)
        clients = [FederatedClient(j, Xc, yc) for j, (Xc, yc) in enumerate(shards)]

        orig_cpr, orig_local_epochs = config.CLIENTS_PER_ROUND, config.LOCAL_EPOCHS
        config.CLIENTS_PER_ROUND, config.LOCAL_EPOCHS = cpr, local_epochs

        server = FederatedServer(get_model, clients, X_test, y_test, class_names)
        _, history = server.run(num_rounds=8, checkpoint_every=100)

        config.CLIENTS_PER_ROUND, config.LOCAL_EPOCHS = orig_cpr, orig_local_epochs

        final = history[-1]
        results.append({
            "alpha": alpha, "local_epochs": local_epochs, "clients_per_round": cpr,
            "final_accuracy": round(final["accuracy"], 4),
            "final_f1_macro": round(final["f1_macro"], 4),
        })

    df = pd.DataFrame(results).sort_values("final_f1_macro", ascending=False)
    output_csv = output_csv or os.path.join(config.LOG_DIR, "hparam_sweep_federated.csv")
    df.to_csv(output_csv, index=False)
    print(f"\nSaved federated sweep results to {output_csv}\n")
    print(df.to_markdown(index=False) if hasattr(df, "to_markdown") else df.to_string(index=False))
    return df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", choices=["centralized", "federated", "both"], default="centralized")
    args = parser.parse_args()

    if args.sweep in ("centralized", "both"):
        run_centralized_sweep()
    if args.sweep in ("federated", "both"):
        run_federated_sweep()
