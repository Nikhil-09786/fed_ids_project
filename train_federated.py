"""
Full federated training pipeline: partitions data across simulated IoT
devices (non-IID by default), runs FedAvg rounds, evaluates the global
model, and saves it for downstream real-time inference / explainability.
"""

import os
import torch

import config
from data.dataset_loader import load_dataset, partition_for_federated
from models.lightweight_cnn import get_model
from federated.client import FederatedClient
from federated.server import FederatedServer
from utils.metrics import measure_inference_latency


def main():
    X_train, X_test, y_train, y_test, n_classes, class_names, scaler = load_dataset()
    # config.NUM_FEATURES/NUM_CLASSES are auto-updated by load_dataset() above.

    client_shards = partition_for_federated(X_train, y_train, num_clients=config.NUM_CLIENTS)
    clients = [
        FederatedClient(client_id=i, X=X_c, y=y_c)
        for i, (X_c, y_c) in enumerate(client_shards)
    ]
    print(f"Created {len(clients)} federated clients "
          f"(non_iid={config.NON_IID}, alpha={config.DIRICHLET_ALPHA})")
    for c in clients:
        print(f"  client {c.client_id}: {c.num_samples} samples (post-augmentation)")

    server = FederatedServer(
        model_fn=get_model, clients=clients,
        X_test=X_test, y_test=y_test, class_names=class_names,
    )

    global_model, history = server.run(num_rounds=config.FED_ROUNDS)

    final_metrics = history[-1]
    print("\nFinal federated global-model report:\n", final_metrics["report"])

    latency = measure_inference_latency(global_model, X_test[0], device=config.DEVICE)
    print(f"Global model inference latency: mean={latency['mean_ms']:.3f}ms "
          f"p95={latency['p95_ms']:.3f}ms")

    final_path = os.path.join(config.CHECKPOINT_DIR, "federated_global_model_final.pt")
    torch.save(global_model.state_dict(), final_path)
    print(f"Saved final federated global model to {final_path}")

    return global_model, scaler, class_names, history


if __name__ == "__main__":
    main()
