"""
Federated learning server / orchestrator: initializes the global model,
samples clients each round, collects local updates, aggregates via FedAvg,
FedProx, or Byzantine-robust operators, evaluates the global model, and checkpoints.
"""

import os, sys
import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from federated.fed_avg import fed_avg_aggregate, apply_dp_update
from federated.robust_aggregation import (
    trimmed_mean_aggregate, median_aggregate, krum_aggregate
)
from utils.metrics import compute_classification_metrics
from utils.logger import ExperimentLogger


class FederatedServer:
    def __init__(self, model_fn, clients, X_test, y_test, class_names=None,
                 device=None, aggregation_method=None, fedprox_mu=None):
        device = config.DEVICE if device is None else device
        self.model_fn = model_fn
        self.clients = clients          # list of FederatedClient
        self.X_test = X_test
        self.y_test = y_test
        self.class_names = class_names
        self.device = device
        self.aggregation_method = aggregation_method or getattr(config, "ROBUST_AGGREGATION", "fedavg")
        self.fedprox_mu = fedprox_mu if fedprox_mu is not None else getattr(config, "FEDPROX_MU", 0.0)

        self.global_model = model_fn().to(device)
        self.logger = ExperimentLogger("federated_training")
        self.history = []

    def sample_clients(self, num_round, seed=None):
        seed = config.RANDOM_SEED if seed is None else seed
        rng = np.random.default_rng(seed + num_round)
        k = min(config.CLIENTS_PER_ROUND, len(self.clients))
        idx = rng.choice(len(self.clients), size=k, replace=False)
        return [self.clients[i] for i in idx]

    def evaluate_global_model(self):
        self.global_model.eval()
        with torch.no_grad():
            X_t = torch.tensor(self.X_test, dtype=torch.float32, device=self.device)
            logits = self.global_model(X_t)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
        return compute_classification_metrics(self.y_test, preds, self.class_names)

    def aggregate_updates(self, local_states, local_sizes):
        """Aggregates client model updates based on selected strategy."""
        method = self.aggregation_method.lower()
        if method == "trimmed_mean":
            return trimmed_mean_aggregate(local_states, local_sizes, beta=0.1)
        elif method == "median":
            return median_aggregate(local_states, local_sizes)
        elif method == "krum":
            return krum_aggregate(local_states, local_sizes, num_byzantine=1)
        else:
            # Default standard FedAvg
            return fed_avg_aggregate(local_states, local_sizes)

    def run(self, num_rounds=None, checkpoint_every=5):
        num_rounds = config.FED_ROUNDS if num_rounds is None else num_rounds
        global_state = self.global_model.state_dict()

        for rnd in range(1, num_rounds + 1):
            participants = self.sample_clients(rnd)
            local_states, local_sizes = [], []

            for client in participants:
                state, n_samples, losses = client.local_train(
                    global_state, self.model_fn, fedprox_mu=self.fedprox_mu
                )
                if config.USE_DP:
                    state = apply_dp_update(
                        global_state, state,
                        clip_norm=config.DP_CLIP_NORM,
                        noise_multiplier=config.DP_NOISE_MULTIPLIER,
                    )
                local_states.append(state)
                local_sizes.append(n_samples)

            global_state = self.aggregate_updates(local_states, local_sizes)
            self.global_model.load_state_dict(global_state)

            metrics = self.evaluate_global_model()
            self.logger.log(
                round=rnd,
                participants=[c.client_id for c in participants],
                accuracy=round(metrics["accuracy"], 4),
                f1_macro=round(metrics["f1_macro"], 4),
                aggregation=self.aggregation_method,
            )
            self.history.append(metrics)

            if rnd % checkpoint_every == 0 or rnd == num_rounds:
                ckpt_path = os.path.join(config.CHECKPOINT_DIR, f"global_model_round{rnd}.pt")
                torch.save(self.global_model.state_dict(), ckpt_path)

        return self.global_model, self.history
