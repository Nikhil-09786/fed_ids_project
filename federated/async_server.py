"""
Asynchronous federated learning variant.

Standard FedAvg (federated/server.py) is *synchronous*: the server waits for
every sampled client in a round to finish before aggregating, so one slow
IoT device (poor connectivity, low compute) stalls the whole round. This
module implements a lightweight asynchronous alternative closer to FedAsync
(Xie et al., 2019): the server maintains a single global model and updates
it incrementally as each client finishes, staleness-weighted so updates
from clients that were working off an old global version count for less.

This stays dependency-free (pure PyTorch + Python threading) and is meant
as a simulation of async behavior (clients "arrive" with random simulated
delays) rather than true networked concurrency.
"""

import os
import sys
import copy
import random
import threading
import queue
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from utils.logger import ExperimentLogger


def staleness_weight(current_version, client_version, alpha=0.6, mode="polynomial"):
    """
    FedAsync-style mixing weight: newer client updates (small staleness)
    count close to `alpha`; stale ones are down-weighted.
    staleness = current_version - client_version (>= 0)
    """
    staleness = max(0, current_version - client_version)
    if mode == "constant":
        return alpha
    if mode == "polynomial":
        return alpha / ((staleness + 1) ** 0.5)
    if mode == "hinge":
        return alpha if staleness <= 4 else alpha / (2 * (staleness - 4 + 1))
    return alpha


class AsyncFederatedServer:
    def __init__(self, model_fn, clients, X_test, y_test, class_names=None,
                 device=config.DEVICE, alpha=0.6, staleness_mode="polynomial",
                 simulate_delay_range=(0.0, 0.3)):
        self.model_fn = model_fn
        self.clients = clients
        self.X_test = X_test
        self.y_test = y_test
        self.class_names = class_names
        self.device = device
        self.alpha = alpha
        self.staleness_mode = staleness_mode
        self.simulate_delay_range = simulate_delay_range

        self.global_model = model_fn().to(device)
        self.global_version = 0
        self.lock = threading.Lock()
        self.logger = ExperimentLogger("federated_training_async")

    def evaluate_global_model(self):
        import torch
        from utils.metrics import compute_classification_metrics
        self.global_model.eval()
        with torch.no_grad():
            X_t = torch.tensor(self.X_test, dtype=torch.float32, device=self.device)
            preds = torch.argmax(self.global_model(X_t), dim=1).cpu().numpy()
        return compute_classification_metrics(self.y_test, preds, self.class_names)

    def _client_worker(self, client, update_queue):
        """
        Runs in a background thread: snapshots the current global model
        version, trains locally (simulating network/compute delay), then
        pushes (client_id, local_state, num_samples, version_trained_from)
        onto the shared queue for the main thread to merge.
        """
        with self.lock:
            version_snapshot = self.global_version
            global_state = copy.deepcopy(self.global_model.state_dict())

        delay = random.uniform(*self.simulate_delay_range)
        time.sleep(delay)  # simulate slow/heterogeneous IoT device

        local_state, n_samples, _ = client.local_train(global_state, self.model_fn)
        update_queue.put((client.client_id, local_state, n_samples, version_snapshot))

    def run(self, total_updates=50, max_concurrent_clients=config.CLIENTS_PER_ROUND,
            eval_every=10):
        """
        Launches clients as background threads (bounded concurrency), merges
        each finished client's update into the global model immediately
        (staleness-weighted), and evaluates periodically.
        """
        update_queue = queue.Queue()
        pending_threads = []
        client_cycle = iter(self._cycle_clients())
        history = []

        def launch_next():
            client = next(client_cycle)
            # daemon=True: once `run()` returns, up to (max_concurrent_clients - 1)
            # in-flight training threads can still be running (we stop
            # consuming from update_queue as soon as `total_updates` results
            # are in, but a few more may already be mid-flight). Their
            # results are intentionally discarded — the returned model
            # already reflects exactly `total_updates` merges. Marking them
            # daemon means the process can still exit cleanly instead of
            # hanging on stray background training threads.
            t = threading.Thread(target=self._client_worker, args=(client, update_queue),
                                  daemon=True)
            t.start()
            pending_threads.append(t)

        for _ in range(min(max_concurrent_clients, len(self.clients))):
            launch_next()

        completed = 0
        while completed < total_updates:
            client_id, local_state, n_samples, version_snapshot = update_queue.get()
            completed += 1

            with self.lock:
                w = staleness_weight(self.global_version, version_snapshot,
                                      alpha=self.alpha, mode=self.staleness_mode)
                global_state = self.global_model.state_dict()
                new_state = copy.deepcopy(global_state)
                for k in new_state.keys():
                    if new_state[k].dtype.is_floating_point:
                        new_state[k] = (1 - w) * global_state[k].float() + w * local_state[k].float()
                        new_state[k] = new_state[k].to(global_state[k].dtype)
                self.global_model.load_state_dict(new_state)
                self.global_version += 1

            if completed % eval_every == 0 or completed == total_updates:
                metrics = self.evaluate_global_model()
                self.logger.log(update=completed, client_id=client_id,
                                 staleness_weight=round(w, 4),
                                 accuracy=round(metrics["accuracy"], 4),
                                 f1_macro=round(metrics["f1_macro"], 4))
                history.append(metrics)

            if completed < total_updates:
                launch_next()

        # Courtesy wait: give any still-in-flight threads a brief chance to
        # finish quietly (keeps log output tidy if they're about to print).
        # Not required for correctness — see the daemon=True note in
        # launch_next() above — so this intentionally stays short rather
        # than blocking `run()`'s return on slow stragglers.
        for t in pending_threads:
            t.join(timeout=0.5)

        return self.global_model, history

    def _cycle_clients(self):
        i = 0
        while True:
            yield self.clients[i % len(self.clients)]
            i += 1


if __name__ == "__main__":
    from data.dataset_loader import load_dataset, partition_for_federated
    from models.lightweight_cnn import get_model
    from federated.client import FederatedClient

    X_train, X_test, y_train, y_test, n_classes, class_names, scaler = load_dataset()
    # config.NUM_FEATURES/NUM_CLASSES are auto-updated by load_dataset() above.

    shards = partition_for_federated(X_train, y_train, num_clients=config.NUM_CLIENTS)
    clients = [FederatedClient(i, Xc, yc) for i, (Xc, yc) in enumerate(shards)]

    server = AsyncFederatedServer(get_model, clients, X_test, y_test, class_names)
    model, history = server.run(total_updates=40, eval_every=10)
    print("\nFinal async global-model report:\n", history[-1]["report"])
