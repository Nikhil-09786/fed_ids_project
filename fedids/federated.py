"""Federated learning: client partitioning, FedAvg / FedProx, Flower or native simulation.

Partitions (how training data is spread over clients):

* ``iid``       – stratified equal shards (what v1 used: every client has the same attack ratio).
* ``dirichlet`` – label skew: for every attack *type*, client shares ~ Dir(alpha). Smaller alpha = more skew.
* ``ip``        – realistic: all flows of one destination IP stay on one client (greedy size balancing),
                  so each client sees the traffic mix of its own devices.

Round selection uses the server-side *validation* split, never the test set; the test set is
touched once, after training, with the best-validation-round weights.
"""

from __future__ import annotations

import logging
import time

import keras
import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold

from . import models
from .config import TYPE_COLUMN, Config
from .data import DataBundle
from .metrics import evaluate

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------- partitioning
def partition(cfg: Config, data: DataBundle, seed: int) -> list[np.ndarray]:
    n, y = len(data.y_train), data.y_train
    rng = np.random.default_rng(seed)
    k = cfg.num_clients

    if cfg.partition == "iid":
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        return [val for _, val in skf.split(np.zeros(n), y)]

    if cfg.partition == "dirichlet":
        groups = data.meta_train[TYPE_COLUMN].to_numpy() if TYPE_COLUMN in data.meta_train else y
        for _ in range(100):
            shards = [[] for _ in range(k)]
            for g in np.unique(groups):
                idx = rng.permutation(np.where(groups == g)[0])
                props = rng.dirichlet(np.full(k, cfg.dirichlet_alpha))
                cuts = (np.cumsum(props) * len(idx)).astype(int)[:-1]
                for c, part in enumerate(np.split(idx, cuts)):
                    shards[c].extend(part.tolist())
            if min(len(s) for s in shards) >= max(10, cfg.batch_size // 4):
                return [rng.permutation(np.array(s)) for s in shards]
        raise RuntimeError("could not draw a Dirichlet partition with non-trivial shards; raise alpha")

    if cfg.partition == "ip":
        ips = data.meta_train["dst_ip"].to_numpy()
        uniq, counts = np.unique(ips, return_counts=True)
        if len(uniq) < k:
            log.warning("only %d distinct dst_ip values; using %d clients", len(uniq), len(uniq))
            k = len(uniq)
        shards, sizes = [[] for _ in range(k)], np.zeros(k)
        for ip in uniq[np.argsort(-counts)]:          # largest groups first -> greedy balancing
            c = int(sizes.argmin())
            members = np.where(ips == ip)[0]
            shards[c].extend(members.tolist())
            sizes[c] += len(members)
        return [rng.permutation(np.array(s)) for s in shards]

    raise ValueError(f"unknown partition '{cfg.partition}'")


def describe_partition(shards, y, class_names) -> list[dict]:
    out = []
    for i, s in enumerate(shards):
        counts = np.bincount(y[s], minlength=len(class_names))
        out.append({"client": i, "samples": int(len(s)), **{class_names[j]: int(c) for j, c in enumerate(counts)}})
    return out


# ----------------------------------------------------------------------------- local training
def local_train(model: keras.Model, weights, X, y, cfg: Config, mu: float, seed: int):
    """Train `model` from `weights` on one client's data; FedProx adds (mu/2)*||w - w_global||^2."""
    model.set_weights(weights)
    if mu <= 0:
        # fresh optimizer every round/client: no Adam state leaks between clients
        model.compile(optimizer=keras.optimizers.Adam(cfg.learning_rate), loss=model.loss, metrics=["accuracy"])
        model.fit(X, y, epochs=cfg.local_epochs, batch_size=cfg.batch_size, verbose=0, shuffle=True)
        return model.get_weights()

    binary = model.output_shape[-1] == 1
    loss_fn = keras.losses.BinaryCrossentropy() if binary else keras.losses.SparseCategoricalCrossentropy()
    opt = keras.optimizers.Adam(cfg.learning_rate)
    anchor = [tf.constant(v.numpy()) for v in model.trainable_variables]
    yy = y.reshape(-1, 1).astype("float32") if binary else y
    ds = tf.data.Dataset.from_tensor_slices((X, yy)).shuffle(len(X), seed=seed).batch(cfg.batch_size)

    @tf.function
    def step(xb, yb):
        with tf.GradientTape() as tape:
            loss = loss_fn(yb, model(xb, training=True))
            prox = tf.add_n([tf.reduce_sum(tf.square(v - a)) for v, a in zip(model.trainable_variables, anchor)])
            loss = loss + 0.5 * mu * prox
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))

    for _ in range(cfg.local_epochs):
        for xb, yb in ds:
            step(xb, yb)
    return model.get_weights()


def fedavg(results: list[tuple[list, int]]) -> list:
    total = sum(n for _, n in results)
    return [sum(w[i] * (n / total) for w, n in results) for i in range(len(results[0][0]))]


# ----------------------------------------------------------------------------- engines
class _Tracker:
    """Server-side validation after each round; remembers the best round's weights."""

    def __init__(self, model, data: DataBundle):
        self.model, self.data = model, data
        self.history, self.best = [], (np.inf, None, -1)

    def __call__(self, rnd: int, weights) -> float:
        self.model.set_weights(weights)
        scores = models.predict_scores(self.model, self.data.X_val)
        m = evaluate(self.data.y_val, scores, self.data.class_names)
        loss = float(self.model.evaluate(self.data.X_val, self.data.y_val, verbose=0, batch_size=4096)[0])
        self.history.append({"round": rnd, "val_loss": loss, "val_accuracy": m["accuracy"],
                             "val_macro_f1": m["macro_f1"], "val_roc_auc": m["roc_auc"]})
        log.info("round %d: val_loss=%.4f val_acc=%.4f val_macroF1=%.4f", rnd, loss, m["accuracy"], m["macro_f1"])
        if rnd > 0 and loss < self.best[0]:
            self.best = (loss, [w.copy() for w in weights], rnd)
        return loss


def _run_native(cfg, data, shards, model_name, mu, seed, tracker, init_weights):
    rng = np.random.default_rng(seed)
    client_model = models.build(model_name, data.X_train.shape[1], data.n_classes, cfg.learning_rate)
    w = init_weights
    tracker(0, w)
    for rnd in range(1, cfg.rounds + 1):
        m = max(1, int(round(cfg.fraction_fit * len(shards))))
        chosen = rng.choice(len(shards), size=m, replace=False)
        results = []
        for c in chosen:
            s = shards[c]
            results.append((local_train(client_model, w, data.X_train[s], data.y_train[s], cfg, mu, seed + rnd), len(s)))
        w = fedavg(results)
        tracker(rnd, w)
    return w


def _run_flower(cfg, data, shards, model_name, mu, seed, tracker, init_weights):
    import flwr as fl
    from flwr.client import ClientApp, NumPyClient
    from flwr.common import Context, ndarrays_to_parameters
    from flwr.server import ServerApp, ServerAppComponents, ServerConfig
    from flwr.simulation import run_simulation

    n_feat, n_cls, X, y = data.X_train.shape[1], data.n_classes, data.X_train, data.y_train

    class Client(NumPyClient):
        def __init__(self, cid: int):
            self.cid = cid
            self.model = models.build(model_name, n_feat, n_cls, cfg.learning_rate)

        def fit(self, parameters, config):
            s = shards[self.cid]
            mu_ = float(config.get("proximal_mu", 0.0))
            w = local_train(self.model, parameters, X[s], y[s], cfg, mu_, seed + int(config.get("round", 0)))
            return w, len(s), {}

    def client_fn(context: Context):
        return Client(int(context.node_config["partition-id"])).to_client()

    def evaluate_fn(server_round, parameters, config):
        return tracker(server_round, parameters), {}

    common = dict(
        fraction_fit=cfg.fraction_fit, fraction_evaluate=0.0,
        min_fit_clients=max(1, int(round(cfg.fraction_fit * len(shards)))), min_available_clients=len(shards),
        evaluate_fn=evaluate_fn, initial_parameters=ndarrays_to_parameters(init_weights),
        on_fit_config_fn=lambda rnd: {"round": rnd},
    )
    if cfg.strategy == "fedprox":
        strategy = fl.server.strategy.FedProx(proximal_mu=mu, **common)
    else:
        strategy = fl.server.strategy.FedAvg(**common)

    def server_fn(context: Context):
        return ServerAppComponents(strategy=strategy, config=ServerConfig(num_rounds=cfg.rounds))

    run_simulation(
        server_app=ServerApp(server_fn=server_fn), client_app=ClientApp(client_fn=client_fn),
        num_supernodes=len(shards),
        backend_config={"client_resources": {"num_cpus": 1, "num_gpus": 0.0}},
    )
    return tracker.best[1]


def train(cfg: Config, data: DataBundle, seed: int, model_name: str | None = None):
    model_name = model_name or cfg.model
    shards = partition(cfg, data, seed)
    mu = cfg.proximal_mu if cfg.strategy == "fedprox" else 0.0
    global_model = models.build(model_name, data.X_train.shape[1], data.n_classes, cfg.learning_rate)
    tracker = _Tracker(global_model, data)
    init = global_model.get_weights()

    engine = cfg.fl_engine
    if engine == "flower":
        try:
            import flwr  # noqa: F401
        except ImportError:
            log.warning("flwr not installed, falling back to the native engine")
            engine = "native"
    t0 = time.time()
    (_run_flower if engine == "flower" else _run_native)(cfg, data, shards, model_name, mu, seed, tracker, init)
    elapsed = time.time() - t0

    _, best_w, best_round = tracker.best
    global_model.set_weights(best_w)
    test = evaluate(data.y_test, models.predict_scores(global_model, data.X_test), data.class_names)
    params = global_model.count_params()
    per_round_mb = 2 * max(1, int(round(cfg.fraction_fit * len(shards)))) * params * 4 / 1e6
    log.info("federated %s/%s/%s: best round %d, test acc=%.4f macroF1=%.4f",
             cfg.partition, cfg.strategy, engine, best_round, test["accuracy"], test["macro_f1"])
    return global_model, {
        "model": model_name, "engine": engine, "partition": cfg.partition, "strategy": cfg.strategy,
        "proximal_mu": mu, "dirichlet_alpha": cfg.dirichlet_alpha if cfg.partition == "dirichlet" else None,
        "num_clients": len(shards), "rounds": cfg.rounds, "local_epochs": cfg.local_epochs,
        "best_round": best_round, "train_time_s": elapsed, "params": params,
        "comm_mb_per_round": per_round_mb, "comm_mb_total": per_round_mb * cfg.rounds,
        "clients": describe_partition(shards, data.y_train, data.class_names),
        "history": tracker.history, "test": test,
    }
