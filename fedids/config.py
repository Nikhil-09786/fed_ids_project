"""Experiment configuration.

All defaults live in `Config`. Override them from a YAML file (`configs/*.yaml`)
or from the command line (see `run.py --help`).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

# Columns the v1 project dropped (identity / high-cardinality text / multiclass label).
V1_DROP_COLUMNS = [
    "src_ip", "dst_ip", "dns_query", "ssl_subject", "ssl_issuer",
    "http_uri", "http_user_agent", "http_orig_mime_types",
    "http_resp_mime_types", "weird_addl",
]

# Extra columns removed by the "clean" protocol: endpoint / capture-time identifiers
# that let a model recognise *where/when* an attack was recorded instead of *how it behaves*
# (shortcut learning). See README, "Why v2".
LEAKAGE_COLUMNS = ["ts", "src_port", "dst_port"]

LABEL_COLUMN = "label"
TYPE_COLUMN = "type"
META_COLUMNS = ["src_ip", "dst_ip"]  # kept aside (never used as features) for IP-based FL partitioning


@dataclass
class Config:
    # ---- data ----
    data_path: str = "data/train_test_network.csv"
    task: str = "binary"            # "binary" (label) or "multiclass" (type)
    protocol: str = "clean"         # "clean" (v2) or "v1" (reproduce the original pipeline)
    test_size: float = 0.20
    log_transform: bool = True     # sign(x)*log1p(|x|) on numeric columns before scaling (clean protocol only)
    val_size: float = 0.10          # fraction of the *training* split held out for early stopping / round selection
    seeds: list = field(default_factory=lambda: [42, 43, 44, 45, 46])

    # ---- model / centralized training ----
    model: str = "cnn_attention"    # cnn_attention | ft_attention | mlp
    epochs: int = 30
    batch_size: int = 256
    learning_rate: float = 1e-3
    patience: int = 5
    class_weight: bool = False

    # ---- federated ----
    fl_engine: str = "flower"       # "flower" (Flower simulation) or "native" (dependency-free FedAvg loop)
    num_clients: int = 10
    rounds: int = 20
    local_epochs: int = 2
    fraction_fit: float = 1.0
    partition: str = "iid"          # iid | dirichlet | ip
    dirichlet_alpha: float = 0.5
    strategy: str = "fedavg"        # fedavg | fedprox | fedavgm | fedadam | fedyogi | fedadagrad
    server_momentum: float = 0.5    # FedAvgM beta (0.9 diverged with Adam clients on the per-IP split)
    server_lr: float = 0.05         # eta for adaptive server optimizers; 0.05 best on per-IP (0.01 under-, 0.1 unstable)
    server_b1: float = 0.9          # 1st-moment decay (adaptive server optimizers)
    server_b2: float = 0.99         # 2nd-moment decay (fedadam/fedyogi)
    server_tau: float = 1e-3        # adaptivity / numerical-stability term (Reddi et al.)
    proximal_mu: float = 0.01
    fl_grid: list = field(default_factory=lambda: [
        "iid_fedavg", "iid_fedprox", "dirichlet_a0.5_fedavg", "dirichlet_a0.5_fedprox",
        "dirichlet_a0.1_fedavg", "dirichlet_a0.1_fedprox", "ip_fedavg", "ip_fedprox"])

    # ---- explainability / feature selection ----
    shap_background: int = 200
    shap_explain: int = 500
    top_k: int = 20

    # ---- deployment ----
    latency_runs: int = 500

    # ---- output ----
    results_dir: str = "results"
    quick: bool = False             # tiny settings for smoke tests / CI

    def drop_columns(self) -> list:
        cols = list(V1_DROP_COLUMNS)
        if self.protocol == "clean":
            cols += LEAKAGE_COLUMNS
        return cols

    def apply_quick(self) -> "Config":
        if self.quick:
            self.seeds = self.seeds[:1]
            self.epochs = min(self.epochs, 2)
            self.rounds = min(self.rounds, 2)
            self.local_epochs = 1
            self.num_clients = min(self.num_clients, 3)
            self.shap_background = min(self.shap_background, 30)
            self.shap_explain = min(self.shap_explain, 40)
            self.latency_runs = min(self.latency_runs, 20)
        return self

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def load_config(path: Optional[str] = None, **overrides) -> Config:
    cfg = Config()
    if path:
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        for k, v in data.items():
            if not hasattr(cfg, k):
                raise KeyError(f"Unknown config key '{k}' in {path}")
            setattr(cfg, k, v)
    for k, v in overrides.items():
        if v is not None:
            setattr(cfg, k, v)
    Path(cfg.results_dir).mkdir(parents=True, exist_ok=True)
    return cfg.apply_quick()
