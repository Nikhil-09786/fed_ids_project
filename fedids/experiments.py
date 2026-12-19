"""Experiment stages. Each stage writes JSON into results/<stage>/ and can be run on its own.

Stages (in the order `run.py all` executes them):
  leakage      v1 protocol vs clean protocol, same model and seeds -> how much the old score was inflated
  baselines    Logistic Regression, Random Forest, XGBoost on the clean protocol
  centralized  cnn_attention (v1 model), ft_attention (v2 lightweight), mlp
  federated    partition x strategy grid (IID / Dirichlet / per-IP  x  FedAvg / FedProx)
  flower       headline federated run through the Flower framework (cross-checks the native engine)
  explain      SHAP on the federated model per seed, top-k stability, consensus feature set
  lightweight  retrain on the SHAP top-k (centralized + federated) and a k-sweep
  deploy       TFLite fp32 / int8 export, size and single-sample latency
  multiclass   attack-type classification (10 classes) for the main models
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path

import pandas as pd

from . import baselines, centralized, deploy, explain, federated
from .config import Config
from .data import prepare, read_raw
from .utils import load_json, save_json, set_seed

log = logging.getLogger(__name__)

_RAW_CACHE: dict = {}


def _data(cfg: Config, seed: int, **over):
    c = copy.copy(cfg)
    for k, v in over.items():
        setattr(c, k, v)
    if c.data_path not in _RAW_CACHE:
        _RAW_CACHE[c.data_path] = read_raw(c.data_path)
    return prepare(c, seed, df=_RAW_CACHE[c.data_path])


def _out(cfg: Config, stage: str) -> Path:
    p = Path(cfg.results_dir) / stage
    p.mkdir(parents=True, exist_ok=True)
    return p


def _strip(res: dict) -> dict:
    """Drop bulky fields (training curves stay in the per-run file)."""
    return {k: v for k, v in res.items() if k not in ("history",)}


def _fl_seeds(cfg):
    return cfg.seeds[: max(1, min(3, len(cfg.seeds)))]


# ----------------------------------------------------------------------------- stages
def stage_leakage(cfg: Config):
    out = _out(cfg, "leakage")
    rows = []
    for protocol in ("v1", "clean"):
        for seed in cfg.seeds:
            set_seed(seed)
            data = _data(cfg, seed, protocol=protocol)
            _, res = centralized.train(cfg, data, "cnn_attention")
            res.update(protocol=protocol, seed=seed, data_stats=data.stats)
            save_json(res, out / f"{protocol}_seed{seed}.json")
            rows.append(_strip(res))
    return rows


def stage_baselines(cfg: Config):
    out = _out(cfg, "baselines")
    for seed in cfg.seeds:
        data = _data(cfg, seed)
        for r in baselines.run(data, seed, cfg.quick):
            r.update(seed=seed)
            save_json(r, out / f"{r['model']}_seed{seed}.json")


def stage_centralized(cfg: Config):
    out = _out(cfg, "centralized")
    for seed in cfg.seeds:
        data = _data(cfg, seed)
        for name in ("cnn_attention", "ft_attention", "mlp"):
            set_seed(seed)
            _, res = centralized.train(cfg, data, name)
            res.update(seed=seed, feature_set="all")
            save_json(res, out / f"{name}_seed{seed}.json")


FL_GRID = [
    ("iid", None, "fedavg"), ("iid", None, "fedprox"),
    ("dirichlet", 0.5, "fedavg"), ("dirichlet", 0.5, "fedprox"),
    ("dirichlet", 0.1, "fedavg"), ("dirichlet", 0.1, "fedprox"),
    ("ip", None, "fedavg"), ("ip", None, "fedprox"),
]


def _fl_tag(part, alpha, strat):
    return f"{part}{'' if alpha is None else f'_a{alpha}'}_{strat}"


def stage_federated(cfg: Config, grid=None):
    out = _out(cfg, "federated")
    grid = grid or (FL_GRID[:2] + FL_GRID[4:5] + FL_GRID[6:7] if cfg.quick else FL_GRID)
    for seed in _fl_seeds(cfg):
        data = _data(cfg, seed)
        for part, alpha, strat in grid:
            c = copy.copy(cfg)
            c.partition, c.strategy = part, strat
            if alpha is not None:
                c.dirichlet_alpha = alpha
            c.fl_engine = "native"  # grid always uses the fast native engine; see stage_flower
            set_seed(seed)
            _, res = federated.train(c, data, seed, "cnn_attention")
            res.update(seed=seed, tag=_fl_tag(part, alpha, strat))
            save_json(res, out / f"{res['tag']}_seed{seed}.json")


def stage_flower(cfg: Config):
    out = _out(cfg, "flower")
    seed = cfg.seeds[0]
    data = _data(cfg, seed)
    c = copy.copy(cfg)
    c.fl_engine, c.partition, c.strategy = "flower", "iid", "fedavg"
    set_seed(seed)
    _, res = federated.train(c, data, seed, "cnn_attention")
    res.update(seed=seed, tag="flower_iid_fedavg")
    save_json(res, out / f"flower_iid_fedavg_seed{seed}.json")


def stage_explain(cfg: Config):
    out = _out(cfg, "explain")
    imps = []
    for seed in _fl_seeds(cfg):
        data = _data(cfg, seed)
        c = copy.copy(cfg)
        c.fl_engine = "native"
        set_seed(seed)
        model, res = federated.train(c, data, seed, "cnn_attention")
        imp, method = explain.importance(model, data, cfg.shap_background, cfg.shap_explain, seed,
                                         out_dir=out / f"seed{seed}")
        imps.append(imp)
        save_json({"seed": seed, "method": method, "federated_test": res["test"],
                   "importance": imp.to_dict("records")}, out / f"seed{seed}.json")
    top = explain.consensus_top_k(imps, cfg.top_k)
    summary = {"top_k": cfg.top_k, "features": top,
               "stability": {k: explain.rank_stability(imps, k) for k in (5, 10, cfg.top_k)}}
    save_json(summary, out / "consensus.json")
    log.info("consensus top-%d: %s", cfg.top_k, top)
    return summary


def _consensus(cfg):
    p = Path(cfg.results_dir) / "explain" / "consensus.json"
    if not p.exists():
        stage_explain(cfg)
    return load_json(p)["features"]


def stage_lightweight(cfg: Config):
    out = _out(cfg, "lightweight")
    ranked = None
    for seed in cfg.seeds:
        data = _data(cfg, seed)
        top = _consensus(cfg)
        small = data.select_features(top)
        for name in ("cnn_attention", "ft_attention", "mlp"):
            set_seed(seed)
            _, res = centralized.train(cfg, small, name)
            res.update(seed=seed, feature_set=f"top{len(top)}", mode="centralized")
            save_json(res, out / f"central_{name}_top{len(top)}_seed{seed}.json")
        if seed in _fl_seeds(cfg):
            c = copy.copy(cfg)
            c.fl_engine = "native"
            for name in ("cnn_attention", "ft_attention"):
                set_seed(seed)
                _, res = federated.train(c, small, seed, name)
                res.update(seed=seed, feature_set=f"top{len(top)}", mode="federated")
                save_json(res, out / f"federated_{name}_top{len(top)}_seed{seed}.json")
        # k-sweep on the cheap model: how many features are really needed?
        if ranked is None:
            imp = pd.DataFrame(load_json(Path(cfg.results_dir) / "explain" / f"seed{_fl_seeds(cfg)[0]}.json")["importance"])
            ranked = imp["feature"].tolist()
        for k in sorted({5, 10, 15, cfg.top_k, len(ranked)}):
            if k > len(ranked):
                continue
            set_seed(seed)
            _, res = centralized.train(cfg, data.select_features(ranked[:k]), "ft_attention")
            res.update(seed=seed, k=k, mode="k_sweep")
            save_json(res, out / f"ksweep_k{k}_seed{seed}.json")


def stage_deploy(cfg: Config):
    out = _out(cfg, "deploy")
    seed = cfg.seeds[0]
    data = _data(cfg, seed)
    top = _consensus(cfg)
    rows = []
    for name, d in (("cnn_attention", data), ("ft_attention", data.select_features(top)),
                    ("mlp", data.select_features(top))):
        set_seed(seed)
        model, res = centralized.train(cfg, d, name)
        tag = f"{name}_{'all' if d is data else f'top{len(top)}'}"
        for r in deploy.profile(model, d, out / "models", cfg.latency_runs, tag):
            r.update(test_accuracy_keras=res["test"]["accuracy"], test_macro_f1_keras=res["test"]["macro_f1"])
            rows.append(r)
    save_json(rows, out / "deploy.json")
    return rows


def stage_multiclass(cfg: Config):
    out = _out(cfg, "multiclass")
    for seed in cfg.seeds[: max(1, min(3, len(cfg.seeds)))]:
        data = _data(cfg, seed, task="multiclass")
        for name in ("cnn_attention", "ft_attention"):
            set_seed(seed)
            _, res = centralized.train(cfg, data, name)
            res.update(seed=seed, task="multiclass")
            save_json(res, out / f"{name}_seed{seed}.json")
        for r in baselines.run(data, seed, cfg.quick):
            if r["model"] == "xgboost":
                r.update(seed=seed, task="multiclass")
                save_json(r, out / f"xgboost_seed{seed}.json")


STAGES = {
    "leakage": stage_leakage, "baselines": stage_baselines, "centralized": stage_centralized,
    "federated": stage_federated, "flower": stage_flower, "explain": stage_explain,
    "lightweight": stage_lightweight, "deploy": stage_deploy, "multiclass": stage_multiclass,
}
