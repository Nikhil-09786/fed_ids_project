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
LEAKAGE_SETTINGS = [  # (label, protocol, log_transform)
    ("1_v1 (ports kept, duplicates kept)", "v1", False),
    ("2_clean, no log transform", "clean", False),
    ("3_clean + log1p (v2 default)", "clean", True),
]


def stage_leakage(cfg: Config):
    out = _out(cfg, "leakage")
    for label, protocol, log_t in LEAKAGE_SETTINGS:
        fname = {"v1": "v1", "clean": "clean_log" if log_t else "clean_nolog"}[protocol]
        for seed in cfg.seeds:
            if (out / f"{fname}_seed{seed}.json").exists():
                continue
            set_seed(seed)
            data = _data(cfg, seed, protocol=protocol, log_transform=log_t)
            _, res = centralized.train(cfg, data, "cnn_attention")
            res.update(protocol=label, seed=seed, data_stats=data.stats)
            save_json(res, out / f"{fname}_seed{seed}.json")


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
            if (out / f"{name}_seed{seed}.json").exists():
                continue
            set_seed(seed)
            _, res = centralized.train(cfg, data, name)
            res.update(seed=seed, feature_set="all")
            save_json(res, out / f"{name}_seed{seed}.json")


def _parse_tag(tag: str):
    """'dirichlet_a0.1_fedprox' -> ('dirichlet', 0.1, 'fedprox')."""
    parts = tag.split("_")
    alpha = float(parts[1][1:]) if parts[1].startswith("a") else None
    return parts[0], alpha, parts[-1]


def _fl_model_path(cfg, seed):
    return Path(cfg.results_dir) / "federated" / "models" / f"iid_fedavg_seed{seed}.keras"


def stage_federated(cfg: Config, grid=None):
    out = _out(cfg, "federated")
    tags = grid or (["iid_fedavg", "iid_fedprox", "dirichlet_a0.1_fedavg", "ip_fedavg"] if cfg.quick else cfg.fl_grid)
    for seed in _fl_seeds(cfg):
        data = _data(cfg, seed)
        for tag in tags:
            if (out / f"{tag}_seed{seed}.json").exists():
                log.info("skip %s seed %d (done)", tag, seed)
                continue
            part, alpha, strat = _parse_tag(tag)
            c = copy.copy(cfg)
            c.partition, c.strategy, c.fl_engine = part, strat, "native"  # fast engine; Flower in stage_flower
            if alpha is not None:
                c.dirichlet_alpha = alpha
            set_seed(seed)
            model, res = federated.train(c, data, seed, "cnn_attention")
            res.update(seed=seed, tag=tag)
            save_json(res, out / f"{tag}_seed{seed}.json")
            if tag == "iid_fedavg":  # reused by the explain stage
                _fl_model_path(cfg, seed).parent.mkdir(parents=True, exist_ok=True)
                model.save(_fl_model_path(cfg, seed))


def stage_flower(cfg: Config, rounds: int = 10):
    """Same IID FedAvg run through Flower and through the native engine (like-for-like check).
    Kept to `rounds` rounds: Ray workers grow in memory on small (8 GB) machines."""
    out = _out(cfg, "flower")
    seed = cfg.seeds[0]
    data = _data(cfg, seed)
    for engine in ("native", "flower"):
        f = out / f"{engine}_iid_fedavg_r{rounds}_seed{seed}.json"
        if f.exists():
            continue
        c = copy.copy(cfg)
        c.fl_engine, c.partition, c.strategy, c.rounds = engine, "iid", "fedavg", rounds
        set_seed(seed)
        _, res = federated.train(c, data, seed, "cnn_attention")
        res.update(seed=seed, tag=f"iid_fedavg_{rounds}rounds")
        save_json(res, f)


def stage_explain(cfg: Config):
    out = _out(cfg, "explain")
    imps = []
    for seed in _fl_seeds(cfg):
        data = _data(cfg, seed)
        mp = _fl_model_path(cfg, seed)
        if mp.exists():
            import keras
            model = keras.models.load_model(mp)
            res = load_json(Path(cfg.results_dir) / "federated" / f"iid_fedavg_seed{seed}.json")
        else:
            c = copy.copy(cfg)
            c.fl_engine, c.partition, c.strategy = "native", "iid", "fedavg"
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
            for name in ("ft_attention",):
                if (out / f"federated_{name}_top{len(top)}_seed{seed}.json").exists():
                    continue
                set_seed(seed)
                _, res = federated.train(c, small, seed, name)
                res.update(seed=seed, feature_set=f"top{len(top)}", mode="federated")
                save_json(res, out / f"federated_{name}_top{len(top)}_seed{seed}.json")
        # k-sweep on the cheapest model (mlp): how many features are really needed?
        if ranked is None:
            imp = pd.DataFrame(load_json(Path(cfg.results_dir) / "explain" / f"seed{_fl_seeds(cfg)[0]}.json")["importance"])
            ranked = imp["feature"].tolist()
        for k in sorted({5, 10, 15, cfg.top_k, len(ranked)}):
            if k > len(ranked):
                continue
            set_seed(seed)
            _, res = centralized.train(cfg, data.select_features(ranked[:k]), "mlp")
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


def stage_extras(cfg: Config):
    """Follow-ups to the main grid: server momentum on the hard splits, and the 2.4K/3.5K-param
    models trained federated on the SHAP top-k under IID and per-IP partitions."""
    # FedAvgM on the per-IP split was tried (beta 0.9 diverged, beta 0.5 = 89.1% vs 90.2% FedAvg, seed 42): not pursued
    out = _out(cfg, "lightweight")
    top = _consensus(cfg)
    for seed in _fl_seeds(cfg):
        small = _data(cfg, seed).select_features(top)
        for part in ("iid", "ip"):
            f = out / f"federated_mlp_{part}_top{len(top)}_seed{seed}.json"
            if f.exists():
                continue
            c = copy.copy(cfg)
            c.fl_engine, c.partition, c.strategy = "native", part, "fedavg"
            set_seed(seed)
            _, res = federated.train(c, small, seed, "mlp")
            res.update(seed=seed, feature_set=f"top{len(top)} {part}", mode="federated")
            save_json(res, f)
        # small models are cheap: give them 100 rounds (5x the CNN budget) under IID
        f = out / f"federated_mlp_iid_top{len(top)}_r100_seed{seed}.json"
        if not f.exists():
            c = copy.copy(cfg)
            c.fl_engine, c.partition, c.strategy, c.rounds = "native", "iid", "fedavg", 100
            set_seed(seed)
            _, res = federated.train(c, small, seed, "mlp")
            res.update(seed=seed, feature_set=f"top{len(top)} iid, 100 rounds", mode="federated")
            save_json(res, f)


STAGES = {
    "leakage": stage_leakage, "baselines": stage_baselines, "centralized": stage_centralized,
    "federated": stage_federated, "flower": stage_flower, "explain": stage_explain,
    "lightweight": stage_lightweight, "deploy": stage_deploy, "multiclass": stage_multiclass, "extras": stage_extras,
}
