#!/usr/bin/env python3
"""Command-line entry point.

Examples
--------
  python run.py all                                 # every stage + results/summary.md
  python run.py leakage centralized                 # just these stages
  python run.py federated --partition ip --strategy fedprox --seeds 42
  python run.py all --quick --data data/synthetic_ton_iot.csv   # 2-minute smoke run
  python run.py report                              # rebuild summary.md from existing JSON
"""

import argparse

from fedids.utils import setup_logging

ORDER = ["leakage", "baselines", "centralized", "federated", "flower",
         "explain", "lightweight", "deploy", "multiclass", "extras"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stages", nargs="+", help=f"'all', 'report', or any of: {', '.join(ORDER)}")
    p.add_argument("--config", help="YAML file with overrides (see configs/)")
    p.add_argument("--data", dest="data_path")
    p.add_argument("--results", dest="results_dir")
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--task", choices=["binary", "multiclass"])
    p.add_argument("--protocol", choices=["clean", "v1"])
    p.add_argument("--model", choices=["cnn_attention", "ft_attention", "mlp"])
    p.add_argument("--engine", dest="fl_engine", choices=["flower", "native"])
    p.add_argument("--partition", choices=["iid", "dirichlet", "ip"])
    p.add_argument("--alpha", dest="dirichlet_alpha", type=float)
    p.add_argument("--strategy", choices=["fedavg", "fedprox", "fedavgm", "fedadam", "fedyogi", "fedadagrad"])
    p.add_argument("--mu", dest="proximal_mu", type=float)
    p.add_argument("--clients", dest="num_clients", type=int)
    p.add_argument("--rounds", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--top-k", dest="top_k", type=int)
    p.add_argument("--quick", action="store_true", default=None)
    p.add_argument("--log", default="INFO")
    a = p.parse_args()
    setup_logging(a.log)

    from fedids import experiments, report
    from fedids.config import load_config

    over = {k: v for k, v in vars(a).items() if k not in ("stages", "config", "log")}
    cfg = load_config(a.config, **over)
    stages = ORDER if "all" in a.stages else [s for s in a.stages if s != "report"]
    for s in stages:
        if s not in experiments.STAGES:
            p.error(f"unknown stage '{s}'")

    if any(s in a.stages for s in ("federated",)) and a.partition and len(stages) == 1:
        # single custom federated run from the CLI flags
        from fedids import federated
        from fedids.utils import save_json, set_seed
        for seed in cfg.seeds:
            set_seed(seed)
            data = experiments._data(cfg, seed)
            _, res = federated.train(cfg, data, seed)
            tag = f"custom_{cfg.partition}_{cfg.strategy}_{cfg.fl_engine}"
            res.update(seed=seed, tag=tag)
            save_json(res, f"{cfg.results_dir}/federated/{tag}_seed{seed}.json")
    else:
        for s in stages:
            experiments.STAGES[s](cfg)
    print(report.build(cfg.results_dir))


if __name__ == "__main__":
    main()
