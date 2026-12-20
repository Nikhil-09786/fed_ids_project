"""Aggregate results/*/*.json into results/summary.md (mean ± std over seeds) and figures."""

from __future__ import annotations

import glob
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
METRICS = ["accuracy", "macro_f1", "f1", "roc_auc", "false_alarm_rate"]


def _load(pattern):
    rows = []
    for f in sorted(glob.glob(pattern)):
        with open(f) as fh:
            r = json.load(fh)
        r["_file"] = Path(f).name
        rows.append(r)
    return rows


def _pm(vals):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not vals:
        return "–"
    if len(vals) == 1:
        return f"{100 * vals[0]:.2f}"
    return f"{100 * np.mean(vals):.2f} ± {100 * np.std(vals):.2f}"


def _table(rows, key, metrics=METRICS, extra=None):
    """Group rows by `key(row)` and print mean±std (percent) of test metrics."""
    groups = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    head = ["setting", "runs"] + metrics + (list(extra) if extra else [])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for g, rs in sorted(groups.items()):
        cells = [g, str(len(rs))] + [_pm([r["test"].get(m) for r in rs]) for m in metrics]
        if extra:
            for _, fn in extra.items():
                cells.append(fn(rs))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build(results_dir: str = "results") -> str:
    R = Path(results_dir)
    fig = R / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    md = ["# Results summary", "",
          "All numbers are test-set percentages, mean ± std over seeds (one value = one run).", ""]

    leak = _load(str(R / "leakage/*.json"))
    if leak:
        md += ["## 1. Leakage audit: v1 protocol vs clean protocol (cnn_attention, centralized)", "",
               _table(leak, lambda r: r["protocol"]), ""]
        d = {r["protocol"]: r["data_stats"] for r in leak}
        for p, s in sorted(d.items()):
            md.append(f"- **{p}**: {s.get('n_features')} features, duplicates removed: {s.get('duplicates_removed')}, "
                      f"rows used: {s.get('rows_after_cleaning')} (train {s.get('train')}, test {s.get('test')}), "
                      f"log transform: {s.get('log_transform', False)}")
        md.append("")

    cen = _load(str(R / "centralized/*.json"))
    base = _load(str(R / "baselines/*.json"))
    if cen or base:
        md += ["## 2. Centralized models and classical baselines (clean protocol, all features)", "",
               _table(cen + base, lambda r: r["model"],
                      extra={"params": lambda rs: f"{rs[0].get('params', '–'):,}" if rs[0].get("params") else "–"}), ""]

    fl = _load(str(R / "federated/*.json"))
    if fl:
        md += ["## 3. Federated learning (cnn_attention, clean protocol)", "",
               _table(fl, lambda r: r["tag"], extra={
                   "clients": lambda rs: str(rs[0]["num_clients"]),
                   "best round": lambda rs: "/".join(str(r["best_round"]) for r in rs),
                   "comm MB": lambda rs: f"{rs[0]['comm_mb_total']:.1f}"}), ""]
        _fl_curves(fl, fig / "federated_convergence.png")
        md += ["![federated convergence](figures/federated_convergence.png)", ""]

    flw = _load(str(R / "flower/*.json"))
    if flw:
        md += ["## 4. Flower vs native engine (same IID FedAvg run, same seed)", "",
               _table(flw, lambda r: f"{r['tag']} ({r['engine']})",
                      extra={"best round": lambda rs: str(rs[0]["best_round"]),
                             "time (s)": lambda rs: f"{rs[0]['train_time_s']:.0f}"}), ""]

    cons = R / "explain/consensus.json"
    if cons.exists():
        c = json.loads(cons.read_text())
        md += ["## 5. Explainability (SHAP on the federated model, training data only)", "",
               f"Consensus top-{c['top_k']} features (mean rank across seeds):", "",
               ", ".join(f"`{f}`" for f in c["features"]), "", "Top-k stability across seeds (Jaccard overlap):", ""]
        for k, s in c["stability"].items():
            md.append(f"- top-{k}: mean {s['mean_jaccard']:.2f}, min {s['min_jaccard']:.2f}")
        md.append("")

    lw = _load(str(R / "lightweight/*.json"))
    if lw:
        main = [r for r in lw if r.get("mode") in ("centralized", "federated")]
        md += ["## 6. Lightweight models on the SHAP feature subset", "",
               _table(main, lambda r: f"{r['mode']} {r['model']} {r['feature_set']}" + (
                          f" {r['partition']}" if r['mode'] == "federated" and r.get("partition") and r["partition"] not in r["feature_set"] else ""),
                      extra={"params": lambda rs: f"{rs[0]['params']:,}",
                             "comm MB": lambda rs: f"{rs[0]['comm_mb_total']:.1f}" if rs[0].get("comm_mb_total") else "–"}), ""]
        ks = [r for r in lw if r.get("mode") == "k_sweep"]
        if ks:
            md += ["k-sweep (mlp, centralized, features ranked by SHAP):", "",
                   _table(ks, lambda r: f"k={r['k']:02d}", metrics=["accuracy", "macro_f1", "roc_auc"]), ""]
            _ksweep(ks, fig / "k_sweep.png")
            md += ["![k sweep](figures/k_sweep.png)", ""]

    dep = R / "deploy/deploy.json"
    if dep.exists():
        rows = json.loads(dep.read_text())
        md += ["## 7. Edge deployment (single-sample CPU latency, 1 thread)", "",
               "| variant | params | size (KB) | latency (µs) | accuracy | macro-F1 |", "|---|---|---|---|---|---|"]
        for r in rows:
            if "error" in r:
                md.append(f"| {r['variant']} | – | – | – | export failed | – |")
                continue
            acc = r.get("test_accuracy", r.get("test_accuracy_keras"))
            mf1 = r.get("test_macro_f1", r.get("test_macro_f1_keras"))
            md.append(f"| {r['variant']} | {r['params']:,} | {1000 * r['size_mb']:.1f} | {1000 * r['latency_ms_per_sample']:.1f} | "
                      f"{100 * acc:.2f} | {100 * mf1:.2f} |")
        md.append("")

    mc = _load(str(R / "multiclass/*.json"))
    if mc:
        md += ["## 8. Multiclass attack-type detection", "",
               _table(mc, lambda r: r["model"], metrics=["accuracy", "macro_f1", "f1"]), ""]
        pc = pd.DataFrame([dict(model=r["model"], **r["test"]["per_class_f1"]) for r in mc if "per_class_f1" in r["test"]])
        if not pc.empty:
            t = (pc.groupby("model").mean() * 100).round(2).T
            md += ["Per-class F1 (mean over seeds):", "", t.to_markdown(), ""]

    text = "\n".join(md)
    (R / "summary.md").write_text(text)
    log.info("wrote %s", R / "summary.md")
    return text


def _fl_curves(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    first_seed = min(r["seed"] for r in rows)
    plt.figure(figsize=(8, 5))
    for r in rows:
        if r["seed"] != first_seed:
            continue
        h = [x for x in r["history"] if x["round"] > 0]
        plt.plot([x["round"] for x in h], [x["val_macro_f1"] for x in h], marker="o", ms=3, label=r["tag"])
    plt.xlabel("communication round")
    plt.ylabel("validation macro-F1")
    plt.title(f"Federated convergence (seed {first_seed})")
    plt.legend(fontsize=7)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _ksweep(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.DataFrame([{"k": r["k"], "macro_f1": r["test"]["macro_f1"]} for r in rows])
    g = df.groupby("k")["macro_f1"].agg(["mean", "std"]).fillna(0)
    plt.figure(figsize=(6, 4))
    plt.errorbar(g.index, 100 * g["mean"], yerr=100 * g["std"], marker="o", capsize=3)
    plt.xlabel("number of SHAP-ranked features (k)")
    plt.ylabel("test macro-F1 (%)")
    plt.title("How many features are needed?")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
