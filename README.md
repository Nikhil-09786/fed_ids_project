# Lightweight Federated Explainable Deep Learning for IoT Intrusion Detection (v2)

[![CI](https://github.com/Nikhil-09786/fed_ids_project/actions/workflows/ci.yml/badge.svg)](https://github.com/Nikhil-09786/fed_ids_project/actions/workflows/ci.yml)

A privacy-preserving, explainable and edge-deployable intrusion detection system for IoT network
traffic (TON-IoT). Models are trained with **Federated Learning** (Flower, FedAvg / FedProx), so raw
traffic never leaves a client. Predictions are explained with **SHAP**, and the explanations drive
feature selection for a model of **~2.4K parameters** that is exported to **TFLite int8** for edge devices.

v2 is a rework of our NIT Silchar summer research internship (May–July 2026). v1 reported 98–99%
accuracy. v2 asks whether those numbers survive a leakage-free evaluation, realistic non-IID clients
and real latency measurements, and it reports what does. The v1 numbers and setup are in
[`docs/v1_results.md`](docs/v1_results.md).

## What changed from v1

| | v1 (internship) | v2 (this repo) |
|---|---|---|
| Features | 32, incl. `src_port`, `dst_port` (+ `ts`) | endpoint / time identifiers removed (`--protocol clean`) |
| Duplicates | 20,569 found, kept | removed before splitting |
| Preprocessing | fitted on all data | fitted on the training split only |
| Evaluation | 1 run | 5 seeds, mean ± std; val split for early stopping and FL round selection |
| FL clients | 4 IID shards | 10 clients: IID, Dirichlet label skew (α = 0.5, 0.1), **per-destination-IP** |
| FL algorithms | FedAvg | FedAvg + FedProx; communication cost reported |
| SHAP | 300 samples, one run | training data only, top-k stability across seeds, consensus feature set |
| Lightweight model | same 100,353-param model | `ft_attention`: ~2.4K params, order-invariant feature tokens |
| Retraining on top-k | centralized only | centralized **and** federated, plus a k-sweep |
| "Real-time" | not measured | TFLite fp32 / int8 export, size and single-sample CPU latency |
| Task | binary | binary + 10-class attack type |
| Baselines | none | Logistic Regression, Random Forest, XGBoost |
| Leakage audit | – | v1 protocol vs clean protocol, same model and seeds |

## Why the clean protocol matters
- Endpoint metadata such as ports lets a model memorise *where* an attack was captured instead of
  learning *how* it behaves. This inflates benchmark scores
  ([D'hooge et al.](https://imec-publications.be/bitstream/handle/20.500.12860/40718.3/8192.pdf?sequence=2),
  [Kostas et al., 2024](https://arxiv.org/abs/2406.07578)).
- On TON-IoT, a federated IDS evaluated without `ts`/IPs/ports and with clients split by destination IP
  fell far below centralized training until FedProx/FedYogi and pre-training were used
  ([Belarbi et al., 2023](https://arxiv.org/abs/2306.02715)). IID shards hide this effect.
- The `leakage` stage measures the effect directly: the same model and seeds, v1 protocol vs clean protocol.

## Pipeline

```mermaid
flowchart LR
  A[TON-IoT CSV] --> B[clean: drop IDs/ports/ts,<br/>dedup, split, fit on train]
  B --> C[Centralized models<br/>+ XGBoost/RF/LR]
  B --> D[Partition: IID / Dirichlet / per-IP]
  D --> E[Federated FedAvg / FedProx<br/>Flower or native engine]
  E --> F[SHAP on federated model<br/>stability across seeds]
  F --> G[Top-k features]
  G --> H[Lightweight ft_attention<br/>central + federated]
  H --> I[TFLite fp32/int8<br/>size + latency]
```

## Models

| name | idea | params (binary) |
|---|---|---|
| `cnn_attention` | the v1 architecture: Conv1D×2 + 4-head self-attention + residual/LayerNorm + GAP | 100,353 |
| `ft_attention` | each feature becomes a learned token, then one 2-head attention block (FT-Transformer style). Column order doesn't matter, unlike Conv1D | ~2.7K (all) / ~2.4K (top-20) |
| `mlp` | Dense 64-32 baseline for the smallest footprint | ~4.2K / ~3.5K |

## Quick start

```bash
pip install -r requirements.txt
# put the dataset at data/train_test_network.csv (see data/README.md)

python run.py all --config configs/default.yaml   # every stage, then results/summary.md
python run.py leakage centralized                 # selected stages
python run.py federated --partition ip --strategy fedprox --engine flower --seeds 42   # one custom FL run
python run.py report                              # rebuild summary.md + figures from saved JSON
```

On Google Colab: open [`notebooks/colab_run_all.ipynb`](notebooks/colab_run_all.ipynb). It clones the
repo, reads the CSV from Google Drive and writes all results back to Drive.

Without the dataset (code check only):
```bash
python -m fedids.synthetic data/synthetic_ton_iot.csv 3000
python run.py all --quick --data data/synthetic_ton_iot.csv --results results_smoke
pytest -q
```

## Experiment stages

| stage | what it answers |
|---|---|
| `leakage` | How much of the v1 score came from ports / timestamp / duplicates? |
| `baselines` | Does deep learning beat XGBoost / RF / LR on the clean protocol? |
| `centralized` | Upper-bound performance of each model with all clean features |
| `federated` | How do non-IID clients (Dirichlet α = 0.5 / 0.1, per-IP) affect FedAvg vs FedProx? |
| `flower` | The headline FL run through the Flower framework (cross-checks the native engine) |
| `explain` | Which features drive the federated model? Is the top-k stable across seeds? |
| `lightweight` | Does a ~2.4K-param model on the SHAP top-k keep the accuracy, centralized and federated? How many features are needed (k-sweep)? |
| `deploy` | Size and single-sample latency of Keras vs TFLite fp32 / int8 |
| `multiclass` | Per-attack-type F1 (MITM, ransomware, XSS, ...) |

Every run writes a JSON file under `results/<stage>/`. `results/summary.md` holds all tables
(mean ± std over seeds) and `results/figures/` the plots.

## Results

The v2 suite is designed to be run on Colab with the real dataset (`notebooks/colab_run_all.ipynb`).
The generated `results/summary.md` is the source of truth. Copy its tables here after a run.
Expect the clean protocol to score below v1's 98–99%: that gap is the finding, not a bug.

v1 reported results (leaky protocol, single run) are in [`docs/v1_results.md`](docs/v1_results.md).

## Repository layout

```
fedids/
  config.py        all settings (YAML/CLI overridable); leakage column lists
  data.py          loading, cleaning, dedup, split, train-only preprocessing (v1 / clean protocols)
  models.py        cnn_attention (v1), ft_attention (v2 lightweight), mlp
  centralized.py   training with early stopping on the validation split
  federated.py     IID / Dirichlet / per-IP partitions, FedAvg, FedProx, Flower + native engines
  explain.py       SHAP GradientExplainer (Integrated Gradients fallback), top-k stability
  baselines.py     Logistic Regression, Random Forest, XGBoost
  deploy.py        TFLite fp32 / int8 export, size, latency
  experiments.py   the experiment stages
  report.py        summary.md + figures
  synthetic.py     schema-compatible fake data for tests/CI
run.py             CLI
configs/           default (5 seeds), colab_fast (3 seeds), v1_reproduce
notebooks/         Colab runner
tests/             pytest suite (runs in CI)
docs/v1_results.md original internship results and known limitations
```

## Team and credits
- **v1 (summer research internship, NIT Silchar, May–July 2026):** Ayush Saini, MD Abdur Rahman Sayem,
  Nikhil Yadav. Supervisor: Dr. Ripon Patgiri, Assistant Professor (CSE), NIT Silchar.
- **v2 rework (this codebase):** Nikhil Yadav.

## References
- TON_IoT datasets, UNSW Canberra: https://research.unsw.edu.au/projects/toniot-datasets
- McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg), 2017.
- Li et al., *Federated Optimization in Heterogeneous Networks* (FedProx), 2020.
- Lundberg & Lee, *A Unified Approach to Interpreting Model Predictions* (SHAP), 2017.
- Gorishniy et al., *Revisiting Deep Learning Models for Tabular Data* (FT-Transformer), 2021.
- Belarbi et al., *Federated Deep Learning for Intrusion Detection in IoT Networks*, 2023. https://arxiv.org/abs/2306.02715
- Kostas, Just & Lones, *Individual Packet Features are a Risk to Model Generalisation in ML-Based Intrusion Detection*, 2024. https://arxiv.org/abs/2406.07578
- D'hooge et al., *Establishing the Contaminating Effect of Metadata Feature Inclusion in Machine-Learned Network Intrusion Detection Models*.
