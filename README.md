# Lightweight Federated Explainable Deep Learning for IoT Intrusion Detection (v2)

[![CI](https://github.com/Nikhil-09786/fed_ids_project/actions/workflows/ci.yml/badge.svg)](https://github.com/Nikhil-09786/fed_ids_project/actions/workflows/ci.yml)

A privacy-preserving, explainable and edge-deployable intrusion detection system for IoT network
traffic (TON-IoT). Models are trained with **Federated Learning** (Flower, FedAvg / FedProx), so raw
traffic never leaves a client. Predictions are explained with **SHAP**, and the explanations drive
feature selection for a **3.5K-parameter** model that matches the 100K-parameter CNN and exports to a **7 KB TFLite int8** file.

v2 is a rework of our NIT Silchar summer research internship (May–July 2026). v1 reported 98–99%
accuracy. v2 asks whether those numbers survive a leakage-free evaluation, realistic non-IID clients
and real latency measurements, and it reports what does. The v1 numbers and setup are in
[`docs/v1_results.md`](docs/v1_results.md).

## What changed from v1

| | v1 (internship) | v2 (this repo) |
|---|---|---|
| Features | 32, incl. `src_port`, `dst_port` (+ `ts`) | endpoint / time identifiers removed (`--protocol clean`) |
| Duplicates | 20,569 found, kept | removed before splitting |
| Preprocessing | fitted on all data | log1p + scaling, fitted on the training split only |
| Evaluation | 1 run | 5 seeds, mean ± std; val split for early stopping and FL round selection |
| FL clients | 4 IID shards | 10 clients: IID, Dirichlet label skew (α = 0.5, 0.1), **per-destination-IP** |
| FL algorithms | FedAvg | FedAvg, FedProx, FedAvgM, FedAdam/FedYogi/FedAdagrad; communication cost reported |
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
./run_cpu.sh                                      # the exact run behind the results below (CPU, ~8 h, resumable)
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
| `extras` | Federated MLP on SHAP features (IID, per-IP, 100 rounds) |

Every run writes a JSON file under `results/<stage>/`. `results/summary.md` holds all tables
(mean ± std over seeds) and `results/figures/` the plots.

## Results (v2, real TON-IoT data)

Run on the 211,043-row TON-IoT network file (identical to the internship's), 2-core CPU, no GPU,
with `configs/cpu_run.yaml`: 3 seeds, 10 clients, 20 rounds, 2 local epochs. All numbers are test-set
percentages, mean ± std over seeds. Full tables: [`results/summary.md`](results/summary.md); every run's
JSON is in `results/`.

### 1. The v1 evaluation was inflated, mostly by duplicates
Once `src_port`/`dst_port` are removed, **117,562 of 211,043 rows (56%) are exact duplicates**.
Only 93,481 unique flows remain, and under v1 many test rows also appeared in training.

| protocol (CNN + attention, centralized) | accuracy | macro-F1 | false-alarm rate |
|---|---|---|---|
| v1: ports kept, duplicates kept | 99.45 ± 0.05 | 99.24 ± 0.07 | 1.37 ± 0.22 |
| clean: no ports, deduplicated | 98.49 ± 0.09 | 97.98 ± 0.13 | 4.68 ± 0.30 |
| **clean + log1p transform (v2)** | **99.20 ± 0.06** | **98.94 ± 0.08** | **1.65 ± 0.18** |

A sign-preserving `log1p` on the heavy-tailed byte/packet counts recovers most of the gap honestly,
and cuts false alarms by 3x.

### 2. Classical trees are the centralized ceiling
XGBoost (99.70 ± 0.05) and Random Forest (99.69 ± 0.03) beat every neural model on centralized data.
The case for the neural models is federated training, explainability-driven compression and edge
deployment, not raw centralized accuracy.

### 3. Federated learning: IID is easy, realistic splits are not

Test accuracy (mean ± std over 3 seeds), with the false-alarm rate (FAR — how often normal traffic
is flagged) in brackets, since for an IDS a low FAR matters as much as accuracy:

| partition (10 clients, CNN + attention) | FedAvg | FedProx (μ=0.01) | FedAdam (η=0.05) |
|---|---|---|---|
| IID (v1 setting) | **99.12 ± 0.04** (1.8%) | 99.00 ± 0.10 (2.4%) | 96.31 ± 1.94 (6.0%) |
| Dirichlet α = 0.1 (label skew) | 97.31 ± 0.35 (5.4%) | **97.50 ± 0.14** (4.3%) | 95.93 ± 0.56 (8.4%) |
| per destination IP (realistic) | 88.61 ± 2.03 (16.9%) | 90.42 ± 0.06 (**5.1%**) | 91.31 ± 2.43 (19.0%) |

- IID federated training matches centralized (99.12 vs 99.20) without sharing raw traffic.
- Clients split by destination IP lose about 9 points — IID hides the real difficulty.
- **No single optimizer wins everywhere.** Plain FedAvg is best on IID; FedProx is best under label
  skew. On the hard per-IP split the adaptive **FedAdam** (server-side Adam on the aggregated update,
  Reddi et al. 2021) reaches the highest mean accuracy (91.3%), but it is unstable (±2.4) and raises
  false alarms to 19%. **FedProx is the better operational choice there:** near-identical macro-F1,
  almost zero seed variance (±0.06), and a 5% false-alarm rate instead of 19%.
- Things that did not help on per-IP: server momentum (FedAvgM) β = 0.9 diverged, β = 0.5 ≈ 89%;
  FedYogi and FedAdagrad both scored below FedProx (seed-42 sweep). FedAdam needs η ≈ 0.05: 0.01
  under-trains, 0.1 is unstable. All strategies are in `fedids/federated.py` (`ServerOptimizer`).

### 4. SHAP: the model now relies on traffic behaviour
Top features of the federated model: `src_pkts`, `duration`, `proto`, `dst_ip_bytes`, `src_ip_bytes`,
`dst_pkts`, `src_bytes`, `dst_bytes`. No endpoint identifiers. Top-20 overlap across seeds: Jaccard 0.88.

### 5. A 3.5K-parameter model matches the 100K-parameter CNN

| model | params | features | setting | accuracy | comm. total |
|---|---|---|---|---|---|
| CNN + attention | 100,353 | 30 | federated IID, 20 rounds | 99.12 ± 0.04 | 160.6 MB |
| **MLP** | **3,457** | **20 (SHAP)** | federated IID, 100 rounds | **99.06 ± 0.06** | **27.7 MB** |
| MLP, TFLite int8 | 3,457 | 20 | edge export | 98.99 | **7 KB file, ~1 µs/sample** |

- k-sweep: 5 SHAP features already give 98.41%, 10 give 98.91%, and 20 give 99.15%.
- Full-integer int8 quantisation is safe for the MLP but costs the attention model 7 points
  (98.83 → 91.78), so dynamic-range int8 is the safe default.
- Caveat: under the per-IP split the small models drift (85.6 ± 0.7%), so the big model plus FedProx
  is still needed there.

### 6. Multiclass (10 attack types)
CNN + attention 96.03 ± 0.25% accuracy (macro-F1 92.38). XGBoost 97.72% (94.64). MITM is the hard
class (F1 67–77; only 1,043 raw samples). Ransomware is the second hardest (F1 about 89).

### Limitations
- One dataset, with random stratified splits. A temporal or cross-dataset test (e.g. CICIoT2023) is the next step.
- The per-IP federated gap is narrowed but not closed: FedAdam raises mean accuracy to 91.3% but is
  unstable, and FedProx's 90.4% at a 5% false-alarm rate is the most reliable result. Personalised FL
  (per-client fine-tuning) is the obvious next step.
- Flower's Ray workers grow in memory on an 8 GB machine, so the grid uses the dependency-free native
  engine. A like-for-like 10-round IID run gives 97.76% through Flower and 97.72% through the native
  engine, so the two implementations agree.
- v1 numbers came from a different random split and did not deduplicate, so they are not directly comparable.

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
- Reddi et al., *Adaptive Federated Optimization* (FedAdam / FedYogi / FedAdagrad), ICLR 2021. https://arxiv.org/abs/2003.00295
- Lundberg & Lee, *A Unified Approach to Interpreting Model Predictions* (SHAP), 2017.
- Gorishniy et al., *Revisiting Deep Learning Models for Tabular Data* (FT-Transformer), 2021.
- Belarbi et al., *Federated Deep Learning for Intrusion Detection in IoT Networks*, 2023. https://arxiv.org/abs/2306.02715
- Kostas, Just & Lones, *Individual Packet Features are a Risk to Model Generalisation in ML-Based Intrusion Detection*, 2024. https://arxiv.org/abs/2406.07578
- D'hooge et al., *Establishing the Contaminating Effect of Metadata Feature Inclusion in Machine-Learned Network Intrusion Detection Models*.
