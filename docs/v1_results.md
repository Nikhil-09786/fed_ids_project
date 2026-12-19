# v1 results (summer internship, NIT Silchar, May–July 2026)

These are the numbers from the original project report and presentation, produced with the
Colab notebooks of the internship team (TensorFlow/Keras + Flower + SHAP). They are kept here
for reference. `configs/v1_reproduce.yaml` re-runs that protocol with this codebase.

**Team:** Ayush Saini, MD Abdur Rahman Sayem, Nikhil Yadav. **Supervisor:** Dr. Ripon Patgiri (CSE, NIT Silchar).

## Setup
- TON-IoT network data, 211,043 rows (161,043 attack / 50,000 normal), binary `label`.
- 32 features after dropping IPs and text columns. `src_port`, `dst_port` (and `ts` if present) were kept.
- LabelEncoder + StandardScaler, then a stratified 80/20 split. 20,569 duplicate rows were found but not removed.
- Model: Conv1D(64) → BN → MaxPool → Dropout → Conv1D(128) → BN → 4-head self-attention + residual + LayerNorm → GAP → Dense(64) → sigmoid. 100,353 parameters.
- Federated: Flower FedAvg, 4 IID clients (stratified K-fold), 2 local epochs, 8 rounds.
- SHAP GradientExplainer on the federated model (200 background / 300 explained), top-20 features, centralized retrain.

## Reported test results (42,209 rows)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Params |
|---|---|---|---|---|---|---|
| Centralized CNN + Attention | 99.43 | 99.44 | 99.81 | 99.63 | 99.92 | 100,353 |
| Federated (FedAvg, 4 IID clients) | 98.10 | 99.43 | 98.08 | 98.75 | 99.86 | 100,353 |
| SHAP top-20, centralized retrain | 99.27 | 99.26 | 99.79 | 99.52 | 99.92 | 100,353 |

Federated accuracy per round: 76.3 → 78.6 → 97.2 → 97.3 → 97.7 → 98.1 → 98.1 → 99.4 → 98.1 (rounds 0–8).

## Known limitations that v2 addresses
1. Port numbers (and possibly the capture timestamp) were model inputs, so the model can identify attack scripts by endpoint instead of by behaviour. Two ports were in the SHAP top 20.
2. Duplicate rows were not removed before the split, so identical rows can appear in both train and test.
3. Encoders and scaler were fitted before the train/test split.
4. Federated clients were IID with an identical attack ratio, which is the easiest possible case.
5. The "lightweight" model had the same 100,353 parameters as the baseline. The 0.45 MB vs 1.23 MB size gap came from saving with and without optimizer state.
6. Single run per model, no error bars. No latency measurement, although the title says "real-time". No data augmentation, although the title mentions it.
7. Binary task only, and no classical baselines.
