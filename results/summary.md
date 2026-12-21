# Results summary

All numbers are test-set percentages, mean ± std over seeds (one value = one run).

## 1. Leakage audit: v1 protocol vs clean protocol (cnn_attention, centralized)

| setting | runs | accuracy | macro_f1 | f1 | roc_auc | false_alarm_rate |
|---|---|---|---|---|---|---|
| 1_v1 (ports kept, duplicates kept) | 3 | 99.45 ± 0.05 | 99.24 ± 0.07 | 99.64 ± 0.03 | 99.95 ± 0.03 | 1.37 ± 0.22 |
| 2_clean, no log transform | 3 | 98.49 ± 0.09 | 97.98 ± 0.13 | 98.99 ± 0.06 | 99.46 ± 0.07 | 4.68 ± 0.30 |
| 3_clean + log1p (v2 default) | 3 | 99.20 ± 0.06 | 98.94 ± 0.08 | 99.46 ± 0.04 | 99.92 ± 0.02 | 1.65 ± 0.18 |

- **1_v1 (ports kept, duplicates kept)**: 32 features, duplicates removed: 0, rows used: 211043 (train 151950, test 42209), log transform: False
- **2_clean, no log transform**: 30 features, duplicates removed: 117562, rows used: 93481 (train 67305, test 18697), log transform: False
- **3_clean + log1p (v2 default)**: 30 features, duplicates removed: 117562, rows used: 93481 (train 67305, test 18697), log transform: True

## 2. Centralized models and classical baselines (clean protocol, all features)

| setting | runs | accuracy | macro_f1 | f1 | roc_auc | false_alarm_rate | params |
|---|---|---|---|---|---|---|---|
| cnn_attention | 3 | 99.20 ± 0.06 | 98.94 ± 0.08 | 99.46 ± 0.04 | 99.92 ± 0.02 | 1.65 ± 0.18 | 100,353 |
| ft_attention | 3 | 99.01 ± 0.08 | 98.68 ± 0.11 | 99.34 ± 0.06 | 99.74 ± 0.10 | 2.57 ± 0.37 | 2,673 |
| logistic_regression | 3 | 97.23 ± 0.06 | 96.34 ± 0.08 | 98.15 ± 0.04 | 98.19 ± 0.03 | 5.32 ± 0.06 | – |
| mlp | 3 | 99.17 ± 0.06 | 98.91 ± 0.08 | 99.45 ± 0.04 | 99.81 ± 0.03 | 1.98 ± 0.37 | 4,097 |
| random_forest | 3 | 99.69 ± 0.03 | 99.58 ± 0.04 | 99.79 ± 0.02 | 99.96 ± 0.01 | 0.86 ± 0.05 | – |
| xgboost | 3 | 99.70 ± 0.05 | 99.60 ± 0.06 | 99.80 ± 0.03 | 99.99 ± 0.00 | 0.73 ± 0.11 | – |

## 3. Federated learning (cnn_attention, clean protocol)

| setting | runs | accuracy | macro_f1 | f1 | roc_auc | false_alarm_rate | clients | best round | comm MB |
|---|---|---|---|---|---|---|---|---|---|
| dirichlet_a0.1_fedadam | 3 | 95.93 ± 0.56 | 94.61 ± 0.70 | 97.28 ± 0.39 | 97.99 ± 0.42 | 8.35 ± 0.83 | 10 | 10/10/11 | 160.6 |
| dirichlet_a0.1_fedavg | 3 | 97.31 ± 0.35 | 96.44 ± 0.45 | 98.20 ± 0.24 | 99.10 ± 0.37 | 5.44 ± 0.97 | 10 | 15/18/17 | 160.6 |
| dirichlet_a0.1_fedprox | 3 | 97.50 ± 0.14 | 96.71 ± 0.18 | 98.32 ± 0.09 | 99.12 ± 0.39 | 4.30 ± 1.34 | 10 | 15/13/20 | 160.6 |
| iid_fedadam | 3 | 96.31 ± 1.94 | 95.22 ± 2.40 | 97.50 ± 1.35 | 99.01 ± 0.54 | 5.96 ± 0.45 | 10 | 7/11/11 | 160.6 |
| iid_fedavg | 3 | 99.12 ± 0.04 | 98.84 ± 0.05 | 99.41 ± 0.02 | 99.83 ± 0.01 | 1.84 ± 0.09 | 10 | 20/20/20 | 160.6 |
| iid_fedprox | 3 | 99.00 ± 0.10 | 98.68 ± 0.14 | 99.33 ± 0.07 | 99.77 ± 0.01 | 2.38 ± 0.38 | 10 | 20/20/20 | 160.6 |
| ip_fedadam | 3 | 91.31 ± 2.43 | 88.23 ± 3.63 | 94.23 ± 1.53 | 94.73 ± 1.67 | 18.98 ± 11.60 | 10 | 11/11/11 | 160.6 |
| ip_fedavg | 3 | 88.61 ± 2.03 | 85.29 ± 3.33 | 92.26 ± 1.19 | 92.64 ± 0.13 | 16.91 ± 11.41 | 10 | 8/8/8 | 160.6 |
| ip_fedavgm | 1 | 89.11 | 85.77 | 92.66 | 93.93 | 19.69 | 10 | 10 | 160.6 |
| ip_fedprox | 3 | 90.42 ± 0.06 | 88.33 ± 0.01 | 93.27 ± 0.07 | 94.79 ± 0.57 | 5.06 ± 1.10 | 10 | 15/13/18 | 160.6 |

![federated convergence](figures/federated_convergence.png)

## 4. Flower vs native engine (same IID FedAvg run, same seed)

| setting | runs | accuracy | macro_f1 | f1 | roc_auc | false_alarm_rate | best round | time (s) |
|---|---|---|---|---|---|---|---|---|
| iid_fedavg_10rounds (flower) | 1 | 97.76 | 97.04 | 98.50 | 99.63 | 4.39 | 10 | 513 |
| iid_fedavg_10rounds (native) | 1 | 97.72 | 96.99 | 98.47 | 99.61 | 4.58 | 10 | 251 |

## 5. Explainability (SHAP on the federated model, training data only)

Consensus top-20 features (mean rank across seeds):

`src_pkts`, `duration`, `proto`, `dst_ip_bytes`, `src_ip_bytes`, `dst_pkts`, `src_bytes`, `dst_bytes`, `dns_rejected`, `service`, `conn_state`, `dns_rcode`, `dns_qtype`, `dns_AA`, `dns_RA`, `dns_RD`, `dns_qclass`, `ssl_version`, `ssl_cipher`, `ssl_established`

Top-k stability across seeds (Jaccard overlap):

- top-5: mean 0.67, min 0.67
- top-10: mean 0.82, min 0.82
- top-20: mean 0.88, min 0.82

## 6. Lightweight models on the SHAP feature subset

| setting | runs | accuracy | macro_f1 | f1 | roc_auc | false_alarm_rate | params | comm MB |
|---|---|---|---|---|---|---|---|---|
| centralized cnn_attention top20 | 3 | 99.16 ± 0.05 | 98.89 ± 0.07 | 99.44 ± 0.03 | 99.88 ± 0.05 | 2.15 ± 0.26 | 100,353 | – |
| centralized ft_attention top20 | 3 | 98.88 ± 0.18 | 98.50 ± 0.24 | 99.25 ± 0.12 | 99.58 ± 0.19 | 3.07 ± 0.76 | 2,353 | – |
| centralized mlp top20 | 3 | 99.09 ± 0.04 | 98.79 ± 0.05 | 99.39 ± 0.03 | 99.75 ± 0.04 | 2.33 ± 0.15 | 3,457 | – |
| federated ft_attention top20 iid | 3 | 97.51 ± 0.15 | 96.71 ± 0.21 | 98.33 ± 0.10 | 99.25 ± 0.05 | 4.65 ± 0.68 | 2,353 | 3.8 |
| federated mlp top20 iid | 3 | 97.40 ± 0.05 | 96.56 ± 0.07 | 98.26 ± 0.04 | 99.32 ± 0.04 | 5.11 ± 0.25 | 3,457 | 5.5 |
| federated mlp top20 iid, 100 rounds | 3 | 99.06 ± 0.06 | 98.76 ± 0.08 | 99.37 ± 0.04 | 99.73 ± 0.03 | 2.50 ± 0.20 | 3,457 | 27.7 |
| federated mlp top20 ip | 3 | 85.58 ± 0.69 | 81.93 ± 0.95 | 90.05 ± 0.45 | 91.33 ± 0.69 | 19.74 ± 2.08 | 3,457 | 5.5 |

k-sweep (mlp, centralized, features ranked by SHAP):

| setting | runs | accuracy | macro_f1 | roc_auc |
|---|---|---|---|---|
| k=05 | 3 | 98.41 ± 0.06 | 97.88 ± 0.08 | 99.56 ± 0.06 |
| k=10 | 3 | 98.91 ± 0.07 | 98.55 ± 0.09 | 99.74 ± 0.05 |
| k=15 | 3 | 99.04 ± 0.07 | 98.73 ± 0.09 | 99.77 ± 0.07 |
| k=20 | 3 | 99.15 ± 0.05 | 98.88 ± 0.07 | 99.78 ± 0.01 |
| k=30 | 3 | 99.19 ± 0.04 | 98.92 ± 0.06 | 99.82 ± 0.01 |

![k sweep](figures/k_sweep.png)

## 7. Edge deployment (single-sample CPU latency, 1 thread)

| variant | params | size (KB) | latency (µs) | accuracy | macro-F1 |
|---|---|---|---|---|---|
| cnn_attention_all/keras_fp32 | 100,353 | 1290.7 | 903.6 | 99.18 | 98.91 |
| cnn_attention_all/tflite_fp32 | 100,353 | 415.7 | 37.2 | 99.18 | 98.91 |
| cnn_attention_all/tflite_int8_dynamic | 100,353 | 129.2 | 23.9 | 99.17 | 98.90 |
| cnn_attention_all/tflite_int8_full | 100,353 | 133.4 | 45.9 | 98.10 | 97.45 |
| ft_attention_top20/keras_fp32 | 2,353 | 105.7 | 691.1 | 98.83 | 98.45 |
| ft_attention_top20/tflite_fp32 | 2,353 | 24.3 | 8.1 | 98.83 | 98.45 |
| ft_attention_top20/tflite_int8_dynamic | 2,353 | 24.3 | 8.1 | 98.83 | 98.45 |
| ft_attention_top20/tflite_int8_full | 2,353 | 21.7 | 22.2 | 91.78 | 89.90 |
| mlp_top20/keras_fp32 | 3,457 | 71.7 | 281.2 | 99.04 | 98.73 |
| mlp_top20/tflite_fp32 | 3,457 | 15.8 | 0.8 | 99.04 | 98.73 |
| mlp_top20/tflite_int8_dynamic | 3,457 | 7.0 | 1.4 | 98.99 | 98.66 |
| mlp_top20/tflite_int8_full | 3,457 | 8.7 | 1.3 | 99.09 | 98.79 |

## 8. Multiclass attack-type detection

| setting | runs | accuracy | macro_f1 | f1 |
|---|---|---|---|---|
| cnn_attention | 3 | 96.03 ± 0.25 | 92.38 ± 0.31 | 96.12 ± 0.25 |
| ft_attention | 3 | 94.47 ± 0.43 | 90.14 ± 1.02 | 94.52 ± 0.46 |
| xgboost | 3 | 97.72 ± 0.12 | 94.64 ± 0.35 | 97.73 ± 0.12 |

Per-class F1 (mean over seeds):

|            |   cnn_attention |   ft_attention |   xgboost |
|:-----------|----------------:|---------------:|----------:|
| backdoor   |           97.77 |          97.39 |     99.49 |
| ddos       |           95.74 |          93.45 |     98.15 |
| dos        |           93.69 |          90.94 |     96.24 |
| injection  |           96.33 |          94.87 |     97.63 |
| mitm       |           66.86 |          59.65 |     77.05 |
| normal     |           98.3  |          96.87 |     99.37 |
| password   |           98.31 |          98.09 |     98.89 |
| ransomware |           89.8  |          86.76 |     88.51 |
| scanning   |           94.78 |          94.24 |     95.56 |
| xss        |           92.21 |          89.18 |     95.49 |
