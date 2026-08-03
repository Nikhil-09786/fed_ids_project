# Lightweight Federated Explainable Deep Learning Framework for Real-Time IoT Intrusion Detection

A lightweight, privacy-preserving, and explainable Intrusion Detection System (IDS) designed for constrained IoT edge devices and gateways.

## Project Structure
```
fed_ids_project/
├── config.py                     # All global hyperparameters and settings
├── main.py                       # CLI entrypoint (--mode centralized|federated|realtime|benchmark|all)
├── train_centralized.py          # Centralized training baseline
├── train_federated.py            # Federated (FedAvg / FedProx) training driver
├── realtime_inference.py         # Real-time streaming inference + live XAI explanations
├── realtime_alerting.py          # Automated threat mitigation & iptables firewall rule generator
├── BENCHMARK_REPORT.md           # Paper-ready experimental comparison report
├── data/
│   ├── dataset_loader.py         # Real CSV or synthetic IoT data + Dirichlet Non-IID partitioning
│   └── augmentation.py           # Jitter, Mixup, SMOTE, Time-warp augmentation
├── models/
│   ├── model_factory.py          # Central model factory & efficiency benchmarking (FLOPs, latency, KB)
│   ├── lightweight_cnn.py        # Depthwise-separable Conv1D IDS model (MobileNet 1D)
│   ├── lightweight_mlp.py        # Compact Tabular Residual MLP for ultra-low-power micro-gateways
│   └── efficient_ids.py          # 1D GhostNet architecture with cheap linear operations
├── federated/
│   ├── client.py                 # Local client training with FedProx proximal regularization
│   ├── server.py                 # Synchronous server orchestration with FedAvg & Robust Aggregation
│   ├── async_server.py           # Asynchronous, staleness-weighted FL server (FedAsync)
│   ├── fed_avg.py                # FedAvg aggregation & DP-FedAvg (clipping + Gaussian noise)
│   ├── robust_aggregation.py     # Byzantine-robust aggregation operators (Trimmed Mean, Median, Krum)
│   └── privacy_accountant.py     # RDP-based (epsilon, delta) privacy budget estimator
├── explainability/
│   ├── integrated_gradients.py   # Ultra-fast real-time Integrated Gradients (~2ms/sample, zero-sampling)
│   ├── shap_explain.py           # SHAP (offline/batch high-fidelity attributions)
│   ├── lime_explain.py           # LIME (fast per-packet perturbation explanations)
│   └── eval_explainability.py    # Quantitative XAI benchmark (Latency, Gini Sparsity, Fidelity Deletion)
├── deployment/
│   ├── compress_model.py         # Magnitude pruning + dynamic int8 quantization
│   ├── export_onnx.py            # ONNX export + onnxruntime verification
│   └── export_tflite.py          # ONNX -> SavedModel -> TFLite edge deployment
├── dashboard/
│   └── app.py                    # Streamlit dashboard: live FL runs, real-time XAI, mitigations & efficiency
├── experiments/
│   ├── hparam_sweep.py           # Hyperparameter grid search
│   └── run_comprehensive_benchmark.py # Side-by-side system comparison benchmark
├── utils/
│   ├── metrics.py                # Accuracy, F1, Precision, Recall
│   └── logger.py                 # CSV experiment logger
├── tests/                        # Comprehensive PyTest suite covering data, models, FL, XAI & mitigations
├── Dockerfile
├── requirements.txt
└── PROGRESS.md                   # Full status tracker and resume instructions
```

## Quick Start
```bash
# Install dependencies
pip install -r requirements.txt

# Run full pipeline (centralized -> federated -> realtime)
python main.py --mode all

# Run comprehensive system benchmark & generate paper report
python main.py --mode benchmark

# Run interactive Streamlit dashboard
streamlit run dashboard/app.py

# Run unit test suite
pytest -v
```

## Key Innovations
1. **Multi-Model Edge Efficiency**: Depthwise-separable Conv1D, Tabular Residual MLP, and 1D GhostNet architectures optimized for micro-gateways (sub-millisecond CPU inference).
2. **Federated Robustness & Non-IID Drift Handling**: Supports FedAvg, FedProx (proximal penalty), and Byzantine-robust aggregation (Trimmed Mean, Median, Krum) against poisoned nodes.
3. **Multi-tier Explainability**: Integrated Gradients for real-time edge attribution (<3ms), LIME for perturbation explanations, and SHAP for offline high-fidelity audits.
4. **Automated Real-Time Mitigation**: Threat evaluation engine that generates iptables firewall rules and rate-limiting commands in real-time based on XAI feature attributions.
5. **Differential Privacy**: DP-FedAvg with RDP privacy budget accounting $(\epsilon, \delta)$.
