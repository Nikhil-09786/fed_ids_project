"""
Streamlit dashboard for the Lightweight Federated Explainable IoT Intrusion Detection System.

Four interactive views:
  1. "Federated Training" — live FL runs with FedAvg, FedProx, and Byzantine-Robust Aggregation.
  2. "Real-Time Detection & Mitigation" — stream packets, view predictions, real-time IG/LIME/SHAP explanations, and automated firewall mitigation commands.
  3. "Model Efficiency & Architecture Benchmark" — compare parameter counts, FLOPs, memory footprint, and inference speeds across model architectures.
  4. "Dataset Overview" — feature stats and class distribution.

Run with:
    streamlit run dashboard/app.py
"""

import os
import sys
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from data.dataset_loader import load_dataset, partition_for_federated
from models.lightweight_cnn import get_model
from models.model_factory import build_model, benchmark_model_efficiency
from federated.client import FederatedClient
from federated.server import FederatedServer
from realtime_alerting import IntrusionMitigationEngine
from explainability.integrated_gradients import IntegratedGradientsExplainer

st.set_page_config(page_title="Fed-IDS Dashboard", layout="wide")
st.title("🔒 Lightweight Federated Explainable IoT Intrusion Detection System")


@st.cache_data(show_spinner="Loading dataset...")
def _load_data():
    return load_dataset()


X_train, X_test, y_train, y_test, n_classes, class_names, scaler = _load_data()

tab1, tab2, tab3, tab4 = st.tabs([
    "📡 Federated Training",
    "🚨 Real-Time Detection & Mitigation",
    "⚡ Model Efficiency",
    "📊 Dataset Overview"
])

# ---------------------------------------------------------------- Tab 4: Dataset Overview
with tab4:
    st.subheader("Class Distribution & Feature Metadata")
    dist = pd.Series(y_train).map(lambda i: class_names[i]).value_counts()
    st.bar_chart(dist)
    st.write(f"Train samples: {len(X_train)} | Test samples: {len(X_test)} | "
             f"Features: {X_train.shape[1]} | Classes: {class_names}")

# ---------------------------------------------------------------- Tab 3: Model Efficiency
with tab3:
    st.subheader("Lightweight Model Architectures Efficiency Comparison")
    st.markdown("Compares parameters, memory footprint, and CPU inference latency across edge-suited architectures.")

    models_list = ["lightweight_cnn", "lightweight_mlp", "efficient_ids"]
    bench_data = []
    for m_name in models_list:
        m = build_model(model_name=m_name)
        stats = benchmark_model_efficiency(m)
        bench_data.append({
            "Architecture": m_name,
            "Parameters": f"{stats['parameters']:,}",
            "Size (KB)": stats["size_kb"],
            "CPU Latency (ms)": stats["avg_latency_ms"]
        })
    st.table(pd.DataFrame(bench_data))

# ---------------------------------------------------------------- Tab 1: Federated Training
with tab1:
    st.subheader("Run Federated Training Live")
    col1, col2, col3, col4 = st.columns(4)
    num_clients = col1.slider("Number of clients", 3, 20, config.NUM_CLIENTS)
    num_rounds = col2.slider("Federated rounds", 1, 30, 10)
    aggregation_method = col3.selectbox("Aggregation Strategy", ["fedavg", "trimmed_mean", "median", "krum"])
    use_fedprox = col4.checkbox("Enable FedProx (Proximal Regularization)", value=False)
    fedprox_mu = 0.01 if use_fedprox else 0.0

    if st.button("▶ Start Federated Run"):
        client_shards = partition_for_federated(
            X_train, y_train, num_clients=num_clients, non_iid=config.NON_IID
        )
        with st.expander("Client sample sizes (post-partition)"):
            sizes = {f"client_{i}": len(Xc) for i, (Xc, _) in enumerate(client_shards)}
            st.bar_chart(pd.Series(sizes))

        clients = [
            FederatedClient(client_id=i, X=Xc, y=yc, use_augmentation=config.USE_AUGMENTATION)
            for i, (Xc, yc) in enumerate(client_shards)
        ]
        server = FederatedServer(
            model_fn=get_model, clients=clients,
            X_test=X_test, y_test=y_test, class_names=class_names,
            aggregation_method=aggregation_method, fedprox_mu=fedprox_mu
        )

        progress = st.progress(0.0)
        status = st.empty()
        chart_placeholder = st.empty()
        acc_history, f1_history = [], []

        for rnd in range(1, num_rounds + 1):
            participants = server.sample_clients(rnd)
            local_states, local_sizes = [], []
            for client in participants:
                state, n_samples, _ = client.local_train(
                    server.global_model.state_dict(), server.model_fn, fedprox_mu=fedprox_mu
                )
                local_states.append(state)
                local_sizes.append(n_samples)

            global_state = server.aggregate_updates(local_states, local_sizes)
            server.global_model.load_state_dict(global_state)

            metrics = server.evaluate_global_model()
            acc_history.append(metrics["accuracy"])
            f1_history.append(metrics["f1_macro"])

            progress.progress(rnd / num_rounds)
            status.write(f"Round {rnd}/{num_rounds} — "
                         f"accuracy={metrics['accuracy']:.4f}, f1_macro={metrics['f1_macro']:.4f}")
            chart_placeholder.line_chart(
                pd.DataFrame({"accuracy": acc_history, "f1_macro": f1_history})
            )

        st.success(f"Federated training complete using {aggregation_method.upper()}!")
        st.session_state["trained_model"] = server.global_model

# ---------------------------------------------------------------- Tab 2: Real-Time Detection & Mitigation
with tab2:
    st.subheader("Simulated Real-Time Packet Stream & Automated Mitigation")
    model = st.session_state.get("trained_model", None)
    if model is None:
        st.info("Using baseline lightweight CNN model. Run federated training in Tab 1 to train global model.")
        model = get_model()

    col_s1, col_s2 = st.columns(2)
    n_packets = col_s1.slider("Packets to stream", 5, 100, 20)
    explain_method = col_s2.selectbox("Explanation method", ["Integrated Gradients (ultra-fast)", "LIME", "SHAP"])

    if st.button("▶ Stream Packets"):
        import torch
        feature_names = [f"feature_{i}" for i in range(X_train.shape[1])]
        mitigation_engine = IntrusionMitigationEngine()

        ig_explainer = IntegratedGradientsExplainer(model, steps=20)
        normal_idx = class_names.index("Normal") if "Normal" in class_names else 0
        results_table = []
        mitigations_list = []

        model.eval()
        for i in range(min(n_packets, len(X_test))):
            x_row = X_test[i:i + 1]
            with torch.no_grad():
                logits = model(torch.tensor(x_row, dtype=torch.float32))
                probs = torch.softmax(logits, dim=1).numpy()[0]
                pred = int(np.argmax(probs))

            is_alert = pred != normal_idx
            pred_class_name = class_names[pred]
            explanation_str = ""
            top_feats = []

            if is_alert:
                if explain_method.startswith("Integrated"):
                    res = ig_explainer.explain_instance(x_row[0], feature_names=feature_names, num_features=5)
                    top_feats = res["top_features"]
                    explanation_str = "; ".join(f"{f}: {w:+.3f}" for f, w in top_feats)
                elif explain_method == "LIME":
                    try:
                        from explainability.lime_explain import build_lime_explainer, explain_instance_with_lime
                        explainer = build_lime_explainer(X_train, feature_names, class_names)
                        exp = explain_instance_with_lime(explainer, model, x_row[0], num_features=5, num_samples=100)
                        top_feats = [(f, w) for f, w in exp.as_list()]
                        explanation_str = "; ".join(f"{f}: {w:+.3f}" for f, w in top_feats)
                    except Exception as e:
                        explanation_str = f"LIME error: {e}"
                elif explain_method == "SHAP":
                    try:
                        from explainability.shap_explain import explain_with_shap, top_k_features_for_sample
                        shap_vals, _ = explain_with_shap(model, X_train[:20], x_row, feature_names=feature_names)
                        top_feats = top_k_features_for_sample(shap_vals, pred, feature_names, k=5)
                        explanation_str = "; ".join(f"{f}: {w:+.3f}" for f, w in top_feats)
                    except Exception as e:
                        explanation_str = f"SHAP error: {e}"

                # Trigger automated mitigation response
                mit_event = mitigation_engine.evaluate_and_respond(
                    pred_class_name, probs[pred], top_feats,
                    sample_metadata={"src_ip": f"192.168.1.{100 + i}", "dst_port": 80}
                )
                mitigations_list.append(mit_event)

            results_table.append({
                "Packet #": i,
                "True Class": class_names[y_test[i]],
                "Predicted": pred_class_name,
                "Confidence": round(float(probs[pred]), 3),
                "Alert": "🚨 ALERT" if is_alert else "✅ NORMAL",
                "Top Explanatory Features": explanation_str,
            })

        df = pd.DataFrame(results_table)
        st.dataframe(df, use_container_width=True)

        if mitigations_list:
            st.subheader("🛡️ Automated Network Mitigation & Firewall Actions Triggered")
            mit_df = pd.DataFrame(mitigations_list)
            st.dataframe(mit_df[["timestamp", "attack_type", "risk_level", "action", "description", "firewall_rule"]], use_container_width=True)
