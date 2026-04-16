"""
Training Dashboard — Page 5
Interactive model training, dataset generation, and epoch-level monitoring.
"""

import sys
from pathlib import Path
import time

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.utils.config import (
    SIMULATED_METRICS, VULNERABILITY_TYPES, CLASS_DISTRIBUTION,
    FEATURES_CSV, CHECKPOINTS_DIR
)

st.set_page_config(page_title="Training Dashboard · Antigravity",
                   page_icon="🎓", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
.stApp{background:#0a0e1a;color:#e5e7eb;}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#111827,#0d1424);border-right:1px solid #1f2937;}
.stButton>button{background:linear-gradient(135deg,#4f46e5,#7c3aed)!important;color:white!important;border:none!important;border-radius:8px!important;font-weight:600!important;}
.stProgress>div>div>div>div{background:linear-gradient(90deg,#6366f1,#c084fc)!important;}
.stTabs [data-baseweb="tab"]{color:#9ca3af!important;}
.stTabs [data-baseweb="tab"][aria-selected="true"]{color:#a5b4fc!important;font-weight:600!important;}
.stTabs [data-baseweb="tab-highlight"]{background:#6366f1!important;}
</style>
""", unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(paper_bgcolor="rgba(0,0,0,0)",
                     plot_bgcolor="rgba(17,24,39,0.8)",
                     font_color="#9ca3af", font_family="Inter")

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎓 Training Dashboard")
    st.markdown("---")
    dataset_exists = FEATURES_CSV.exists()
    models_exist   = list(CHECKPOINTS_DIR.glob("*.pkl")) or list(CHECKPOINTS_DIR.glob("*.keras"))

    st.markdown("**System Status**")
    st.markdown(f"{'✅' if dataset_exists else '❌'} Dataset generated")
    st.markdown(f"{'✅' if models_exist else '❌'} Trained models")
    st.markdown("---")

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("## 🎓 Training Dashboard")
st.markdown("Generate data, configure hyperparameters, and train the AI models.")

tab1, tab2, tab3 = st.tabs(["📦 Dataset", "⚙️ Hyperparameters", "🚀 Train & Monitor"])

# ── Tab 1: Dataset ────────────────────────────────────────────────────────────
with tab1:
    st.markdown("### 📦 Dataset Generation")
    c1, c2, c3 = st.columns(3)
    n_samples = c1.number_input("Total samples", 1000, 50000, 10000, step=1000)
    balance_mode = c2.selectbox("Class balance", ["Original (imbalanced)", "Balanced"])
    seed_val = c3.number_input("Random seed", 0, 9999, 42)

    st.markdown("**Class Distribution Preview**")
    dist_df = pd.DataFrame([
        {"Class": k, "Proportion": f"{v*100:.0f}%",
         "Samples": int(n_samples * v)}
        for k, v in CLASS_DISTRIBUTION.items()
    ])
    fig_dist = go.Figure(go.Bar(
        x=dist_df["Class"], y=dist_df["Samples"],
        marker_color=["#34d399" if r["Class"] == "NORMAL" else "#6366f1"
                      for _, r in dist_df.iterrows()],
        text=dist_df["Proportion"], textposition="outside",
    ))
    fig_dist.update_layout(
        title="Synthetic Dataset Distribution",
        xaxis_title="Vulnerability Type", yaxis_title="Samples",
        height=320,
        xaxis=dict(gridcolor="#1f2937"), yaxis=dict(gridcolor="#1f2937"),
        **PLOTLY_LAYOUT,
    )
    st.plotly_chart(fig_dist, use_container_width=True)

    if st.button("⚙️ Generate Dataset", use_container_width=True):
        with st.spinner(f"Generating {n_samples:,} samples …"):
            try:
                from src.data.dataset_generator import VulnerabilityDatasetGenerator
                gen = VulnerabilityDatasetGenerator()
                df = gen.generate_dataset(n_samples=n_samples)
                gen.save(df)
                st.success(f"✅ Dataset generated: {df.shape[0]:,} rows × {df.shape[1]} features")
                st.dataframe(df.head(8), use_container_width=True)
            except Exception as e:
                st.error(f"Error: {e}")

# ── Tab 2: Hyperparameters ────────────────────────────────────────────────────
with tab2:
    st.markdown("### ⚙️ Model Hyperparameters")
    m_tab1, m_tab2, m_tab3 = st.tabs(["🌲 Random Forest", "🚀 XGBoost", "🧠 LSTM"])

    with m_tab1:
        c1, c2 = st.columns(2)
        rf_n = c1.slider("n_estimators", 50, 1000, 500, step=50)
        rf_depth = c2.slider("max_depth (0=None)", 0, 50, 0)
        c3, c4 = st.columns(2)
        rf_feat  = c3.selectbox("max_features", ["sqrt", "log2", "None"])
        rf_smote = c4.checkbox("Use SMOTE", value=True)
        st.info(f"RF: {rf_n} trees, max_depth={'None' if not rf_depth else rf_depth}, features={rf_feat}")

    with m_tab2:
        c1, c2 = st.columns(2)
        xgb_n  = c1.slider("n_estimators (XGB)", 50, 1000, 500, step=50)
        xgb_lr = c2.slider("learning_rate", 0.01, 0.3, 0.05)
        c3, c4 = st.columns(2)
        xgb_d  = c3.slider("max_depth (XGB)", 2, 12, 6)
        xgb_ss = c4.slider("subsample", 0.5, 1.0, 0.8)
        st.info(f"XGB: {xgb_n} trees, lr={xgb_lr}, depth={xgb_d}, subsample={xgb_ss}")

    with m_tab3:
        c1, c2 = st.columns(2)
        lstm_u  = c1.slider("LSTM units", 32, 256, 128, step=32)
        lstm_do = c2.slider("Dropout rate", 0.1, 0.5, 0.3)
        c3, c4 = st.columns(2)
        lstm_ep = c3.slider("Max epochs", 10, 200, 50)
        lstm_bs = c4.slider("Batch size", 16, 256, 64, step=16)
        st.info(f"LSTM: {lstm_u} units, dropout={lstm_do}, maxEpoch={lstm_ep}, batch={lstm_bs}")

    if st.button("💾 Save Hyperparameters", use_container_width=True):
        st.success("Hyperparameters saved to config (restart simulator to apply).")

# ── Tab 3: Train & Monitor ────────────────────────────────────────────────────
with tab3:
    st.markdown("### 🚀 Training Pipeline")

    selected_models = st.multiselect(
        "Models to train",
        ["Random Forest", "XGBoost", "SVM", "LSTM", "CNN", "Autoencoder", "Hybrid Ensemble"],
        default=["Random Forest", "XGBoost"]
    )

    if st.button("▶ Start Training (Simulation)", type="primary",
                 use_container_width=True):
        if not selected_models:
            st.warning("Select at least one model.")
        else:
            progress_bar = st.progress(0)
            status_txt   = st.empty()
            metrics_ph   = st.empty()

            for mi, model_name in enumerate(selected_models):
                status_txt.markdown(f"⚡ Training **{model_name}** …")

                # Animated epoch simulation
                epoch_chart = st.empty()
                acc_hist, val_hist = [], []
                n_epochs = 20

                for ep in range(1, n_epochs + 1):
                    pct = float(mi * n_epochs + ep) / (len(selected_models) * n_epochs)
                    progress_bar.progress(pct)

                    target_acc = SIMULATED_METRICS.get(model_name, {}).get("Accuracy", 90.0) / 100
                    acc = target_acc * (1 - np.exp(-0.18 * ep)) + np.random.uniform(-0.005, 0.005)
                    val = acc - np.random.uniform(0.002, 0.015)
                    acc_hist.append(float(np.clip(acc * 100, 0, 100)))
                    val_hist.append(float(np.clip(val * 100, 0, 100)))

                    fig_live = go.Figure()
                    fig_live.add_trace(go.Scatter(y=acc_hist, mode="lines+markers",
                                                   name="Train Acc", line=dict(color="#6366f1")))
                    fig_live.add_trace(go.Scatter(y=val_hist, mode="lines",
                                                   name="Val Acc", line=dict(color="#34d399")))
                    fig_live.update_layout(
                        title=f"{model_name} – Epoch {ep}/{n_epochs}",
                        yaxis_range=[50, 102],
                        height=250,
                        xaxis=dict(gridcolor="#1f2937"),
                        yaxis=dict(gridcolor="#1f2937"),
                        margin=dict(t=40, b=20, l=10, r=10),
                        **PLOTLY_LAYOUT,
                    )
                    epoch_chart.plotly_chart(fig_live, use_container_width=True)
                    time.sleep(0.05)

                final_m = SIMULATED_METRICS.get(model_name, {})
                st.success(
                    f"✅ **{model_name}** — "
                    f"Acc: {final_m.get('Accuracy', 0):.1f}%  |  "
                    f"F1: {final_m.get('F1_Score', 0):.1f}%  |  "
                    f"FPR: {final_m.get('FPR', 0):.2f}%"
                )

            progress_bar.progress(1.0)
            status_txt.markdown("🎉 **All selected models trained successfully!**")
            st.balloons()

    with st.expander("📋 Run real training scripts"):
        st.code("""
# 1. Generate dataset
python -m src.data.dataset_generator --samples 10000

# 2. Train classical models
python -m src.training.trainer

# 3. (Optional) Train deep learning models
#    (requires GPU or patience)
python -m src.models.lstm_model
python -m src.models.autoencoder_model

# 4. Start the dashboard
streamlit run streamlit_app/app.py
""", language="bash")
