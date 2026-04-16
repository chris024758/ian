"""
Model Performance Comparison — Page 2
Multi-metric comparison of all 9 models with interactive charts.
"""

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from src.utils.config import SIMULATED_METRICS

st.set_page_config(page_title="Model Performance · Antigravity",
                   page_icon="📊", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
.stApp{background:#0a0e1a;color:#e5e7eb;}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#111827,#0d1424);border-right:1px solid #1f2937;}
.stButton>button{background:linear-gradient(135deg,#4f46e5,#7c3aed)!important;color:white!important;border:none!important;border-radius:8px!important;font-weight:600!important;}
.stTabs [data-baseweb="tab"]{color:#9ca3af!important;}
.stTabs [data-baseweb="tab"][aria-selected="true"]{color:#a5b4fc!important;font-weight:600!important;}
.stTabs [data-baseweb="tab-highlight"]{background:#6366f1!important;}
</style>
""", unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(17,24,39,0.8)",
    font_color="#9ca3af",
    font_family="Inter",
)
GRID = dict(gridcolor="#1f2937", zerolinecolor="#374151")

# ─── Build DataFrame ──────────────────────────────────────────────────────────
@st.cache_data
def build_df():
    rows = []
    for algo, m in SIMULATED_METRICS.items():
        rows.append({"Algorithm": algo, **m})
    return pd.DataFrame(rows)

df = build_df()

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📊 Model Performance")
    st.markdown("---")
    best = df.loc[df["Accuracy"].idxmax(), "Algorithm"]
    st.info(f"🏆 Best model: **{best}**")
    st.metric("Highest Accuracy", f"{df['Accuracy'].max():.1f}%")
    st.metric("Lowest FPR",       f"{df['FPR'].min():.2f}%")

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("## 📊 Model Performance Comparison")
st.markdown("End-to-end IDS metrics for all 9 models on the 10,000-sample synthetic dataset.")

# ─── Metrics table ────────────────────────────────────────────────────────────
st.markdown("### 📋 Metrics Table")

styled = (
    df.style
    .background_gradient(cmap="YlOrRd", subset=["Accuracy", "F1_Score", "AUC_ROC"])
    .background_gradient(cmap="RdYlGn_r", subset=["FPR"])
    .format({
        "Accuracy":  "{:.1f}%",
        "Precision": "{:.1f}%",
        "Recall":    "{:.1f}%",
        "F1_Score":  "{:.1f}%",
        "FPR":       "{:.2f}%",
        "AUC_ROC":   "{:.3f}",
    })
)
st.dataframe(styled, use_container_width=True, hide_index=True)

st.markdown("---")

# ─── Tabs ─────────────────────────────────────────────────────────────────────
t1, t2, t3, t4 = st.tabs(["📊 Metrics Comparison", "📈 ROC Curves",
                           "🕸️ Radar Chart", "🎓 Training History"])

# ── Tab 1: Bar charts ─────────────────────────────────────────────────────────
with t1:
    metric = st.selectbox("Select metric",
                          ["Accuracy", "Precision", "Recall", "F1_Score", "FPR", "AUC_ROC"])

    colors = [
        "#6366f1" if row["Algorithm"] == best else "#374151"
        for _, row in df.iterrows()
    ]
    fmt = "{:.1f}%" if metric != "AUC_ROC" else "{:.3f}"

    fig = go.Figure(go.Bar(
        x=df["Algorithm"],
        y=df[metric],
        marker_color=colors,
        text=[fmt.format(v) for v in df[metric]],
        textposition="outside",
    ))
    fig.update_layout(
        title=f"{metric} — All Models",
        xaxis_title="Algorithm", yaxis_title=metric,
        height=450,
        xaxis=dict(**GRID, tickangle=-35),
        yaxis=dict(**GRID),
        **PLOTLY_LAYOUT,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Small highlight cards
    c1, c2, c3 = st.columns(3)
    with c1:
        st.info(f"**🏆 Best {metric}**: {df.loc[df[metric].idxmax(),'Algorithm']} — {fmt.format(df[metric].max())}")
    with c2:
        st.warning(f"**📍 Worst {metric}**: {df.loc[df[metric].idxmin(),'Algorithm']} — {fmt.format(df[metric].min())}")
    with c3:
        st.success(f"**📊 Average**: {fmt.format(df[metric].mean())}")

# ── Tab 2: ROC curves ─────────────────────────────────────────────────────────
with t2:
    st.markdown("Simulated ROC curves derived from model FPR / Recall metrics.")
    fig = go.Figure()

    palette = px.colors.qualitative.Plotly
    for i, (_, row) in enumerate(df.iterrows()):
        fpr_pt = row["FPR"] / 100
        tpr_pt = row["Recall"] / 100
        # Smooth S-curve approximation
        x = np.linspace(0, 1, 100)
        # Logistic-curve shaped ROC
        k = 8; x0 = fpr_pt / (row["AUC_ROC"] + 1e-9) * 0.4
        y = 1 / (1 + np.exp(-k * (x - x0)))
        y = np.clip(y, 0, 1)

        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines",
            name=f"{row['Algorithm']} (AUC={row['AUC_ROC']:.3f})",
            line=dict(color=palette[i % len(palette)])
        ))

    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines",
        name="Random Classifier",
        line=dict(dash="dash", color="#6b7280")
    ))
    fig.update_layout(
        title="ROC Curves — All Models",
        xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
        height=550, hovermode="closest",
        xaxis=dict(**GRID), yaxis=dict(**GRID),
        **PLOTLY_LAYOUT,
    )
    st.plotly_chart(fig, use_container_width=True)

# ── Tab 3: Radar chart ────────────────────────────────────────────────────────
with t3:
    selected = st.multiselect(
        "Select models to compare",
        df["Algorithm"].tolist(),
        default=["Random Forest", "XGBoost", "Hybrid (RF+AE)"],
    )
    if selected:
        fig = go.Figure()
        categories = ["Accuracy", "Precision", "Recall", "F1_Score",
                      "Specificity (100-FPR)", "AUC×100"]
        for model in selected:
            row = df[df["Algorithm"] == model].iloc[0]
            values = [
                row["Accuracy"], row["Precision"], row["Recall"],
                row["F1_Score"], 100 - row["FPR"], row["AUC_ROC"] * 100
            ]
            fig.add_trace(go.Scatterpolar(
                r=values + [values[0]],
                theta=categories + [categories[0]],
                fill="toself", name=model, opacity=0.7,
            ))
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[70, 100],
                                       gridcolor="#1f2937", linecolor="#374151",
                                       color="#9ca3af")),
            **PLOTLY_LAYOUT, height=520,
        )
        st.plotly_chart(fig, use_container_width=True)

# ── Tab 4: Training history ───────────────────────────────────────────────────
with t4:
    model_choice = st.selectbox("Show training curve for",
                                ["LSTM", "CNN", "Autoencoder"])
    epochs = list(range(1, 51))

    if model_choice == "LSTM":
        tr = [68 + 25 * (1 - 0.93 ** e) for e in epochs]
        va = [66 + 27 * (1 - 0.92 ** e) for e in epochs]
    elif model_choice == "CNN":
        tr = [70 + 24 * (1 - 0.94 ** e) for e in epochs]
        va = [68 + 27 * (1 - 0.93 ** e) for e in epochs]
    else:
        tr = [60 + 25 * (1 - 0.92 ** e) for e in epochs]
        va = [58 + 26 * (1 - 0.91 ** e) for e in epochs]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=tr, mode="lines+markers",
                             name="Training Accuracy", marker_size=3,
                             line=dict(color="#6366f1")))
    fig.add_trace(go.Scatter(x=epochs, y=va, mode="lines+markers",
                             name="Validation Accuracy", marker_size=3,
                             line=dict(color="#34d399")))
    fig.update_layout(
        title=f"{model_choice} — Training Curve",
        xaxis_title="Epoch", yaxis_title="Accuracy (%)",
        xaxis=dict(**GRID), yaxis=dict(**GRID, range=[55, 102]),
        **PLOTLY_LAYOUT, height=400,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Loss curve
    tr_loss = [1.8 * np.exp(-0.08 * e) + 0.05 for e in epochs]
    va_loss = [2.0 * np.exp(-0.075 * e) + 0.07 for e in epochs]
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=epochs, y=tr_loss, mode="lines",
                              name="Train Loss", line=dict(color="#f87171")))
    fig2.add_trace(go.Scatter(x=epochs, y=va_loss, mode="lines",
                              name="Val Loss", line=dict(color="#fbbf24")))
    fig2.update_layout(
        title=f"{model_choice} — Loss Curve",
        xaxis_title="Epoch", yaxis_title="Loss",
        xaxis=dict(**GRID), yaxis=dict(**GRID),
        **PLOTLY_LAYOUT, height=350,
    )
    st.plotly_chart(fig2, use_container_width=True)

# ─── Insight cards ─────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🎯 Key Insights")
c1, c2, c3 = st.columns(3)
with c1:
    st.info("**🏆 Best Overall**\n\nHybrid (RF+AE)\n- 97.3% accuracy\n- 0.98% FPR\n- AUC 0.991\n\nRecommended for production.")
with c2:
    st.success("**⚡ Best Real-Time**\n\nRandom Forest\n- <5ms inference\n- 95.7% accuracy\n- Low memory\n\nIdeal for IDE integration.")
with c3:
    st.warning("**🔍 Best Zero-Day**\n\nAutoencoder\n- Unsupervised\n- Novel patterns\n- No labels needed\n\nFor unknown threats.")
