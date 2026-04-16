"""
Confusion Matrix Explorer — Page 3
Interactive annotated heatmap with per-class IDS metrics.
"""

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import streamlit as st
import numpy as np
import plotly.figure_factory as ff
import plotly.graph_objects as go
import pandas as pd

from src.utils.config import VULNERABILITY_TYPES

st.set_page_config(page_title="Confusion Matrix · Antigravity",
                   page_icon="🎯", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
.stApp{background:#0a0e1a;color:#e5e7eb;}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#111827,#0d1424);border-right:1px solid #1f2937;}
.stButton>button{background:linear-gradient(135deg,#4f46e5,#7c3aed)!important;color:white!important;border:none!important;border-radius:8px!important;}
.stTabs [data-baseweb="tab"]{color:#9ca3af!important;}
.stTabs [data-baseweb="tab"][aria-selected="true"]{color:#a5b4fc!important;font-weight:600!important;}
.stTabs [data-baseweb="tab-highlight"]{background:#6366f1!important;}
</style>
""", unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(paper_bgcolor="rgba(0,0,0,0)",
                     plot_bgcolor="rgba(17,24,39,0.9)",
                     font_color="#9ca3af", font_family="Inter")

SHORT_LABELS = ["NORMAL", "INJECT", "INFO_DIS", "WEAK_AUTH",
                "PRIV_ESC", "BACKDOOR", "INPUT_V", "LOGIC_B"]

# ─── Simulated confusion matrices (per model) ─────────────────────────────────

_ACCURACY_MAP = {
    "Random Forest":    0.957,
    "XGBoost":          0.968,
    "SVM":              0.923,
    "LSTM":             0.932,
    "CNN":              0.949,
    "Autoencoder":      0.856,
    "Hybrid (RF+AE)":   0.973,
}

rng = np.random.default_rng(99)

@st.cache_data
def make_cm(model_name: str) -> np.ndarray:
    acc = _ACCURACY_MAP.get(model_name, 0.92)
    n = len(SHORT_LABELS)
    # Off-diagonal: weighted by (1-acc) budget
    cm = rng.integers(2, 25, size=(n, n))
    # Class sample counts roughly matching class distribution
    class_samples = [700, 80, 50, 50, 30, 40, 30, 20]
    for i in range(n):
        total = class_samples[i]
        # Diagonal = acc * total
        tp = int(total * acc * rng.uniform(0.9, 1.05))
        tp = min(tp, total - 1)
        cm[i, :] = rng.integers(0, max(1, (total - tp) // (n - 1) + 1), n)
        cm[i, i] = tp
    return cm


model_choice = st.sidebar.selectbox(
    "Select Model", list(_ACCURACY_MAP.keys()))

with st.sidebar:
    st.markdown("---")
    st.markdown("### 🎯 Confusion Matrix")
    st.markdown("**Normalisation**")
    norm = st.radio("", ["None", "By True Class", "By Predicted", "By Total"],
                    label_visibility="collapsed")
    st.markdown("---")
    st.info(f"Model accuracy: **{_ACCURACY_MAP[model_choice]*100:.1f}%**")

# ─── Build matrix & normalise ─────────────────────────────────────────────────
cm_raw = make_cm(model_choice)

if norm == "By True Class":
    cm_d = cm_raw.astype(float) / (cm_raw.sum(axis=1, keepdims=True) + 1e-9)
elif norm == "By Predicted":
    cm_d = cm_raw.astype(float) / (cm_raw.sum(axis=0, keepdims=True) + 1e-9)
elif norm == "By Total":
    cm_d = cm_raw.astype(float) / cm_raw.sum()
else:
    cm_d = cm_raw.astype(float)

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("## 🎯 Confusion Matrix Explorer")
st.markdown(f"**Model**: {model_choice} · **Normalisation**: {norm}")

col_main, col_side = st.columns([2.5, 1], gap="large")

with col_main:
    ann_text = (np.around(cm_d, 3) if norm != "None"
                else cm_raw).tolist()

    fig = ff.create_annotated_heatmap(
        z=cm_d.tolist(),
        x=SHORT_LABELS, y=SHORT_LABELS,
        annotation_text=ann_text,
        colorscale="Viridis",
        showscale=True,
    )
    fig.update_layout(
        title=f"{model_choice} — Confusion Matrix ({norm})",
        xaxis_title="Predicted Label",
        yaxis_title="True Label",
        yaxis_autorange="reversed",
        height=550,
        **PLOTLY_LAYOUT,
    )
    fig.update_xaxes(side="bottom")
    st.plotly_chart(fig, use_container_width=True)

with col_side:
    st.markdown("### 📊 Per-Class Metrics")
    for i, lbl in enumerate(SHORT_LABELS):
        tp = int(cm_raw[i, i])
        fp = int(cm_raw[:, i].sum() - tp)
        fn = int(cm_raw[i, :].sum() - tp)
        tn = int(cm_raw.sum() - tp - fp - fn)
        prec = tp / (tp + fp + 1e-9)
        rec  = tp / (tp + fn + 1e-9)
        f1   = 2 * prec * rec / (prec + rec + 1e-9)

        with st.expander(f"**{lbl}**"):
            mc1, mc2, mc3 = st.columns(3)
            mc1.metric("P", f"{prec:.2%}")
            mc2.metric("R", f"{rec:.2%}")
            mc3.metric("F1", f"{f1:.2%}")
            st.write(f"TP={tp}  FP={fp}  FN={fn}  TN={tn}")

# ─── Per-class grouped bar ────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 📈 Per-Class Performance")

metrics_rows = []
for i, lbl in enumerate(SHORT_LABELS):
    tp = int(cm_raw[i, i])
    fp = int(cm_raw[:, i].sum() - tp)
    fn = int(cm_raw[i, :].sum() - tp)
    prec = tp / (tp + fp + 1e-9)
    rec  = tp / (tp + fn + 1e-9)
    f1   = 2 * prec * rec / (prec + rec + 1e-9)
    metrics_rows.append(dict(Class=lbl, Precision=prec, Recall=rec, F1=f1))

mdf = pd.DataFrame(metrics_rows)

fig2 = go.Figure()
for col_, color in [("Precision", "#6366f1"), ("Recall", "#34d399"), ("F1", "#f59e0b")]:
    fig2.add_trace(go.Bar(name=col_, x=mdf["Class"], y=mdf[col_],
                          marker_color=color))
fig2.update_layout(
    barmode="group", height=380,
    xaxis=dict(gridcolor="#1f2937"), yaxis=dict(gridcolor="#1f2937", range=[0, 1.05]),
    **PLOTLY_LAYOUT,
)
st.plotly_chart(fig2, use_container_width=True)

# ─── Summary table ────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 📋 Summary Table")
mdf_styled = mdf.style.format({"Precision": "{:.2%}", "Recall": "{:.2%}", "F1": "{:.2%}"})
st.dataframe(mdf_styled, hide_index=True, use_container_width=True)
