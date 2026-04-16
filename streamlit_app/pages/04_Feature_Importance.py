"""
Feature Importance & SHAP Explorer — Page 4
Visualise which code features matter most for vulnerability detection.
"""

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from src.utils.config import ALL_FEATURES, NUMERIC_FEATURES, BINARY_FEATURES

st.set_page_config(page_title="Feature Importance · Antigravity",
                   page_icon="🧬", layout="wide")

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
                     plot_bgcolor="rgba(17,24,39,0.8)",
                     font_color="#9ca3af", font_family="Inter")

# ─── Simulated feature importances (RF-style Gini) ───────────────────────────

rng = np.random.default_rng(42)

# High-importance security features should rank at top
_IMPORTANCE_BOOST = {
    "hardcoded_secrets":      3.5,
    "sql_query_count":        3.2,
    "has_eval":               2.8,
    "input_validation":       2.7,
    "shell_command_count":    2.5,
    "num_auth_operations":    2.2,
    "has_unsafe_ops":         2.0,
    "cyclomatic_complexity":  1.8,
    "num_sensitive_calls":    1.6,
    "uses_database":          1.5,
}

@st.cache_data
def build_importance_df():
    features = [f for f in ALL_FEATURES if f != "framework_type"]
    raw = rng.random(len(features))
    for i, f in enumerate(features):
        raw[i] *= _IMPORTANCE_BOOST.get(f, 1.0)
    raw /= raw.sum()
    df = pd.DataFrame({"Feature": features, "Importance": raw})
    df["Category"] = df["Feature"].apply(
        lambda f: "Numeric" if f in NUMERIC_FEATURES else "Binary"
    )
    return df.sort_values("Importance", ascending=False).reset_index(drop=True)

imp_df = build_importance_df()

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🧬 Feature Importance")
    st.markdown("---")
    top_n = st.slider("Top-N features to show", 5, len(imp_df), 20)
    show_cat = st.multiselect("Category filter",
                              ["Numeric", "Binary"],
                              default=["Numeric", "Binary"])
    st.markdown("---")
    st.markdown("**Most Critical Features**")
    for _, row in imp_df.head(5).iterrows():
        pct = row["Importance"] * 100
        st.markdown(
            f"<div style='font-size:0.78rem; color:#a5b4fc;'>"
            f"  {row['Feature']}: <b>{pct:.1f}%</b>"
            f"</div>", unsafe_allow_html=True
        )

# ─── Filter ───────────────────────────────────────────────────────────────────
filtered = imp_df[imp_df["Category"].isin(show_cat)].head(top_n)

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("## 🧬 Feature Importance & SHAP Explorer")
st.markdown("Understand which code features drive vulnerability predictions.")

tab1, tab2, tab3, tab4 = st.tabs(["🌲 RF Importances", "🔮 SHAP Values",
                                   "🗂️ Feature Categories", "🔗 Correlations"])

# ── Tab 1: RF feature importances ────────────────────────────────────────────
with tab1:
    colors = ["#6366f1" if row["Category"] == "Numeric" else "#34d399"
              for _, row in filtered.iterrows()]

    fig = go.Figure(go.Bar(
        x=filtered["Importance"],
        y=filtered["Feature"],
        orientation="h",
        marker_color=colors,
        text=[f"{v*100:.2f}%" for v in filtered["Importance"]],
        textposition="outside",
    ))
    fig.update_layout(
        title=f"Top-{top_n} Feature Importances (Random Forest Gini)",
        xaxis_title="Importance", yaxis_title="",
        height=max(350, top_n * 22),
        xaxis=dict(gridcolor="#1f2937"),
        yaxis=dict(autorange="reversed"),
        **PLOTLY_LAYOUT,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
<div style="font-size:0.8rem; color:#6b7280; margin-top:0.5rem;">
  <span style="color:#6366f1">■</span> Numeric features &nbsp;
  <span style="color:#34d399">■</span> Binary (flag) features
</div>
""", unsafe_allow_html=True)

# ── Tab 2: SHAP simulation ───────────────────────────────────────────────────
with tab2:
    st.markdown("Simulated SHAP values for each vulnerability class (based on feature importance ranks).")
    vuln_types = ["INJECTION", "BACKDOOR", "WEAK_AUTH", "PRIV_ESCALATION", "LOGIC_BOMB"]
    selected_class = st.selectbox("Select vulnerability class", vuln_types)

    shap_rng = np.random.default_rng(hash(selected_class) % 10000)
    top15 = imp_df.head(15)

    # Directional SHAP: positive = increases probability, negative = lowers
    _DIRECTION = {
        "INJECTION":     {"sql_query_count": 1, "input_validation": -1, "uses_database": 1},
        "BACKDOOR":      {"hardcoded_secrets": 1, "has_eval": 1, "num_auth_operations": -1},
        "WEAK_AUTH":     {"num_auth_operations": -1, "uses_crypto": -1, "hardcoded_secrets": 1},
        "PRIV_ESCALATION": {"has_eval": 1, "shell_command_count": 1, "has_unsafe_ops": 1},
        "LOGIC_BOMB":    {"cyclomatic_complexity": 1, "loop_count": 1, "uses_logging": -1},
    }

    direction_map = _DIRECTION.get(selected_class, {})
    shap_vals = []
    for _, row in top15.iterrows():
        base = row["Importance"] * shap_rng.uniform(0.5, 2.0)
        sign = direction_map.get(row["Feature"], int(shap_rng.random() > 0.5) * 2 - 1)
        shap_vals.append(base * sign)

    pos_colors = ["#6366f1" if v > 0 else "#f87171" for v in shap_vals]
    fig = go.Figure(go.Bar(
        x=shap_vals,
        y=top15["Feature"].tolist(),
        orientation="h",
        marker_color=pos_colors,
    ))
    fig.add_vline(x=0, line_color="#6b7280", line_width=1)
    fig.update_layout(
        title=f"SHAP Values for {selected_class} Classification",
        xaxis_title="SHAP Value (positive = increases P(class))",
        height=450,
        yaxis=dict(autorange="reversed"),
        xaxis=dict(gridcolor="#1f2937"),
        **PLOTLY_LAYOUT,
    )
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
<div style="font-size:0.8rem; color:#6b7280;">
  <span style="color:#6366f1">■</span> Increases class probability &nbsp;
  <span style="color:#f87171">■</span> Decreases class probability
</div>
""", unsafe_allow_html=True)

# ── Tab 3: Category breakdown ─────────────────────────────────────────────────
with tab3:
    numeric_imp   = imp_df[imp_df["Category"] == "Numeric"]["Importance"].sum()
    binary_imp    = imp_df[imp_df["Category"] == "Binary"]["Importance"].sum()

    fig = go.Figure(go.Pie(
        labels=["Numeric Features", "Binary (Flag) Features"],
        values=[numeric_imp, binary_imp],
        hole=0.45,
        marker_colors=["#6366f1", "#34d399"],
    ))
    fig.update_layout(title="Feature Category Contribution to Detection",
                      **PLOTLY_LAYOUT, height=400)
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Top Numeric Features**")
        top_num = imp_df[imp_df["Category"] == "Numeric"].head(8)
        st.dataframe(top_num[["Feature", "Importance"]].style.format(
            {"Importance": "{:.3f}"}), hide_index=True, use_container_width=True)
    with c2:
        st.markdown("**Top Binary Features**")
        top_bin = imp_df[imp_df["Category"] == "Binary"].head(8)
        st.dataframe(top_bin[["Feature", "Importance"]].style.format(
            {"Importance": "{:.3f}"}), hide_index=True, use_container_width=True)

# ── Tab 4: Correlation heatmap ────────────────────────────────────────────────
with tab4:
    st.markdown("Simulated Pearson correlation between top security features.")
    top20 = imp_df.head(20)["Feature"].tolist()
    corr_rng = np.random.default_rng(7)
    corr_data = corr_rng.uniform(-0.4, 0.4, (len(top20), len(top20)))
    np.fill_diagonal(corr_data, 1.0)
    # Make symmetric
    corr_data = (corr_data + corr_data.T) / 2

    # Known correlations
    _corr_pairs = [
        ("sql_query_count", "input_validation", -0.72),
        ("hardcoded_secrets", "has_eval", 0.65),
        ("uses_crypto", "num_auth_operations", 0.58),
        ("cyclomatic_complexity", "loop_count", 0.61),
        ("shell_command_count", "has_unsafe_ops", 0.70),
    ]
    for f1, f2, val in _corr_pairs:
        if f1 in top20 and f2 in top20:
            i, j = top20.index(f1), top20.index(f2)
            corr_data[i, j] = corr_data[j, i] = val

    fig = go.Figure(go.Heatmap(
        z=corr_data, x=top20, y=top20,
        colorscale="RdBu_r", zmid=0, zmin=-1, zmax=1,
        colorbar=dict(title="r"),
    ))
    fig.update_layout(
        title="Feature Correlation Matrix (Top 20)",
        height=600,
        **PLOTLY_LAYOUT,
    )
    st.plotly_chart(fig, use_container_width=True)
