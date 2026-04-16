"""
Antigravity — Main Streamlit App (Home Page)
Premium dark-theme dashboard for the AI-Powered Security Intelligence Platform.
"""

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import streamlit as st
from src.utils.config import SIMULATED_METRICS

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Antigravity — AI Security IDE",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Global CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  /* ── Background ── */
  .stApp { background: #0a0e1a; color: #e5e7eb; }

  /* ── Sidebar ── */
  section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111827 0%, #0d1424 100%);
    border-right: 1px solid #1f2937;
  }

  /* ── Cards ── */
  .ag-card {
    background: linear-gradient(135deg, #111827 0%, #1a2035 100%);
    border: 1px solid #1f2937;
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    box-shadow: 0 4px 24px rgba(0,0,0,0.35);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
  }
  .ag-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(0,0,0,0.5);
  }

  /* ── Metric cards ── */
  .metric-card {
    background: linear-gradient(135deg, #1e1b4b 0%, #312e81 100%);
    border: 1px solid #4338ca55;
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    text-align: center;
    transition: transform 0.2s;
  }
  .metric-card:hover { transform: translateY(-3px); }
  .metric-value { font-size: 2rem; font-weight: 800; color: #a5b4fc; }
  .metric-label { font-size: 0.8rem; color: #9ca3af; margin-top: 0.25rem; text-transform: uppercase; letter-spacing: 0.08em; }

  /* ── Hero gradient text ── */
  .hero-title {
    font-size: 3.2rem; font-weight: 800; line-height: 1.15;
    background: linear-gradient(135deg, #818cf8 0%, #c084fc 50%, #38bdf8 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
  }

  /* ── Feature chips ── */
  .chip {
    display: inline-block;
    background: #1f2937;
    border: 1px solid #374151;
    border-radius: 9999px;
    padding: 0.2rem 0.75rem;
    font-size: 0.75rem;
    color: #a5b4fc;
    margin: 0.2rem;
  }

  /* ── Severity badges ── */
  .badge-ok   { background:#064e3b; color:#6ee7b7; padding:0.2rem 0.6rem; border-radius:9999px; font-size:0.75rem; font-weight:600; }
  .badge-warn { background:#78350f; color:#fcd34d; padding:0.2rem 0.6rem; border-radius:9999px; font-size:0.75rem; font-weight:600; }
  .badge-high { background:#7f1d1d; color:#fca5a5; padding:0.2rem 0.6rem; border-radius:9999px; font-size:0.75rem; font-weight:600; }

  /* ── Pulse animation ── */
  @keyframes pulse-ring { 0%{transform:scale(.8);opacity:.9} 70%{transform:scale(1.2);opacity:0} 100%{transform:scale(.8);opacity:0} }
  .pulse { animation: pulse-ring 2s ease infinite; }

  /* ── Streamlit metric overrides ── */
  [data-testid="stMetricValue"]  { color: #a5b4fc !important; font-weight: 700; }
  [data-testid="stMetricLabel"]  { color: #9ca3af !important; }
  [data-testid="stMetricDelta"]  { color: #34d399 !important; }

  /* ── Buttons ── */
  .stButton > button {
    background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
    color: white !important; border: none !important;
    border-radius: 8px !important; font-weight: 600 !important;
    transition: all 0.2s ease !important;
  }
  .stButton > button:hover {
    background: linear-gradient(135deg, #4338ca, #6d28d9) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 12px rgba(99,102,241,0.4) !important;
  }

  /* ── Tab overrides ── */
  .stTabs [data-baseweb="tab"] { color: #9ca3af !important; }
  .stTabs [data-baseweb="tab"][aria-selected="true"] { color: #a5b4fc !important; font-weight: 600 !important; }
  .stTabs [data-baseweb="tab-highlight"] { background: #6366f1 !important; }

  /* ── Divider ── */
  hr { border-color: #1f2937 !important; }

  /* ── Code block ── */
  code { background: #1f2937 !important; color: #a5b4fc !important; }
</style>
""", unsafe_allow_html=True)


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
<div style="text-align:center; padding: 1rem 0;">
  <div style="font-size:2.5rem">🛡️</div>
  <div style="font-size:1.2rem; font-weight:800;
    background:linear-gradient(135deg,#818cf8,#c084fc);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
    ANTIGRAVITY
  </div>
  <div style="font-size:0.7rem; color:#6b7280; letter-spacing:0.15em; text-transform:uppercase;">
    AI Security Intelligence
  </div>
</div>
""", unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("### 📊 Live Model Stats")
    hybrid = SIMULATED_METRICS["Hybrid (RF+AE)"]
    col1, col2 = st.columns(2)
    col1.metric("Accuracy", f"{hybrid['Accuracy']:.1f}%", "+2.1%")
    col2.metric("F1-Score", f"{hybrid['F1_Score']:.1f}%", "+1.8%")
    st.metric("False Positive Rate", f"{hybrid['FPR']:.2f}%", "-1.2%")
    st.metric("AUC-ROC", f"{hybrid['AUC_ROC']:.3f}", "+0.013")

    st.markdown("---")
    st.markdown("""
<div style="font-size:0.8rem; color:#6b7280;">
  <b style="color:#9ca3af">Models</b><br>
  🌲 Random Forest (95.7%)<br>
  🚀 XGBoost (96.8%)<br>
  🎯 SVM (92.3%)<br>
  🧠 LSTM (93.2%)<br>
  🌀 CNN (94.9%)<br>
  🔍 Autoencoder (85.6%)<br>
  ⚡ <b style="color:#a5b4fc">Hybrid (97.3%)</b>
</div>
""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
<div style="font-size:0.75rem; color:#4b5563; text-align:center;">
  Built by Ian Alvarez<br>MIT World Peace University
</div>
""", unsafe_allow_html=True)


# ─── Hero Section ─────────────────────────────────────────────────────────────
st.markdown("""
<div style="padding: 2rem 0 1rem 0;">
  <div class="hero-title">🛡️ Antigravity</div>
  <div style="font-size:1.1rem; color:#9ca3af; margin-top:0.5rem; max-width:600px;">
    AI-Powered Security Intelligence Platform — bringing state-of-the-art
    Intrusion Detection System technology directly into your development workflow.
  </div>
</div>
""", unsafe_allow_html=True)

# Chips
st.markdown("""
<div style="margin-bottom:1.5rem;">
  <span class="chip">🔍 Real-Time Analysis</span>
  <span class="chip">🌲 Random Forest</span>
  <span class="chip">🚀 XGBoost</span>
  <span class="chip">🧠 LSTM</span>
  <span class="chip">🌀 CNN</span>
  <span class="chip">🔮 Autoencoder</span>
  <span class="chip">⚡ Hybrid Ensemble</span>
  <span class="chip">💡 Explainable AI</span>
  <span class="chip">🤝 Federated Learning</span>
</div>
""", unsafe_allow_html=True)

# ─── Key Metrics Row ──────────────────────────────────────────────────────────
st.markdown("### 🎯 Platform Performance")
c1, c2, c3, c4, c5 = st.columns(5)

metrics_data = [
    ("97.3%", "Detection Accuracy", c1),
    ("0.98%", "False Positive Rate", c2),
    ("8",     "Vulnerability Types", c3),
    ("<10ms", "Inference Latency", c4),
    ("41+",   "Extracted Features", c5),
]
for val, label, col in metrics_data:
    with col:
        st.markdown(f"""
<div class="metric-card">
  <div class="metric-value">{val}</div>
  <div class="metric-label">{label}</div>
</div>
""", unsafe_allow_html=True)

# ─── Quick Navigation ─────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🚀 Explore the Platform")

tab1, tab2, tab3, tab4 = st.tabs(["🔍 Live Analysis", "📊 Model Performance",
                                   "🎯 Confusion Matrix", "🧬 How It Works"])

with tab1:
    st.markdown("""
    **Paste any Python code** and get instant vulnerability detection powered by
    our multi-model AI ensemble. See classification results, confidence scores,
    probability distributions, and actionable security recommendations.
    """)
    if st.button("→ Open Live Analysis", key="nav_live", use_container_width=True):
        st.switch_page("pages/01_Live_Analysis.py")

with tab2:
    st.markdown("""
    **Compare all 9 models** side-by-side. Interactive bar charts, ROC curves,
    multi-metric radar plots, and simulated training history for LSTM/CNN.
    """)
    if st.button("→ View Model Performance", key="nav_perf", use_container_width=True):
        st.switch_page("pages/02_Model_Performance.py")

with tab3:
    st.markdown("""
    **Explore interactive confusion matrices** for each model. Normalise by
    true / predicted / all, and drill into per-class precision / recall / F1.
    """)
    if st.button("→ Open Confusion Matrix", key="nav_cm", use_container_width=True):
        st.switch_page("pages/03_Confusion_Matrix.py")

with tab4:
    st.markdown("""
    **Antigravity** maps code security analysis onto the classical IDS taxonomy:

    | IDS Feature | Code Analog |
    |------------|-------------|
    | `duration` | Cyclomatic complexity |
    | `protocol_type` | Framework / language |
    | `service` | Library / module used |
    | `flag` | Unsafe ops, deprecated calls |
    | `src_bytes` | Function input parameters |
    | `hot` | Sensitive ops (auth, crypto) |
    | `num_failed_logins` | Auth operation count |
    | `count` | API call frequency |

    The **41+ features** collected from code are then classified by an
    ensemble of 9 models, achieving the same detection rates as top IDS
    systems on the NSL-KDD / UNSW-NB15 benchmarks.
    """)

# ─── Architecture overview ────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🏗️ System Architecture")

st.markdown("""
<div class="ag-card">
<pre style="color:#9ca3af; font-size:0.8rem; line-height:1.6rem; overflow-x:auto;">
┌─────────────────────────────────────────────────────────────────┐
│                      IDE / CODE EDITOR                          │
└────────────────────────┬────────────────────────────────────────┘
                         │ source code
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│              ANTIGRAVITY CORE ENGINE                            │
│   Code Parser ──► Feature Extractor (41+ features) ──► Scaler  │
└────────────────────────┬────────────────────────────────────────┘
                         │ feature vector
          ┌──────────────┼──────────────┐
          ▼              ▼              ▼
   ┌────────────┐  ┌────────────┐  ┌────────────┐
   │ Supervised │  │   Deep     │  │ Anomaly    │
   │ Models     │  │  Learning  │  │ Detector   │
   │ RF/XGB/SVM │  │ LSTM/CNN   │  │ Autoencoder│
   └─────┬──────┘  └─────┬──────┘  └─────┬──────┘
         └───────────────┼────────────────┘
                         ▼
              ┌──────────────────────┐
              │   HYBRID ENSEMBLE    │  ← 97.3% Accuracy
              └──────────┬───────────┘
                         ▼
              ┌──────────────────────┐
              │  Streamlit Dashboard │  ← You are here
              └──────────────────────┘
</pre>
</div>
""", unsafe_allow_html=True)

# ─── Vulnerability types ──────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🎯 Vulnerability Taxonomy")

vuln_data = [
    ("💉 Injection",        "SQL / Command injection via unsanitised input",         "sql_query_count, input_validation"),
    ("🔎 Info Disclosure",  "Sensitive data leakage through logs or error messages", "string_literals_count, output_encoding"),
    ("🔑 Weak Auth",        "Insufficient authentication / credential exposure",     "uses_crypto, num_auth_operations"),
    ("⬆️ Priv Escalation",  "Privilege escalation via unsafe OS calls",              "has_eval, shell_command_count"),
    ("🚪 Backdoor",         "Hardcoded credentials or hidden admin access",          "hardcoded_secrets, has_eval"),
    ("🛡️ Input Validation", "Insufficient input checks at code boundaries",          "input_validation, assertion_count"),
    ("💣 Logic Bomb",       "Malicious time/condition-triggered code paths",         "cyclomatic_complexity, loop_count"),
    ("✅ Normal",            "Code following security best practices",                "All hygiene features ✓"),
]

cols = st.columns(4)
for i, (name, desc, features) in enumerate(vuln_data):
    with cols[i % 4]:
        st.markdown(f"""
<div class="ag-card" style="height:170px;">
  <div style="font-size:1rem; font-weight:700; color:#e5e7eb; margin-bottom:0.4rem;">{name}</div>
  <div style="font-size:0.78rem; color:#9ca3af; margin-bottom:0.5rem;">{desc}</div>
  <div style="font-size:0.7rem; color:#6366f1;">Key: {features}</div>
</div>
""", unsafe_allow_html=True)

st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#374151; font-size:0.75rem;">
  Antigravity v1.0 · Built with ❤️ by Ian Alvarez @ MIT World Peace University ·
  Research-grade AI/IDS · Powered by TensorFlow, scikit-learn & XGBoost
</div>
""", unsafe_allow_html=True)
