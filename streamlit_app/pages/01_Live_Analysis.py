"""
Live Code Analysis — Page 1
Real-time vulnerability detection with dual-pane layout.
"""

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import streamlit as st
import plotly.graph_objects as go
import pandas as pd

from streamlit_app.utils.model_loader import load_all_models, load_preprocessors
from streamlit_app.utils.prediction_engine import PredictionEngine, RECOMMENDATIONS

st.set_page_config(page_title="Live Analysis · Antigravity", page_icon="🔍",
                   layout="wide")

# ─── Shared CSS (inline minimal) ──────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: #0a0e1a; color: #e5e7eb; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg,#111827,#0d1424); border-right:1px solid #1f2937; }
.result-card { background:linear-gradient(135deg,#111827,#1a2035); border:1px solid #1f2937; border-radius:12px; padding:1.5rem; margin:0.5rem 0; }
.vuln-label  { font-size:1.8rem; font-weight:800; }
.ok   { color:#34d399 }
.warn { color:#fbbf24 }
.high { color:#f87171 }
.stTextArea textarea { background:#111827 !important; color:#e5e7eb !important; border:1px solid #374151 !important; border-radius:8px !important; font-family:'JetBrains Mono',monospace !important; }
.stSelectbox div[data-baseweb="select"] { background:#111827 !important; }
.stButton>button { background:linear-gradient(135deg,#4f46e5,#7c3aed) !important; color:white !important; border:none !important; border-radius:8px !important; font-weight:600 !important; transition:all 0.2s !important; }
.stButton>button:hover { transform:translateY(-1px) !important; }
</style>
""", unsafe_allow_html=True)

# ─── Sample code snippets ─────────────────────────────────────────────────────
SAMPLES = {
    "— Select a sample —": "",
    "✅ Secure API endpoint": '''import hashlib
import logging
from fastapi import FastAPI, HTTPException

app = FastAPI()
logger = logging.getLogger(__name__)

def hash_password(password: str) -> str:
    """Securely hash a password using SHA-256."""
    return hashlib.sha256(password.encode()).hexdigest()

def validate_username(username: str) -> bool:
    """Validate username length and characters."""
    if not username or len(username) < 3 or len(username) > 50:
        return False
    return username.isalnum()

@app.post("/login")
def login(username: str, password: str):
    if not validate_username(username):
        raise HTTPException(status_code=400, detail="Invalid username")
    hashed = hash_password(password)
    logger.info("Login attempt for user: %s", username)
    return {"status": "ok"}
''',
    "💉 SQL Injection Risk": '''import sqlite3

def login(username, password):
    conn = sqlite3.connect("users.db")
    query = f"SELECT * FROM users WHERE user=\\'{username}\\' AND pass=\\'{password}\\'"
    result = conn.execute(query).fetchone()
    return result

def get_user_data(user_id):
    conn = sqlite3.connect("users.db")
    sql = "SELECT * FROM accounts WHERE id=" + str(user_id)
    return conn.execute(sql).fetchall()
''',
    "🚪 Hardcoded Backdoor": '''import requests

API_KEY = "sk-live-abc123supersecretkey"
DB_PASS = "admin1234"
SECRET   = "my_jwt_secret_do_not_share"

def call_api(endpoint):
    headers = {"Authorization": f"Bearer {API_KEY}"}
    return requests.get(endpoint, headers=headers)

def admin_access(cmd):
    import os
    result = eval(cmd)
    os.system(f"sudo {cmd}")
    return result
''',
    "🔑 Weak Authentication": '''def authenticate(user, pwd):
    if user == "admin" and pwd == "password":
        return True
    return False

def get_token(user):
    import random
    return str(random.randint(1000, 9999))

def check_permission(token):
    # No validation — always True
    return True
''',
    "💣 Logic Bomb": '''import datetime
import subprocess
import os

def check_system():
    now = datetime.datetime.now()
    if now.day == 1 and now.month == 4:
        for i in range(1000):
            for j in range(1000):
                subprocess.run(["ping", "localhost"], capture_output=True)
        os.system("rm -rf /tmp/cache")

def run():
    while True:
        check_system()
''',
}

# ─── Load engine ──────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_engine():
    models = load_all_models()
    scaler, le, feats = load_preprocessors()
    return PredictionEngine(models, scaler, le, feats)

engine = get_engine()

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔍 Live Analysis")
    st.markdown("Paste code or pick a sample, then click **Analyze**.")
    st.markdown("---")
    if engine.using_real_models:
        st.success(f"✅ Real models loaded ({len(engine.models)} active)")
    else:
        st.info("🔬 Demo mode — using heuristic predictor\n\nRun `Session 2` training to activate real ML models.")
    st.markdown("---")
    st.markdown("**Vulnerability Types**")
    for v in ["✅ NORMAL", "💉 INJECTION", "🔎 INFO DISCLOSURE", "🔑 WEAK AUTH",
              "⬆️ PRIV ESCALATION", "🚪 BACKDOOR", "🛡️ INPUT VALIDATION", "💣 LOGIC BOMB"]:
        st.markdown(f"<span style='font-size:0.8rem;color:#9ca3af;'>{v}</span>", unsafe_allow_html=True)

# ─── Main layout ──────────────────────────────────────────────────────────────
st.markdown("## 🔍 Live Code Security Analysis")
st.markdown("Enter code below for AI-powered vulnerability detection.")

col_left, col_right = st.columns([3, 2], gap="large")

with col_left:
    st.markdown("### 📝 Code Input")

    sample_choice = st.selectbox("Load a sample", list(SAMPLES.keys()), index=0)
    initial_code = SAMPLES[sample_choice]

    code_input = st.text_area(
        "Paste your Python code here:",
        value=initial_code,
        height=420,
        placeholder="# Paste your Python code here...",
        key="live_code",
    )

    analyze_col, clear_col = st.columns([3, 1])
    with analyze_col:
        analyze_btn = st.button("🔍 Analyze Code", type="primary",
                                use_container_width=True, key="analyze_btn")
    with clear_col:
        clear_btn = st.button("🗑️ Clear", use_container_width=True, key="clear_btn")
        if clear_btn:
            st.rerun()

with col_right:
    st.markdown("### 🎯 Analysis Results")

    if analyze_btn and code_input.strip():
        with st.spinner("Analysing with AI ensemble …"):
            result = engine.analyze(code_input)

        label    = result["label"]
        severity = result["severity"]
        conf     = result["confidence"]
        proba    = result["probabilities"]
        features = result["features"]
        recs     = result["recommendations"]
        mode_txt = "🤖 Real AI" if result["mode"] == "real" else "🔬 Demo Heuristic"

        css_class = {"OK": "ok", "MEDIUM": "warn", "HIGH": "high", "LOW": "warn"}.get(severity, "ok")

        st.markdown(f"""
<div class="result-card">
  <div class="vuln-label {css_class}">{result['severity_display']}</div>
  <div style="color:#9ca3af; font-size:0.85rem; margin-top:0.4rem;">
    Confidence: <b style="color:#e5e7eb">{conf*100:.1f}%</b> &nbsp;·&nbsp; {mode_txt}
  </div>
</div>
""", unsafe_allow_html=True)

        # Probability bar chart
        if proba:
            sorted_proba = dict(sorted(proba.items(), key=lambda x: x[1], reverse=True))
            colors = []
            for k in sorted_proba:
                if k == label:
                    colors.append("#6366f1")
                elif k == "NORMAL":
                    colors.append("#34d399")
                else:
                    colors.append("#374151")

            fig = go.Figure(go.Bar(
                x=list(sorted_proba.values()),
                y=list(sorted_proba.keys()),
                orientation="h",
                marker_color=colors,
                text=[f"{v*100:.1f}%" for v in sorted_proba.values()],
                textposition="outside",
            ))
            fig.update_layout(
                title="Probability Distribution",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#9ca3af",
                height=280,
                margin=dict(l=10, r=10, t=40, b=10),
                xaxis=dict(showgrid=False, range=[0, 1.1],
                           tickformat=".0%", color="#6b7280"),
                yaxis=dict(color="#e5e7eb"),
            )
            st.plotly_chart(fig, use_container_width=True)

        # Model votes
        if result["model_predictions"]:
            st.markdown("**Model Predictions**")
            votes_df = pd.DataFrame(
                list(result["model_predictions"].items()),
                columns=["Model", "Prediction"]
            )
            st.dataframe(votes_df, hide_index=True, use_container_width=True)

        # Recommendations
        st.markdown("**💡 Security Recommendations**")
        sev_color = {"OK": "#064e3b", "MEDIUM": "#78350f",
                     "HIGH": "#7f1d1d", "LOW": "#78350f"}.get(severity, "#1f2937")
        for rec in recs:
            st.markdown(
                f"<div style='background:{sev_color};border-radius:8px;"
                f"padding:0.5rem 0.75rem;margin:0.2rem 0;font-size:0.83rem;"
                f"color:#e5e7eb;'>• {rec}</div>",
                unsafe_allow_html=True
            )

    elif analyze_btn:
        st.warning("Please enter some code to analyse.")
    else:
        st.markdown("""
<div style="text-align:center; padding:4rem 1rem; color:#374151;">
  <div style="font-size:3rem;">🔍</div>
  <div style="margin-top:0.5rem; font-size:0.9rem;">
    Enter code on the left and click <b style="color:#6366f1">Analyze Code</b>
  </div>
</div>
""", unsafe_allow_html=True)

# ─── Feature detail (below fold) ──────────────────────────────────────────────
if analyze_btn and code_input.strip() and "result" in dir():
    st.markdown("---")
    st.markdown("### 🔬 Extracted Feature Breakdown")
    feats = result["features"]

    key_feats = {
        "Cyclomatic Complexity":  feats.get("cyclomatic_complexity", 0),
        "Nesting Depth":          feats.get("nesting_depth", 0),
        "SQL Queries":            feats.get("sql_query_count", 0),
        "Shell Commands":         feats.get("shell_command_count", 0),
        "Hardcoded Secrets":      feats.get("hardcoded_secrets", 0),
        "Has Eval/Exec":          "Yes" if feats.get("has_eval") else "No",
        "Input Validation":       "Yes" if feats.get("input_validation") else "No",
        "Exception Handling":     "Yes" if feats.get("exception_handling") else "No",
        "Uses Crypto":            "Yes" if feats.get("uses_crypto") else "No",
        "Auth Operations":        feats.get("num_auth_operations", 0),
    }

    feat_cols = st.columns(5)
    for i, (k, v) in enumerate(key_feats.items()):
        danger = isinstance(v, int) and v > 0 and k in (
            "SQL Queries", "Shell Commands", "Hardcoded Secrets")
        danger_val = v == "Yes" and k == "Has Eval/Exec"
        safe_val   = v == "Yes" and k in ("Input Validation", "Exception Handling", "Uses Crypto")
        color = "#f87171" if (danger or danger_val) else "#34d399" if safe_val else "#a5b4fc"
        with feat_cols[i % 5]:
            st.markdown(f"""
<div style="background:#111827;border:1px solid #1f2937;border-radius:8px;
padding:0.75rem;text-align:center;margin:0.2rem;">
  <div style="font-size:1.2rem;font-weight:700;color:{color};">{v}</div>
  <div style="font-size:0.7rem;color:#6b7280;margin-top:0.15rem;">{k}</div>
</div>
""", unsafe_allow_html=True)
