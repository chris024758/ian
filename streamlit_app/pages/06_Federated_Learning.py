"""
Federated Learning Simulator — Page 6
Demonstrates privacy-preserving collaborative model improvement.
"""

import sys
from pathlib import Path
import time

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import streamlit as st
import numpy as np
import plotly.graph_objects as go

st.set_page_config(page_title="Federated Learning · Antigravity",
                   page_icon="🤝", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
.stApp{background:#0a0e1a;color:#e5e7eb;}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#111827,#0d1424);border-right:1px solid #1f2937;}
.stButton>button{background:linear-gradient(135deg,#4f46e5,#7c3aed)!important;color:white!important;border:none!important;border-radius:8px!important;font-weight:600!important;}
.stProgress>div>div>div>div{background:linear-gradient(90deg,#6366f1,#c084fc)!important;}
.node-card{background:linear-gradient(135deg,#1e1b4b,#312e81);border:1px solid #4338ca44;border-radius:12px;padding:1rem;text-align:center;margin:0.3rem;}
</style>
""", unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(paper_bgcolor="rgba(0,0,0,0)",
                     plot_bgcolor="rgba(17,24,39,0.8)",
                     font_color="#9ca3af", font_family="Inter")

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🤝 Federated Learning")
    st.markdown("---")
    n_clients = st.slider("Number of clients", 2, 10, 5)
    n_rounds   = st.slider("Federated rounds", 1, 20, 10)
    agg_method = st.selectbox("Aggregation", ["FedAvg", "FedProx", "Scaffold"])
    dp_enabled = st.checkbox("Differential Privacy", value=True)
    noise_mult = st.slider("DP Noise multiplier", 0.01, 1.0, 0.1) if dp_enabled else 0.0
    st.markdown("---")
    st.markdown("""
<div style="font-size:0.78rem; color:#6b7280;">
  <b style="color:#9ca3af;">Federated Learning</b> allows teams to improve
  the shared security model without sharing raw code data.
  Each client trains locally and only sends model weight deltas.
</div>
""", unsafe_allow_html=True)

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("## 🤝 Federated Learning Simulator")
st.markdown("Simulate privacy-preserving collaborative model training across distributed teams.")

# ─── Architecture diagram ─────────────────────────────────────────────────────
st.markdown("### 🏗️ FL Architecture")
st.markdown("""
<div style="background:linear-gradient(135deg,#111827,#1a2035);border:1px solid #1f2937;border-radius:12px;padding:1.5rem;">
<pre style="color:#9ca3af; font-size:0.8rem; line-height:1.7rem; overflow-x:auto;">
 ┌──────────────┐     model weights     ┌──────────────────────┐
 │  Client 1    │ ─────────────────────► │                      │
 │  (Team A)    │ ◄────────────────────  │   GLOBAL AGGREGATOR  │
 └──────────────┘     aggregated update  │   (FedAvg / FedProx) │
                                         │                      │
 ┌──────────────┐                        │   No raw code shared │
 │  Client 2    │ ───────────────────── ► │                      │
 │  (Team B)    │ ◄──────────────────── │                      │
 └──────────────┘                        └──────────────────────┘
                                                    ▲
 ┌──────────────┐                                   │
 │  Client N    │ ─────────────────────────────── ► │
 │  (Team N)    │ ◄────────────────────────────── │
 └──────────────┘
</pre>
</div>
""", unsafe_allow_html=True)

# ─── Client cards ─────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(f"### 🖥️ {n_clients} Federated Clients")

client_names = ["Security Corp", "Dev Team A", "FinTech Inc", "HealthTech", "Gov Agency",
                "Open Source", "Startup X", "Enterprise Y", "Research Lab", "Cloud Co"]
client_data_sizes = np.random.randint(500, 5000, n_clients)

cols = st.columns(min(n_clients, 5))
for i in range(n_clients):
    with cols[i % 5]:
        st.markdown(f"""
<div class="node-card">
  <div style="font-size:1.5rem">🖥️</div>
  <div style="font-size:0.8rem; font-weight:700; color:#a5b4fc; margin-top:0.3rem;">
    {client_names[i]}
  </div>
  <div style="font-size:0.7rem; color:#6b7280;">
    {client_data_sizes[i]:,} samples
  </div>
  <div style="font-size:0.7rem; color:#4ade80; margin-top:0.2rem;">
    ● Active
  </div>
</div>
""", unsafe_allow_html=True)

# ─── Run simulation ───────────────────────────────────────────────────────────
st.markdown("---")
if st.button("▶ Run Federated Training Simulation", type="primary",
             use_container_width=True):
    progress = st.progress(0.0)
    status   = st.empty()
    chart_ph = st.empty()

    global_acc_history = []
    local_acc_histories = [[] for _ in range(n_clients)]
    rng = np.random.default_rng(42)

    for rnd in range(1, n_rounds + 1):
        status.markdown(f"**Round {rnd}/{n_rounds}** — Training on {n_clients} clients …")

        local_accs = []
        noise = noise_mult * rng.standard_normal(n_clients) if dp_enabled else np.zeros(n_clients)

        for c in range(n_clients):
            base_acc = 78 + 18 * (1 - np.exp(-0.3 * rnd))
            local_acc = np.clip(base_acc + rng.uniform(-3, 3) + noise[c] * 2, 65, 99)
            local_accs.append(local_acc)
            local_acc_histories[c].append(local_acc)

        # FedAvg: weighted by data size
        weights = client_data_sizes[:n_clients] / client_data_sizes[:n_clients].sum()
        global_acc = float(np.dot(local_accs, weights))
        if dp_enabled:
            global_acc += float(noise_mult * rng.standard_normal() * 0.5)
        global_acc = np.clip(global_acc, 65, 99)
        global_acc_history.append(global_acc)

        # Build live chart
        fig = go.Figure()
        for c in range(n_clients):
            fig.add_trace(go.Scatter(
                y=local_acc_histories[c], mode="lines",
                name=f"Client {c+1}", opacity=0.4,
                line=dict(width=1),
            ))
        fig.add_trace(go.Scatter(
            y=global_acc_history, mode="lines+markers",
            name="🌍 Global Model", line=dict(color="#f59e0b", width=3),
            marker=dict(size=6),
        ))
        fig.update_layout(
            title=f"Federated Training — {agg_method} | Round {rnd}/{n_rounds}",
            xaxis_title="Round", yaxis_title="Accuracy (%)",
            yaxis_range=[60, 102],
            xaxis=dict(gridcolor="#1f2937"), yaxis=dict(gridcolor="#1f2937"),
            **PLOTLY_LAYOUT, height=380,
            legend=dict(orientation="h", y=-0.2),
        )
        chart_ph.plotly_chart(fig, use_container_width=True)
        progress.progress(rnd / n_rounds)
        time.sleep(0.15)

    final_acc = global_acc_history[-1]
    status.markdown(f"🎉 **Federated training complete!** Global model accuracy: **{final_acc:.1f}%**")
    st.balloons()

    # Summary
    improvement = final_acc - global_acc_history[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Final Accuracy",  f"{final_acc:.1f}%")
    c2.metric("Improvement",     f"+{improvement:.1f}%")
    c3.metric("Rounds",          n_rounds)
    c4.metric("Privacy Budget ε", f"{noise_mult:.2f}" if dp_enabled else "None")

# ─── Benefits ─────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### ✨ Why Federated Learning?")
c1, c2, c3 = st.columns(3)
with c1:
    st.info("**🔒 Privacy First**\n\nRaw source code never leaves your infrastructure. Only model gradient updates are shared.")
with c2:
    st.success("**🌍 Collective Intelligence**\n\nEvery team's codebase teaches the shared model while preserving IP confidentiality.")
with c3:
    st.warning("**🛡️ Differential Privacy**\n\nOptional noise injection provides mathematical privacy guarantees (ε-DP).")

st.markdown("""
---
<div style="font-size:0.75rem; color:#374151; text-align:center;">
  Federated Learning simulation — Antigravity v1.0 · Ian Alvarez @ MIT World Peace University
</div>
""", unsafe_allow_html=True)
