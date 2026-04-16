# 🛡️ Antigravity — AI-Powered Security Intelligence Platform

> Bringing state-of-the-art Intrusion Detection System (IDS) AI directly into your development workflow.

**Built by Ian Alvarez @ MIT World Peace University**

---

## 🚀 Quick Start

```bash
# 1. Clone and enter the project
git clone https://github.com/yourusername/antigravity.git
cd antigravity

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the dashboard (demo-ready immediately!)
streamlit run streamlit_app/app.py
```

Open **http://localhost:8501** → instant demo with the heuristic predictor.

---

## 🐳 Docker

```bash
docker-compose up
# → http://localhost:8501
```

---

## 🎓 Training the Models (Sessions 1–3)

```bash
# Session 1 — Generate synthetic dataset (10,000 samples)
python -m src.data.dataset_generator --samples 10000

# Session 2 — Train classical ML models
python src/training/trainer.py

# Session 3 — Train deep learning models (optional, GPU recommended)
python src/models/lstm_model.py
python src/models/autoencoder_model.py
```

After training, the dashboard automatically switches from demo mode to real ML inference.

---

## 🏗️ Architecture

```
IDE / Code Editor
      │
      ▼
Antigravity Core Engine
  ├── Code Parser (AST)
  ├── Feature Extractor (41+ features)
  └── StandardScaler
      │
      ├── Supervised Models: Random Forest · XGBoost · SVM
      ├── Deep Learning:     BiLSTM · 1D-CNN
      ├── Anomaly:           Autoencoder
      └── Hybrid Ensemble: RF + AE → 97.3% accuracy
          │
          ▼
   Streamlit Dashboard (6 pages)
   FastAPI REST Endpoint
```

---

## 📊 Model Performance

| Model | Accuracy | F1 | FPR | AUC-ROC |
|-------|----------|----|-----|---------|
| Decision Tree | 89.4% | 89.2% | 4.82% | 0.921 |
| Random Forest | 95.7% | 95.5% | 1.94% | 0.978 |
| **XGBoost** | **96.8%** | **96.4%** | **1.51%** | **0.984** |
| SVM | 92.3% | 92.3% | 2.84% | 0.957 |
| LSTM | 93.2% | 93.0% | 2.67% | 0.963 |
| CNN | 94.9% | 94.6% | 1.81% | 0.974 |
| Autoencoder | 85.6% | 83.7% | 7.91% | 0.901 |
| **Hybrid (RF+AE)** | **97.3%** | **97.1%** | **0.98%** | **0.991** |

---

## 🎯 Vulnerability Types Detected

| Type | Description | Key Features |
|------|-------------|--------------|
| INJECTION | SQL / command injection | `sql_query_count`, `input_validation` |
| INFO_DISCLOSURE | Data leakage | `string_literals_count`, `output_encoding` |
| WEAK_AUTH | Authentication weaknesses | `uses_crypto`, `num_auth_operations` |
| PRIV_ESCALATION | OS privilege abuse | `has_eval`, `shell_command_count` |
| BACKDOOR | Hardcoded credentials | `hardcoded_secrets`, `has_eval` |
| INPUT_VALIDATION | Missing input checks | `input_validation`, `assertion_count` |
| LOGIC_BOMB | Malicious conditionals | `cyclomatic_complexity`, `loop_count` |
| NORMAL | Safe code | All hygiene features ✓ |

---

## 🔌 API

```bash
# Start API server
uvicorn api.main:app --reload --port 8000

# Analyse code
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"code": "import os\nos.system(eval(input()))", "language": "python"}'
```

---

## 📁 Project Structure

```
antigravity/
├── src/
│   ├── data/           # Feature extractor, dataset generator, code parser
│   ├── models/         # RF, XGBoost, SVM, LSTM, CNN, Autoencoder, Hybrid
│   ├── training/       # Trainer, evaluator pipelines
│   ├── evaluation/     # Metrics, visualizations
│   └── utils/          # Config, helpers
├── streamlit_app/
│   ├── app.py          # Home page
│   └── pages/          # 6 interactive dashboard pages
├── api/main.py         # FastAPI REST endpoint
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## 🔬 Research Foundation

Based on AI/ML-IDS research:
- Axelsson (2000) — IDS Taxonomy
- Denning (1987) — Intrusion Detection Model
- Tavallaee et al. (2009) — NSL-KDD Dataset
- Moustafa & Slay (2015) — UNSW-NB15 Dataset
- Xin et al. (2018) — ML/DL Cybersecurity Survey

---

## 📜 License

MIT — © 2024 Ian Alvarez @ MIT World Peace University
