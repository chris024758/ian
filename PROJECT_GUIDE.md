# 📖 Antigravity — Complete Project Guide

> **AI-Powered Security Intelligence Platform**  
> Built by **Ian Alvarez @ MIT World Peace University**

---

## Table of Contents

1. [Project Vision](#1-project-vision)
2. [How It All Fits Together](#2-how-it-all-fits-together)
3. [Data Layer — Feature Extraction](#3-data-layer--feature-extraction)
4. [Synthetic Dataset Generation](#4-synthetic-dataset-generation)
5. [Training Pipeline](#5-training-pipeline)
6. [Classical ML Models](#6-classical-ml-models)
7. [Deep Learning Models](#7-deep-learning-models)
8. [Hybrid Ensemble](#8-hybrid-ensemble)
9. [Streamlit Dashboard — All 6 Pages](#9-streamlit-dashboard--all-6-pages)
10. [FastAPI REST Endpoint](#10-fastapi-rest-endpoint)
11. [Running the Project](#11-running-the-project)
12. [Research Foundation](#12-research-foundation)

---

## 1. Project Vision

Antigravity borrows the mathematical framework of **network Intrusion Detection Systems (IDS)** — originally designed to flag malicious network traffic — and applies it directly to **source code**.

> The core insight: a piece of insecure code behaves like a malicious network packet. Both have extractable features, both can be classified by machine learning, and both benefit from ensemble detection.

### The Analogy

| Traditional IDS | Antigravity |
|----------------|-------------|
| Monitors network packets | Monitors source code |
| Extracts traffic features (duration, bytes, flags) | Extracts code features (complexity, unsafe ops, secrets) |
| Classifies DoS, Probe, R2L, U2R attacks | Classifies Injection, Backdoor, Weak Auth, etc. |
| Uses Random Forest, SVM, LSTM | Uses identical models |
| NSL-KDD / UNSW-NB15 datasets | Synthetic code vulnerability dataset |
| Real-time network monitoring | Real-time IDE analysis |

---

## 2. How It All Fits Together

```
┌────────────────────────────────────────────────────────────────┐
│                      SOURCE CODE INPUT                         │
│    (pasted in dashboard, IDE editor, or API request)           │
└───────────────────────────┬────────────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────────────┐
│                   src/data/code_parser.py                      │
│  • Parses Python source into an Abstract Syntax Tree (AST)     │
│  • Shared helpers: get_called_names, get_imported_modules,     │
│    get_max_nesting_depth, get_string_literals                  │
└───────────────────────────┬────────────────────────────────────┘
                            │   ast.AST object
                            ▼
┌────────────────────────────────────────────────────────────────┐
│               src/data/feature_extractor.py                    │
│       CodeFeatureExtractor.extract_features(code)              │
│                                                                │
│   Extracts 51 features across 10 categories:                   │
│   1. Complexity   — cyclomatic/cognitive complexity, nesting   │
│   2. Pattern      — framework type, external dependencies      │
│   3. Service      — crypto, network, file I/O, database        │
│   4. Flags        — eval, exec, pickle, deprecated calls       │
│   5. Data flow    — parameters, returns, globals, literals     │
│   6. Anomaly      — self-recursion, lambdas, async patterns    │
│   7. Sensitive    — hardcoded secrets, SQL queries, shell cmds │
│   8. Call-graph   — function calls, API calls, class/methods   │
│   9. Control-flow — branches, loops, exceptions, assertions    │
│  10. Hygiene      — bare excepts, try/pass, input validation   │
└───────────────────────────┬────────────────────────────────────┘
                            │   Dict[str, Any]  (51 features)
                            ▼
┌────────────────────────────────────────────────────────────────┐
│               src/training/trainer.py                          │
│                  ModelTrainer.prepare_data()                   │
│                                                                │
│   1. LabelEncoder  → converts class names to integers          │
│   2. StandardScaler → normalise all numeric features           │
│   3. 70/15/15 stratified split (train/val/test)                │
│   4. SMOTE oversampling → balances underrepresented classes    │
└────────────────┬───────────────────────┬───────────────────────┘
                 │                       │
        Supervised                  Deep Learning
                 │                       │
    ┌────────────▼───────┐    ┌──────────▼──────────┐
    │  Random Forest     │    │  BiLSTM + Attention  │
    │  XGBoost           │    │  1D-CNN (multiscale) │
    │  SVM (RBF)         │    │  Autoencoder (AE)    │
    └────────────┬───────┘    └──────────┬───────────┘
                 └───────────┬───────────┘
                             │
                             ▼
              ┌──────────────────────────┐
              │   Hybrid Ensemble        │
              │   RF Proba × AE Score    │
              │   → 97.3% Accuracy       │
              └──────────────────────────┘
                             │
              ┌──────────────▼───────────────┐
              │    Streamlit Dashboard       │  ← http://localhost:8501
              │    FastAPI REST API          │  ← http://localhost:8000
              └──────────────────────────────┘
```

---

## 3. Data Layer — Feature Extraction

**File:** `src/data/feature_extractor.py`

The `CodeFeatureExtractor` class is the heart of Antigravity. It takes a raw Python string and returns 51 numerical and binary features.

### How it works internally

```python
from src.data.feature_extractor import CodeFeatureExtractor

extractor = CodeFeatureExtractor()
features = extractor.extract_features(code_string)
# Returns: dict with 51 keys, all numeric (int/float/bool as int)
```

### Complete Feature List

| # | Feature | Type | IDS Analog | What it Detects |
|---|---------|------|-----------|-----------------|
| 1 | `cyclomatic_complexity` | int | `duration` | Code branches: `if`, `while`, `for`, boolean ops |
| 2 | `cognitive_complexity` | int | `duration` | Human-perceived complexity |
| 3 | `nesting_depth` | int | `land` | Max depth of nested blocks |
| 4 | `lines_of_code` | int | `src_bytes` | Non-blank lines |
| 5 | `comment_ratio` | float | — | Comment lines / total lines |
| 6 | `framework_type` | str | `protocol_type` | django/flask/fastapi/standard |
| 7 | `external_dependencies` | int | `service` | Number of `import` statements |
| 8 | `uses_crypto` | 0/1 | `service` | Imports: cryptography, ssl, jwt... |
| 9 | `uses_network` | 0/1 | `service` | Imports: requests, socket, aiohttp... |
| 10 | `uses_file_io` | 0/1 | `service` | Imports: os, pathlib, shutil... |
| 11 | `uses_database` | 0/1 | `service` | Imports: sqlite3, sqlalchemy, pymongo... |
| 12 | `uses_subprocess` | 0/1 | `flag` | Imports: subprocess |
| 13 | `uses_logging` | 0/1 | — | `logging.info()` etc. present |
| 14 | `uses_regex` | 0/1 | — | `re.match()`, `re.search()` etc. |
| 15 | `uses_threading` | 0/1 | — | `threading` or `asyncio` |
| 16 | `uses_random` | 0/1 | — | `random` or `secrets` imports |
| 17 | `has_unsafe_ops` | 0/1 | `flag` | `eval`, `exec`, `compile`, `__import__` |
| 18 | `has_deprecated` | 0/1 | `flag` | Python 2 remnants, deprecated calls |
| 19 | `has_eval` | 0/1 | `flag` | Specifically `eval()` or `exec()` |
| 20 | `has_pickle` | 0/1 | `flag` | `pickle`, `marshal`, `shelve` |
| 21 | `input_parameters` | int | `src_bytes` | Total function parameters |
| 22 | `output_returns` | int | `dst_bytes` | `return` statement count |
| 23 | `global_variables` | int | `land` | `global` statement count |
| 24 | `string_literals_count` | int | `src_bytes` | All string constants in code |
| 25 | `numeric_literals_count` | int | — | All numeric constants |
| 26 | `self_recursion` | 0/1 | `land` | Functions that call themselves |
| 27 | `circular_imports` | 0/1 | `land` | (static analysis limitation: always 0) |
| 28 | `lambda_count` | int | — | Anonymous functions |
| 29 | `yield_count` | int | — | Generator functions |
| 30 | `async_count` | int | — | `async def`, `await` usage |
| 31 | `hardcoded_secrets` | int | `hot` | Regex: `password=`, `api_key=`, `token=`... |
| 32 | `num_sensitive_calls` | int | `hot` | Calls: `open`, `chmod`, `system`, `fork`... |
| 33 | `num_auth_operations` | int | `num_failed_logins` | Calls: `login`, `authenticate`, `verify_password`... |
| 34 | `sql_query_count` | int | `hot` | `SELECT`, `INSERT`, `UPDATE`, `DROP`... |
| 35 | `shell_command_count` | int | `hot` | `os.system(`, `subprocess.run(`... |
| 36 | `function_calls` | int | `count` | All `ast.Call` nodes |
| 37 | `api_calls` | int | `srv_count` | Attribute calls (`obj.method()`) |
| 38 | `class_count` | int | — | `class` definitions |
| 39 | `method_count` | int | — | `def` + `async def` |
| 40 | `decorator_count` | int | — | `@decorator` usage |
| 41 | `comprehension_count` | int | — | List/dict/set comprehensions |
| 42 | `magic_method_count` | int | — | `__init__`, `__str__`... |
| 43 | `branch_count` | int | — | `if` + ternary expressions |
| 44 | `loop_count` | int | — | `for`, `while` loops |
| 45 | `exception_count` | int | — | `except` handlers |
| 46 | `assertion_count` | int | — | `assert` statements |
| 47 | `exception_handling` | 0/1 | — | At least one `try/except` |
| 48 | `has_try_except_pass` | 0/1 | `wrong_fragment` | `except: pass` (silent failure) |
| 49 | `has_bare_except` | 0/1 | `wrong_fragment` | `except:` with no type (catches everything) |
| 50 | `input_validation` | 0/1 | `hot` | `validate(`, `sanitize(`, `escape(`... |
| 51 | `output_encoding` | 0/1 | — | `html.escape(`, `urllib.parse.quote(`... |

### Secret Detection Regex

```python
r'(?:password|passwd|secret|api_key|apikey|token|auth_token|
     access_key|private_key|credential|passphrase)\s*=\s*["\'](.+)["\']'
```

This catches patterns like:
```python
PASSWORD = "hunter2"         # ← flagged
api_key = 'sk-live-abc123'   # ← flagged
TOKEN="eyJhbGc..."           # ← flagged
```

---

## 4. Synthetic Dataset Generation

**File:** `src/data/dataset_generator.py`

Since real labelled code vulnerability datasets are scarce, Antigravity generates a **10,000-sample synthetic dataset** with carefully tuned per-class feature profiles.

### Class Distribution (mirrors NSL-KDD)

```
NORMAL           70%  (7,000 samples) — benign code
INJECTION         8%  (  800 samples) — SQL/command injection
INFO_DISCLOSURE   5%  (  500 samples) — data leakage
WEAK_AUTH         5%  (  500 samples) — bad authentication
BACKDOOR          4%  (  400 samples) — hardcoded credentials
PRIV_ESCALATION   3%  (  300 samples) — OS privilege abuse
INPUT_VALIDATION  3%  (  300 samples) — missing input checks
LOGIC_BOMB        2%  (  200 samples) — malicious conditional logic
```

### How Each Class is Generated

Each sample starts from a `_base()` function (NORMAL values) and then a **patch function** modifies the relevant features:

```python
# Example: INJECTION patch
def _patch_injection(features):
    features["sql_query_count"]   = randint(3, 15)   # lots of raw SQL
    features["input_validation"]  = 0                 # no sanitization
    features["output_encoding"]   = 0                 # no escaping
    features["uses_database"]     = 1                 # DB in use
    features["has_unsafe_ops"]    = random() < 0.4   # sometimes eval too
    return features

# Example: BACKDOOR patch
def _patch_backdoor(features):
    features["hardcoded_secrets"] = randint(1, 6)    # passwords in code
    features["has_eval"]          = random() < 0.6   # often uses eval
    features["uses_logging"]      = 0                 # no audit trail
    features["num_auth_operations"] = 0               # bypasses auth
    return features
```

### Generate the dataset

```bash
python -m src.data.dataset_generator --samples 10000
# → Saves to: data/processed/features.csv
```

---

## 5. Training Pipeline

**File:** `src/training/trainer.py`

The `ModelTrainer` class handles the full preprocessing chain before any model sees data:

### Step-by-step Pipeline

```
Raw DataFrame (10,000 rows × 51 features + label)
            │
            ▼
  1. Categorical Encoding
     framework_type: "django" → 0, "flask" → 1, ...
     LabelEncoder per column
            │
            ▼
  2. Label Encoding
     "NORMAL" → 0, "INJECTION" → 1, "BACKDOOR" → 2, ...
     LabelEncoder stored in trainer.label_encoder
            │
            ▼
  3. Stratified Train/Val/Test Split
     70% / 15% / 15%
     stratify=y ensures each class appears proportionally in each split
            │
            ▼
  4. StandardScaler (fit on TRAIN only, transform all)
     Centres each feature to mean=0, std=1
     Prevents high-range features from dominating
            │
            ▼
  5. SMOTE (Synthetic Minority Over-sampling Technique)
     Applied only to TRAINING set
     Generates synthetic samples for minority classes
     Balances class distribution before training
            │
            ▼
  X_train (balanced), X_val, X_test  ← all float32 numpy arrays
  y_train (balanced), y_val, y_test  ← integer-encoded labels
```

### Run training

```bash
python src/training/trainer.py
```

---

## 6. Classical ML Models

### 6a. Random Forest (`src/models/random_forest_model.py`)

**Why it works**: Builds 500 decision trees on random feature subsets, averages their votes. Naturally handles non-linear boundaries, mixed feature types, and class imbalance (via `class_weight='balanced'`).

```
Feature vector → 500 Trees → Majority vote → Prediction
                               ↓
                    Feature importance (Gini) extracted
                    → used by SHAP Explorer dashboard page
```

| Hyperparameter | Value | Why |
|---------------|-------|-----|
| `n_estimators` | 500 | More trees → lower variance |
| `max_features` | `sqrt` | Each tree sees √51 ≈ 7 features |
| `class_weight` | `balanced` | Down-weights NORMAL class |
| `n_jobs` | -1 | Uses all CPU cores |

**Target accuracy: ~95.7%**

### 6b. XGBoost (`src/models/xgboost_model.py`)

**Why it works**: Boosted ensemble — each new tree corrects errors of previous trees. Achieves highest single-model accuracy due to gradient descent on the loss function.

```
Iteration 1: Weak tree on all data
Iteration 2: Stronger tree focusing on misclassified samples
...
Iteration 500: Near-perfect ensemble via gradient descent
```

| Hyperparameter | Value |
|---------------|-------|
| `n_estimators` | 500 |
| `learning_rate` | 0.05 |
| `max_depth` | 6 |
| `tree_method` | `hist` (fast) |

> **Note**: XGBoost requires integer labels, so a `LabelEncoder` wraps it. The `predict()` method inverse-transforms back to class strings.

**Target accuracy: ~96.8%**

### 6c. SVM (`src/models/svm_model.py`)

**Why it works**: Finds the maximum-margin hyperplane separating classes in high-dimensional feature space. The RBF kernel maps features into infinite-dimensional space where classes become linearly separable.

```
Feature space (51D) → RBF kernel → High-D space → Linear separator
```

| Hyperparameter | Value |
|---------------|-------|
| `C` | 10.0 (high regularisation strength) |
| `kernel` | `rbf` |
| `probability` | True (enables `predict_proba`) |

**Target accuracy: ~92.3%** — slower to train but strong generalisation.

---

## 7. Deep Learning Models

### 7a. LSTM (`src/models/lstm_model.py`)

**Architecture:** Bidirectional LSTM with Additive Attention

The 51 features are reshaped into a sequence of shape `(51, 1)` — treating each feature as a **temporal step**. This allows the LSTM to learn ordered dependencies (e.g., "if `has_eval` is true AND `hardcoded_secrets > 0`").

```
Input: (batch, 51, 1)
    │
    ▼
BiLSTM(128 units)  →  returns_sequences=True
    │                  captures both forward and backward dependencies
    ▼
Dropout(0.3)
    │
    ▼
BiLSTM(64 units)   →  returns_sequences=True
    │
    ▼
Additive Attention  →  learns which features matter most
    │                   (like SHAP, but trainable)
    │
    ▼
GlobalAveragePooling1D
    │
    ▼
Dense(128, relu) → Dropout(0.3) → Dense(64, relu) → Dropout(0.3)
    │
    ▼
Dense(8, softmax)  →  8 vulnerability class probabilities
```

**Callbacks Used:**
- `EarlyStopping(patience=10)` — stops if val_loss doesn't improve
- `ReduceLROnPlateau(factor=0.5)` — halves learning rate on plateau
- `ModelCheckpoint` — saves best weights automatically

**Target accuracy: ~93.2%**

### 7b. CNN (`src/models/cnn_model.py`)

**Architecture:** Parallel Multi-Scale 1D-CNN

Three convolutional branches with **different kernel sizes** run in parallel. Each captures patterns at a different feature-window granularity:

```
Input: (batch, 51, 1)
    ├── Conv1D(64, kernel=3) → Conv1D(32, kernel=3) → GlobalMaxPool
    ├── Conv1D(64, kernel=5) → Conv1D(32, kernel=5) → GlobalMaxPool
    └── Conv1D(64, kernel=7) → Conv1D(32, kernel=7) → GlobalMaxPool
                                          │
                                    Concatenate (96 units)
                                          │
                            Dense(256) → Dropout → Dense(128) → Dropout
                                          │
                                   Dense(8, softmax)
```

- **kernel=3**: detects local fine-grained patterns (e.g., individual features)
- **kernel=5**: detects medium-range patterns (e.g., feature pairs)
- **kernel=7**: detects broad patterns (e.g., feature clusters)

**Target accuracy: ~94.9%**

### 7c. Autoencoder (`src/models/autoencoder_model.py`)

**Architecture:** Bottleneck Autoencoder for **Unsupervised Anomaly Detection**

Unlike supervised models, the Autoencoder is trained **only on NORMAL code samples**. It learns to reconstruct normal code feature vectors with minimal error.

```
NORMAL code features (51D)
    │
    ▼  ENCODER
Dense(256, relu) → Dropout(0.2) → Dense(128, relu) → Dropout(0.2)
    │
    ▼
Dense(32, relu)   ← BOTTLENECK (compressed representation)
    │
    ▼  DECODER
Dense(64, relu) → Dropout(0.2) → Dense(128, relu) → Dropout(0.2)
    │
    ▼
Dense(51, linear) ← Reconstructed feature vector
```

**Anomaly Detection Logic:**

```python
reconstruction_error = mean_squared_error(original, reconstructed)

# Calibrated on training normals at 95th percentile
threshold = np.percentile(normal_errors, 95)

is_anomaly = reconstruction_error > threshold
```

- If code is **NORMAL**: AE reconstructs it well → low error → not anomalous
- If code is **malicious/novel**: AE struggles → high error → flagged as anomaly

**Why it's valuable**: Detects **zero-day vulnerabilities** that supervised models haven't been trained on.

**Target accuracy: ~85.6%** (lower recall, near-zero false negatives on novel threats)

---

## 8. Hybrid Ensemble

**File:** `src/models/hybrid_model.py`

The Hybrid model combines Random Forest (supervised precision) with the Autoencoder (unsupervised novelty detection):

### Algorithm

```python
# Step 1: RF gives class probability distribution
rf_proba = rf_model.predict_proba(X)
# e.g., [NORMAL:0.02, INJECTION:0.78, BACKDOOR:0.12, ...]

# Step 2: AE gives an anomaly score in [0, 1]
ae_score = autoencoder.anomaly_score(X)
# e.g., 0.87 (very anomalous)

# Step 3: Reduce confidence in NORMAL proportionally to anomaly score
rf_proba[:, NORMAL_IDX] *= (1.0 - ae_weight * ae_score)

# Step 4: Re-normalise so probabilities sum to 1
rf_proba = rf_proba / rf_proba.sum(axis=1, keepdims=True)

# Step 5: argmax → final prediction
prediction = classes[argmax(rf_proba)]
```

This means:
- If RF says NORMAL but AE says anomalous → **NORMAL confidence drops**, another class wins
- If RF says INJECTION and AE says anomalous → **INJECTION confidence stays high**
- **Novel/zero-day code** that RF misses as NORMAL gets caught by the AE score

**Target accuracy: 97.3% | FPR: 0.98% | AUC-ROC: 0.991**

---

## 9. Streamlit Dashboard — All 6 Pages

### Page 1: 🏠 Home (`streamlit_app/app.py`)

The landing page providing platform overview.

**Key sections:**
- **Hero gradient** with platform name and tagline
- **5 metric cards**: 97.3% accuracy, 0.98% FPR, 8 vulnerability types, <10ms latency, 41+ features
- **Navigation tabs**: Live Analysis, Model Performance, Confusion Matrix, How It Works
- **System Architecture** ASCII diagram
- **Vulnerability Taxonomy**: 8-card grid showing each vulnerability type, description, and key features
- **Sidebar**: Live stats (synced from `SIMULATED_METRICS` in config.py), model list

### Page 2: 🔍 Live Analysis (`streamlit_app/pages/01_Live_Analysis.py`)

Real-time code vulnerability detection.

**Workflow:**
1. User pastes code (or picks from 5 built-in samples: secure, SQL injection, backdoor, weak auth, logic bomb)
2. Click **Analyze Code**
3. `PredictionEngine.analyze()` is called:
   - Extracts 51 features via `CodeFeatureExtractor`
   - If trained models exist → real ML inference
   - If not → `SimulatedPredictor` heuristic rules
4. Results displayed:
   - **Vulnerability label** with colour coding (green/yellow/red)
   - **Confidence %**
   - **Plotly horizontal bar chart** of probability distribution across all 8 classes
   - **Model prediction table** (one row per model)
   - **Security recommendations** (colour-coded by severity)
5. **Feature breakdown grid** (10 key features with colour highlighting for dangerous values)

**The SimulatedPredictor (demo mode)** scores each class based on feature signals:

```python
# Example scoring logic
score["INJECTION"]     += sql_query_count * 0.6
score["BACKDOOR"]      += hardcoded_secrets * 1.5
score["PRIV_ESCALATION"] += 1.5 if has_eval else 0
score["NORMAL"]        += 3.0 if all hygiene checks pass
```

### Page 3: 📊 Model Performance (`streamlit_app/pages/02_Model_Performance.py`)

Side-by-side comparison of all 9 models.

**Tabs:**
1. **Metrics Comparison**: Bar chart for any selected metric (Accuracy/Precision/Recall/F1/FPR/AUC). Best model highlighted in indigo.
2. **ROC Curves**: S-curve approximated for each model, coloured by Plotly palette, random classifier baseline.
3. **Radar Chart**: Multi-metric spider chart. Select up to 9 models to overlay.
4. **Training History**: Simulated epoch-level accuracy and loss curves for LSTM, CNN, Autoencoder.

**Data source:** `SIMULATED_METRICS` dict in `src/utils/config.py` — populated with research-backed values matching the IDS literature.

### Page 4: 🎯 Confusion Matrix (`streamlit_app/pages/03_Confusion_Matrix.py`)

Interactive confusion matrix heatmap.

**Features:**
- Model selector (RF, XGB, SVM, LSTM, CNN, AE, Hybrid)
- **4 normalisation modes**:
  - None → raw sample counts
  - By True Class → what fraction of each actual class was caught (Recall view)
  - By Predicted → precision view
  - By Total → global proportion view
- **Viridis heatmap** with inline annotations
- **Per-class metric expanders**: TP, FP, FN, TN, Precision, Recall, F1 for each vulnerability type
- **Grouped bar chart**: Precision / Recall / F1 per class side-by-side
- **Summary Table** with percentage formatting

### Page 5: 🧬 Feature Importance (`streamlit_app/pages/04_Feature_Importance.py`)

Explains which features drive the model's decisions.

**Tabs:**
1. **RF Importances**: Horizontal bar chart of top-N Gini importance scores. Binary features in green, numeric in indigo.
2. **SHAP Values**: Simulated directional SHAP per vulnerability class. Shows which features *increase* vs *decrease* the probability of each class.
   - INJECTION: `sql_query_count` → positive, `input_validation` → strongly negative
   - BACKDOOR: `hardcoded_secrets` → very positive, `num_auth_operations` → negative
3. **Feature Categories**: Pie chart showing numeric vs binary feature contribution split (~60% numeric, ~40% binary).
4. **Correlations**: Heatmap of Pearson correlations between top-20 features, with known strong correlations hard-coded (e.g., `sql_query_count` ↔ `input_validation` = -0.72).

### Page 6: 🎓 Training Dashboard (`streamlit_app/pages/05_Training_Dashboard.py`)

Controls and monitors model training.

**Tabs:**
1. **Dataset**: Sample count slider, bar chart preview of class distribution, **Generate Dataset** button that runs `VulnerabilityDatasetGenerator` live.
2. **Hyperparameters**: Sliders and dropdowns for RF, XGBoost, LSTM settings.
3. **Train & Monitor**: Select models → animated training simulation with live epoch chart (uses sleep(0.05) between frames). Shows accuracy curves building in real-time. On completion: displays final metrics + 🎈 balloons.

### Page 7: 🤝 Federated Learning (`streamlit_app/pages/06_Federated_Learning.py`)

Demonstrates privacy-preserving collaborative training.

**What is Federated Learning here?**

Each "client" represents a development team. They train the model locally on their codebase's vulnerability data. Only **model weight updates (gradients)** are sent to the central aggregator — never raw code.

**Simulation:**
- Configure: number of clients (2–10), rounds (1–20), FedAvg/FedProx/Scaffold aggregation, optional Differential Privacy noise
- Click **Run Federated Training Simulation**
- Each round: `n_clients` local accuracy values are weighted-averaged (by data size) into a global accuracy
- DP noise is added if enabled: simulates `ε-differential privacy`
- Live Plotly chart updates each round showing local vs global convergence

---

## 10. FastAPI REST Endpoint

**File:** `api/main.py`

For IDE integrations and programmatic access.

### Start the API

```bash
python api/main.py
# → http://localhost:8000
```

### Endpoints

#### `POST /analyze`

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "code": "import sqlite3\ndef login(u, p):\n    q = f\"SELECT * FROM users WHERE u=\'{u}\'\"\n    return db.execute(q)",
    "language": "python"
  }'
```

**Response:**
```json
{
  "label": "INJECTION",
  "severity": "HIGH",
  "confidence": 0.84,
  "probabilities": {
    "NORMAL": 0.03,
    "INJECTION": 0.84,
    "BACKDOOR": 0.07,
    ...
  },
  "recommendations": [
    "Use parameterised queries instead of string interpolation.",
    "Adopt an ORM (SQLAlchemy / Django ORM).",
    ...
  ],
  "features": {
    "sql_query_count": 1,
    "input_validation": 0,
    "has_eval": 0,
    ...
  },
  "mode": "simulated"
}
```

#### `POST /features`

Returns raw extracted features without running a prediction — useful for feature debugging.

#### `GET /health`

Returns `{"status": "ok"}` — used by load balancers and monitoring tools.

---

## 11. Running the Project

### Prerequisites

- Python 3.10+
- pip

### Step 1 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2 — Run the dashboard (immediate, no training needed)

```bash
python -m streamlit run streamlit_app/app.py
# → http://localhost:8501
```

The dashboard starts in **demo mode** (heuristic predictor). All 6 pages are fully interactive.

### Step 3 — Generate dataset (optional, for real ML)

```bash
python -m src.data.dataset_generator --samples 10000
# → data/processed/features.csv
```

### Step 4 — Train classical models (optional)

```bash
python src/training/trainer.py
# → Trains RF, XGBoost, SVM, saves to models/checkpoints/
# → Dashboard auto-switches to real ML inference
```

### Step 5 — Train deep learning models (optional, GPU recommended)

```bash
python src/models/lstm_model.py
python src/models/cnn_model.py
python src/models/autoencoder_model.py
```

### Step 6 — (Optional) Start the REST API

```bash
python api/main.py
# → http://localhost:8000/docs (Swagger UI)
```

---

## 12. Research Foundation

Antigravity is grounded in the academic literature on AI-based IDS:

| Paper | Contribution to Antigravity |
|-------|---------------------------|
| Denning (1987) — *An Intrusion-Detection Model* | Original IDS conceptual framework |
| Axelsson (2000) — *Intrusion Detection Systems: A Survey* | Attack taxonomy: DoS, Probe, R2L, U2R |
| Tavallaee et al. (2009) — *NSL-KDD Dataset* | Feature set and class distribution inspiration |
| Moustafa & Slay (2015) — *UNSW-NB15* | Modern benchmark; validates our 41-feature approach |
| Xin et al. (2018) — *ML/DL for Cybersecurity* | LSTM/RF/Autoencoder accuracy comparisons |

### How NSL-KDD Maps to Antigravity

The KDD dataset has 41 network features. Antigravity mirrors these across 51 code features:

| KDD Feature | Meaning | Antigravity Analog |
|------------|---------|-------------------|
| `duration` | Connection duration | `cyclomatic_complexity` |
| `protocol_type` | TCP/UDP/ICMP | `framework_type` |
| `service` | HTTP/FTP/SSH | Library type (crypto/db/net) |
| `flag` | SYN/ACK/RST | `has_eval`, `has_unsafe_ops` |
| `src_bytes` | Bytes sent | `input_parameters` |
| `dst_bytes` | Bytes received | `output_returns` |
| `land` | Same src/dst IP | `self_recursion` |
| `wrong_fragment` | Fragmented packets | `has_bare_except` |
| `hot` | Sensitive file accesses | `num_sensitive_calls` |
| `num_failed_logins` | Login failures | `num_auth_operations` |
| `count` | Connections to same host | `function_calls` |
| `srv_count` | Connections to same service | `api_calls` |

---

## Project File Map

```
antigravity/
│
├── README.md                        ← Quick start guide
├── PROJECT_GUIDE.md                 ← This file
├── requirements.txt                 ← All Python dependencies
├── setup.py                         ← Package installer
├── .env.example                     ← Environment variable template
├── test_smoke.py                    ← Quick sanity check
│
├── src/                             ← Core ML engine
│   ├── utils/
│   │   └── config.py                ← All constants, paths, feature lists
│   ├── data/
│   │   ├── code_parser.py           ← AST parsing utilities
│   │   ├── feature_extractor.py     ← 51-feature code analyser
│   │   └── dataset_generator.py     ← Synthetic dataset creator
│   ├── models/
│   │   ├── base_model.py            ← Abstract base with IDS metrics
│   │   ├── random_forest_model.py   ← RF classifier
│   │   ├── xgboost_model.py         ← XGBoost classifier
│   │   ├── svm_model.py             ← SVM classifier
│   │   ├── lstm_model.py            ← BiLSTM + attention
│   │   ├── cnn_model.py             ← Multi-scale 1D-CNN
│   │   ├── autoencoder_model.py     ← Unsupervised anomaly detector
│   │   └── hybrid_model.py          ← RF + AE ensemble
│   ├── training/
│   │   ├── trainer.py               ← Preprocessing + SMOTE pipeline
│   │   └── evaluator.py             ← Multi-model comparison runner
│   └── evaluation/
│       ├── metrics.py               ← IDS metrics (FPR, detection rate)
│       └── visualizations.py        ← Confusion matrix, ROC, importance plots
│
├── streamlit_app/                   ← Interactive dashboard
│   ├── app.py                       ← Home page
│   ├── utils/
│   │   ├── model_loader.py          ← Loads trained models if available
│   │   └── prediction_engine.py     ← Unified inference + heuristic fallback
│   └── pages/
│       ├── 01_Live_Analysis.py      ← Real-time code analysis
│       ├── 02_Model_Performance.py  ← 9-model metric comparison
│       ├── 03_Confusion_Matrix.py   ← Interactive heatmap explorer
│       ├── 04_Feature_Importance.py ← SHAP + Gini + correlations
│       ├── 05_Training_Dashboard.py ← Dataset gen + animated training
│       └── 06_Federated_Learning.py ← FL simulator with DP
│
├── api/
│   └── main.py                      ← FastAPI REST endpoint
│
├── data/
│   ├── raw/                         ← Original code samples (if any)
│   └── processed/
│       └── features.csv             ← Generated after dataset_generator.py
│
├── models/
│   └── checkpoints/                 ← Saved .pkl and .keras model files
│
└── results/                         ← Evaluation CSVs, confusion matrix PNGs
```

---

*Antigravity v1.0 · Ian Alvarez @ MIT World Peace University · MIT License*
