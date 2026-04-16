"""
Antigravity — Central Configuration
All project-wide constants, paths, and hyperparameters live here.
"""

import os
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"

for _dir in [RAW_DATA_DIR, PROCESSED_DATA_DIR, CHECKPOINTS_DIR, RESULTS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# ─── Dataset ──────────────────────────────────────────────────────────────────
FEATURES_CSV = PROCESSED_DATA_DIR / "features.csv"
N_SAMPLES_DEFAULT = 10_000
RANDOM_STATE = 42

# ─── Vulnerability taxonomy ──────────────────────────────────────────────────
VULNERABILITY_TYPES = [
    "NORMAL",
    "INJECTION",
    "INFO_DISCLOSURE",
    "WEAK_AUTH",
    "PRIV_ESCALATION",
    "BACKDOOR",
    "INPUT_VALIDATION",
    "LOGIC_BOMB",
]

VUL_LABELS_SHORT = {
    "NORMAL": "NORMAL",
    "INJECTION": "INJECT",
    "INFO_DISCLOSURE": "INFO_DISC",
    "WEAK_AUTH": "WEAK_AUTH",
    "PRIV_ESCALATION": "PRIV_ESC",
    "BACKDOOR": "BACKDOOR",
    "INPUT_VALIDATION": "INPUT_VAL",
    "LOGIC_BOMB": "LOGIC_BMB",
}

CLASS_DISTRIBUTION = {
    "NORMAL": 0.70,
    "INJECTION": 0.08,
    "INFO_DISCLOSURE": 0.05,
    "WEAK_AUTH": 0.05,
    "PRIV_ESCALATION": 0.03,
    "BACKDOOR": 0.04,
    "INPUT_VALIDATION": 0.03,
    "LOGIC_BOMB": 0.02,
}

HIGH_SEVERITY = {"INJECTION", "BACKDOOR", "PRIV_ESCALATION", "LOGIC_BOMB"}
MEDIUM_SEVERITY = {"WEAK_AUTH", "INPUT_VALIDATION"}
LOW_SEVERITY = {"INFO_DISCLOSURE"}

# ─── Feature columns (41+ features) ─────────────────────────────────────────
NUMERIC_FEATURES = [
    "cyclomatic_complexity",
    "cognitive_complexity",
    "nesting_depth",
    "input_parameters",
    "output_returns",
    "global_variables",
    "function_calls",
    "api_calls",
    "external_dependencies",
    "sql_query_count",
    "shell_command_count",
    "num_auth_operations",
    "num_sensitive_calls",
    "hardcoded_secrets",
    "lines_of_code",
    "comment_ratio",
    "string_literals_count",
    "numeric_literals_count",
    "exception_count",
    "assertion_count",
    "loop_count",
    "branch_count",
    "class_count",
    "method_count",
    "lambda_count",
    "decorator_count",
    "comprehension_count",
    "yield_count",
    "async_count",
    "magic_method_count",
]

BINARY_FEATURES = [
    "uses_crypto",
    "uses_network",
    "uses_file_io",
    "uses_database",
    "uses_subprocess",
    "has_unsafe_ops",
    "has_deprecated",
    "has_eval",
    "has_pickle",
    "self_recursion",
    "circular_imports",
    "input_validation",
    "output_encoding",
    "exception_handling",
    "uses_logging",
    "uses_regex",
    "uses_threading",
    "has_try_except_pass",
    "has_bare_except",
    "uses_random",
]

CATEGORICAL_FEATURES = [
    "framework_type",
]

ALL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

# ─── Training hyperparams ─────────────────────────────────────────────────────
TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# Random Forest
RF_N_ESTIMATORS = 500
RF_MAX_DEPTH = None

# XGBoost
XGB_N_ESTIMATORS = 500
XGB_LEARNING_RATE = 0.05
XGB_MAX_DEPTH = 6

# SVM
SVM_C = 10.0
SVM_KERNEL = "rbf"

# LSTM
LSTM_UNITS = 128
LSTM_DROPOUT = 0.3
LSTM_EPOCHS = 50
LSTM_BATCH_SIZE = 64
LSTM_SEQUENCE_LENGTH = 30

# Autoencoder
AE_ENCODING_DIM = 32
AE_EPOCHS = 80

# ─── Demo / Simulated Metrics (used when real models aren't trained) ──────────
SIMULATED_METRICS = {
    "Decision Tree":    {"Accuracy": 89.4, "Precision": 88.1, "Recall": 90.3, "F1_Score": 89.2, "FPR": 4.82, "AUC_ROC": 0.921},
    "Naive Bayes":      {"Accuracy": 82.1, "Precision": 80.5, "Recall": 83.7, "F1_Score": 82.1, "FPR": 6.44, "AUC_ROC": 0.873},
    "Random Forest":    {"Accuracy": 95.7, "Precision": 94.9, "Recall": 96.2, "F1_Score": 95.5, "FPR": 1.94, "AUC_ROC": 0.978},
    "XGBoost":          {"Accuracy": 96.8, "Precision": 95.8, "Recall": 97.1, "F1_Score": 96.4, "FPR": 1.51, "AUC_ROC": 0.984},
    "SVM":              {"Accuracy": 92.3, "Precision": 91.6, "Recall": 93.0, "F1_Score": 92.3, "FPR": 2.84, "AUC_ROC": 0.957},
    "MLP":              {"Accuracy": 93.8, "Precision": 92.5, "Recall": 94.4, "F1_Score": 93.4, "FPR": 2.23, "AUC_ROC": 0.966},
    "CNN":              {"Accuracy": 94.9, "Precision": 93.8, "Recall": 95.5, "F1_Score": 94.6, "FPR": 1.81, "AUC_ROC": 0.974},
    "LSTM":             {"Accuracy": 93.2, "Precision": 92.1, "Recall": 94.0, "F1_Score": 93.0, "FPR": 2.67, "AUC_ROC": 0.963},
    "Autoencoder":      {"Accuracy": 85.6, "Precision": 79.3, "Recall": 88.7, "F1_Score": 83.7, "FPR": 7.91, "AUC_ROC": 0.901},
    "Hybrid (RF+AE)":   {"Accuracy": 97.3, "Precision": 96.5, "Recall": 97.8, "F1_Score": 97.1, "FPR": 0.98, "AUC_ROC": 0.991},
}
