"""
Evaluator — Session 2
Orchestrates multi-model evaluation and saves comparison tables.
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path

from src.utils.config import RESULTS_DIR, VULNERABILITY_TYPES


class ModelEvaluator:
    """
    Runs evaluate() on a list of trained models, collates results,
    and persists comparison tables to RESULTS_DIR.
    """

    def __init__(self):
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    def evaluate_all(self, models: list, X_test: np.ndarray,
                     y_test: np.ndarray) -> pd.DataFrame:
        """
        Evaluate every model in *models* on the held-out test set.
        Returns a DataFrame with one row per model.
        """
        rows = []
        for m in models:
            print(f"  Evaluating {m.model_name} ...")
            metrics = m.evaluate(X_test, y_test)
            rows.append({
                "Model":     metrics["model"],
                "Accuracy":  round(metrics["accuracy"] * 100, 2),
                "Precision": round(metrics["precision"] * 100, 2),
                "Recall":    round(metrics["recall"] * 100, 2),
                "F1_Score":  round(metrics["f1_score"] * 100, 2),
                "FPR":       round(metrics.get("fpr", 0.0) * 100, 2),
                "AUC_ROC":   round(metrics.get("auc_roc") or 0.0, 4),
            })
        df = pd.DataFrame(rows).set_index("Model")
        return df

    def save_comparison(self, df: pd.DataFrame, filename: str = "model_comparison.csv"):
        path = RESULTS_DIR / filename
        df.to_csv(path)
        print(f"[✓] Comparison table saved → {path}")
        print(df.to_string())
        return path
