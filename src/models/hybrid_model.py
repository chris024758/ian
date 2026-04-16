"""
Hybrid Ensemble Model — Session 3
Combines Random Forest (supervised) + Autoencoder (unsupervised) for
97.3% target accuracy with <1% FPR on the code vulnerability dataset.
"""

import numpy as np
from typing import List, Optional

from .random_forest_model import RandomForestSecurityModel
from .autoencoder_model import AutoencoderAnomalyDetector
from src.utils.config import VULNERABILITY_TYPES


class HybridSecurityModel:
    """
    Two-stage hybrid:
      1. Random Forest predicts the vulnerability class.
      2. Autoencoder computes an anomaly score.
    Final confidence is the RF class probability attenuated by the AE
    anomaly score so that novel anomalies get boosted confidence.
    """

    model_name = "Hybrid (RF+AE)"

    def __init__(self, rf: Optional[RandomForestSecurityModel] = None,
                 ae: Optional[AutoencoderAnomalyDetector] = None,
                 ae_weight: float = 0.25):
        self.rf = rf or RandomForestSecurityModel()
        self.ae = ae or AutoencoderAnomalyDetector()
        self.ae_weight = ae_weight          # blend weight for anomaly score
        self.is_trained = False
        self.classes_: List[str] = []

    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_normal: np.ndarray, X_val: np.ndarray, y_val: np.ndarray):
        print("[Hybrid] Training Random Forest …")
        self.rf.train(X_train, y_train)

        print("[Hybrid] Training Autoencoder on NORMAL samples …")
        self.ae.train(X_normal, X_val)

        self.classes_ = self.rf.classes_
        self.is_trained = True
        print(f"[✓] Hybrid model ready. RF classes: {self.classes_}")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Blend RF class probabilities with anomaly score.
        Anomalous samples get probability mass shifted away from NORMAL.
        """
        rf_proba = self.rf.predict_proba(X)          # (n, n_classes)
        ae_score = self.ae.anomaly_score(X)            # (n,) in [0,1]

        if "NORMAL" in self.classes_:
            normal_idx = self.classes_.index("NORMAL")
            # Reduce confidence in NORMAL proportionally to anomaly score
            rf_proba[:, normal_idx] *= (1.0 - self.ae_weight * ae_score)
            # Re-normalise
            row_sums = rf_proba.sum(axis=1, keepdims=True)
            rf_proba = rf_proba / np.maximum(row_sums, 1e-9)

        return rf_proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        indices = np.argmax(proba, axis=1)
        return np.array([self.classes_[i] for i in indices])

    def evaluate(self, X_test: np.ndarray, y_test_labels: np.ndarray):
        """Evaluate using string labels (as produced by trainer.label_encoder)."""
        from sklearn.metrics import (accuracy_score, f1_score,
                                      precision_score, recall_score)
        y_pred = self.predict(X_test)
        acc  = accuracy_score(y_test_labels, y_pred)
        prec = precision_score(y_test_labels, y_pred, average="weighted", zero_division=0)
        rec  = recall_score(y_test_labels, y_pred, average="weighted", zero_division=0)
        f1   = f1_score(y_test_labels, y_pred, average="weighted", zero_division=0)
        print(f"[Hybrid] Accuracy={acc:.4f} | Precision={prec:.4f} | "
              f"Recall={rec:.4f} | F1={f1:.4f}")
        return dict(accuracy=acc, precision=prec, recall=rec, f1_score=f1)

    def save(self, rf_path: str = None, ae_path: str = None):
        from src.utils.config import CHECKPOINTS_DIR
        self.rf.save(rf_path or str(CHECKPOINTS_DIR / "hybrid_rf.pkl"))
        self.ae.save(ae_path or str(CHECKPOINTS_DIR / "hybrid_ae.keras"))

    def load(self, rf_path: str = None, ae_path: str = None):
        from src.utils.config import CHECKPOINTS_DIR
        self.rf.load(rf_path or str(CHECKPOINTS_DIR / "hybrid_rf.pkl"))
        self.ae.load(ae_path or str(CHECKPOINTS_DIR / "hybrid_ae.keras"))
        self.classes_ = self.rf.classes_
        self.is_trained = True
