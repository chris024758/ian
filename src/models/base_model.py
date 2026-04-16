"""
Base Model — abstract interface for all Antigravity security detectors.
Implements IDS-style evaluation metrics (Accuracy, Precision, Recall,
F1, FPR, AUC-ROC) and consistent save / load helpers.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


class BaseSecurityModel(ABC):
    """Abstract base for all Antigravity models."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model: Any = None
        self.classes_: Optional[List[str]] = None
        self.is_trained: bool = False

    # ── Core interface ────────────────────────────────────────────────

    @abstractmethod
    def train(self, X_train: np.ndarray, y_train: np.ndarray, **kwargs):
        """Train the model on labelled data."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predicted class labels."""

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probability estimates."""
        if self.model is not None and hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)
        raise NotImplementedError(f"{self.model_name} does not support probability predictions")

    # ── Evaluation ────────────────────────────────────────────────────

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray,
                 binary: bool = False) -> Dict[str, Any]:
        """
        Compute comprehensive IDS evaluation metrics.

        Parameters
        ----------
        binary : bool
            If True, compute binary (vulnerable / not-vulnerable) metrics
            in addition to multi-class metrics.
        """
        y_pred = self.predict(X_test)
        avg = "binary" if len(np.unique(y_test)) == 2 else "weighted"

        metrics: Dict[str, Any] = {
            "model": self.model_name,
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, average=avg, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, average=avg, zero_division=0)),
            "f1_score": float(f1_score(y_test, y_pred, average=avg, zero_division=0)),
        }

        # False Positive Rate — meaningful for binary or per-class reduction
        cm = confusion_matrix(y_test, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            metrics["fpr"] = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
            metrics["tp"] = int(tp)
            metrics["tn"] = int(tn)
            metrics["fp"] = int(fp)
            metrics["fn"] = int(fn)
        else:
            # Macro-average FPR across all classes
            fpr_list = []
            for i in range(cm.shape[0]):
                fp_i = cm[:, i].sum() - cm[i, i]
                tn_i = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
                fpr_list.append(fp_i / (fp_i + tn_i) if (fp_i + tn_i) > 0 else 0.0)
            metrics["fpr"] = float(np.mean(fpr_list))

        # AUC-ROC
        try:
            y_proba = self.predict_proba(X_test)
            n_classes = y_proba.shape[1]
            if n_classes == 2:
                metrics["auc_roc"] = float(roc_auc_score(y_test, y_proba[:, 1]))
            else:
                metrics["auc_roc"] = float(
                    roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted")
                )
        except Exception:
            metrics["auc_roc"] = None

        # Detailed per-class report
        target_names = [str(c) for c in (self.classes_ or sorted(np.unique(y_test)))]
        metrics["classification_report"] = classification_report(
            y_test, y_pred, target_names=target_names, zero_division=0, output_dict=True
        )

        return metrics

    # ── Persistence ───────────────────────────────────────────────────

    def save(self, path: str):
        """Serialise trained model to *path* (joblib)."""
        if not self.is_trained:
            raise RuntimeError("Cannot save: model has not been trained yet.")
        payload = {"model": self.model, "classes": self.classes_,
                   "model_name": self.model_name}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(payload, path)
        print(f"[✓] {self.model_name} → {path}")

    def load(self, path: str):
        """Restore model from *path*."""
        payload = joblib.load(path)
        self.model = payload["model"]
        self.classes_ = payload.get("classes")
        self.is_trained = True

    # ── Helpers ───────────────────────────────────────────────────────

    def _assert_trained(self):
        if not self.is_trained:
            raise RuntimeError(f"{self.model_name}: call train() before predict().")

    def __repr__(self) -> str:
        status = "trained" if self.is_trained else "untrained"
        return f"<{self.model_name} [{status}]>"
