"""
Metrics — Session 2
IDS-specific metric calculations and per-class breakdowns.
"""

import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
from typing import Dict, List, Optional


def calculate_ids_metrics(tp: int, tn: int, fp: int, fn: int) -> Dict[str, float]:
    """Compute IDS metrics from confusion matrix components."""
    total = tp + tn + fp + fn or 1
    accuracy  = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    fpr       = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return dict(accuracy=accuracy, precision=precision,
                recall=recall, f1_score=f1, fpr=fpr)


def per_class_metrics(cm: np.ndarray,
                      class_names: Optional[List[str]] = None) -> List[Dict]:
    """
    Derive per-class TP/FP/FN/TN and IDS metrics from a confusion matrix.
    """
    n = cm.shape[0]
    results = []
    for i in range(n):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        tn = int(cm.sum() - tp - fp - fn)
        m = calculate_ids_metrics(tp, tn, fp, fn)
        m["class"] = class_names[i] if class_names else str(i)
        m["tp"] = tp; m["fp"] = fp; m["fn"] = fn; m["tn"] = tn
        results.append(m)
    return results


def print_report(y_true, y_pred, label_names=None):
    """Pretty-print a full classification report."""
    sep = "=" * 65
    print(f"\n{sep}\n  ANTIGRAVITY — CLASSIFICATION REPORT\n{sep}")
    print(classification_report(y_true, y_pred,
                                target_names=label_names,
                                zero_division=0,
                                digits=4))


def detection_rate(y_true, y_pred) -> float:
    """Detection Rate = TP / (TP + FN) — IDS primary metric."""
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        return tp / (tp + fn) if (tp + fn) > 0 else 0.0
    # Multi-class: macro average recall
    recalls = []
    for i in range(cm.shape[0]):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        recalls.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
    return float(np.mean(recalls))
