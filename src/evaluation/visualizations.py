"""
Visualizations — Session 2
Confusion matrix, ROC curves, and feature importance plots.
Saves figures to RESULTS_DIR.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # Headless rendering
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.utils.config import RESULTS_DIR


def plot_confusion_matrix(cm: np.ndarray, class_names: list,
                          title: str = "Confusion Matrix",
                          filename: str = "confusion_matrix.png") -> str:
    """Render a labelled confusion-matrix heatmap and save to disk."""
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    plt.tight_layout()
    path = str(RESULTS_DIR / filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[✓] Saved confusion matrix → {path}")
    return path


def plot_feature_importance(feature_names: list, importances: np.ndarray,
                             top_n: int = 20,
                             title: str = "Feature Importance",
                             filename: str = "feature_importance.png") -> str:
    """Bar chart of top-N feature importances."""
    idx = np.argsort(importances)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh([feature_names[i] for i in reversed(idx)],
            importances[idx[::-1]], color="steelblue")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    path = str(RESULTS_DIR / filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[✓] Saved feature importance → {path}")
    return path


def plot_training_history(history_dict: dict,
                          filename: str = "training_history.png") -> str:
    """
    Plot train/val accuracy and loss curves from a Keras history dict.
    history_dict = {"accuracy": [...], "val_accuracy": [...], "loss": [...], ...}
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    if "accuracy" in history_dict:
        axes[0].plot(history_dict["accuracy"], label="Train")
    if "val_accuracy" in history_dict:
        axes[0].plot(history_dict["val_accuracy"], label="Validation")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    if "loss" in history_dict:
        axes[1].plot(history_dict["loss"], label="Train")
    if "val_loss" in history_dict:
        axes[1].plot(history_dict["val_loss"], label="Validation")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = str(RESULTS_DIR / filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[✓] Saved training history → {path}")
    return path
