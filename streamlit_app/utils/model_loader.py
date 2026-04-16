"""
Model Loader — Streamlit utils
Attempts to load trained model artifacts from CHECKPOINTS_DIR.
Falls back to SimulatedPredictor if no trained models exist yet.
"""

import sys
import os
from pathlib import Path

# Ensure repo root on path when launched from streamlit_app/
_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import joblib
from src.utils.config import CHECKPOINTS_DIR


def _try_load_rf():
    """Load trained Random Forest if available."""
    try:
        from src.models.random_forest_model import RandomForestSecurityModel
        m = RandomForestSecurityModel()
        m.load(str(CHECKPOINTS_DIR / "rf_model.pkl"))
        return m
    except Exception:
        return None


def _try_load_xgb():
    try:
        from src.models.xgboost_model import XGBoostSecurityModel
        m = XGBoostSecurityModel()
        m.load(str(CHECKPOINTS_DIR / "xgb_model.pkl"))
        return m
    except Exception:
        return None


def _try_load_svm():
    try:
        from src.models.svm_model import SVMSecurityModel
        m = SVMSecurityModel()
        m.load(str(CHECKPOINTS_DIR / "svm_model.pkl"))
        return m
    except Exception:
        return None


def load_preprocessors():
    """Load scaler + label_encoder. Returns None if not trained yet."""
    try:
        scaler = joblib.load(str(CHECKPOINTS_DIR / "preprocessors_scaler.pkl"))
        le     = joblib.load(str(CHECKPOINTS_DIR / "preprocessors_label_encoder.pkl"))
        feats  = joblib.load(str(CHECKPOINTS_DIR / "preprocessors_features.pkl"))
        return scaler, le, feats
    except Exception:
        return None, None, None


def load_all_models() -> dict:
    """
    Return a dict { model_name: model_object }.
    Uses trained models if present, otherwise empty dict.
    Caller should check for empty and use SimulatedPredictor.
    """
    models = {}
    for loader, key in [(_try_load_rf, "Random Forest"),
                        (_try_load_xgb, "XGBoost"),
                        (_try_load_svm, "SVM")]:
        m = loader()
        if m is not None:
            models[key] = m
    return models
