"""
Prediction Engine — Streamlit utils
Provides real-time vulnerability prediction.

When trained models are available:   uses them directly.
When not (demo before Session 2):    uses a rule-based SimulatedPredictor
                                     built on the feature extractor output.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Tuple

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from src.data.feature_extractor import CodeFeatureExtractor
from src.utils.config import VULNERABILITY_TYPES, HIGH_SEVERITY, MEDIUM_SEVERITY


# ─── Colour / severity helpers ────────────────────────────────────────────────

SEVERITY_MAP: Dict[str, str] = {
    "NORMAL":           "✅ NORMAL",
    "INJECTION":        "🚨 INJECTION",
    "INFO_DISCLOSURE":  "⚠️ INFO DISCLOSURE",
    "WEAK_AUTH":        "⚠️ WEAK AUTH",
    "PRIV_ESCALATION":  "🚨 PRIV ESCALATION",
    "BACKDOOR":         "🚨 BACKDOOR",
    "INPUT_VALIDATION": "⚠️ INPUT VALIDATION",
    "LOGIC_BOMB":       "🚨 LOGIC BOMB",
}

RECOMMENDATIONS: Dict[str, List[str]] = {
    "INJECTION": [
        "Use parameterised queries instead of string interpolation.",
        "Adopt an ORM (SQLAlchemy / Django ORM).",
        "Validate and sanitise all user-controlled input.",
        "Apply least-privilege DB user permissions.",
    ],
    "INFO_DISCLOSURE": [
        "Remove or restrict debug / logging statements in production.",
        "Never log sensitive user data or stack traces to end-users.",
        "Use structured logging with appropriate log levels.",
    ],
    "WEAK_AUTH": [
        "Use bcrypt / Argon2 for password hashing.",
        "Implement MFA and account lockout after failed attempts.",
        "Store credentials in environment variables or a secrets manager.",
        "Add rate-limiting to authentication endpoints.",
    ],
    "PRIV_ESCALATION": [
        "Avoid eval/exec; use ast.literal_eval for safe parsing.",
        "Apply principle of least privilege to subprocess calls.",
        "Validate all paths before file / OS operations.",
    ],
    "BACKDOOR": [
        "Remove hardcoded credentials immediately.",
        "Use a secrets manager (HashiCorp Vault, AWS Secrets Manager).",
        "Rotate any exposed tokens / API keys.",
        "Audit commit history for accidentally committed secrets.",
    ],
    "INPUT_VALIDATION": [
        "Validate all inputs with explicit type/range checks.",
        "Use strict allow-lists rather than deny-lists.",
        "Add assertions or pydantic models at API boundaries.",
    ],
    "LOGIC_BOMB": [
        "Code-review all time / condition-triggered actions.",
        "Avoid obfuscated conditional branches.",
        "Add comprehensive test coverage for edge-case branches.",
    ],
    "NORMAL": [
        "No critical issues detected — great work!",
        "Continue applying OWASP Top-10 best practices.",
        "Consider adding automated SAST to your CI pipeline.",
    ],
}


# ─── Rule-based simulated predictor ──────────────────────────────────────────

class SimulatedPredictor:
    """
    Heuristic predictor that infers vulnerability type from extracted features.
    Used as demo fallback when trained ML models are not yet available.
    """

    #  (label, score_fn) — higher score wins
    _RULES: List[Tuple[str, Any]] = []

    def predict(self, features: Dict[str, Any]) -> Tuple[str, float, Dict[str, float]]:
        """
        Returns (predicted_label, confidence_0_to_1, score_dict).
        """
        scores = self._score_all(features)
        best = max(scores, key=scores.get)
        total = sum(scores.values()) or 1.0
        proba = {k: round(v / total, 4) for k, v in scores.items()}
        confidence = proba[best]
        return best, confidence, proba

    def _score_all(self, f: Dict[str, Any]) -> Dict[str, float]:
        s: Dict[str, float] = {v: 0.5 for v in VULNERABILITY_TYPES}

        # INJECTION signals
        s["INJECTION"] += f.get("sql_query_count", 0) * 0.6
        if f.get("sql_query_count", 0) > 1 and not f.get("input_validation"):
            s["INJECTION"] += 2.0
        s["INJECTION"] += f.get("shell_command_count", 0) * 0.4

        # BACKDOOR signals
        s["BACKDOOR"] += f.get("hardcoded_secrets", 0) * 1.5
        if f.get("has_eval") and f.get("hardcoded_secrets", 0):
            s["BACKDOOR"] += 1.5

        # PRIV_ESCALATION signals
        if f.get("has_eval"):
            s["PRIV_ESCALATION"] += 1.5
            s["INJECTION"] += 0.5
        s["PRIV_ESCALATION"] += f.get("shell_command_count", 0) * 0.5
        if f.get("uses_subprocess") and not f.get("input_validation"):
            s["PRIV_ESCALATION"] += 1.0

        # WEAK_AUTH signals
        if not f.get("uses_crypto") and f.get("uses_network"):
            s["WEAK_AUTH"] += 1.0
        if f.get("num_auth_operations", 1) == 0:
            s["WEAK_AUTH"] += 0.8
        if f.get("hardcoded_secrets", 0):
            s["WEAK_AUTH"] += 0.5

        # INPUT_VALIDATION signals
        if not f.get("input_validation") and f.get("input_parameters", 0) > 2:
            s["INPUT_VALIDATION"] += 1.0
        if f.get("has_bare_except") or f.get("has_try_except_pass"):
            s["INPUT_VALIDATION"] += 0.5

        # LOGIC_BOMB signals
        if f.get("cyclomatic_complexity", 0) > 20:
            s["LOGIC_BOMB"] += 0.8
        if f.get("loop_count", 0) > 5 and not f.get("uses_logging"):
            s["LOGIC_BOMB"] += 0.6

        # INFO_DISCLOSURE signals
        if f.get("string_literals_count", 0) > 15 and not f.get("output_encoding"):
            s["INFO_DISCLOSURE"] += 0.7
        if not f.get("exception_handling") and f.get("uses_network"):
            s["INFO_DISCLOSURE"] += 0.5

        # NORMAL boost when code is clean
        if (f.get("input_validation") and f.get("output_encoding") and
                f.get("exception_handling") and not f.get("hardcoded_secrets") and
                not f.get("has_eval") and f.get("sql_query_count", 0) == 0):
            s["NORMAL"] += 3.0
        elif (not f.get("input_validation") or f.get("hardcoded_secrets") or
              f.get("has_eval")):
            s["NORMAL"] -= 1.0

        return s


# ─── Unified prediction interface ─────────────────────────────────────────────

class PredictionEngine:
    """
    Single entry-point for the Streamlit pages.
    Automatically uses trained models when available, falls back to simulation.
    """

    def __init__(self, models: dict, scaler=None, label_encoder=None,
                 feature_names: List[str] = None):
        self.models = models
        self.scaler = scaler
        self.label_encoder = label_encoder
        self.feature_names = feature_names
        self.extractor = CodeFeatureExtractor()
        self.simulated = SimulatedPredictor()
        self.using_real_models = bool(models and scaler is not None)

    def analyze(self, code: str, language: str = "python") -> Dict[str, Any]:
        """
        Full analysis pipeline:
          1. Extract features from code
          2. Run prediction (real or simulated)
          3. Return structured result dict
        """
        features = self.extractor.extract_features(code, language)

        if self.using_real_models:
            result = self._real_predict(features)
        else:
            result = self._simulated_predict(features)

        result["features"] = features
        result["recommendations"] = RECOMMENDATIONS.get(result["label"], [])
        result["severity"] = (
            "HIGH" if result["label"] in HIGH_SEVERITY
            else "MEDIUM" if result["label"] in MEDIUM_SEVERITY
            else "LOW" if result["label"] != "NORMAL"
            else "OK"
        )
        result["severity_display"] = SEVERITY_MAP.get(result["label"], result["label"])
        return result

    def _real_predict(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """Use trained ML models."""
        df = pd.DataFrame([features])
        # Ensure column order matches training
        if self.feature_names:
            for col in self.feature_names:
                if col not in df.columns:
                    df[col] = 0
            # Encode categoricals
            from sklearn.preprocessing import LabelEncoder
            for col in df.select_dtypes(include=["object"]).columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
            df = df[self.feature_names]

        X = self.scaler.transform(df.values)
        preds: Dict[str, str] = {}
        probas: Dict[str, np.ndarray] = {}
        for name, m in self.models.items():
            preds[name] = str(m.predict(X)[0])
            try:
                probas[name] = m.predict_proba(X)[0]
            except Exception:
                pass

        from collections import Counter
        vote = Counter(preds.values()).most_common(1)[0][0]
        confidence = list(preds.values()).count(vote) / len(preds)
        proba_dict: Dict[str, float] = {}
        if probas:
            first_proba = next(iter(probas.values()))
            classes = self.label_encoder.classes_
            proba_dict = {c: float(first_proba[i]) for i, c in enumerate(classes)}

        return dict(label=vote, confidence=confidence,
                    probabilities=proba_dict, model_predictions=preds,
                    mode="real")

    def _simulated_predict(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """Use heuristic SimulatedPredictor."""
        label, confidence, proba_dict = self.simulated.predict(features)
        return dict(label=label, confidence=confidence,
                    probabilities=proba_dict,
                    model_predictions={"Simulated (Demo)": label},
                    mode="simulated")
