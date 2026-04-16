"""
Model Trainer — Session 2
End-to-end preprocessing + training pipeline with SMOTE, StandardScaler,
LabelEncoder, and 70/15/15 stratified split.
"""

import sys
import os
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Tuple

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.utils.config import (
    FEATURES_CSV, CHECKPOINTS_DIR, RANDOM_STATE,
    TRAIN_SIZE, VAL_SIZE, TEST_SIZE, VULNERABILITY_TYPES
)


class ModelTrainer:
    """
    Preprocesses the vulnerability dataset and trains any BaseSecurityModel.
    Follows the NSL-KDD IDS training pipeline:
      1. Encode categoricals
      2. Normalise numerics (StandardScaler)
      3. Stratified train / val / test split
      4. SMOTE oversampling on training set
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names: list = []

    # ── Data preparation ──────────────────────────────────────────────

    def load_data(self, path=FEATURES_CSV) -> pd.DataFrame:
        df = pd.read_csv(path)
        print(f"[✓] Loaded {len(df):,} rows × {df.shape[1]} columns from {path}")
        return df

    def prepare_data(self, df: pd.DataFrame,
                     target_col: str = "vulnerability_type",
                     use_smote: bool = True) -> Tuple:
        """
        Returns (X_train, y_train, X_val, y_val, X_test, y_test)
        where all X arrays are numpy float32 and y arrays are integer-encoded.
        """
        # Drop label helper column if present
        drop_cols = [target_col, "is_vulnerable"]
        X = df.drop(columns=[c for c in drop_cols if c in df.columns])
        y = df[target_col]

        # Encode categoricals
        for col in X.select_dtypes(include=["object"]).columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))

        self.feature_names = X.columns.tolist()

        # Encode target
        y_enc = self.label_encoder.fit_transform(y)

        # Stratified split: temp → test, then temp → train / val
        X_temp, X_test, y_temp, y_test = train_test_split(
            X.values, y_enc,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y_enc,
        )
        val_frac = VAL_SIZE / (1 - TEST_SIZE)
        X_train_raw, X_val_raw, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_frac,
            random_state=RANDOM_STATE,
            stratify=y_temp,
        )

        # Scale
        X_train_sc = self.scaler.fit_transform(X_train_raw).astype(np.float32)
        X_val_sc   = self.scaler.transform(X_val_raw).astype(np.float32)
        X_test_sc  = self.scaler.transform(X_test).astype(np.float32)

        # SMOTE
        if use_smote:
            smote = SMOTE(random_state=RANDOM_STATE)
            X_train_sc, y_train = smote.fit_resample(X_train_sc, y_train)
            print(f"[SMOTE] Train set: {X_train_sc.shape}, class counts: {np.bincount(y_train)}")

        print(f"[Split] Train={X_train_sc.shape[0]:,}  Val={X_val_sc.shape[0]:,}  Test={X_test_sc.shape[0]:,}")
        return X_train_sc, y_train, X_val_sc, y_val, X_test_sc, y_test

    # ── Training ──────────────────────────────────────────────────────

    def train_model(self, model, X_train, y_train, **kwargs):
        """Train *model* and set its classes_ from label_encoder."""
        model.train(X_train, y_train, **kwargs)
        model.classes_ = list(self.label_encoder.classes_)
        return model

    # ── Persistence ───────────────────────────────────────────────────

    def save_preprocessors(self, prefix: str = "preprocessors"):
        out = CHECKPOINTS_DIR / prefix
        joblib.dump(self.scaler, f"{out}_scaler.pkl")
        joblib.dump(self.label_encoder, f"{out}_label_encoder.pkl")
        joblib.dump(self.feature_names, f"{out}_features.pkl")
        print(f"[✓] Preprocessors saved with prefix {out}")

    def load_preprocessors(self, prefix: str = "preprocessors"):
        out = CHECKPOINTS_DIR / prefix
        self.scaler = joblib.load(f"{out}_scaler.pkl")
        self.label_encoder = joblib.load(f"{out}_label_encoder.pkl")
        self.feature_names = joblib.load(f"{out}_features.pkl")

    def transform_features(self, X: np.ndarray) -> np.ndarray:
        """Apply fitted scaler to new feature array."""
        return self.scaler.transform(X).astype(np.float32)
