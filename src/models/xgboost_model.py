"""
XGBoost Security Model — Session 2
Highest single-model accuracy target: ~96.8%.
"""

import numpy as np
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder

from .base_model import BaseSecurityModel
from src.utils.config import XGB_N_ESTIMATORS, XGB_LEARNING_RATE, XGB_MAX_DEPTH, RANDOM_STATE


class XGBoostSecurityModel(BaseSecurityModel):
    """
    Gradient-boosted trees for vulnerability detection.
    Excels at handling imbalanced, tabular feature sets.
    """

    def __init__(self, n_estimators: int = XGB_N_ESTIMATORS,
                 learning_rate: float = XGB_LEARNING_RATE,
                 max_depth: int = XGB_MAX_DEPTH):
        super().__init__("XGBoost")
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self._le = LabelEncoder()

    def train(self, X_train: np.ndarray, y_train: np.ndarray, **kwargs):
        # XGBoost needs integer labels
        y_enc = self._le.fit_transform(y_train)

        self.model = XGBClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            use_label_encoder=False,
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            tree_method="hist",
        )
        self.model.fit(X_train, y_enc,
                       eval_set=[(X_train, y_enc)],
                       verbose=False)
        self.classes_ = list(self._le.classes_)
        self.is_trained = True
        print(f"[✓] {self.model_name} trained. Classes: {self.classes_}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        self._assert_trained()
        return self._le.inverse_transform(self.model.predict(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._assert_trained()
        return self.model.predict_proba(X)

    def feature_importances(self) -> np.ndarray:
        self._assert_trained()
        return self.model.feature_importances_
