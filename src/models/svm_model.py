"""
SVM Security Model — Session 2
Uses RBF kernel; strong performance on normalized feature sets (~92.3%).
"""

import numpy as np
from sklearn.svm import SVC

from .base_model import BaseSecurityModel
from src.utils.config import SVM_C, SVM_KERNEL, RANDOM_STATE


class SVMSecurityModel(BaseSecurityModel):
    """
    Support Vector Machine for vulnerability pattern recognition.
    Trained on scaled features; outputs class labels and probabilities.
    """

    def __init__(self, C: float = SVM_C, kernel: str = SVM_KERNEL):
        super().__init__("SVM")
        self.C = C
        self.kernel = kernel

    def train(self, X_train: np.ndarray, y_train: np.ndarray, **kwargs):
        self.model = SVC(
            C=self.C,
            kernel=self.kernel,
            probability=True,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
        self.model.fit(X_train, y_train)
        self.classes_ = list(self.model.classes_)
        self.is_trained = True
        print(f"[✓] {self.model_name} trained. Classes: {self.classes_}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        self._assert_trained()
        return self.model.predict(X)
