"""
Autoencoder Anomaly Detector — Session 3
Unsupervised anomaly detection via reconstruction error.
Trained only on NORMAL samples; flags high-error inputs as anomalous.
Target: ~85.6% accuracy, excels at zero-day / novel pattern detection.
"""

import joblib
import numpy as np
from pathlib import Path

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

from src.utils.config import AE_ENCODING_DIM, AE_EPOCHS, CHECKPOINTS_DIR, RANDOM_STATE


class AutoencoderAnomalyDetector:
    """
    Deep autoencoder that reconstructs code feature vectors.
    Anomaly score = mean squared reconstruction error.
    Threshold calibrated at the 95th percentile of normal-sample errors.
    """

    def __init__(self, encoding_dim: int = AE_ENCODING_DIM):
        if not TF_AVAILABLE:
            raise RuntimeError("TensorFlow is required for AutoencoderAnomalyDetector")
        self.model_name = "Autoencoder"
        self.encoding_dim = encoding_dim
        self.model = None
        self.encoder = None
        self.threshold: float = 0.0
        self.is_trained = False
        self.history: dict = {}
        self.classes_ = ["NORMAL", "ANOMALY"]
        tf.random.set_seed(RANDOM_STATE)

    def build(self, input_dim: int) -> keras.Model:
        inp = keras.Input(shape=(input_dim,), name="features")

        # Encoder
        e = layers.Dense(256, activation="relu")(inp)
        e = layers.Dropout(0.2)(e)
        e = layers.Dense(128, activation="relu")(e)
        e = layers.Dropout(0.2)(e)
        e = layers.Dense(64, activation="relu")(e)
        bottleneck = layers.Dense(self.encoding_dim, activation="relu",
                                   name="bottleneck")(e)

        # Decoder
        d = layers.Dense(64, activation="relu")(bottleneck)
        d = layers.Dropout(0.2)(d)
        d = layers.Dense(128, activation="relu")(d)
        d = layers.Dropout(0.2)(d)
        d = layers.Dense(256, activation="relu")(d)
        output = layers.Dense(input_dim, activation="linear", name="reconstruction")(d)

        self.model = keras.Model(inp, output, name="Antigravity_Autoencoder")
        self.encoder = keras.Model(inp, bottleneck, name="Antigravity_Encoder")
        self.model.compile(optimizer="adam", loss="mse", metrics=["mae"])
        return self.model

    def train(self, X_normal: np.ndarray, X_val: np.ndarray,
              epochs: int = AE_EPOCHS, batch_size: int = 256,
              percentile: float = 95.0):
        """Train on NORMAL samples only."""
        if self.model is None:
            self.build(X_normal.shape[1])

        callbacks = [
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=15,
                                          restore_best_weights=True),
        ]
        hist = self.model.fit(
            X_normal, X_normal,
            validation_data=(X_val, X_val),
            epochs=epochs, batch_size=batch_size,
            callbacks=callbacks, verbose=1,
        )
        self.history = hist.history

        # Calibrate threshold on training normals
        recon = self.model.predict(X_normal, verbose=0)
        errors = np.mean(np.square(X_normal - recon), axis=1)
        self.threshold = float(np.percentile(errors, percentile))
        self.is_trained = True
        print(f"[✓] Autoencoder trained — anomaly threshold={self.threshold:.6f}")

    # ── Inference ─────────────────────────────────────────────────────

    def reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        """Return per-sample MSE reconstruction error."""
        recon = self.model.predict(X, verbose=0)
        return np.mean(np.square(X - recon), axis=1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return 0 (NORMAL) or 1 (ANOMALY) per sample."""
        errors = self.reconstruction_error(X)
        return (errors > self.threshold).astype(int)

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Normalised anomaly score in [0, 1]."""
        errors = self.reconstruction_error(X)
        return np.clip(errors / (self.threshold * 2), 0.0, 1.0)

    def encode(self, X: np.ndarray) -> np.ndarray:
        """Return latent encoding of X."""
        return self.encoder.predict(X, verbose=0)

    # ── Persistence ───────────────────────────────────────────────────

    def save(self, path: str = None):
        path = path or str(CHECKPOINTS_DIR / "autoencoder_final.keras")
        self.model.save(path)
        meta = {"threshold": self.threshold, "encoding_dim": self.encoding_dim}
        joblib.dump(meta, str(CHECKPOINTS_DIR / "autoencoder_meta.pkl"))

    def load(self, path: str = None):
        path = path or str(CHECKPOINTS_DIR / "autoencoder_final.keras")
        self.model = keras.models.load_model(path)
        meta = joblib.load(str(CHECKPOINTS_DIR / "autoencoder_meta.pkl"))
        self.threshold = meta["threshold"]
        self.is_trained = True
