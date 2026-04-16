"""
LSTM Security Model — Session 3
Bidirectional LSTM with attention mechanism for sequential feature analysis.
Target accuracy: ~93.2%.
"""

import numpy as np
from pathlib import Path

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

from src.utils.config import (
    LSTM_UNITS, LSTM_DROPOUT, LSTM_EPOCHS, LSTM_BATCH_SIZE,
    LSTM_SEQUENCE_LENGTH, CHECKPOINTS_DIR, RANDOM_STATE
)


class LSTMSecurityModel:
    """
    Bidirectional LSTM with additive attention for vulnerability detection.
    Converts the flat feature vector into a pseudo-sequence by treating
    each feature as one temporal step (shape: [batch, n_features, 1]).
    """

    def __init__(self, num_classes: int = 8,
                 units: int = LSTM_UNITS,
                 dropout_rate: float = LSTM_DROPOUT):
        if not TF_AVAILABLE:
            raise RuntimeError("TensorFlow is required for LSTMSecurityModel")
        self.model_name = "LSTM"
        self.num_classes = num_classes
        self.units = units
        self.dropout_rate = dropout_rate
        self.model = None
        self.classes_: list = []
        self.is_trained = False
        self.history: dict = {}
        tf.random.set_seed(RANDOM_STATE)

    def build(self, input_dim: int) -> keras.Model:
        """Construct the BiLSTM + attention architecture."""
        inputs = keras.Input(shape=(input_dim, 1), name="feature_sequence")

        # First BiLSTM
        x = layers.Bidirectional(
            layers.LSTM(self.units, return_sequences=True, dropout=self.dropout_rate),
            name="bilstm_1"
        )(inputs)

        # Second BiLSTM
        x = layers.Bidirectional(
            layers.LSTM(self.units // 2, return_sequences=True, dropout=self.dropout_rate),
            name="bilstm_2"
        )(x)

        # Additive attention
        attn = layers.Dense(1, activation="tanh")(x)
        attn = layers.Flatten()(attn)
        attn = layers.Activation("softmax", name="attention_weights")(attn)
        attn = layers.RepeatVector(self.units)(attn)
        attn = layers.Permute([2, 1])(attn)
        x = layers.multiply([x[:, :, : self.units], attn], name="attended")

        # Aggregate
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dense(128, activation="relu")(x)
        x = layers.Dropout(self.dropout_rate)(x)
        x = layers.Dense(64, activation="relu")(x)
        x = layers.Dropout(self.dropout_rate)(x)
        outputs = layers.Dense(self.num_classes, activation="softmax", name="output")(x)

        model = keras.Model(inputs, outputs, name="Antigravity_LSTM")
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        self.model = model
        return model

    def _reshape(self, X: np.ndarray) -> np.ndarray:
        """Reshape (batch, features) → (batch, features, 1) for LSTM."""
        return X.reshape(X.shape[0], X.shape[1], 1)

    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray, y_val: np.ndarray,
              epochs: int = LSTM_EPOCHS,
              batch_size: int = LSTM_BATCH_SIZE):
        if self.model is None:
            self.build(X_train.shape[1])

        ckpt_path = str(CHECKPOINTS_DIR / "lstm_best.keras")
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=10, restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6
            ),
            keras.callbacks.ModelCheckpoint(
                ckpt_path, monitor="val_accuracy", save_best_only=True
            ),
        ]

        hist = self.model.fit(
            self._reshape(X_train), y_train,
            validation_data=(self._reshape(X_val), y_val),
            epochs=epochs, batch_size=batch_size,
            callbacks=callbacks, verbose=1,
        )
        self.history = hist.history
        self.is_trained = True
        print(f"[✓] LSTM trained — best val_acc: {max(hist.history.get('val_accuracy', [0])):.4f}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.model.predict(self._reshape(X), verbose=0)
        return np.argmax(proba, axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(self._reshape(X), verbose=0)

    def save(self, path: str = None):
        path = path or str(CHECKPOINTS_DIR / "lstm_final.keras")
        self.model.save(path)
        print(f"[✓] LSTM saved → {path}")

    def load(self, path: str = None):
        path = path or str(CHECKPOINTS_DIR / "lstm_final.keras")
        self.model = keras.models.load_model(path)
        self.is_trained = True
