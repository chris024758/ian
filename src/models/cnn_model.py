"""
1D-CNN Security Model — Session 3
Multi-scale convolutional network for local pattern detection in feature space.
Target accuracy: ~94.9%.
"""

import numpy as np

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

from src.utils.config import CHECKPOINTS_DIR, RANDOM_STATE


class CNNSecurityModel:
    """
    Parallel 1D-CNN with kernel sizes 3, 5, 7 to capture patterns at
    multiple feature-window scales, followed by global max pooling.
    """

    def __init__(self, num_classes: int = 8, dropout_rate: float = 0.3):
        if not TF_AVAILABLE:
            raise RuntimeError("TensorFlow is required for CNNSecurityModel")
        self.model_name = "CNN"
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.model = None
        self.classes_: list = []
        self.is_trained = False
        self.history: dict = {}
        tf.random.set_seed(RANDOM_STATE)

    def build(self, input_dim: int) -> keras.Model:
        inputs = keras.Input(shape=(input_dim, 1), name="feature_seq")

        # Parallel convolutional branches
        branches = []
        for k in (3, 5, 7):
            x = layers.Conv1D(64, kernel_size=k, activation="relu",
                              padding="same")(inputs)
            x = layers.BatchNormalization()(x)
            x = layers.Conv1D(32, kernel_size=k, activation="relu",
                              padding="same")(x)
            x = layers.GlobalMaxPooling1D()(x)
            branches.append(x)

        merged = layers.Concatenate()(branches)
        x = layers.Dense(256, activation="relu")(merged)
        x = layers.Dropout(self.dropout_rate)(x)
        x = layers.Dense(128, activation="relu")(x)
        x = layers.Dropout(self.dropout_rate)(x)
        outputs = layers.Dense(self.num_classes, activation="softmax")(x)

        self.model = keras.Model(inputs, outputs, name="Antigravity_CNN")
        self.model.compile(
            optimizer=keras.optimizers.Adam(1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return self.model

    def _reshape(self, X):
        return X.reshape(X.shape[0], X.shape[1], 1)

    def train(self, X_train, y_train, X_val, y_val,
              epochs: int = 50, batch_size: int = 64):
        if self.model is None:
            self.build(X_train.shape[1])

        callbacks = [
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                          restore_best_weights=True),
            keras.callbacks.ModelCheckpoint(
                str(CHECKPOINTS_DIR / "cnn_best.keras"),
                monitor="val_accuracy", save_best_only=True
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
        print(f"[✓] CNN trained — best val_acc: {max(hist.history.get('val_accuracy', [0])):.4f}")

    def predict(self, X):
        return np.argmax(self.model.predict(self._reshape(X), verbose=0), axis=1)

    def predict_proba(self, X):
        return self.model.predict(self._reshape(X), verbose=0)

    def save(self, path=None):
        path = path or str(CHECKPOINTS_DIR / "cnn_final.keras")
        self.model.save(path)

    def load(self, path=None):
        path = path or str(CHECKPOINTS_DIR / "cnn_final.keras")
        self.model = keras.models.load_model(path)
        self.is_trained = True
