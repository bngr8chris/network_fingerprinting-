from __future__ import annotations

from dataclasses import dataclass
import json

import numpy as np
import pandas as pd


@dataclass
class CNNResult:
    history: dict
    predictions: np.ndarray | None
    metrics: dict
    model_path: str | None


def train_cnn(df: pd.DataFrame, epochs: int = 10, batch_size: int = 32,
              random_seed: int = 42) -> CNNResult:
    try:
        import tensorflow as tf
        from sklearn.preprocessing import LabelEncoder
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    except ImportError as exc:
        raise RuntimeError("TensorFlow is not installed.") from exc

    if df.empty or "sequence" not in df.columns:
        raise ValueError("Sequence data is not available.")
    df = df[df["application"].notna()].copy()
    if df["application"].nunique() < 2:
        raise ValueError("At least two application classes are required.")

    sequences = []
    for value in df["sequence"]:
        if isinstance(value, str):
            value = json.loads(value)
        sizes = np.array(value.get("signed_sizes", []), dtype=float)
        iat = np.array(value.get("normalized_iat", []), dtype=float)
        sequences.append(np.column_stack([sizes, iat]))
    X = np.array(sequences, dtype=np.float32)
    if X.ndim != 3 or X.shape[1] != 64:
        raise ValueError("CNN requires 64 packet sequence positions.")
    encoder = LabelEncoder()
    y = encoder.fit_transform(df["application"].astype(str))
    if len(np.unique(y)) < 2:
        raise ValueError("At least two application classes are required.")

    tf.keras.utils.set_random_seed(random_seed)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_seed, stratify=y
    )
    inputs = tf.keras.layers.Input(shape=(64, 2))
    x = tf.keras.layers.Conv1D(32, 5, padding="same")(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.Conv1D(64, 5, padding="same")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.Conv1D(128, 3, padding="same")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(len(encoder.classes_), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    history = model.fit(
        X_train, y_train, validation_split=0.2,
        epochs=epochs, batch_size=batch_size, verbose=0,
    )
    predictions = np.argmax(model.predict(X_test, verbose=0), axis=1)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_precision": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        "training_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
    }
    return CNNResult(
        history={k: [float(v) for v in values] for k, values in history.history.items()},
        predictions=predictions,
        metrics=metrics,
        model_path=None,
    )
