from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "packet_count", "total_bytes", "average_size", "inbound_packets",
    "outbound_packets", "direction_ratio", "packet_size_mean",
    "packet_size_std", "packet_size_min", "packet_size_max",
    "packet_size_q25", "packet_size_q50", "packet_size_q75",
    "iat_mean", "iat_std", "iat_median", "flow_duration",
    "burst_count", "burst_duration", "burst_ratio", "tcp_indicator",
    "udp_indicator", "quic_indicator", "other_protocol_indicator",
]
MINIMUM_NETWORK_FEATURES = 3


@dataclass
class TrainingResult:
    model_name: str
    model: Any
    scaler: StandardScaler | None
    metrics: dict
    predictions: np.ndarray
    probabilities: np.ndarray | None
    train_time: float
    peak_memory_mb: float
    inference_time_ms: float
    classes: list


def _permutation_feature_importance(
    model: RandomForestClassifier,
    test_features: np.ndarray,
    feature_columns: list[str],
    score_features,
    random_seed: int,
    repeats: int = 3,
) -> list[dict]:
    """Measure each feature's held-out score change while keeping all features in the model."""
    baseline_score = float(score_features(test_features))
    random = np.random.default_rng(random_seed)
    rows = []
    for column_index, column in enumerate(feature_columns):
        scores = []
        for _ in range(repeats):
            shuffled = test_features.copy()
            shuffled[:, column_index] = random.permutation(
                shuffled[:, column_index]
            )
            scores.append(float(score_features(shuffled)))
        rows.append({
            "feature": column,
            "permutation_score_drop": baseline_score - float(np.mean(scores)),
            "permutation_score_std": float(np.std(scores)),
            "impurity_importance": float(model.feature_importances_[column_index]),
        })
    return sorted(
        rows,
        key=lambda row: row["permutation_score_drop"],
        reverse=True,
    )


def prepare_supervised_frame(df: pd.DataFrame, label_column: str = "application",
                             session_column: str = "session_id",
                             test_size: float = 0.25, random_seed: int = 42):
    if df.empty:
        raise ValueError("No extracted flows are available.")
    df = df.copy()
    if label_column not in df.columns:
        for candidate in ("label", "class", "target"):
            if candidate in df.columns:
                df[label_column] = df[candidate].astype(str)
                break
    if label_column not in df.columns:
        raise ValueError(f"Label column '{label_column}' is not available.")
    df = df[df[label_column].notna()]
    df[label_column] = df[label_column].astype(str)
    counts = df[label_column].value_counts()
    usable = counts[counts >= 2].index
    df = df[df[label_column].isin(usable)].copy()
    if df[label_column].nunique() < 2:
        raise ValueError("At least two classes with at least two flows are required.")

    train_df, test_df = split_by_session(
        df, test_size=test_size, random_seed=random_seed,
        label_column=label_column, require_all_classes=True,
    )
    combined = pd.concat([train_df, test_df], ignore_index=True)
    columns = []
    for column in FEATURE_COLUMNS:
        if column not in combined:
            continue
        values = pd.to_numeric(combined[column], errors="coerce")
        if values.replace([np.inf, -np.inf], np.nan).notna().any():
            columns.append(column)
    if len(columns) < MINIMUM_NETWORK_FEATURES:
        raise ValueError(
            f"At least {MINIMUM_NETWORK_FEATURES} numeric networking features are required."
        )
    X = combined[columns].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    train_mask = pd.Series(
        [True] * len(train_df) + [False] * len(test_df), index=combined.index
    )
    test_mask = ~train_mask
    X = X.fillna(X.loc[train_mask].median().fillna(0))
    y = combined[label_column].astype(str)
    return X, y, train_mask, test_mask, columns


def split_by_session(df: pd.DataFrame, test_size: float = 0.25,
                     random_seed: int = 42, label_column: str = "application",
                     session_column: str = "session_id",
                     require_all_classes: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = df[df[label_column].notna()].copy()
    if data.empty:
        raise ValueError("No rows have a usable ground-truth label.")
    data[label_column] = data[label_column].astype(str)
    if session_column in data.columns:
        groups = data[session_column].fillna("").astype(str)
        groups = groups.where(groups.ne(""), data.index.astype(str))
    else:
        groups = pd.Series(data.index.astype(str), index=data.index)
    if groups.nunique() < 2:
        raise ValueError("At least two distinct capture sessions are required for a leakage-safe split.")

    splitter = GroupShuffleSplit(
        n_splits=40, test_size=test_size, random_state=random_seed
    )
    labels = set(data[label_column])
    for train_idx, test_idx in splitter.split(data, data[label_column], groups):
        train_df = data.iloc[train_idx]
        test_df = data.iloc[test_idx]
        if train_df.empty or test_df.empty or train_df[label_column].nunique() < 2:
            continue
        if require_all_classes and set(train_df[label_column]) != labels:
            continue
        return train_df, test_df
    raise ValueError(
        "Could not create a session-disjoint split with sufficient class coverage. "
        "Add more labeled capture sessions per class or adjust the experiment grouping."
    )


def prepare_train_test(train_df: pd.DataFrame, test_df: pd.DataFrame,
                       label_column: str = "application"):
    train_df = train_df[train_df[label_column].notna()].copy()
    test_df = test_df[test_df[label_column].notna()].copy()
    columns = []
    for column in FEATURE_COLUMNS:
        if column not in train_df or column not in test_df:
            continue
        train_values = pd.to_numeric(train_df[column], errors="coerce")
        test_values = pd.to_numeric(test_df[column], errors="coerce")
        train_has_values = train_values.replace([np.inf, -np.inf], np.nan).notna().any()
        test_has_values = test_values.replace([np.inf, -np.inf], np.nan).notna().any()
        if train_has_values and test_has_values:
            columns.append(column)
    if len(columns) < MINIMUM_NETWORK_FEATURES:
        raise ValueError(
            f"At least {MINIMUM_NETWORK_FEATURES} shared numeric networking features are required."
        )
    if train_df[label_column].nunique() < 2:
        raise ValueError("Training data must contain at least two known classes.")
    X_train = train_df[columns].apply(pd.to_numeric, errors="coerce")
    X_test = test_df[columns].apply(pd.to_numeric, errors="coerce")
    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_test = X_test.replace([np.inf, -np.inf], np.nan)
    medians = X_train.median().fillna(0)
    X_train = X_train.fillna(medians)
    X_test = X_test.fillna(medians)
    return (
        X_train, X_test,
        train_df[label_column].astype(str),
        test_df[label_column].astype(str),
        columns,
    )


def evaluate_random_forest(train_df: pd.DataFrame, test_df: pd.DataFrame,
                           n_estimators: int = 300, random_seed: int = 42,
                           label_column: str = "application") -> TrainingResult:
    X_train, X_test, y_train, y_test, feature_columns = prepare_train_test(
        train_df, test_df, label_column
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    model = RandomForestClassifier(
        n_estimators=n_estimators, random_state=random_seed,
        class_weight="balanced", n_jobs=-1,
    )
    tracemalloc.start()
    start = time.perf_counter()
    try:
        model.fit(X_train, y_train)
        train_time = time.perf_counter() - start
        _, peak_memory = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    training_predictions = model.predict(X_train)
    start = time.perf_counter()
    predictions = model.predict(X_test)
    inference_ms = (time.perf_counter() - start) * 1000 / max(len(X_test), 1)
    labels = sorted(set(y_test) | set(predictions))
    def score_features(features):
        return f1_score(
            y_test, model.predict(features), average="macro", zero_division=0
        )

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_precision": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=labels).tolist(),
        "class_labels": labels,
        "training_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "training_macro_f1": float(f1_score(
            y_train, training_predictions, average="macro", zero_division=0
        )),
        "training_seconds": train_time,
        "peak_training_memory_mb": peak_memory / (1024 * 1024),
        "inference_ms_per_flow": inference_ms,
        "feature_columns": feature_columns,
        "feature_importance": _permutation_feature_importance(
            model, X_test, feature_columns, score_features, random_seed
        ),
    }
    return TrainingResult(
        "Random Forest", model, scaler, metrics, predictions,
        model.predict_proba(X_test), train_time, 0.0, inference_ms,
        list(model.classes_),
    )


def prepare_packet_train_test(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    label_column: str = "application",
):
    train_df = train_df[train_df[label_column].notna()].copy()
    test_df = test_df[test_df[label_column].notna()].copy()
    if train_df.empty or test_df.empty:
        raise ValueError("Packet-level training and test rows must both have labels.")
    if train_df[label_column].astype(str).nunique() < 2:
        raise ValueError("Packet-level training data must contain at least two classes.")

    def session_groups(frame):
        if "session_id" in frame:
            groups = frame["session_id"].fillna("").astype(str)
        elif "file_name" in frame:
            groups = pd.Series("", index=frame.index, dtype="object")
        else:
            raise ValueError(
                "Packet-level evaluation requires capture session or source-file identifiers."
            )
        if "file_name" in frame:
            groups = groups.where(
                groups.str.strip().ne(""),
                frame["file_name"].fillna("").astype(str),
            )
        if groups.str.strip().eq("").any():
            raise ValueError(
                "Every packet must have a capture session or source-file identifier "
                "to prevent train/test leakage."
            )
        return set(groups)

    overlapping_sessions = session_groups(train_df) & session_groups(test_df)
    if overlapping_sessions:
        raise ValueError(
            "Packet-level train and test data share capture sessions; split by session "
            "before evaluating packets."
        )

    numeric_columns = ("packet_length", "payload_length", "iat", "direction")
    feature_columns = []
    train_features = pd.DataFrame(index=train_df.index)
    test_features = pd.DataFrame(index=test_df.index)
    for column in numeric_columns:
        if column not in train_df or column not in test_df:
            continue
        train_values = pd.to_numeric(train_df[column], errors="coerce")
        test_values = pd.to_numeric(test_df[column], errors="coerce")
        train_values = train_values.where(np.isfinite(train_values))
        test_values = test_values.where(np.isfinite(test_values))
        if train_values.notna().any() and test_values.notna().any():
            train_features[column] = train_values
            test_features[column] = test_values
            feature_columns.append(column)

    protocol_values = ("TCP", "UDP", "OTHER")
    if "protocol" in train_df and "protocol" in test_df:
        train_protocols = train_df["protocol"].fillna("OTHER").astype(str).str.upper()
        test_protocols = test_df["protocol"].fillna("OTHER").astype(str).str.upper()
        for protocol in protocol_values:
            column = f"protocol_{protocol.lower()}"
            train_features[column] = (train_protocols == protocol).astype(float)
            test_features[column] = (test_protocols == protocol).astype(float)
            feature_columns.append(column)

    if len(feature_columns) < MINIMUM_NETWORK_FEATURES:
        raise ValueError(
            f"Packet analysis needs at least {MINIMUM_NETWORK_FEATURES} available "
            "numeric packet-size, payload, timing, direction, or protocol features."
        )

    medians = train_features.median().fillna(0)
    train_features = train_features.replace([np.inf, -np.inf], np.nan).fillna(medians)
    test_features = test_features.replace([np.inf, -np.inf], np.nan).fillna(medians)
    return (
        train_features,
        test_features,
        train_df[label_column].astype(str),
        test_df[label_column].astype(str),
        feature_columns,
    )


def _summarize_packet_activity(
    packet_df: pd.DataFrame,
    label_column: str = "application",
) -> list[dict]:
    activity = packet_df.copy()
    for column, source in (
        ("_packet_length", "packet_length"),
        ("_payload_length", "payload_length"),
        ("_iat", "iat"),
        ("_direction", "direction"),
    ):
        activity[column] = (
            pd.to_numeric(activity[source], errors="coerce")
            if source in activity
            else pd.Series(np.nan, index=activity.index)
        )
    activity["_protocol"] = (
        activity["protocol"].fillna("OTHER").astype(str).str.upper()
        if "protocol" in activity
        else pd.Series("OTHER", index=activity.index)
    )
    summaries = []
    for label, rows in activity.groupby(label_column, dropna=False):
        packet_count = len(rows)
        summaries.append({
            "application": str(label),
            "packets": int(packet_count),
            "mean_packet_length_bytes": (
                float(rows["_packet_length"].mean())
                if rows["_packet_length"].notna().any()
                else None
            ),
            "mean_payload_length_bytes": (
                float(rows["_payload_length"].mean())
                if rows["_payload_length"].notna().any()
                else None
            ),
            "mean_interarrival_seconds": (
                float(rows["_iat"].mean())
                if rows["_iat"].notna().any()
                else None
            ),
            "outbound_packet_share": float(
                rows["_direction"].eq(1).sum() / packet_count
            ),
            "inbound_packet_share": float(
                rows["_direction"].eq(-1).sum() / packet_count
            ),
            "tcp_packet_share": float(rows["_protocol"].eq("TCP").sum() / packet_count),
            "udp_packet_share": float(rows["_protocol"].eq("UDP").sum() / packet_count),
            "other_packet_share": float(rows["_protocol"].eq("OTHER").sum() / packet_count),
        })
    return summaries


def evaluate_packet_random_forest(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    n_estimators: int = 300,
    random_seed: int = 42,
    label_column: str = "application",
) -> TrainingResult:
    X_train, X_test, y_train, y_test, feature_columns = prepare_packet_train_test(
        train_df, test_df, label_column
    )
    scaler = StandardScaler()
    train_x = scaler.fit_transform(X_train)
    test_x = scaler.transform(X_test)
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_seed,
        class_weight="balanced",
        n_jobs=-1,
    )
    start = time.perf_counter()
    model.fit(train_x, y_train)
    training_predictions = model.predict(train_x)
    train_time = time.perf_counter() - start
    start = time.perf_counter()
    predictions = model.predict(test_x)
    inference_ms = (time.perf_counter() - start) * 1000 / max(len(test_x), 1)
    labels = sorted(set(y_test) | set(predictions))

    def score_features(features):
        return f1_score(
            y_test, model.predict(features), average="macro", zero_division=0
        )

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_precision": float(precision_score(
            y_test, predictions, average="macro", zero_division=0
        )),
        "macro_recall": float(recall_score(
            y_test, predictions, average="macro", zero_division=0
        )),
        "macro_f1": float(f1_score(
            y_test, predictions, average="macro", zero_division=0
        )),
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=labels
        ).tolist(),
        "class_labels": labels,
        "training_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "training_macro_f1": float(f1_score(
            y_train, training_predictions, average="macro", zero_division=0
        )),
        "training_seconds": train_time,
        "inference_ms_per_packet": inference_ms,
        "analysis_unit": "packet",
        "feature_columns": feature_columns,
        "packet_activity": _summarize_packet_activity(test_df, label_column),
        "feature_importance": _permutation_feature_importance(
            model, test_x, feature_columns, score_features, random_seed
        ),
    }
    return TrainingResult(
        "Random Forest (packet-level)",
        model,
        scaler,
        metrics,
        predictions,
        model.predict_proba(test_x),
        train_time,
        0.0,
        inference_ms,
        list(model.classes_),
    )


def run_open_world_packets(
    packet_df: pd.DataFrame,
    held_out_classes: list[str],
    threshold: float = 0.6,
    random_seed: int = 42,
    n_estimators: int = 300,
) -> tuple[TrainingResult, dict]:
    data = packet_df[packet_df["application"].notna()].copy()
    data["application"] = data["application"].astype(str)
    held_out_classes = [str(value) for value in held_out_classes]
    if not held_out_classes:
        raise ValueError("Select at least one held-out application class.")
    known = data[~data["application"].isin(held_out_classes)]
    unknown = data[data["application"].isin(held_out_classes)]
    if known.empty or unknown.empty:
        raise ValueError(
            "Selected held-out classes must exist in the labeled packet rows."
        )
    train_df, known_test = split_by_session(
        known, random_seed=random_seed, label_column="application",
        require_all_classes=True,
    )
    if "session_id" in train_df and "session_id" in known_test:
        held_out_sessions = set(
            known_test["session_id"].dropna().astype(str)
        )
        unknown_sessions = set(
            unknown["session_id"].dropna().astype(str)
        )
        train_df = train_df[
            ~train_df["session_id"].astype(str).isin(
                held_out_sessions | unknown_sessions
            )
        ]
    if train_df.empty or train_df["application"].nunique() < 2:
        raise ValueError("Held-out sessions leave too few known packet training rows.")
    test_df = pd.concat([known_test, unknown], ignore_index=True)
    X_train, X_test, y_train, y_test, feature_columns = prepare_packet_train_test(
        train_df, test_df
    )
    scaler = StandardScaler()
    train_x = scaler.fit_transform(X_train)
    test_x = scaler.transform(X_test)
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_seed,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(train_x, y_train)
    probabilities = model.predict_proba(test_x)
    best_indices = probabilities.argmax(axis=1)
    best_scores = probabilities.max(axis=1)
    predictions = np.array(model.classes_)[best_indices].astype(object)
    known_mask = ~np.isin(y_test.to_numpy(), held_out_classes)
    closed_world_f1 = f1_score(
        y_test.to_numpy()[known_mask],
        predictions[known_mask],
        average="macro",
        zero_division=0,
    ) if known_mask.any() else 0.0
    predictions[best_scores < threshold] = "<UNKNOWN>"
    truth = y_test.to_numpy(dtype=object)
    truth[np.isin(truth, held_out_classes)] = "<UNKNOWN>"
    labels = sorted(set(truth) | set(predictions))
    unseen_mask = ~known_mask
    risk_scores = np.clip(1.0 - best_scores, 0.0, 1.0)
    risk_edges = np.linspace(0.0, 1.0, 11)
    risk_counts, _ = np.histogram(risk_scores, bins=risk_edges)
    risk_histogram = [
        {
            "risk_interval": f"{left:.1f}–{right:.1f}",
            "packets": int(count),
        }
        for left, right, count in zip(
            risk_edges[:-1], risk_edges[1:], risk_counts
        )
    ]
    risk_by_prediction = []
    for predicted_label in sorted(set(predictions.astype(str))):
        prediction_mask = predictions.astype(str) == predicted_label
        risk_by_prediction.append({
            "predicted_label": predicted_label,
            "packets": int(prediction_mask.sum()),
            "mean_confidence": float(best_scores[prediction_mask].mean()),
            "mean_risk": float(risk_scores[prediction_mask].mean()),
            "high_risk_packet_share": float(
                np.mean(risk_scores[prediction_mask] > 1.0 - threshold)
            ),
        })
    metrics = {
        "closed_world_macro_f1": float(closed_world_f1),
        "open_world_macro_f1": float(f1_score(
            truth, predictions, average="macro", zero_division=0
        )),
        "unknown_detection_rate": float(np.mean(
            predictions[unseen_mask] == "<UNKNOWN>"
        )) if unseen_mask.any() else 0.0,
        "false_positive_rate_unseen": float(np.mean(
            predictions[known_mask] == "<UNKNOWN>"
        )) if known_mask.any() else 0.0,
        "threshold": float(threshold),
        "held_out_classes": held_out_classes,
        "training_samples": int(len(y_train)),
        "known_test_samples": int(known_mask.sum()),
        "unseen_test_samples": int(unseen_mask.sum()),
        "test_samples": int(len(y_test)),
        "mean_prediction_risk": float(risk_scores.mean()),
        "high_risk_packet_share": float(
            np.mean(risk_scores > 1.0 - threshold)
        ),
        "risk_rejection_cutoff": float(1.0 - threshold),
        "packet_risk_histogram": risk_histogram,
        "packet_risk_by_prediction": risk_by_prediction,
        "confusion_matrix": confusion_matrix(
            truth, predictions, labels=labels
        ).tolist(),
        "class_labels": labels,
        "analysis_unit": "packet",
        "feature_columns": feature_columns,
        "packet_activity": _summarize_packet_activity(test_df),
    }

    def score_features(features):
        feature_probabilities = model.predict_proba(features)
        feature_indices = feature_probabilities.argmax(axis=1)
        feature_scores = feature_probabilities.max(axis=1)
        feature_predictions = np.array(model.classes_)[feature_indices].astype(object)
        feature_predictions[feature_scores < threshold] = "<UNKNOWN>"
        return f1_score(
            truth, feature_predictions, average="macro", zero_division=0
        )

    metrics["feature_importance"] = _permutation_feature_importance(
        model, test_x, feature_columns, score_features, random_seed
    )
    result = TrainingResult(
        "Random Forest (packet-level open-set threshold)",
        model,
        scaler,
        metrics,
        predictions,
        probabilities,
        0.0,
        0.0,
        0.0,
        list(model.classes_),
    )
    return result, metrics


def run_open_world(df: pd.DataFrame, held_out_classes: list[str],
                   threshold: float = 0.6, random_seed: int = 42,
                   n_estimators: int = 300) -> tuple[TrainingResult, dict]:
    data = df[df["application"].notna()].copy()
    data["application"] = data["application"].astype(str)
    held_out_classes = [str(value) for value in held_out_classes]
    if not held_out_classes:
        raise ValueError("Select at least one held-out application class.")
    known = data[~data["application"].isin(held_out_classes)]
    unknown = data[data["application"].isin(held_out_classes)]
    if known.empty or unknown.empty:
        raise ValueError("Selected held-out classes must exist and leave known classes for training.")
    train_df, known_test = split_by_session(
        known, random_seed=random_seed, label_column="application",
        require_all_classes=True,
    )
    if "session_id" in train_df and "session_id" in known_test:
        known_test_sessions = set(known_test["session_id"].dropna().astype(str))
        unknown_sessions = set(unknown["session_id"].dropna().astype(str)) if "session_id" in unknown else set()
        train_df = train_df[
            ~train_df["session_id"].astype(str).isin(known_test_sessions | unknown_sessions)
        ]
    if train_df.empty or train_df["application"].nunique() < 2:
        raise ValueError("Held-out sessions leave too few known training classes.")
    if "session_id" in train_df and "session_id" in known_test and not set(
        train_df["session_id"].dropna().astype(str)
    ).isdisjoint(set(known_test["session_id"].dropna().astype(str))):
        raise ValueError("Training and known-test sessions overlap.")
    test_df = pd.concat([known_test, unknown], ignore_index=True)
    X_train, X_test, y_train, y_test, feature_columns = prepare_train_test(
        train_df, test_df, "application"
    )
    scaler = StandardScaler()
    train_x = scaler.fit_transform(X_train)
    test_x = scaler.transform(X_test)
    model = RandomForestClassifier(
        n_estimators=n_estimators, random_state=random_seed,
        class_weight="balanced", n_jobs=-1,
    )
    model.fit(train_x, y_train)
    probabilities = model.predict_proba(test_x)
    best_indices = probabilities.argmax(axis=1)
    best_scores = probabilities.max(axis=1)
    predicted = np.array(model.classes_)[best_indices].astype(object)
    known_mask = ~np.isin(y_test.to_numpy(), held_out_classes)
    closed_world_f1 = f1_score(
        y_test.to_numpy()[known_mask],
        predicted[known_mask],
        average="macro",
        zero_division=0,
    ) if known_mask.any() else 0.0
    predicted[best_scores < threshold] = "<UNKNOWN>"
    truth = y_test.to_numpy(dtype=object)
    truth[np.isin(truth, held_out_classes)] = "<UNKNOWN>"
    labels = sorted(set(truth) | set(predicted))
    unseen_mask = ~known_mask
    metrics = {
        "closed_world_macro_f1": float(closed_world_f1),
        "open_world_macro_f1": float(f1_score(truth, predicted, average="macro", zero_division=0)),
        "unknown_detection_rate": float(np.mean(predicted[unseen_mask] == "<UNKNOWN>")) if unseen_mask.any() else 0.0,
        "false_positive_rate_unseen": float(np.mean(predicted[known_mask] == "<UNKNOWN>")) if known_mask.any() else 0.0,
        "threshold": float(threshold),
        "held_out_classes": held_out_classes,
        "training_samples": int(len(train_df)),
        "known_test_samples": int(len(known_test)),
        "unseen_test_samples": int(len(unknown)),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=labels).tolist(),
        "class_labels": labels,
    }
    truth = y_test.to_numpy(dtype=object)
    truth[np.isin(truth, held_out_classes)] = "<UNKNOWN>"

    def score_features(features):
        probabilities = model.predict_proba(features)
        best_indices = probabilities.argmax(axis=1)
        best_scores = probabilities.max(axis=1)
        predicted_features = np.array(model.classes_)[best_indices].astype(object)
        predicted_features[best_scores < threshold] = "<UNKNOWN>"
        return f1_score(
            truth, predicted_features, average="macro", zero_division=0
        )

    metrics["feature_columns"] = feature_columns
    metrics["feature_importance"] = _permutation_feature_importance(
        model, test_x, feature_columns, score_features, random_seed
    )
    result = TrainingResult(
        "Random Forest (open-set threshold)", model, scaler, metrics,
        predicted, probabilities, 0.0, 0.0, 0.0, list(model.classes_),
    )
    return result, metrics


def train_random_forest(df: pd.DataFrame, n_estimators: int = 300,
                        max_depth: int | None = None, random_seed: int = 42,
                        label_column: str = "application") -> TrainingResult:
    X, y, train_mask, test_mask, columns = prepare_supervised_frame(
        df, label_column=label_column, random_seed=random_seed
    )
    X_train = X.loc[train_mask].replace([np.inf, -np.inf], np.nan).fillna(0)
    X_test = X.loc[test_mask].replace([np.inf, -np.inf], np.nan).fillna(0)
    y_train = y.loc[train_mask]
    y_test = y.loc[test_mask]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    tracemalloc.start()
    start = time.perf_counter()
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_seed,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(X_train_scaled, y_train)
    train_time = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    start = time.perf_counter()
    predictions = model.predict(X_test_scaled)
    inference_time = (time.perf_counter() - start) * 1000 / max(len(X_test_scaled), 1)
    probabilities = model.predict_proba(X_test_scaled)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_precision": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=sorted(set(y_test) | set(predictions))
        ).tolist(),
        "class_labels": sorted(set(y_test) | set(predictions)),
        "training_samples": int(len(X_train_scaled)),
        "test_samples": int(len(X_test_scaled)),
    }
    return TrainingResult(
        "Random Forest", model, scaler, metrics, predictions,
        probabilities, train_time, peak / (1024 * 1024),
        inference_time, list(model.classes_),
    )


def foap_similarity_classify(df: pd.DataFrame, random_seed: int = 42,
                             similarity_threshold: float = 0.75,
                             label_column: str = "application") -> TrainingResult:
    X, y, train_mask, test_mask, columns = prepare_supervised_frame(
        df, label_column=label_column, random_seed=random_seed
    )
    X_train = X.loc[train_mask].fillna(0)
    X_test = X.loc[test_mask].fillna(0)
    y_train = y.loc[train_mask]
    y_test = y.loc[test_mask]
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(X_train)
    test_scaled = scaler.transform(X_test)
    clusters: dict[str, np.ndarray] = {}
    for label in sorted(y_train.unique()):
        clusters[str(label)] = train_scaled[y_train.astype(str).to_numpy() == str(label)].mean(axis=0)

    predictions = []
    probabilities = []
    start = time.perf_counter()
    for row in test_scaled:
        similarities = {}
        norm = np.linalg.norm(row)
        for label, centroid in clusters.items():
            denominator = norm * np.linalg.norm(centroid)
            similarity = float(np.dot(row, centroid) / denominator) if denominator else 0.0
            similarities[label] = max(0.0, (similarity + 1.0) / 2.0)
        best_label = max(similarities, key=similarities.get)
        best_score = similarities[best_label]
        if best_score < similarity_threshold:
            best_label = "<UNKNOWN>"
        predictions.append(best_label)
        probabilities.append([similarities.get(c, 0.0) for c in sorted(clusters)])
    inference_time = (time.perf_counter() - start) * 1000 / max(len(test_scaled), 1)

    known_mask = np.array(predictions) != "<UNKNOWN>"
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)) if len(predictions) else 0.0,
        "macro_precision": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        "unknown_rejection_rate": float(np.mean(~known_mask)),
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=sorted(set(y_test) | set(predictions))
        ).tolist(),
        "class_labels": sorted(set(y_test) | set(predictions)),
        "training_samples": int(len(train_scaled)),
        "test_samples": int(len(test_scaled)),
    }
    return TrainingResult(
        "FOAP-inspired", None, scaler, metrics, np.array(predictions),
        np.array(probabilities) if probabilities else None, 0.0, 0.0,
        inference_time, sorted(clusters),
    )
