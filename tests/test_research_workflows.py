import numpy as np
import pandas as pd
import pytest

from src.models import (
    FEATURE_COLUMNS, evaluate_packet_random_forest, evaluate_random_forest,
    foap_similarity_classify, run_open_world, run_open_world_packets,
    split_by_session, train_random_forest,
)


def labeled_flows():
    rows = []
    for environment in ("Qom", "Tehran", "Baghdad"):
        for app_index, application in enumerate(("app-a", "app-b", "app-c", "app-d")):
            for replicate in range(4):
                concurrency = 1 + replicate % 4
                bandwidth = (4.0, 25.0, 75.0)[replicate % 3]
                rows.append({
                    "application": application,
                    "environment": environment,
                    "concurrency": concurrency,
                    "bandwidth_mbps": bandwidth,
                    "session_id": f"{environment}-{application}-{replicate}",
                    "packet_count": 10 + app_index * 5 + replicate,
                    "total_bytes": 1000 + app_index * 700 + replicate,
                    "average_size": 100 + app_index * 20,
                    "inbound_packets": 5 + replicate,
                    "outbound_packets": 5,
                    "direction_ratio": 0.5,
                    "packet_size_mean": 100 + app_index * 20,
                    "packet_size_std": 10 + app_index,
                    "packet_size_min": 50,
                    "packet_size_max": 200 + app_index * 10,
                    "packet_size_q25": 80,
                    "packet_size_q50": 100 + app_index * 20,
                    "packet_size_q75": 130,
                    "iat_mean": 0.1 + app_index * 0.03,
                    "iat_std": 0.02,
                    "iat_median": 0.1,
                    "flow_duration": 1 + app_index,
                    "burst_count": 2 + app_index,
                    "burst_duration": 0.5,
                    "burst_ratio": 0.5,
                    "tcp_indicator": 1,
                    "udp_indicator": 0,
                    "quic_indicator": 0,
                    "other_protocol_indicator": 0,
                })
    return pd.DataFrame(rows)


def labeled_packets():
    rows = []
    for flow in labeled_flows().to_dict("records"):
        application_index = ord(flow["application"][-1]) - ord("a")
        for packet_index in range(3):
            rows.append({
                **flow,
                "packet_length": 70 + application_index * 30 + packet_index,
                "payload_length": 40 + application_index * 20 + packet_index,
                "iat": 0.01 * (application_index + packet_index + 1),
                "direction": 1 if packet_index % 2 else -1,
                "protocol": ("TCP", "UDP", "OTHER")[application_index % 3],
            })
    return pd.DataFrame(rows)


def test_grouped_split_and_rf_evaluate():
    frame = labeled_flows()
    train, test = split_by_session(frame, random_seed=3)
    assert set(train["session_id"]).isdisjoint(test["session_id"])
    result = evaluate_random_forest(train, test, n_estimators=20, random_seed=3)
    confusion = np.asarray(result.metrics["confusion_matrix"])
    true_positive = np.diag(confusion)
    precision = np.divide(
        true_positive, confusion.sum(axis=0),
        out=np.zeros_like(true_positive, dtype=float),
        where=confusion.sum(axis=0) != 0,
    )
    recall = np.divide(
        true_positive, confusion.sum(axis=1),
        out=np.zeros_like(true_positive, dtype=float),
        where=confusion.sum(axis=1) != 0,
    )
    f1 = np.divide(
        2 * precision * recall, precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )
    assert confusion.sum() == len(test)
    assert np.isclose(result.metrics["accuracy"], true_positive.sum() / confusion.sum())
    assert np.isclose(result.metrics["macro_f1"], f1.mean())
    assert result.metrics["test_samples"] == len(test)
    assert set(result.metrics["feature_columns"]) == set(FEATURE_COLUMNS)
    assert len(result.metrics["feature_importance"]) == len(result.metrics["feature_columns"])
    assert all(
        "permutation_score_drop" in item
        for item in result.metrics["feature_importance"]
    )


def test_open_world_run_measures_unknown_detection():
    result, metrics = run_open_world(
        labeled_flows(), ["app-d"], threshold=0.6,
        random_seed=3, n_estimators=20,
    )
    assert metrics["unseen_test_samples"] > 0
    assert 0 <= metrics["closed_world_macro_f1"] <= 1
    assert 0 <= metrics["open_world_macro_f1"] <= 1
    assert 0 <= metrics["unknown_detection_rate"] <= 1
    assert len(result.predictions) == metrics["known_test_samples"] + metrics["unseen_test_samples"]


def test_packet_classifier_scores_each_packet_without_session_leakage():
    frame = labeled_packets()
    train, test = split_by_session(frame, random_seed=3)
    assert set(train["session_id"]).isdisjoint(test["session_id"])

    result = evaluate_packet_random_forest(
        train, test, n_estimators=20, random_seed=3
    )
    assert result.metrics["analysis_unit"] == "packet"
    assert result.metrics["test_samples"] == len(test)
    assert result.metrics["feature_columns"] == [
        "packet_length", "payload_length", "iat", "direction",
        "protocol_tcp", "protocol_udp", "protocol_other",
    ]
    assert len(result.metrics["feature_importance"]) == 7
    assert sum(
        row["packets"] for row in result.metrics["packet_activity"]
    ) == len(test)
    assert result.metrics["confusion_matrix"]

    with pytest.raises(ValueError, match="share capture sessions"):
        evaluate_packet_random_forest(
            train, train, n_estimators=5, random_seed=3
        )


def test_packet_classifier_supports_rq1_three_column_comparison():
    frame = labeled_packets()
    train, test = split_by_session(frame, random_seed=3)
    selected_columns = [
        "application", "session_id",
        "packet_length", "iat", "payload_length",
    ]

    result = evaluate_packet_random_forest(
        train[selected_columns],
        test[selected_columns],
        n_estimators=20,
        random_seed=3,
    )

    assert result.metrics["feature_columns"] == [
        "packet_length", "payload_length", "iat",
    ]


def test_packet_open_world_evaluation_reports_unknown_packet_detection():
    result, metrics = run_open_world_packets(
        labeled_packets(), ["app-d"], threshold=0.6,
        random_seed=3, n_estimators=20,
    )
    assert metrics["analysis_unit"] == "packet"
    assert metrics["unseen_test_samples"] > 0
    assert metrics["test_samples"] == (
        metrics["known_test_samples"] + metrics["unseen_test_samples"]
    )
    assert 0 <= metrics["open_world_macro_f1"] <= 1
    assert len(result.predictions) == metrics["test_samples"]
    assert 0 <= metrics["mean_prediction_risk"] <= 1
    assert 0 <= metrics["high_risk_packet_share"] <= 1
    assert sum(
        row["packets"] for row in metrics["packet_risk_histogram"]
    ) == metrics["test_samples"]
    assert result.probabilities is not None


def test_existing_machine_learning_training_helpers_still_work():
    frame = labeled_flows()
    assert 0 <= train_random_forest(
        frame, n_estimators=20, random_seed=3
    ).metrics["macro_f1"] <= 1
    assert 0 <= foap_similarity_classify(
        frame, random_seed=3
    ).metrics["macro_f1"] <= 1
