import numpy as np
import pandas as pd

from src.models import (
    evaluate_random_forest, foap_similarity_classify, run_open_world,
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


def test_existing_machine_learning_training_helpers_still_work():
    frame = labeled_flows()
    assert 0 <= train_random_forest(
        frame, n_estimators=20, random_seed=3
    ).metrics["macro_f1"] <= 1
    assert 0 <= foap_similarity_classify(
        frame, random_seed=3
    ).metrics["macro_f1"] <= 1
