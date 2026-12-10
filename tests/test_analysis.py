import pandas as pd
import pytest

from src.analysis import normalize_network_columns, profile_traffic_flows
from src.models import prepare_train_test


def test_normalizes_common_network_feature_aliases():
    source = pd.DataFrame({
        " Packets ": [2, 4],
        "BYTES": [200, 500],
        "Duration_Seconds": [1.0, 2.0],
        "Mean_Inter_Arrival_Time": [0.2, 0.1],
    })

    normalized = normalize_network_columns(source)

    assert normalized["packet_count"].tolist() == [2, 4]
    assert normalized["total_bytes"].tolist() == [200, 500]
    assert normalized["flow_duration"].tolist() == [1.0, 2.0]
    assert normalized["iat_mean"].tolist() == [0.2, 0.1]


def test_profiles_unlabeled_flows_from_relative_feature_ranks():
    source = pd.DataFrame({
        "file_name": ["capture-a.pcap"] * 4,
        "packet_count": [1, 2, 3, 4],
        "total_bytes": [100, 200, 300, 400],
        "flow_duration": [1.0, 2.0, 3.0, 4.0],
        "iat_mean": [0.4, 0.3, 0.2, 0.1],
    })

    profiled, summary = profile_traffic_flows(source)

    assert "application" not in profiled
    assert profiled["formula_activity_score"].is_monotonic_increasing
    assert profiled["formula_traffic_profile"].iloc[0] == "Lower relative activity"
    assert profiled["formula_traffic_profile"].iloc[-1] == "Higher relative activity"
    assert profiled["packets_per_second"].tolist() == [1.0, 1.0, 1.0, 1.0]
    assert profiled["bytes_per_packet"].tolist() == [100.0, 100.0, 100.0, 100.0]
    assert summary["profiled_flow_count"] == 4
    assert summary["unprofiled_flow_count"] == 0
    assert summary["label_column_available"] is False
    assert summary["source_file_count"] == 1


def test_profile_requires_three_features_and_three_values_per_scored_row():
    with pytest.raises(ValueError, match="at least three numeric networking columns"):
        profile_traffic_flows(pd.DataFrame({
            "packet_count": [2],
            "total_bytes": [200],
        }))

    profiled, summary = profile_traffic_flows(pd.DataFrame({
        "packet_count": [2, 4],
        "total_bytes": [200, 500],
        "flow_duration": [1.0, None],
    }))

    assert summary["profiled_flow_count"] == 1
    assert summary["unprofiled_flow_count"] == 1
    assert pd.isna(profiled.loc[1, "formula_traffic_profile"])


def test_supervised_evaluation_requires_three_numeric_network_features():
    train = pd.DataFrame({
        "application": ["a", "b"],
        "packet_count": [2, 4],
        "total_bytes": [200, 500],
    })
    test = pd.DataFrame({
        "application": ["a"],
        "packet_count": [3],
        "total_bytes": [300],
    })

    with pytest.raises(ValueError, match="At least 3 shared numeric networking features"):
        prepare_train_test(train, test)
