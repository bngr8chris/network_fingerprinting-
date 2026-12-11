import pandas as pd
import pytest

from src.analysis import (
    build_rq3_packet_comparison,
    choose_packet_size_comparison_column,
    normalize_network_columns,
    per_class_f1_scores,
    profile_traffic_flows,
    rank_packet_columns,
    summarize_packet_timing,
)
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


def test_packet_size_comparison_chooses_reproducible_available_column():
    packets = pd.DataFrame({
        "packet_length": [100, 200],
        "payload_length": [50, 150],
        "frame_length": [110, 210],
    })

    selected = choose_packet_size_comparison_column(packets, random_seed=17)

    assert selected in {"payload_length", "frame_length"}
    assert selected == choose_packet_size_comparison_column(
        packets, random_seed=17
    )
    assert choose_packet_size_comparison_column(
        packets[["packet_length"]], random_seed=17
    ) is None


def test_packet_column_ranks_are_descending_and_ties_share_the_minimum_rank():
    packets = pd.DataFrame({
        "packet_length": [150, 150, 120, 80],
        "payload_length": [90, 60, 90, 30],
    })

    ranked = rank_packet_columns(packets, ("packet_length", "payload_length"))

    assert ranked["packet_length_rank_desc"].tolist() == [1, 1, 3, 4]
    assert ranked["payload_length_rank_desc"].tolist() == [1, 3, 1, 4]


def test_per_class_f1_scores_derive_from_confusion_counts():
    scores = per_class_f1_scores(
        [[5, 1], [2, 2]],
        ["app-a", "app-b"],
    )

    assert scores["application"].tolist() == ["app-a", "app-b"]
    assert scores["f1_score"].tolist() == pytest.approx([10 / 13, 4 / 7])
    assert scores["test_packets"].tolist() == [6, 4]


def test_rq3_comparison_ranks_rates_and_baseline_distance_per_capture():
    packets = pd.DataFrame({
        "dataset_id": [1, 1, 1, 1, 1, 1],
        "file_name": ["capture-a"] * 4 + ["capture-b"] * 2,
        "packet_index": [0, 2, 1, 3, 0, 1],
        "timestamp": [10.0, 11.5, 10.5, float("nan"), 5.0, 7.0],
        "packet_length": [100, 100, 200, 150, 80, 160],
        "payload_length": [50, 50, 100, 70, 40, 80],
    })

    comparison, excluded_rows = build_rq3_packet_comparison(packets)

    capture_a = comparison[comparison["file_name"] == "capture-a"]
    capture_b = comparison[comparison["file_name"] == "capture-b"]
    assert excluded_rows == 1
    assert capture_a["packet_index"].tolist() == [0, 1, 2]
    assert capture_a["interarrival_seconds"].tolist() == [0.0, 0.5, 1.0]
    assert capture_a["packet_rate_pps"].iloc[1:].tolist() == [2.0, 1.0]
    assert capture_a["byte_rate_Bps"].iloc[1:].tolist() == [400.0, 100.0]
    assert capture_a["packet_rate_pps_rank_desc"].iloc[1:].tolist() == [1, 2]
    assert capture_a["baseline_feature_distance"].iloc[0] == 0.0
    assert capture_b["baseline_feature_distance"].iloc[0] == 0.0
    assert capture_b["baseline_packet_index"].tolist() == [0, 0]


def test_packet_timing_summary_reports_interarrival_and_capture_elapsed_time():
    packets = pd.DataFrame({
        "dataset_id": [1, 1, 1, 1],
        "file_name": ["capture-a.pcap"] * 3 + ["capture-b.pcap"],
        "timestamp": [100.0, 100.5, 102.0, 300.0],
        "iat": [0.0, 0.5, 1.5, 0.0],
    })

    timing, summary = summarize_packet_timing(packets)

    capture_a = summary.loc[
        summary["_capture"].str.endswith("capture-a.pcap")
    ].iloc[0]
    assert timing.loc[timing["_capture"].str.endswith("capture-a.pcap"),
                      "_elapsed_seconds"].tolist() == [0.0, 0.5, 2.0]
    assert capture_a["packets"] == 3
    assert capture_a["elapsed_seconds"] == 2.0
    assert capture_a["mean_interarrival_seconds"] == 1.0
    assert capture_a["median_interarrival_seconds"] == 1.0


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
