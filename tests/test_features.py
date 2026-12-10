import numpy as np

from src.features import bidirectional_flows


def test_bidirectional_flow_can_be_profiled_with_one_packet():
    records = [{
        "timestamp": 10.0,
        "src_ip": "10.0.0.2",
        "dst_ip": "8.8.8.8",
        "src_port": 50000,
        "dst_port": 443,
        "protocol": "TCP",
        "packet_length": 100,
    }]
    flows = bidirectional_flows(
        records, "10.0.0.2", "sample.pcap", "session-1",
        {"application": "app-a", "environment": "Qom"},
    )
    assert len(flows) == 1
    assert flows[0]["packet_count"] == 1
    assert flows[0]["features"]["flow_duration"] == 0.0
    assert flows[0]["features"]["iat_mean"] == 0.0


def test_bidirectional_flow_sequence_has_64_positions():
    records = []
    for i in range(8):
        records.append({
            "timestamp": float(i),
            "src_ip": "10.0.0.2" if i % 2 == 0 else "8.8.8.8",
            "dst_ip": "8.8.8.8" if i % 2 == 0 else "10.0.0.2",
            "src_port": 50000 if i % 2 == 0 else 443,
            "dst_port": 443 if i % 2 == 0 else 50000,
            "protocol": "TCP",
            "packet_length": 100 + i,
        })
    flows = bidirectional_flows(
        records, "10.0.0.2", "sample.pcap", "session-1",
        {"application": "app-a", "environment": "Qom"},
    )
    assert len(flows) == 1
    assert len(flows[0]["sequence"]["signed_sizes"]) == 64
    assert len(flows[0]["sequence"]["normalized_iat"]) == 64
