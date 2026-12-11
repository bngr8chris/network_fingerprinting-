from src.database import ResearchDatabase


def test_database_round_trip(tmp_path):
    db = ResearchDatabase(tmp_path / "test.db")
    assert db.count_experiments() == 0
    dataset_id = db.register_dataset("Test", "Local", "{}")
    count = db.insert_flows(dataset_id, [{
        "file_name": "test.pcap",
        "flow_key": "a-b-TCP",
        "application": "app-a",
        "environment": "Qom",
        "bandwidth_mbps": 5.0,
        "concurrency": 2,
        "session_id": "session-1",
        "packet_count": 10,
        "total_bytes": 1000,
        "features": {"packet_count": 10, "total_bytes": 1000},
        "sequence": {"signed_sizes": [1.0] * 64, "normalized_iat": [0.1] * 64},
    }])
    assert count == 1
    frame = db.get_flows(dataset_id)
    assert len(frame) == 1
    assert frame.iloc[0]["application"] == "app-a"
    assert frame.iloc[0]["concurrency"] == 2
    db.insert_packets(dataset_id, [{
        "file_name": "test.pcap",
        "packet_index": 0,
        "timestamp": 1.0,
        "src_ip": "10.0.0.2",
        "dst_ip": "198.51.100.8",
        "src_port": 50000,
        "dst_port": 443,
        "protocol": "TCP",
        "packet_length": 100,
        "flow_key": "10.0.0.2:50000-198.51.100.8:443-TCP",
    }])
    packets = db.get_packets(dataset_id)
    assert len(packets) == 1
    assert packets.iloc[0]["protocol"] == "TCP"
    assert packets.iloc[0]["packet_index"] == 0
    assert packets.iloc[0]["file_name"] == "test.pcap"
    db.save_experiment(
        "Test evaluation", "RQ1", "Random Forest", {}, {"accuracy": 1.0}, []
    )
    assert db.count_experiments() == 1
