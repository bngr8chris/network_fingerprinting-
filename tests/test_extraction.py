import gzip
import shutil
import struct

from scapy.layers.inet import IP, TCP, UDP
from scapy.layers.l2 import ARP, Ether
from scapy.packet import Raw
from scapy.utils import PcapNgWriter, wrpcap

from src.extraction import extract_pcap, is_supported


def tcp_packet(index, reverse=False, source="10.0.0.2", destination="198.51.100.8"):
    packet = Ether() / IP(
        src=destination if reverse else source,
        dst=source if reverse else destination,
    ) / TCP(
        sport=443 if reverse else 51000,
        dport=51000 if reverse else 443,
        flags="PA",
    ) / Raw(load=b"test-payload")
    packet.time = 100.0 + index * 0.25
    return packet


def test_extracts_bidirectional_tcp_packets_and_capture_metadata(tmp_path):
    path = tmp_path / "app_demo_qom_low_10_concurrency_2.pcap"
    source_name = f"archive-folder/{path.name}"
    wrpcap(str(path), [tcp_packet(i, reverse=i % 2 == 1) for i in range(4)])

    packets, flows = extract_pcap(path, source_name=source_name)

    assert len(packets) == 4
    assert len(flows) == 1
    assert [packet["packet_index"] for packet in packets] == [0, 1, 2, 3]
    assert [packet["direction"] for packet in packets] == [1, -1, 1, -1]
    assert all(packet["flow_key"] == flows[0]["flow_key"] for packet in packets)
    assert all(packet["file_name"] == source_name for packet in packets)
    assert flows[0]["file_name"] == source_name
    assert flows[0]["application"] == "demo"
    assert flows[0]["environment"] == "Qom"
    assert flows[0]["bandwidth_mbps"] == 10.0
    assert flows[0]["concurrency"] == 2
    assert flows[0]["packet_count"] == 4
    assert all(packet["payload_length"] == len(b"test-payload") for packet in packets)
    assert all(packet["tcp_flags"] == "PA" for packet in packets)
    features = flows[0]["features"]
    packet_size = packets[0]["packet_length"]
    assert features["total_bytes"] == packet_size * 4
    assert features["average_size"] == features["packet_size_mean"] == packet_size
    assert features["packet_size_std"] == 0.0
    assert features["packet_size_min"] == features["packet_size_max"] == packet_size
    assert features["packet_size_q25"] == features["packet_size_q50"] == packet_size
    assert features["packet_size_q75"] == packet_size
    assert features["inbound_packets"] == features["outbound_packets"] == 2
    assert features["direction_ratio"] == 0.5
    assert features["iat_mean"] == features["iat_median"] == 0.25
    assert features["iat_std"] == 0.0
    assert features["flow_start"] == 100.0
    assert features["flow_end"] == 100.75
    assert features["flow_duration"] == 0.75
    assert features["burst_count"] == 1
    assert features["burst_duration"] == 0.75
    assert features["burst_ratio"] == 1.0
    assert features["tcp_indicator"] == 1
    assert features["udp_indicator"] == features["quic_indicator"] == 0
    assert features["other_protocol_indicator"] == 0
    assert flows[0]["sequence"]["signed_sizes"][:4] == [1.0, -1.0, 1.0, -1.0]
    assert flows[0]["sequence"]["normalized_iat"][:4] == [0.0, 1.0, 1.0, 1.0]


def test_extracts_udp_and_marks_quic_port_traffic(tmp_path):
    path = tmp_path / "udp_quic.pcap"
    packets = []
    for index in range(4):
        reverse = index % 2 == 1
        packet = Ether() / IP(
            src="203.0.113.9" if reverse else "10.0.0.2",
            dst="10.0.0.2" if reverse else "203.0.113.9",
        ) / UDP(sport=443 if reverse else 53000, dport=53000 if reverse else 443) / Raw(load=b"encrypted")
        packet.time = 200.0 + index
        packets.append(packet)
    wrpcap(str(path), packets)

    extracted_packets, flows = extract_pcap(path)

    assert len(extracted_packets) == 4
    assert {packet["protocol"] for packet in extracted_packets} == {"UDP"}
    assert len(flows) == 1
    assert flows[0]["features"]["udp_indicator"] == 1
    assert flows[0]["features"]["quic_indicator"] == 1


def test_configured_phone_endpoint_controls_direction_and_interarrival_time(tmp_path):
    path = tmp_path / "two_private_endpoints.pcap"
    packets = [
        tcp_packet(0, source="10.0.0.1", destination="10.0.0.2"),
        tcp_packet(1, reverse=True, source="10.0.0.1", destination="10.0.0.2"),
        tcp_packet(2, source="10.0.0.1", destination="10.0.0.2"),
        tcp_packet(3, reverse=True, source="10.0.0.1", destination="10.0.0.2"),
    ]
    wrpcap(str(path), packets)

    extracted_packets, flows = extract_pcap(path, phone_ip="10.0.0.2")

    assert [packet["direction"] for packet in extracted_packets] == [-1, 1, -1, 1]
    assert [packet["iat"] for packet in extracted_packets] == [0.0, 0.25, 0.25, 0.25]
    assert len(flows) == 1


def test_extracts_pcapng_and_skips_non_ip_frames(tmp_path):
    path = tmp_path / "mixed_capture.pcapng"
    writer = PcapNgWriter(str(path))
    writer.write(Ether() / ARP())
    for index in range(4):
        writer.write(tcp_packet(index, reverse=index % 2 == 1))
    writer.close()

    packets, flows = extract_pcap(path)

    assert len(packets) == 4
    assert [packet["packet_index"] for packet in packets] == [1, 2, 3, 4]
    assert len(flows) == 1


def test_identifies_captures_by_signature_and_reads_pcapng_with_cap_extension(tmp_path):
    extensionless_capture = tmp_path / "capture.data"
    wrpcap(str(extensionless_capture), [tcp_packet(0)])
    assert is_supported(extensionless_capture)
    assert len(extract_pcap(extensionless_capture)[0]) == 1

    pcapng_capture = tmp_path / "capture.cap"
    writer = PcapNgWriter(str(pcapng_capture))
    writer.write(tcp_packet(0))
    writer.close()

    assert is_supported(pcapng_capture)
    assert len(extract_pcap(pcapng_capture)[0]) == 1


def test_identifies_and_extracts_gzip_compressed_pcap(tmp_path):
    source = tmp_path / "source.pcap"
    compressed = tmp_path / "capture.pcap.gz"
    wrpcap(str(source), [tcp_packet(0), tcp_packet(1)])
    with source.open("rb") as input_file, gzip.open(compressed, "wb") as output_file:
        shutil.copyfileobj(input_file, output_file)

    assert is_supported(compressed)
    packets, flows = extract_pcap(compressed)

    assert len(packets) == 2
    assert len(flows) == 1


def test_identifies_and_extracts_gzip_compressed_pcapng(tmp_path):
    source = tmp_path / "source.pcapng"
    compressed = tmp_path / "capture.pcapng.gz"
    writer = PcapNgWriter(str(source))
    writer.write(tcp_packet(0))
    writer.close()
    with source.open("rb") as input_file, gzip.open(compressed, "wb") as output_file:
        shutil.copyfileobj(input_file, output_file)

    assert is_supported(compressed)
    packets, flows = extract_pcap(compressed)

    assert len(packets) == 1
    assert len(flows) == 1


def test_empty_pcap_returns_no_packets_or_flows(tmp_path):
    path = tmp_path / "empty.pcap"
    path.write_bytes(struct.pack("<IHHIIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))

    assert extract_pcap(path) == ([], [])
