from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable

import numpy as np
from scapy.packet import Packet
from scapy.layers.inet import IP, TCP, UDP


def packet_record(packet: Packet, packet_index: int) -> dict | None:
    if IP not in packet:
        return None
    ip = packet[IP]
    transport = "TCP" if TCP in packet else "UDP" if UDP in packet else "OTHER"
    src_port = int(packet[TCP].sport) if TCP in packet else int(packet[UDP].sport) if UDP in packet else 0
    dst_port = int(packet[TCP].dport) if TCP in packet else int(packet[UDP].dport) if UDP in packet else 0
    tcp_flags = str(packet[TCP].flags) if TCP in packet else ""
    payload = bytes(packet[TCP].payload) if TCP in packet else bytes(packet[UDP].payload) if UDP in packet else b""
    return {
        "packet_index": packet_index,
        "timestamp": float(packet.time),
        "src_ip": str(ip.src),
        "dst_ip": str(ip.dst),
        "src_port": src_port,
        "dst_port": dst_port,
        "protocol": transport,
        "packet_length": int(len(packet)),
        "tcp_flags": tcp_flags,
        "payload_length": len(payload),
    }


def _flow_key(record: dict) -> str:
    a = (record["src_ip"], record["src_port"])
    b = (record["dst_ip"], record["dst_port"])
    endpoints = sorted((a, b))
    protocol = record["protocol"]
    return f"{endpoints[0][0]}:{endpoints[0][1]}-{endpoints[1][0]}:{endpoints[1][1]}-{protocol}"


def burst_statistics(sizes: np.ndarray, timestamps: np.ndarray,
                     gap_threshold: float = 1.0) -> dict:
    if len(timestamps) < 2:
        return {"burst_count": 0, "burst_duration": 0.0, "burst_ratio": 0.0}
    iat = np.diff(timestamps)
    burst_starts = np.flatnonzero(iat > gap_threshold)
    burst_count = int(len(burst_starts) + 1)
    duration = 0.0
    if burst_count:
        bursts = np.split(timestamps, burst_starts + 1)
        duration = sum(float(b[-1] - b[0]) for b in bursts if len(b))
    return {
        "burst_count": burst_count,
        "burst_duration": duration,
        "burst_ratio": float(duration / max(float(timestamps[-1] - timestamps[0]), 1e-9)),
    }


def flow_features(records: list[dict], phone_ip: str | None) -> dict:
    sizes = np.array([r["packet_length"] for r in records], dtype=float)
    timestamps = np.array([r["timestamp"] for r in records], dtype=float)
    timestamps.sort()
    iat = np.diff(timestamps)
    directions = np.array([
        1 if phone_ip and r["src_ip"] == phone_ip else -1
        for r in records
    ])
    outbound = int(np.sum(directions == 1))
    inbound = int(np.sum(directions == -1))
    duration = float(max(timestamps[-1] - timestamps[0], 0.0))
    protocols = {r["protocol"] for r in records}
    bursts = burst_statistics(sizes, timestamps)
    signed_sizes = sizes.copy()
    signed_sizes[directions == -1] *= -1
    sequence_sizes = np.zeros(64, dtype=float)
    sequence_iat = np.zeros(64, dtype=float)
    count = min(64, len(signed_sizes))
    if count:
        sequence_sizes[:count] = signed_sizes[:count]
        if len(iat):
            sequence_iat[1:count] = iat[: count - 1]
    max_size = max(float(sizes.max()), 1.0)
    result = {
        "packet_count": len(records),
        "total_bytes": int(sizes.sum()),
        "average_size": float(sizes.mean()),
        "inbound_packets": inbound,
        "outbound_packets": outbound,
        "direction_ratio": float(outbound / max(outbound + inbound, 1)),
        "packet_size_mean": float(sizes.mean()),
        "packet_size_std": float(sizes.std()),
        "packet_size_min": float(sizes.min()),
        "packet_size_max": float(sizes.max()),
        "packet_size_q25": float(np.quantile(sizes, 0.25)),
        "packet_size_q50": float(np.quantile(sizes, 0.50)),
        "packet_size_q75": float(np.quantile(sizes, 0.75)),
        "iat_mean": float(iat.mean()) if len(iat) else 0.0,
        "iat_std": float(iat.std()) if len(iat) else 0.0,
        "iat_median": float(np.median(iat)) if len(iat) else 0.0,
        "flow_start": float(timestamps[0]),
        "flow_end": float(timestamps[-1]),
        "flow_duration": duration,
        "burst_count": bursts["burst_count"],
        "burst_duration": bursts["burst_duration"],
        "burst_ratio": bursts["burst_ratio"],
        "tcp_indicator": int("TCP" in protocols),
        "udp_indicator": int("UDP" in protocols),
        "quic_indicator": int("UDP" in protocols and any(r["dst_port"] == 443 or r["src_port"] == 443 for r in records)),
        "other_protocol_indicator": int("OTHER" in protocols),
    }
    return result


def bidirectional_flows(records: list[dict], phone_ip: str | None,
                       file_name: str, session_id: str,
                       metadata: dict | None = None) -> list[dict]:
    metadata = metadata or {}
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        key = _flow_key(record)
        record["flow_key"] = key
        grouped[key].append(record)

    flows = []
    for key, flow_records in grouped.items():
        flow_records.sort(key=lambda r: r["timestamp"])
        features = flow_features(flow_records, phone_ip)
        sizes = np.array([r["packet_length"] for r in flow_records], dtype=float)
        timestamps = np.array([r["timestamp"] for r in flow_records], dtype=float)
        iat = np.diff(timestamps)
        signed_sizes = []
        for r in flow_records:
            size = float(r["packet_length"])
            signed_sizes.append(size if r["src_ip"] == phone_ip else -size)
        seq_sizes = np.zeros(64, dtype=float)
        seq_iat = np.zeros(64, dtype=float)
        count = min(64, len(signed_sizes))
        seq_sizes[:count] = signed_sizes[:count]
        if count > 1:
            seq_iat[1:count] = iat[: count - 1]
        max_size = max(float(np.max(np.abs(seq_sizes))), 1.0)
        if len(iat):
            max_iat = max(float(np.max(iat)), 1e-9)
            normalized_iat = seq_iat / max_iat
        else:
            normalized_iat = seq_iat
        flows.append({
            "file_name": file_name,
            "flow_key": key,
            "application": metadata.get("application"),
            "environment": metadata.get("environment"),
            "bandwidth_mbps": metadata.get("bandwidth_mbps"),
            "concurrency": metadata.get("concurrency"),
            "session_id": session_id,
            "packet_count": len(flow_records),
            "total_bytes": int(sizes.sum()),
            "features": features,
            "sequence": {
                "signed_sizes": (seq_sizes / max_size).tolist(),
                "normalized_iat": normalized_iat.tolist(),
            },
        })
    return flows
