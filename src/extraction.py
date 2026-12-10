from __future__ import annotations

import hashlib
import ipaddress
import json
import re
import tarfile
import zipfile
from pathlib import Path
from typing import Iterator

from scapy.all import PcapReader, PcapNgReader, TCP, UDP, IP

from .features import bidirectional_flows, packet_record


SUPPORTED_EXTENSIONS = {".pcap", ".pcapng", ".csv", ".zip", ".rar", ".7z", ".tar", ".tgz"}


def is_supported(path: str | Path) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_EXTENSIONS


def normalized_flow_key(src_ip: str, dst_ip: str, src_port: int,
                        dst_port: int, protocol: str) -> tuple[str, str]:
    endpoints = sorted([(str(src_ip), int(src_port)), (str(dst_ip), int(dst_port))])
    return (
        f"{endpoints[0][0]}:{endpoints[0][1]}-{endpoints[1][0]}:{endpoints[1][1]}-{protocol}",
        str(src_ip),
    )


def infer_phone_ip(packets: list[dict], configured_ip: str | None = None) -> str | None:
    if configured_ip:
        return configured_ip
    counts: dict[str, int] = {}
    for packet in packets:
        for ip in (packet.get("src_ip"), packet.get("dst_ip")):
            if not ip:
                continue
            try:
                if ipaddress.ip_address(ip).is_private:
                    counts[ip] = counts.get(ip, 0) + 1
            except ValueError:
                pass
    if not counts:
        return None
    return max(counts, key=counts.get)


def parse_capture_metadata(file_name: str) -> dict:
    text = file_name.lower()
    match = re.search(r"(low|medium|high)[_-]?(\d+(?:\.\d+)?)", text)
    bandwidth = None
    if match:
        try:
            bandwidth = float(match.group(2))
        except ValueError:
            pass
    environments = {
        "qom": "Qom", "tehran": "Tehran", "baghdad": "Baghdad",
        "iraq": "Iraq",
    }
    environment = next(
        (name for key, name in environments.items() if key in text), None
    )
    concurrency_match = re.search(r"(?:concurrency|concurrent|conc)[_-]?(\d+)", text)
    concurrency = int(concurrency_match.group(1)) if concurrency_match else None
    application = None
    app_match = re.search(r"(?:app[_-]?|application[_-]?)([^/\\_-]+)", text)
    if app_match:
        application = app_match.group(1)
    return {
        "application": application,
        "environment": environment,
        "bandwidth_mbps": bandwidth,
        "concurrency": concurrency,
    }


def extract_pcap(
    path: str | Path,
    phone_ip: str | None = None,
    source_name: str | None = None,
) -> tuple[list[dict], list[dict]]:
    path = Path(path)
    capture_name = source_name or path.name
    if path.suffix.lower() == ".pcapng":
        reader = PcapNgReader(str(path))
    else:
        reader = PcapReader(str(path))

    records: list[dict] = []
    try:
        for packet_index, packet in enumerate(reader):
            record = packet_record(packet, packet_index)
            if record:
                record["file_name"] = capture_name
                records.append(record)
    finally:
        reader.close()

    if not records:
        return [], []
    phone_ip = infer_phone_ip(records, phone_ip)
    previous_timestamp: float | None = None
    for record in records:
        timestamp = record["timestamp"]
        record["iat"] = (
            0.0 if previous_timestamp is None
            else max(timestamp - previous_timestamp, 0.0)
        )
        record["direction"] = 1 if phone_ip and record["src_ip"] == phone_ip else -1
        previous_timestamp = timestamp
    metadata = parse_capture_metadata(Path(capture_name).name)
    flows = bidirectional_flows(
        records,
        phone_ip=phone_ip,
        file_name=capture_name,
        session_id=hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:16],
        metadata=metadata,
    )
    return records, flows


def iter_archive_files(path: str | Path) -> Iterator[tuple[Path, str]]:
    path = Path(path)
    suffix = path.suffix.lower()
    destination = path.parent / f".extracted_{path.stem}"
    destination.mkdir(parents=True, exist_ok=True)

    if suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            archive.extractall(destination)
    elif suffix in {".tar", ".tgz"}:
        with tarfile.open(path) as archive:
            archive.extractall(destination)
    elif suffix == ".7z":
        import py7zr
        with py7zr.SevenZipFile(path, mode="r") as archive:
            archive.extractall(destination)
    elif suffix == ".rar":
        import rarfile
        with rarfile.RarFile(path) as archive:
            archive.extractall(destination)
    else:
        yield path, str(path)
        return

    for candidate in sorted(destination.rglob("*")):
        if candidate.is_file() and candidate.suffix.lower() in {".pcap", ".pcapng"}:
            yield candidate, str(candidate.relative_to(destination))
