from __future__ import annotations

import hashlib
import gzip
import ipaddress
import json
import re
import shutil
import stat
import tarfile
import tempfile
import zipfile
from pathlib import Path
from pathlib import PurePosixPath, PureWindowsPath
from typing import Iterator

from scapy.all import PcapReader, PcapNgReader, TCP, UDP, IP

from .features import bidirectional_flows, packet_record


SUPPORTED_EXTENSIONS = {
    ".pcap", ".pcapng", ".cap", ".dmp", ".dump", ".csv",
    ".zip", ".rar", ".7z", ".tar", ".tgz",
}
ARCHIVE_EXTENSIONS = {".zip", ".rar", ".7z", ".tar", ".tgz", ".tar.gz"}
CAPTURE_EXTENSIONS = {
    ".pcap", ".pcapng", ".cap", ".dmp", ".dump", ".pcap.gz", ".pcapng.gz", ".csv",
}
PCAPNG_MAGIC = b"\x0a\x0d\x0d\x0a"
PCAP_MAGIC = {
    b"\xa1\xb2\xc3\xd4",
    b"\xd4\xc3\xb2\xa1",
    b"\xa1\xb2\x3c\x4d",
    b"\x4d\x3c\xb2\xa1",
}
GZIP_MAGIC = b"\x1f\x8b"


def _capture_format(path: Path) -> str | None:
    try:
        with path.open("rb") as source:
            magic = source.read(4)
        if magic[:2] == GZIP_MAGIC:
            with gzip.open(path, "rb") as source:
                magic = source.read(4)
    except (OSError, EOFError):
        return None
    if magic == PCAPNG_MAGIC:
        return "pcapng"
    if magic in PCAP_MAGIC:
        return "pcap"
    return None


def is_supported(path: str | Path) -> bool:
    path = Path(path)
    lowered_name = path.name.lower()
    if lowered_name.endswith(".tar.gz") or path.suffix.lower() in SUPPORTED_EXTENSIONS:
        return True
    return _capture_format(path) is not None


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
    if application is None:
        path_parts = Path(file_name.replace("\\", "/")).parts
        for index, part in enumerate(path_parts[:-1]):
            normalized_part = re.sub(r"[^a-z0-9]", "", part.lower())
            if normalized_part == "networktrafficdataset" and index + 1 < len(path_parts) - 1:
                application = path_parts[index + 1].replace("_", " ").strip()
                break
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
    reader_path = path
    temporary_capture = None
    reader = None
    records: list[dict] = []
    try:
        with path.open("rb") as source:
            is_gzip = source.read(2) == GZIP_MAGIC
        if is_gzip:
            with gzip.open(path, "rb") as source:
                with tempfile.NamedTemporaryFile(
                    prefix="fingerprint_capture_",
                    suffix=".pcap",
                    delete=False,
                ) as temporary:
                    temporary_capture = Path(temporary.name)
                    shutil.copyfileobj(source, temporary)
            reader_path = temporary_capture

        capture_format = _capture_format(reader_path)
        if capture_format is None:
            raise ValueError(
                f"{path.name} does not contain a supported PCAP or PCAPNG signature."
            )
        reader = (
            PcapNgReader(str(reader_path))
            if capture_format == "pcapng"
            else PcapReader(str(reader_path))
        )
        for packet_index, packet in enumerate(reader):
            record = packet_record(packet, packet_index)
            if record:
                record["file_name"] = capture_name
                records.append(record)
    finally:
        if reader is not None:
            reader.close()
        if temporary_capture is not None:
            temporary_capture.unlink(missing_ok=True)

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


def _archive_suffix(path: Path) -> str:
    lowered_name = path.name.lower()
    for suffix in (".tar.gz", ".pcapng.gz", ".pcap.gz"):
        if lowered_name.endswith(suffix):
            return suffix
    return path.suffix.lower()


def _safe_archive_target(destination: Path, member_name: str) -> Path:
    normalized_name = member_name.replace("\\", "/")
    member_path = PurePosixPath(normalized_name)
    if (
        member_path.is_absolute()
        or PureWindowsPath(member_name).drive
        or ".." in member_path.parts
    ):
        raise ValueError(f"Archive member escapes its extraction directory: {member_name}")
    target = (destination / Path(*member_path.parts)).resolve()
    if not target.is_relative_to(destination.resolve()):
        raise ValueError(f"Archive member escapes its extraction directory: {member_name}")
    return target


def _extract_archive(path: Path, destination: Path, suffix: str) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    if suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                target = _safe_archive_target(destination, member.filename)
                mode = member.external_attr >> 16
                if stat.S_ISLNK(mode):
                    raise ValueError(f"Symbolic links are not supported in archives: {member.filename}")
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
        return

    if suffix in {".tar", ".tgz", ".tar.gz"}:
        with tarfile.open(path, mode="r:*") as archive:
            for member in archive:
                target = _safe_archive_target(destination, member.name)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    source = archive.extractfile(member)
                    if source is None:
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with source, target.open("wb") as output:
                        shutil.copyfileobj(source, output)
        return

    if suffix == ".rar":
        import rarfile

        with rarfile.RarFile(path) as archive:
            for member in archive.infolist():
                target = _safe_archive_target(destination, member.filename)
                if member.is_symlink():
                    raise ValueError(f"Symbolic links are not supported in archives: {member.filename}")
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
        return

    if suffix == ".7z":
        import py7zr

        with py7zr.SevenZipFile(path, mode="r") as archive:
            for member_name in archive.getnames():
                _safe_archive_target(destination, member_name)
            archive.extractall(destination)
        return

    raise ValueError(f"Unsupported archive format: {path.name}")


def iter_archive_files(
    path: str | Path, source_name: str | None = None
) -> Iterator[tuple[Path, str]]:
    """Yield supported packet/flow files from archives, including nested archives."""
    path = Path(path)

    def walk(
        candidate: Path,
        source_name: str,
        depth: int,
    ) -> Iterator[tuple[Path, str]]:
        suffix = _archive_suffix(candidate)
        if suffix in CAPTURE_EXTENSIONS or _capture_format(candidate) is not None:
            yield candidate, source_name
            return
        if suffix not in ARCHIVE_EXTENSIONS:
            return
        if depth >= 8:
            raise ValueError(f"Archive nesting exceeds the supported depth: {source_name}")

        destination = candidate.parent / f".extracted_{candidate.stem}"
        _extract_archive(candidate, destination, suffix)
        for extracted in sorted(destination.rglob("*")):
            if not extracted.is_file():
                continue
            relative_name = extracted.relative_to(destination).as_posix()
            nested_source_name = f"{source_name}/{relative_name}"
            yield from walk(extracted, nested_source_name, depth + 1)

    yield from walk(path, source_name or path.name, 0)
