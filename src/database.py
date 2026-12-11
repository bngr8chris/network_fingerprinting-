from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import pandas as pd


SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    source TEXT,
    provenance TEXT,
    ingested_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS packets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id INTEGER,
    file_name TEXT,
    packet_index INTEGER,
    timestamp REAL,
    src_ip TEXT,
    dst_ip TEXT,
    src_port INTEGER,
    dst_port INTEGER,
    protocol TEXT,
    packet_length INTEGER,
    tcp_flags TEXT,
    direction INTEGER,
    iat REAL,
    payload_length INTEGER,
    flow_key TEXT,
    FOREIGN KEY(dataset_id) REFERENCES datasets(id)
);
CREATE TABLE IF NOT EXISTS flows (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id INTEGER,
    file_name TEXT,
    flow_key TEXT,
    application TEXT,
    environment TEXT,
    bandwidth_mbps REAL,
    concurrency INTEGER,
    session_id TEXT,
    packet_count INTEGER,
    total_bytes INTEGER,
    features_json TEXT,
    sequence_json TEXT,
    FOREIGN KEY(dataset_id) REFERENCES datasets(id)
);
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    rq TEXT,
    model_name TEXT,
    configuration_json TEXT,
    metrics_json TEXT,
    predictions_json TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    random_seed INTEGER
);
CREATE TABLE IF NOT EXISTS extraction_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id INTEGER,
    file_name TEXT,
    status TEXT,
    packets INTEGER,
    flows INTEGER,
    error TEXT,
    processed_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_flows_key ON flows(flow_key);
CREATE INDEX IF NOT EXISTS idx_flows_application ON flows(application);
CREATE INDEX IF NOT EXISTS idx_packets_file ON packets(file_name);
"""


class ResearchDatabase:
    def __init__(self, path: str | Path = "research.db"):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as conn:
            conn.executescript(SCHEMA)
            flow_columns = {
                row[1] for row in conn.execute("PRAGMA table_info(flows)").fetchall()
            }
            if "concurrency" not in flow_columns:
                conn.execute("ALTER TABLE flows ADD COLUMN concurrency INTEGER")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def register_dataset(self, name: str, source: str, provenance: str) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO datasets(name, source, provenance) VALUES (?, ?, ?)",
                (name, source, provenance),
            )
            return int(cur.lastrowid)

    def get_datasets(self) -> pd.DataFrame:
        query = """
            SELECT d.id, d.name, d.source, d.provenance, d.ingested_at,
                   COALESCE(p.packet_count, 0) AS packet_count,
                   COALESCE(f.flow_count, 0) AS flow_count
            FROM datasets d
            LEFT JOIN (
                SELECT dataset_id, COUNT(*) AS packet_count
                FROM packets GROUP BY dataset_id
            ) p ON p.dataset_id = d.id
            LEFT JOIN (
                SELECT dataset_id, COUNT(*) AS flow_count
                FROM flows GROUP BY dataset_id
            ) f ON f.dataset_id = d.id
            ORDER BY d.id DESC
        """
        with self._connect() as conn:
            return pd.read_sql_query(query, conn)

    def insert_packets(self, dataset_id: int, records: Iterable[Mapping]) -> int:
        records = list(records)
        if not records:
            return 0
        columns = [
            "file_name", "packet_index", "timestamp", "src_ip", "dst_ip",
            "src_port", "dst_port", "protocol", "packet_length", "tcp_flags",
            "direction", "iat", "payload_length", "flow_key",
        ]
        with self._connect() as conn:
            conn.executemany(
                f"INSERT INTO packets(dataset_id, {', '.join(columns)}) "
                f"VALUES (?, " + ",".join("?" for _ in columns) + ")",
                [(dataset_id, *(r.get(c) for c in columns)) for r in records],
            )
        return len(records)

    def insert_flows(self, dataset_id: int, records: Iterable[Mapping]) -> int:
        records = list(records)
        if not records:
            return 0
        with self._connect() as conn:
            conn.executemany(
                """INSERT INTO flows(dataset_id, file_name, flow_key, application,
                environment, bandwidth_mbps, concurrency, session_id, packet_count, total_bytes,
                features_json, sequence_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        dataset_id,
                        r.get("file_name"),
                        r.get("flow_key"),
                        r.get("application"),
                        r.get("environment"),
                        r.get("bandwidth_mbps"),
                        r.get("concurrency"),
                        r.get("session_id"),
                        r.get("packet_count"),
                        r.get("total_bytes"),
                        json.dumps(r.get("features", {})),
                        json.dumps(r.get("sequence", {})),
                    )
                    for r in records
                ],
            )
        return len(records)

    def log_extraction(self, dataset_id: int, file_name: str, status: str,
                       packets: int = 0, flows: int = 0, error: str | None = None):
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO extraction_log(dataset_id, file_name, status, packets, flows, error) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (dataset_id, file_name, status, packets, flows, error),
            )

    def save_experiment(self, name: str, rq: str, model_name: str,
                        configuration: Mapping, metrics: Mapping,
                        predictions: Sequence | None = None, random_seed: int = 42) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO experiments(name, rq, model_name, configuration_json,
                metrics_json, predictions_json, random_seed) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    name, rq, model_name,
                    json.dumps(configuration),
                    json.dumps(metrics),
                    json.dumps(predictions or []),
                    random_seed,
                ),
            )
            return int(cur.lastrowid)

    @staticmethod
    def _dataset_filter(
        dataset_id: int | Sequence[int] | None,
    ) -> tuple[str, tuple[int, ...]]:
        if dataset_id is None:
            return "", ()
        if isinstance(dataset_id, int):
            return " WHERE dataset_id = ?", (dataset_id,)
        dataset_ids = tuple(int(value) for value in dataset_id)
        if not dataset_ids:
            return " WHERE 1 = 0", ()
        placeholders = ", ".join("?" for _ in dataset_ids)
        return f" WHERE dataset_id IN ({placeholders})", dataset_ids

    def get_flows(
        self, dataset_id: int | Sequence[int] | None = None
    ) -> pd.DataFrame:
        query = "SELECT * FROM flows"
        dataset_clause, params = self._dataset_filter(dataset_id)
        query += dataset_clause
        with self._connect() as conn:
            df = pd.read_sql_query(query, conn, params=params)
        if df.empty:
            return df
        feature_rows = df["features_json"].map(
            lambda value: json.loads(value) if value else {}
        )
        features = pd.DataFrame(feature_rows.tolist(), index=df.index)
        for column in features.columns:
            df[column] = features[column]
        df["sequence"] = df["sequence_json"].map(
            lambda value: json.loads(value) if value else {}
        )
        return df

    def get_packets(
        self, dataset_id: int | Sequence[int] | None = None
    ) -> pd.DataFrame:
        query = "SELECT * FROM packets"
        dataset_clause, params = self._dataset_filter(dataset_id)
        query += dataset_clause
        query += " ORDER BY file_name, packet_index"
        with self._connect() as conn:
            return pd.read_sql_query(query, conn, params=params)

    def get_experiments(self) -> pd.DataFrame:
        with self._connect() as conn:
            df = pd.read_sql_query(
                "SELECT * FROM experiments ORDER BY created_at DESC, id DESC", conn
            )
        if df.empty:
            return df
        df["configuration"] = df["configuration_json"].map(json.loads)
        df["metrics"] = df["metrics_json"].map(json.loads)
        df["predictions"] = df["predictions_json"].map(json.loads)
        return df

    def count_experiments(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM experiments").fetchone()
        return int(row[0])

    def get_extraction_log(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM extraction_log ORDER BY processed_at DESC", conn
            )
