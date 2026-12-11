from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


MINIMUM_NETWORK_COLUMNS = 3
PROFILE_COLUMNS = (
    "packet_count",
    "total_bytes",
    "flow_duration",
    "packet_size_mean",
    "iat_mean",
    "burst_count",
)
# Aliases normalize common CSV headers into the feature names already used by the app.
COLUMN_ALIASES = {
    "packet_count": ("packets", "total_packets", "num_packets"),
    "total_bytes": ("bytes", "byte_count", "total_packet_bytes"),
    "flow_duration": ("duration", "duration_seconds", "duration_s"),
    "packet_size_mean": ("mean_packet_size", "avg_packet_size"),
    "iat_mean": (
        "mean_iat",
        "avg_iat",
        "mean_interarrival_time",
        "avg_interarrival_time",
        "mean_inter_arrival_time",
    ),
    "burst_count": ("num_bursts",),
}
PACKET_SIZE_COMPARISON_COLUMNS = (
    "payload_length",
    "frame_length",
    "wire_length",
    "captured_length",
    "packet_size",
    "size",
    "length",
)


def normalize_network_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with normalized headers and recognized network-column aliases."""
    normalized = frame.copy()
    normalized.columns = [str(column).strip().lower() for column in normalized.columns]
    for canonical, aliases in COLUMN_ALIASES.items():
        if canonical not in normalized.columns:
            source = next((name for name in aliases if name in normalized.columns), None)
            if source:
                normalized[canonical] = normalized[source]
    return normalized


def choose_packet_size_comparison_column(
    frame: pd.DataFrame,
    random_seed: int = 42,
) -> str | None:
    """Choose a reproducible available packet-size-like column other than packet_length."""
    candidates = [
        column
        for column in PACKET_SIZE_COMPARISON_COLUMNS
        if column in frame
        and pd.to_numeric(frame[column], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .notna()
        .any()
    ]
    if not candidates:
        return None
    return str(np.random.default_rng(random_seed).choice(candidates))


def rank_packet_columns(
    frame: pd.DataFrame,
    columns: Sequence[str],
) -> pd.DataFrame:
    """Add descending, competition-style ranks for numeric packet columns."""
    missing_columns = [column for column in columns if column not in frame]
    if missing_columns:
        raise ValueError(
            "Cannot rank missing packet columns: " + ", ".join(missing_columns)
        )

    ranked = frame.copy()
    for column in columns:
        values = pd.to_numeric(ranked[column], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        ranked[f"{column}_rank_desc"] = values.rank(
            method="min", ascending=False
        ).astype("Int64")
    return ranked


def per_class_f1_scores(
    confusion: Sequence[Sequence[int]],
    labels: Sequence[str],
) -> pd.DataFrame:
    """Calculate per-class F1 and support from a labeled confusion matrix."""
    matrix = np.asarray(confusion, dtype=float)
    if (
        matrix.ndim != 2
        or matrix.shape[0] == 0
        or matrix.shape[0] != matrix.shape[1]
        or len(labels) != matrix.shape[0]
    ):
        raise ValueError("A square confusion matrix and one label per class are required.")

    true_positives = np.diag(matrix)
    actual_support = matrix.sum(axis=1)
    predicted_support = matrix.sum(axis=0)
    denominator = actual_support + predicted_support
    f1_scores = np.divide(
        2 * true_positives,
        denominator,
        out=np.zeros_like(true_positives),
        where=denominator > 0,
    )
    return pd.DataFrame({
        "application": list(labels),
        "f1_score": f1_scores,
        "test_packets": actual_support.astype(int),
    })


def build_rq3_packet_comparison(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    """Rank packet rates and size/timing deviation from each capture's first packet."""
    if frame.empty:
        return pd.DataFrame(), 0
    missing_columns = [
        column for column in ("timestamp", "packet_length") if column not in frame
    ]
    if missing_columns:
        raise ValueError(
            "RQ3 packet comparison requires: " + ", ".join(missing_columns)
        )

    data = frame.copy()
    data["_rq3_timestamp"] = pd.to_numeric(data["timestamp"], errors="coerce")
    data["packet_length"] = pd.to_numeric(data["packet_length"], errors="coerce")
    if "payload_length" in data:
        data["payload_length"] = pd.to_numeric(
            data["payload_length"], errors="coerce"
        )
    valid_rows = (
        np.isfinite(data["_rq3_timestamp"])
        & np.isfinite(data["packet_length"])
    )
    excluded_rows = int((~valid_rows).sum())
    data = data.loc[valid_rows].copy()
    if data.empty:
        return data, excluded_rows

    group_columns = [
        column for column in ("dataset_id", "file_name") if column in data
    ]
    if not group_columns:
        data["_rq3_capture"] = "All packets"
        group_columns = ["_rq3_capture"]

    data["_source_row_index"] = data.index
    sort_columns = [*group_columns, "_rq3_timestamp"]
    if "packet_index" in data:
        sort_columns.append("packet_index")
    data = data.sort_values(sort_columns, kind="mergesort").reset_index(drop=True)
    grouped = data.groupby(group_columns, dropna=False, sort=False)
    data["interarrival_seconds"] = grouped["_rq3_timestamp"].diff().fillna(0.0)
    data["capture_elapsed_seconds"] = grouped["_rq3_timestamp"].transform(
        lambda values: values - values.iloc[0]
    )
    if "packet_index" in data:
        data["baseline_packet_index"] = grouped["packet_index"].transform("first")
    else:
        data["baseline_packet_index"] = grouped["_rq3_timestamp"].transform("first")

    positive_gaps = data["interarrival_seconds"].gt(0)
    data["packet_rate_pps"] = np.nan
    data["byte_rate_Bps"] = np.nan
    data.loc[positive_gaps, "packet_rate_pps"] = (
        1.0 / data.loc[positive_gaps, "interarrival_seconds"]
    )
    data.loc[positive_gaps, "byte_rate_Bps"] = (
        data.loc[positive_gaps, "packet_length"]
        / data.loc[positive_gaps, "interarrival_seconds"]
    )

    feature_columns = ["packet_length"]
    if "payload_length" in data and data["payload_length"].notna().any():
        feature_columns.append("payload_length")
    feature_columns.append("interarrival_seconds")
    standardized_columns = []
    for column in feature_columns:
        mean = data.groupby(group_columns, dropna=False)[column].transform("mean")
        scale = data.groupby(group_columns, dropna=False)[column].transform(
            lambda values: values.std(ddof=0)
        )
        scale = scale.mask(~np.isfinite(scale) | scale.eq(0), 1.0)
        standardized_name = f"_rq3_z_{column}"
        data[standardized_name] = (data[column] - mean) / scale
        standardized_columns.append(standardized_name)

    distance_squared = pd.Series(0.0, index=data.index)
    for column in standardized_columns:
        baseline = data.groupby(group_columns, dropna=False)[column].transform("first")
        distance_squared += (data[column] - baseline).pow(2)
    data["baseline_feature_distance"] = np.sqrt(distance_squared)

    for column in (
        "packet_rate_pps",
        "byte_rate_Bps",
        "baseline_feature_distance",
    ):
        rank_column = f"{column}_rank_desc"
        data[rank_column] = data.groupby(
            group_columns, dropna=False
        )[column].rank(method="min", ascending=False).astype("Int64")
    return data, excluded_rows


def summarize_packet_timing(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return packet inter-arrival samples and elapsed-time summaries by capture."""
    if frame.empty or "timestamp" not in frame:
        return pd.DataFrame(), pd.DataFrame()

    timing = frame.copy()
    timing["_timestamp"] = pd.to_numeric(timing["timestamp"], errors="coerce")
    timing["_timestamp"] = timing["_timestamp"].where(
        np.isfinite(timing["_timestamp"])
    )
    timing = timing.dropna(subset=["_timestamp"])
    if timing.empty:
        return pd.DataFrame(), pd.DataFrame()

    if "file_name" in timing:
        capture_names = timing["file_name"].fillna("Unknown").astype(str)
    else:
        capture_names = pd.Series("All packets", index=timing.index)
    if "dataset_id" in timing:
        capture_names = (
            timing["dataset_id"].astype(str) + " — " + capture_names
        )
    timing["_capture"] = capture_names
    timing = timing.sort_values(["_capture", "_timestamp"])
    derived_iat = timing.groupby("_capture", sort=False)["_timestamp"].diff()
    if "iat" in timing:
        observed_iat = pd.to_numeric(timing["iat"], errors="coerce")
        timing["_interarrival"] = observed_iat.where(
            np.isfinite(observed_iat), derived_iat
        )
    else:
        timing["_interarrival"] = derived_iat
    timing["_positive_interarrival"] = timing["_interarrival"].where(
        timing["_interarrival"].gt(0)
    )
    timing["_elapsed_seconds"] = timing["_timestamp"] - timing.groupby(
        "_capture", sort=False
    )["_timestamp"].transform("min")

    summaries = (
        timing.groupby("_capture", as_index=False, sort=False)
        .agg(
            packets=("_timestamp", "size"),
            start_timestamp=("_timestamp", "min"),
            end_timestamp=("_timestamp", "max"),
            mean_interarrival_seconds=("_positive_interarrival", "mean"),
            median_interarrival_seconds=("_positive_interarrival", "median"),
        )
    )
    summaries["elapsed_seconds"] = (
        summaries["end_timestamp"] - summaries["start_timestamp"]
    )
    return timing, summaries


def profile_traffic_flows(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Create transparent dataset-relative activity tiers without requiring labels.

    For flow i and available feature set F, score_i is the mean of percentile_rank(x_i)
    across F. For iat_mean only, use 1 - percentile_rank(x_i), because a shorter gap
    means more frequent packets. Rows need at least three finite values. Dataset
    one-third and two-thirds quantiles turn scores into lower, middle, and higher
    relative tiers. These are descriptive formula outputs, not application predictions
    or calibrated probabilities.
    """
    if frame.empty:
        raise ValueError("No flow rows are available for formula-based analysis.")

    profiled = normalize_network_columns(frame)
    values = {}
    for column in PROFILE_COLUMNS:
        if column in profiled.columns:
            numeric = pd.to_numeric(profiled[column], errors="coerce")
            values[column] = numeric.where(np.isfinite(numeric))
    numeric = pd.DataFrame(values, index=profiled.index)
    usable_columns = [column for column in PROFILE_COLUMNS if column in numeric and numeric[column].notna().any()]
    if len(usable_columns) < MINIMUM_NETWORK_COLUMNS:
        raise ValueError(
            "Formula analysis needs at least three numeric networking columns: "
            "packet_count, total_bytes, flow_duration, packet_size_mean, iat_mean, "
            "or burst_count."
        )

    numeric = numeric[usable_columns]
    profiled["network_feature_count"] = numeric.notna().sum(axis=1)
    eligible = profiled["network_feature_count"] >= MINIMUM_NETWORK_COLUMNS
    if not eligible.any():
        raise ValueError(
            "No flow row has valid values in at least three networking columns."
        )

    # Percentile ranks put bytes, counts, durations, and intervals on the same 0-to-1
    # scale, so a large unit such as bytes cannot dominate only because of its magnitude.
    ranked = numeric.loc[eligible].rank(pct=True, method="average")
    if "iat_mean" in ranked:
        # Reverse this rank so a smaller mean inter-arrival time contributes a larger
        # activity value, matching the direction of packet-count and byte-count ranks.
        ranked["iat_mean"] = 1.0 - ranked["iat_mean"]
    scores = ranked.mean(axis=1)
    profiled["formula_activity_score"] = np.nan
    profiled.loc[eligible, "formula_activity_score"] = scores

    if scores.nunique() == 1:
        tiers = pd.Series("Similar activity", index=scores.index)
    else:
        # Tertile boundaries are calculated only from eligible flows in this dataset.
        # They create relative profile names and are not learned labels or accuracy scores.
        lower_cutoff, upper_cutoff = scores.quantile([1 / 3, 2 / 3])
        tiers = pd.Series(
            np.select(
                [scores <= lower_cutoff, scores <= upper_cutoff],
                ["Lower relative activity", "Mid-range relative activity"],
                default="Higher relative activity",
            ),
            index=scores.index,
        )
    profiled["formula_traffic_profile"] = pd.Series(pd.NA, index=profiled.index, dtype="string")
    profiled.loc[eligible, "formula_traffic_profile"] = tiers.astype("string")

    if "packet_count" in numeric and "flow_duration" in numeric:
        duration = pd.to_numeric(profiled["flow_duration"], errors="coerce")
        packets = pd.to_numeric(profiled["packet_count"], errors="coerce")
        # A zero-duration flow has no finite packets-per-second rate, so report it missing.
        profiled["packets_per_second"] = (packets / duration).where(duration > 0)
    if "total_bytes" in numeric and "packet_count" in numeric:
        byte_count = pd.to_numeric(profiled["total_bytes"], errors="coerce")
        packets = pd.to_numeric(profiled["packet_count"], errors="coerce")
        # This is observed bytes per recorded packet, not link capacity or throughput.
        profiled["bytes_per_packet"] = (byte_count / packets).where(packets > 0)

    label_count = (
        int(profiled["application"].notna().sum())
        if "application" in profiled
        else 0
    )
    summary = {
        "flow_count": len(profiled),
        "profiled_flow_count": int(eligible.sum()),
        "unprofiled_flow_count": int((~eligible).sum()),
        "source_file_count": (
            int(profiled["file_name"].nunique()) if "file_name" in profiled else 0
        ),
        "label_count": label_count,
        "label_column_available": "application" in profiled and label_count > 0,
        "feature_columns": usable_columns,
        "profile_counts": {
            str(name): int(count)
            for name, count in profiled.loc[eligible, "formula_traffic_profile"].value_counts().items()
        },
    }
    return profiled, summary
