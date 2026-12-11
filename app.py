from __future__ import annotations

import html
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analysis import normalize_network_columns, profile_traffic_flows
from src.database import ResearchDatabase
from src.extraction import extract_pcap, iter_archive_files, is_supported
from src.kaggle import parse_kaggle_resource
from src.models import (
    FEATURE_COLUMNS, evaluate_packet_random_forest, evaluate_random_forest,
    run_open_world, run_open_world_packets, split_by_session,
)


st.set_page_config(
    page_title="Encrypted Mobile Application Fingerprinting Laboratory",
    page_icon="",
    layout="wide",
)

CSS = """
<style>
.stApp { background: #090d12; color: #e8f1ff; }
[data-testid="stSidebar"] { background: #10151c; border-right: 1px solid #1e3a52; }
[data-testid="stHeader"] { background: #090d12; }
h1,h2,h3 { color: #dff7ff; }
.metric-card { border: 1px solid #173b55; border-radius: 10px; padding: 16px; background: #101821; }
.status-ok { color: #54e6a6; } .status-warn { color: #8ab4d3; }
div[data-testid="stMetric"] { background: #101821; border: 1px solid #173b55; padding: 12px; border-radius: 8px; }
.app-page-header { display: flex; justify-content: space-between; gap: 24px; align-items: center; padding: 18px 22px; margin: 4px 0 22px; border: 1px solid #173b55; border-radius: 12px; background: linear-gradient(110deg, #101821, #102436); }
.app-page-header h1 { margin: 2px 0 0; color: #dff7ff; font-size: 1.8rem; }
.app-page-header .eyebrow { color: #54e6a6; font-size: 0.75rem; letter-spacing: 0.12em; font-weight: 700; }
.app-page-header .file-info { max-width: 55%; text-align: right; color: #b8cce0; overflow-wrap: anywhere; }
.app-footer { border-top: 1px solid #173b55; margin-top: 40px; padding: 18px 8px 8px; color: #b8cce0; }
.app-footer .footer-title { color: #dff7ff; font-weight: 700; margin-bottom: 10px; }
.app-footer .footer-stats { display: flex; flex-wrap: wrap; gap: 12px 28px; }
.app-footer .footer-stat strong { color: #54e6a6; font-size: 1.1rem; margin-right: 5px; }
.app-footer .footer-attribution { border-top: 1px solid #173b55; margin-top: 16px; padding-top: 14px; line-height: 1.65; }
@media (max-width: 700px) { .app-page-header { align-items: flex-start; flex-direction: column; } .app-page-header .file-info { max-width: 100%; text-align: left; } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

DB_PATH = os.getenv("DATABASE_PATH", "./research.db")
db = ResearchDatabase(DB_PATH)

if "dataset_id" not in st.session_state:
    st.session_state.dataset_id = None


SAMPLE_KAGGLE_DATASETS = {
    "Application-based PCAP/PCAPNG (22 applications, about 6.56 GB)": {
        "url": "https://www.kaggle.com/datasets/applicationdataset/applicationbasednetworktrafficdataset",
        "description": "Raw PCAP/PCAPNG captures organized by application; best sample for application-label tests.",
    },
    "Google Home PCAP (multiple conditions, about 2.26 GB)": {
        "url": "https://www.kaggle.com/datasets/smartspeaker/google-home-pcap",
        "description": "Multiple captures from one device under different conditions; useful for packet tracing, not a multi-app benchmark.",
    },
    "BoT-IoT PCAP (attack categories, about 5.20 GB)": {
        "url": "https://www.kaggle.com/datasets/sonalimishra3/bot-iot-pcap",
        "description": "Raw IoT attack captures; suitable for packet tracing and exploratory profiles, not application-identity labels.",
    },
}


if "selected_dataset_ids" not in st.session_state:
    current_dataset_id = st.session_state.dataset_id
    st.session_state.selected_dataset_ids = (
        [int(current_dataset_id)] if current_dataset_id is not None else []
    )
if "pending_dataset_ids" in st.session_state:
    st.session_state.dataset_selector = st.session_state.pop("pending_dataset_ids")
if "dataset_selector" not in st.session_state:
    st.session_state.dataset_selector = st.session_state.selected_dataset_ids


def selected_dataset_ids() -> list[int]:
    return [int(value) for value in st.session_state.get("dataset_selector", [])]


def source_links():
    st.page_link("https://data.mendeley.com/datasets/96jwzrp7fd/1", label="ITC-Net-MingledApp / Qom")
    st.page_link("https://data.mendeley.com/datasets/9frgkybxhn/1", label="Tehran 1")
    st.page_link("https://data.mendeley.com/datasets/4b9xpz4gd3/1", label="Tehran 2")
    st.page_link("https://data.mendeley.com/datasets/zsffy3j9y6/1", label="Iraq")
    st.page_link("https://data.mendeley.com/datasets/23v73hh7r5/1", label="Supplementary code")
    st.page_link("https://www.kaggle.com/competitions/android-malware-detection/data", label="Android Malware Detection (binary malware labels)")


def load_flows():
    dataset_ids = tuple(selected_dataset_ids())
    cached = st.session_state.get("_flow_frame_cache")
    if cached is not None and cached[0] == dataset_ids:
        return cached[1]
    flows = db.get_flows(dataset_ids) if dataset_ids else pd.DataFrame()
    st.session_state["_flow_frame_cache"] = (dataset_ids, flows)
    return flows


def load_packets():
    dataset_ids = tuple(selected_dataset_ids())
    cached = st.session_state.get("_packet_frame_cache")
    if cached is not None and cached[0] == dataset_ids:
        return cached[1]
    packets = db.get_packets(dataset_ids) if dataset_ids else pd.DataFrame()
    st.session_state["_packet_frame_cache"] = (dataset_ids, packets)
    return packets


def load_labeled_packets():
    packets = load_packets()
    flows = load_flows()
    if packets.empty or flows.empty:
        return pd.DataFrame()
    join_columns = ["dataset_id", "file_name", "flow_key"]
    if any(column not in packets or column not in flows for column in join_columns):
        return pd.DataFrame()
    flow_metadata = [
        column for column in (
            "application", "session_id", "environment",
            "bandwidth_mbps", "concurrency",
        )
        if column in flows
    ]
    labels = flows[join_columns + flow_metadata].drop_duplicates(join_columns)
    matched_packets = packets.merge(
        labels,
        on=join_columns,
        how="inner",
        validate="many_to_one",
    )
    if "session_id" in matched_packets:
        missing_sessions = matched_packets["session_id"].isna() | (
            matched_packets["session_id"].astype(str).str.strip() == ""
        )
        matched_packets.loc[missing_sessions, "session_id"] = (
            matched_packets.loc[missing_sessions, "file_name"]
        )
    return matched_packets


def process_candidate_paths(dataset_id, candidate_paths, phone_ip, progress=None):
    packet_count = 0
    flow_count = 0
    empty_captures = []
    failures = []

    def process_entry(path, source_name):
        nonlocal packet_count, flow_count
        if path.suffix.lower() == ".csv":
            frame = normalize_network_columns(pd.read_csv(path))
            for feature in FEATURE_COLUMNS:
                if feature in frame:
                    frame[feature] = pd.to_numeric(frame[feature], errors="coerce")
            label_candidates = [
                column for column in frame.columns
                if column in {"label", "class", "application", "target"}
            ]
            label = label_candidates[0] if label_candidates else None
            feature_records = []
            for row_index, row in frame.iterrows():
                features = {
                    column: float(row[column])
                    for column in FEATURE_COLUMNS
                    if column in frame
                    and pd.notna(row[column])
                    and np.isfinite(row[column])
                }
                if not features:
                    continue
                packet_count_value = pd.to_numeric(
                    row.get("packet_count", 0), errors="coerce"
                )
                total_bytes_value = pd.to_numeric(
                    row.get("total_bytes", 0), errors="coerce"
                )
                bandwidth_value = pd.to_numeric(
                    row.get("bandwidth_mbps"), errors="coerce"
                )
                concurrency_value = pd.to_numeric(
                    row.get("concurrency"), errors="coerce"
                )
                feature_records.append({
                    "file_name": source_name,
                    "flow_key": f"csv-{row_index}",
                    "application": str(row[label]) if label and pd.notna(row[label]) else None,
                    "environment": str(row["environment"]) if "environment" in row and pd.notna(row["environment"]) else None,
                    "bandwidth_mbps": float(bandwidth_value) if pd.notna(bandwidth_value) else None,
                    "concurrency": int(concurrency_value) if pd.notna(concurrency_value) else None,
                    "session_id": str(row["session_id"]) if "session_id" in row and pd.notna(row["session_id"]) else f"csv-{path.stem}-{row_index // 100}",
                    "packet_count": int(packet_count_value) if pd.notna(packet_count_value) else 0,
                    "total_bytes": int(total_bytes_value) if pd.notna(total_bytes_value) else 0,
                    "features": features,
                    "sequence": {"signed_sizes": [0.0] * 64, "normalized_iat": [0.0] * 64},
                })
            db.insert_flows(dataset_id, feature_records)
            flow_count += len(feature_records)
            db.log_extraction(
                dataset_id, source_name, "success", 0, len(feature_records)
            )
            return

        packets, flows = extract_pcap(
            path,
            phone_ip or None,
            source_name=source_name,
        )
        db.insert_packets(dataset_id, packets)
        db.insert_flows(dataset_id, flows)
        packet_count += len(packets)
        flow_count += len(flows)
        status = "success" if packets else "no_supported_packets"
        db.log_extraction(
            dataset_id, source_name, status, len(packets), len(flows)
        )
        if not packets:
            empty_captures.append(source_name)

    for index, candidate in enumerate(candidate_paths):
        if isinstance(candidate, tuple):
            path, source_name = candidate
        else:
            path, source_name = candidate, candidate.name
        path = Path(path)
        try:
            if path.name.lower().endswith(
                (".zip", ".rar", ".7z", ".tar", ".tgz", ".tar.gz")
            ):
                entries = iter_archive_files(path, source_name)
            else:
                entries = iter(((path, source_name),))

            found_supported_files = False
            for data_path, entry_name in entries:
                found_supported_files = True
                try:
                    process_entry(data_path, entry_name)
                except Exception as exc:
                    db.log_extraction(
                        dataset_id, entry_name, "failed", error=str(exc)
                    )
                    failures.append(f"{entry_name}: {exc}")
            if not found_supported_files:
                raise ValueError("No PCAP, PCAPNG, or CSV files were found.")
        except Exception as exc:
            db.log_extraction(
                dataset_id, source_name, "failed", error=str(exc)
            )
            failures.append(f"{source_name}: {exc}")
        if progress is not None:
            progress.progress((index + 1) / max(len(candidate_paths), 1))

    st.session_state.pop("_flow_frame_cache", None)
    st.session_state.pop("_packet_frame_cache", None)
    return {
        "packet_count": packet_count,
        "flow_count": flow_count,
        "empty_captures": empty_captures,
        "failures": failures,
    }


def download_kaggle_paths(source, resource_type):
    kind, slug = parse_kaggle_resource(source, resource_type)
    from kaggle.api.kaggle_api_extended import KaggleApi

    destination = Path(tempfile.mkdtemp(prefix="kaggle_fingerprint_"))
    api = KaggleApi()
    api.authenticate()
    if kind == "dataset":
        api.dataset_download_files(
            slug, path=str(destination), quiet=False, unzip=False
        )
    else:
        api.competition_download_files(
            slug, path=str(destination), quiet=False, unzip=False
        )
    files = sorted(
        path for path in destination.iterdir()
        if path.is_file() and is_supported(path)
    )
    if not files:
        raise ValueError(
            "Kaggle completed the download but produced no supported archive, "
            "PCAP, PCAPNG, or CSV files."
        )
    return kind, slug, files


def render_ingestion_summary(result):
    summary_columns = st.columns(3)
    summary_columns[0].metric("Total packets loaded", result["packet_count"])
    summary_columns[1].metric("Flows loaded", result["flow_count"])
    summary_columns[2].metric("Files with errors", len(result["failures"]))
    if result["packet_count"] or result["flow_count"]:
        st.success(
            f"Loaded {result['packet_count']:,} packet records and "
            f"{result['flow_count']:,} flow rows."
        )
    else:
        st.error(
            "No packet or flow records were loaded. Check the extraction messages "
            "and confirm the capture contains supported IPv4 packets."
        )
    if result["empty_captures"]:
        st.warning(
            "No supported IPv4 packets were found in: "
            + ", ".join(result["empty_captures"])
        )
    if result["failures"]:
        st.error("Some files could not be processed:")
        for failure in result["failures"]:
            st.write(f"- {failure}")


def navigate_to(page_name):
    st.session_state.navigation = page_name


def render_page_header(current_page, flows, packets):
    source_files = set()
    for frame in (flows, packets):
        if "file_name" in frame:
            source_files.update(frame["file_name"].dropna().astype(str))
    file_list = sorted(source_files)
    dataset_ids = selected_dataset_ids()
    if not dataset_ids:
        dataset_info = "No dataset loaded"
        file_info = "Counts remain at zero until data is loaded."
    else:
        dataset_info = (
            f"Dataset #{dataset_ids[0]}"
            if len(dataset_ids) == 1
            else f"{len(dataset_ids)} datasets selected"
        )
        if file_list:
            file_info = " · ".join(file_list[:3])
            if len(file_list) > 3:
                file_info += f" · +{len(file_list) - 3} more source files"
        else:
            file_info = "No source filenames recorded"
    st.markdown(
        f"""
        <header class="app-page-header">
          <div>
            <div class="eyebrow">NETWORK FINGERPRINTING LAB</div>
            <h1>{html.escape(str(current_page))}</h1>
          </div>
          <div class="file-info">
            <strong>{html.escape(dataset_info)}</strong><br>
            <span>{html.escape(file_info)}</span>
          </div>
        </header>
        """,
        unsafe_allow_html=True,
    )


def render_page_footer(flows, packets, experiment_count):
    source_files = set()
    for frame in (flows, packets):
        if "file_name" in frame:
            source_files.update(frame["file_name"].dropna().astype(str))
    stats = [
        ("Source files", len(source_files)),
        ("Packets loaded", len(packets)),
        ("Flows", len(flows)),
        ("Saved runs", experiment_count),
    ]
    stat_markup = "".join(
        f'<span class="footer-stat"><strong>{value:,}</strong>{label}</span>'
        for label, value in stats
    )
    st.markdown(
        f"""
        <footer class="app-footer">
          <div class="footer-title">Current dataset summary</div>
          <div class="footer-stats">{stat_markup}</div>
          <div class="footer-attribution">
            <strong>Created by Christopher Smith</strong><br>
            Ph.D. Student in Information Technology<br>
            Department of Computer and Information Sciences<br>
            Towson University<br>
            Towson, Maryland, USA<br>
            Fall 2026
          </div>
        </footer>
        """,
        unsafe_allow_html=True,
    )


def render_formula_profile(frame, show_details=False):
    st.subheader("Formula-based traffic story")
    try:
        profiled, summary = profile_traffic_flows(frame)
    except ValueError as exc:
        st.info(str(exc))
        return None, None

    label_text = (
        f"{summary['label_count']:,} of {summary['flow_count']:,} flow rows have "
        "application labels."
        if summary["label_column_available"]
        else f"No application labels are available across {summary['flow_count']:,} flow rows."
    )
    source_text = (
        f"{summary['source_file_count']:,} source files"
        if summary["source_file_count"]
        else "an unknown number of source files"
    )
    profile_text = ", ".join(
        f"{name}: {count:,}"
        for name, count in summary["profile_counts"].items()
    ) or "no rows could be profiled"
    st.write(
        f"The loaded data contain {summary['flow_count']:,} flow rows from {source_text}. "
        f"{label_text} Formula profiles were produced for "
        f"{summary['profiled_flow_count']:,} rows using "
        f"{', '.join(summary['feature_columns'])}. Relative activity groups: {profile_text}."
    )

    metric_columns = st.columns(4)
    metric_columns[0].metric("Profiled flows", summary["profiled_flow_count"])
    metric_columns[1].metric("Unprofiled flows", summary["unprofiled_flow_count"])
    metric_columns[2].metric("Network features", len(summary["feature_columns"]))
    metric_columns[3].metric("Labeled flows", summary["label_count"])
    profile_counts = pd.DataFrame(
        [
            {"Traffic profile": name, "Flows": count}
            for name, count in summary["profile_counts"].items()
        ]
    )
    if not profile_counts.empty:
        st.plotly_chart(
            px.bar(
                profile_counts,
                x="Traffic profile",
                y="Flows",
                title="Formula-derived relative traffic profiles",
            ),
            use_container_width=True,
        )
        st.caption(
            "Profiles are relative activity tiers calculated from numeric feature ranks "
            "within this dataset; they are not application labels or measured classifier scores."
        )

    with st.expander("Limitations and uncertainty"):
        st.markdown(
            "- The profile is a deterministic ranking heuristic, not a trained classifier "
            "or a calibrated probability. Its tiers describe relative activity within the "
            "currently loaded dataset.\n"
            "- At least three recognized numeric networking features must be available, "
            "and each profiled row must have values for at least three. Rows below that "
            "threshold remain visible but are not assigned a tier.\n"
            "- Feature correlations, tied values, missing data, capture composition, and "
            "the selected feature set can change the tiers. No ground-truth labels means "
            "accuracy, precision, recall, and F1 cannot be calculated.\n"
            "- These predictions describe traffic activity only. They do not identify an "
            "application, prove an experiment hypothesis, or replace a supervised RQ result."
        )
    if show_details:
        detail_columns = [
            "file_name", "flow_key", "application", "formula_traffic_profile",
            "formula_activity_score", "packets_per_second", "bytes_per_packet",
        ]
        available_detail_columns = [
            column for column in detail_columns if column in profiled.columns
        ]
        st.dataframe(
            profiled[available_detail_columns],
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Each result retains the source filename. Rate columns are calculated only "
            "when the required packet, byte, and duration inputs are valid."
        )
    return profiled, summary


def render_rq_data_analysis(frame, page):
    rq_code = page.split(" - ", maxsplit=1)[0]
    st.subheader(f"{page}: dataset-specific analysis")

    if rq_code == "RQ1":
        grouping = (
            "session_id"
            if "session_id" in frame and frame["session_id"].notna().any()
            else "file_name"
        )
        if grouping in frame:
            session_summary = (
                frame.assign(_session=frame[grouping].fillna("Unknown").astype(str))
                .groupby("_session", as_index=False)
                .agg(
                    **{
                        "Flow rows": ("_session", "size"),
                        "Distinct applications": (
                            "application",
                            "nunique",
                        ) if "application" in frame else ("_session", "nunique"),
                    }
                )
                .sort_values("Flow rows", ascending=False)
                .head(40)
            )
            st.plotly_chart(
                px.bar(
                    session_summary,
                    x="_session",
                    y="Flow rows",
                    color="Distinct applications",
                    title="RQ1 session-held-out coverage",
                    labels={"_session": grouping.replace("_", " ").title()},
                ),
                use_container_width=True,
            )
            st.caption(
                "RQ1 holds complete sessions out of training. This chart checks the "
                "number of flows and class coverage available in each split unit."
            )
        else:
            st.info("RQ1 session coverage is unavailable because the data has no session or source-file identifiers.")
        return

    if rq_code == "RQ2":
        if "environment" in frame and frame["environment"].notna().any():
            summary = (
                frame["environment"].fillna("Unknown").astype(str)
                .value_counts().rename_axis("Environment")
                .reset_index(name="Flow rows")
            )
            if "application" in frame:
                classes = (
                    frame.groupby("environment")["application"]
                    .nunique().rename("Application classes")
                )
                summary["Application classes"] = summary["Environment"].map(classes)
            st.plotly_chart(
                px.bar(
                    summary,
                    x="Environment",
                    y="Flow rows",
                    color="Application classes" if "Application classes" in summary else None,
                    title="RQ2 environment and class coverage",
                ),
                use_container_width=True,
            )
            st.caption(
                "RQ2 tests transfer to a held-out environment and scores only classes "
                "shared between train and test environments."
            )
        else:
            st.info("Environment metadata is missing; the fallback chart is source-file coverage, not an environment score.")
            if "file_name" in frame:
                source_counts = (
                    frame["file_name"].fillna("Unknown").astype(str)
                    .value_counts().head(40).rename_axis("Source file")
                    .reset_index(name="Flow rows")
                )
                st.plotly_chart(
                    px.bar(source_counts, x="Source file", y="Flow rows", title="RQ2 source-file coverage (environment missing)"),
                    use_container_width=True,
                )
        return

    if rq_code == "RQ3":
        labels = (
            frame["application"].fillna("Unlabeled").astype(str)
            if "application" in frame
            else pd.Series(["Unlabeled"] * len(frame), index=frame.index)
        )
        class_counts = (
            labels.value_counts().rename_axis("Application label")
            .reset_index(name="Flow rows")
        )
        st.plotly_chart(
            px.bar(
                class_counts,
                x="Application label",
                y="Flow rows",
                title="RQ3 known/held-out class coverage",
            ),
            use_container_width=True,
        )
        st.caption(
            "RQ3 holds selected labeled classes out as unknown. Unlabeled flows are "
            "not treated as ground-truth unknown applications."
        )
        return

    if rq_code == "RQ4":
        if "concurrency" in frame and frame["concurrency"].notna().any():
            counts = pd.to_numeric(frame["concurrency"], errors="coerce").dropna()
            concurrency_summary = (
                counts.value_counts().sort_index().rename_axis("Active applications")
                .reset_index(name="Flow rows")
            )
            st.plotly_chart(
                px.bar(
                    concurrency_summary,
                    x="Active applications",
                    y="Flow rows",
                    title="RQ4 flows by recorded concurrency",
                ),
                use_container_width=True,
            )
            st.caption("RQ4 compares 1–2 active applications with 3 or more using recorded concurrency metadata.")
        else:
            st.info("Concurrency metadata is missing; this packet-count view is descriptive only and does not replace the RQ4 split.")
            if "packet_count" in frame:
                st.plotly_chart(
                    px.histogram(frame, x="packet_count", nbins=30, title="RQ4 available flow packet-count distribution"),
                    use_container_width=True,
                )
        return

    if rq_code == "RQ5":
        if "bandwidth_mbps" in frame and frame["bandwidth_mbps"].notna().any():
            bandwidth = pd.to_numeric(frame["bandwidth_mbps"], errors="coerce")
            groups = pd.Series("Unclassified", index=frame.index, dtype="object")
            groups.loc[bandwidth < 10] = "Low (<10 Mbps)"
            groups.loc[bandwidth.between(10, 50, inclusive="both")] = "Medium (10–50 Mbps)"
            groups.loc[bandwidth > 50] = "High (>50 Mbps)"
            band_counts = (
                groups.value_counts().rename_axis("Bandwidth group")
                .reset_index(name="Flow rows")
            )
            st.plotly_chart(
                px.bar(
                    band_counts,
                    x="Bandwidth group",
                    y="Flow rows",
                    title="RQ5 measured bandwidth-group coverage",
                ),
                use_container_width=True,
            )
            st.caption("RQ5 evaluates the low, medium, and high bands only when numeric Mbps metadata is available.")
        else:
            st.info("Bandwidth metadata is missing; this flow-duration view is descriptive only and does not replace the RQ5 comparison.")
            if "flow_duration" in frame:
                st.plotly_chart(
                    px.histogram(frame, x="flow_duration", nbins=30, title="RQ5 available flow-duration distribution"),
                    use_container_width=True,
                )


def render_confusion_matrix(metrics, title):
    matrix = np.asarray(metrics.get("confusion_matrix", []))
    labels = metrics.get("class_labels", [])
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[0] != matrix.shape[1]:
        return
    if len(labels) != matrix.shape[0]:
        labels = [str(index) for index in range(matrix.shape[0])]
    figure = px.imshow(
        matrix,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        labels={"x": "Predicted class", "y": "Actual class", "color": "Flow rows"},
        title=title,
    )
    st.plotly_chart(figure, use_container_width=True)


def save_packet_experiment(name, rq, configuration, result, metrics=None):
    metrics = metrics or result.metrics
    packet_configuration = {
        **configuration,
        "analysis_unit": "packet",
        "split_group": "session_id with source-file fallback",
        "feature_columns": metrics.get("feature_columns", []),
    }
    db.save_experiment(
        name,
        rq,
        result.model_name,
        packet_configuration,
        metrics,
        result.predictions.tolist(),
    )
    st.markdown(f"**Packet-level result: {name}**")
    st.write(
        f"Classified {metrics.get('test_samples', len(result.predictions)):,} "
        "individual test packets. Packets from a capture session remain in the "
        "same train or test partition."
    )
    render_packet_activity(metrics, name)
    render_feature_importance(metrics, name)
    render_confusion_matrix(metrics, f"{name} — packet-level confusion matrix")
    render_experiment_formulas(
        metrics,
        "open_world" if rq == "RQ3" else "classification",
        rq,
    )


def render_packet_activity(metrics, title):
    activity = metrics.get("packet_activity")
    if metrics.get("analysis_unit") != "packet" or not isinstance(activity, list) or not activity:
        return
    activity_frame = pd.DataFrame(activity)
    if not {"application", "packets"}.issubset(activity_frame.columns):
        return
    st.markdown(f"**Packet activity by application — {title}**")
    st.plotly_chart(
        px.bar(
            activity_frame,
            x="application",
            y="packets",
            color="mean_packet_length_bytes"
            if "mean_packet_length_bytes" in activity_frame
            else None,
            hover_data=[
                column for column in (
                    "mean_payload_length_bytes",
                    "mean_interarrival_seconds",
                    "outbound_packet_share",
                    "inbound_packet_share",
                    "tcp_packet_share",
                    "udp_packet_share",
                    "other_packet_share",
                )
                if column in activity_frame
            ],
            labels={
                "application": "Inherited flow label",
                "packets": "Held-out packet count",
                "mean_packet_length_bytes": "Mean packet length (bytes)",
            },
            title=f"{title} — held-out packet activity by label",
        ),
        use_container_width=True,
    )
    st.dataframe(activity_frame, use_container_width=True, hide_index=True)
    st.caption(
        "Packet counts, sizes, payload lengths, inter-arrival times, direction, and "
        "protocol shares summarize the labeled test packets for this experiment's "
        "specific split or metadata group."
    )


def save_tier_comparison(outcomes, rq):
    comparison_metrics = {
        outcome["tier"]: float(outcome["metrics"]["macro_f1"])
        for outcome in outcomes
    }
    if not comparison_metrics:
        return
    low_score = next(
        (
            score for group, score in comparison_metrics.items()
            if group.startswith("Low")
        ),
        None,
    )
    high_score = next(
        (
            score for group, score in comparison_metrics.items()
            if group.startswith("High")
        ),
        None,
    )
    for outcome in outcomes:
        metrics = outcome["metrics"]
        metrics["comparison_metrics"] = comparison_metrics
        if rq == "RQ4":
            metrics["comparison_delta_macro_f1"] = (
                high_score - low_score
                if low_score is not None and high_score is not None
                else None
            )
        else:
            metrics["comparison_deltas"] = (
                {
                    group: score - low_score
                    for group, score in comparison_metrics.items()
                    if not group.startswith("Low")
                }
                if low_score is not None
                else {}
            )

        if outcome["analysis_unit"] == "packet":
            save_packet_experiment(
                outcome["name"],
                rq,
                outcome["configuration"],
                outcome["result"],
                metrics,
            )
        else:
            db.save_experiment(
                outcome["name"],
                rq,
                outcome["result"].model_name,
                outcome["configuration"],
                metrics,
                outcome["result"].predictions.tolist(),
            )
            render_feature_importance(metrics, outcome["name"])
            render_experiment_formulas(metrics, "classification", rq)


def render_feature_importance(metrics, title):
    importance = metrics.get("feature_importance")
    if not isinstance(importance, list) or not importance:
        return
    importance_frame = pd.DataFrame(importance)
    if not {"feature", "permutation_score_drop"}.issubset(importance_frame.columns):
        return
    importance_frame = importance_frame.sort_values(
        "permutation_score_drop", ascending=True
    )
    st.plotly_chart(
        px.bar(
            importance_frame,
            x="permutation_score_drop",
            y="feature",
            orientation="h",
            error_x="permutation_score_std"
            if "permutation_score_std" in importance_frame
            else None,
            color="impurity_importance"
            if "impurity_importance" in importance_frame
            else None,
            labels={
                "permutation_score_drop": "Macro F1 decrease after shuffling",
                "feature": "Network feature column",
                "impurity_importance": "Tree impurity importance",
            },
            title=f"{title} — individual feature comparison",
        ),
        use_container_width=True,
    )
    st.caption(
        "Every available numeric networking feature is used together in the model. "
        "Each bar measures the held-out Macro F1 change when only that feature column "
        "is shuffled; larger positive drops indicate greater predictive contribution. "
        "This is an association measure, not a causal effect."
    )


def render_saved_experiment_chart(metrics, rq, title):
    render_packet_activity(metrics, title)
    render_feature_importance(metrics, title)
    profile_counts = metrics.get("profile_counts")
    if isinstance(profile_counts, dict) and profile_counts:
        profile_frame = pd.DataFrame(
            [{"Traffic profile": name, "Flows": count}
             for name, count in profile_counts.items()]
        )
        st.plotly_chart(
            px.pie(
                profile_frame,
                names="Traffic profile",
                values="Flows",
                hole=0.35,
                title=f"{title} — relative traffic profile",
            ),
            use_container_width=True,
        )
        return "formula"

    if rq == "RQ1":
        render_confusion_matrix(metrics, f"{title} — actual vs predicted")
        return "classification"

    if rq == "RQ2":
        matrix = np.asarray(metrics.get("confusion_matrix", []))
        labels = metrics.get("class_labels", [])
        if matrix.ndim == 2 and matrix.shape[0] > 0 and matrix.shape[0] == matrix.shape[1]:
            if len(labels) != matrix.shape[0]:
                labels = [str(index) for index in range(matrix.shape[0])]
            size = len(labels)
            source, target, values = [], [], []
            for actual_index in range(size):
                for predicted_index in range(size):
                    count = int(matrix[actual_index, predicted_index])
                    if count > 0:
                        source.append(actual_index)
                        target.append(size + predicted_index)
                        values.append(count)
            if values:
                figure = go.Figure(go.Sankey(
                    node={"label": [f"Actual: {label}" for label in labels]
                          + [f"Predicted: {label}" for label in labels]},
                    link={"source": source, "target": target, "value": values},
                ))
                figure.update_layout(title=f"{title} — cross-environment class flows")
                st.plotly_chart(figure, use_container_width=True)
                return "classification"
        st.info("This saved RQ2 run has no usable confusion matrix to visualize.")
        return "classification"

    if rq == "RQ3":
        metric_names = {
            "closed_world_macro_f1": "Closed-world Macro F1",
            "open_world_macro_f1": "Open-world Macro F1",
            "unknown_detection_rate": "Unknown detection rate",
            "false_positive_rate_unseen": "Known-class rejection rate",
        }
        values = [
            {"Metric": label, "Score": metrics[key]}
            for key, label in metric_names.items()
            if isinstance(metrics.get(key), (int, float))
        ]
        if values:
            st.plotly_chart(
                px.bar(
                    pd.DataFrame(values), x="Metric", y="Score",
                    title=f"{title} — open-world performance",
                    range_y=[0, 1],
                ),
                use_container_width=True,
            )
            return "open_world"

    if rq == "RQ4" and isinstance(metrics.get("macro_f1"), (int, float)):
        figure = go.Figure(go.Indicator(
            mode="gauge+number",
            value=float(metrics["macro_f1"]),
            title={"text": str(metrics.get("concurrency_group", "Macro F1"))},
            gauge={"axis": {"range": [0, 1]}, "bar": {"color": "#54e6a6"}},
        ))
        figure.update_layout(title=f"{title} — concurrency result")
        st.plotly_chart(figure, use_container_width=True)
        return "classification"

    if rq == "RQ5" and isinstance(metrics.get("macro_f1"), (int, float)):
        bandwidth_group = str(metrics.get("bandwidth_group", "Bandwidth group"))
        figure = px.scatter(
            pd.DataFrame([{
                "Bandwidth group": bandwidth_group,
                "Macro F1": float(metrics["macro_f1"]),
            }]),
            x="Bandwidth group",
            y="Macro F1",
            range_y=[0, 1],
            title=f"{title} — bandwidth sensitivity",
        )
        figure.update_traces(marker={"size": 18})
        st.plotly_chart(figure, use_container_width=True)
        return "classification"

    matrix = np.asarray(metrics.get("confusion_matrix", []))
    if matrix.ndim == 2 and matrix.shape[0] > 0 and matrix.shape[0] == matrix.shape[1]:
        render_confusion_matrix(metrics, f"{title} — confusion matrix")
        return "classification"

    chart_metrics = [
        {"Metric": key.replace("_", " ").title(), "Score": value}
        for key, value in metrics.items()
        if isinstance(value, (int, float)) and np.isfinite(value)
    ]
    if chart_metrics:
        st.plotly_chart(
            px.bar(
                pd.DataFrame(chart_metrics),
                x="Metric",
                y="Score",
                title=f"{title} — recorded metrics",
            ),
            use_container_width=True,
        )
    else:
        st.info("This saved experiment contains no numeric result or confusion matrix to chart.")
    return "classification"


def render_experiment_formulas(metrics, formula_type, rq=None):
    st.markdown("**Formulas used for this experiment**")
    if metrics.get("analysis_unit") == "packet":
        st.latex(
            r"x_p=[L_p,B_p,\Delta t_p,d_p,"
            r"\mathbf{1}_{TCP},\mathbf{1}_{UDP},\mathbf{1}_{OTHER}]"
        )
        st.latex(
            r"\bar L_a=\frac{1}{N_a}\sum_{p\in a}L_p,"
            r"\qquad q_{\mathrm{out},a}="
            r"\frac{\#\{p\in a:d_p=1\}}{N_a}"
        )
        st.caption(
            "Each labeled packet is one sample. Packet length, payload length, "
            "inter-arrival time, direction, and transport indicators are used; "
            "addresses, ports, timestamps, and flow identifiers are excluded."
        )
    if formula_type == "formula":
        st.latex(
            r"s_i=\frac{1}{|F_i|}\sum_{f\in F_i}r_{i,f},"
            r"\qquad r_{i,\mathrm{IAT}}=1-\operatorname{rankpct}(x_i)"
        )
        st.latex(
            r"\text{tier}_i=\begin{cases}"
            r"\text{lower},&s_i\le Q_{1/3}\\"
            r"\text{middle},&Q_{1/3}<s_i\le Q_{2/3}\\"
            r"\text{higher},&s_i>Q_{2/3}"
            r"\end{cases}"
        )
        st.caption(
            "Feature percentile ranks and tier cutoffs are computed within the analyzed "
            "dataset. These are descriptive activity profiles, not accuracy scores."
        )
        return

    if metrics.get("feature_importance"):
        st.markdown("**Per-column comparison rules**")
        st.latex(
            r"I_j=F_{1,\mathrm{macro}}(X)-"
            r"\frac{1}{R}\sum_{r=1}^{R}"
            r"F_{1,\mathrm{macro}}(X_{\mathrm{shuffle}(j,r)})"
        )
        st.latex(
            r"G_j=\frac{\text{impurity reduction from splits on }j}"
            r"\text{total impurity reduction}"
        )
        st.caption(
            "I_j is the average test-score drop over repeated shuffles of column j "
            "while all other columns remain unchanged. G_j is the Random Forest's "
            "normalized impurity importance. Negative I_j means shuffling improved "
            "the score on this held-out sample."
        )

    if rq == "RQ1":
        st.markdown("**RQ1: session-held-out closed-world comparison**")
        st.latex(
            r"\mathrm{Accuracy}=\frac{\sum_i\mathbf{1}(y_i=\hat y_i)}{N}"
            r"=" + f"{float(metrics.get('accuracy', 0)):.4f}"
        )
        st.latex(
            r"F_{1,\mathrm{macro}}=\frac{1}{K}\sum_{k=1}^{K}"
            r"\frac{2P_kR_k}{P_k+R_k}"
            r"=" + f"{float(metrics.get('macro_f1', 0)):.4f}"
        )
        st.latex(r"\mathrm{Sessions}_{train}\cap\mathrm{Sessions}_{test}=\varnothing")
        st.caption(
            f"RQ1 compares {metrics.get('test_samples', 0):,} held-out flows or packets "
            "with their ground-truth labels; the session rule prevents capture overlap."
        )
        return

    if rq == "RQ2":
        training_f1 = metrics.get("training_macro_f1")
        test_f1 = metrics.get("macro_f1")
        shared_classes = metrics.get("shared_classes", [])
        st.markdown("**RQ2: held-out environment transfer comparison**")
        st.latex(
            r"F_{1,\mathrm{transfer}}=F_{1,\mathrm{macro}}"
            r"(\mathrm{held\text{-}out\ environment})"
            r"=" + f"{float(test_f1):.4f}"
            if isinstance(test_f1, (int, float))
            else r"F_{1,\mathrm{transfer}}=F_{1,\mathrm{macro}}"
        )
        if isinstance(training_f1, (int, float)) and isinstance(test_f1, (int, float)):
            st.latex(
                r"\Delta_{\mathrm{environment}}="
                r"F_{1,\mathrm{training}}-F_{1,\mathrm{transfer}}"
                r"=" + f"{float(training_f1 - test_f1):.4f}"
            )
        st.latex(
            r"C_{\mathrm{shared}}="
            r"\left|C_{\mathrm{train}}\cap C_{\mathrm{test}}\right|"
            r"=" + str(len(shared_classes))
        )
        st.caption(
            "The transfer gap compares training-set Macro F1 with held-out-environment "
            "Macro F1. Interpret it with the shared-class count and packet/flow sample "
            "sizes; it is descriptive, not a causal environment effect."
        )
        return

    if rq in {"RQ4", "RQ5"}:
        comparison_metrics = metrics.get("comparison_metrics", {})
        st.markdown(
            "**RQ4: concurrency-tier comparison**"
            if rq == "RQ4"
            else "**RQ5: bandwidth-band comparison**"
        )
        for group, score in comparison_metrics.items():
            st.latex(
                r"F_{1,\mathrm{macro}}("
                + str(group).replace("_", r"\ ")
                + r")=" + f"{float(score):.4f}"
            )
        if rq == "RQ4":
            st.latex(
                r"\Delta_{\mathrm{concurrency}}="
                r"F_{1,\mathrm{high}}-F_{1,\mathrm{low}}"
                r"=" + (
                    f"{float(metrics['comparison_delta_macro_f1']):.4f}"
                    if isinstance(metrics.get("comparison_delta_macro_f1"), (int, float))
                    else r"\mathrm{not\ available}"
                )
            )
            st.caption(
                "The delta compares high (3+) with low (1–2) active-app groups using "
                "the run's own labels and held-out sessions."
            )
        else:
            st.latex(
                r"\Delta_{\mathrm{band},b}="
                r"F_{1,b}-F_{1,\mathrm{low}}"
                r" \quad (b\in\{\mathrm{medium},\mathrm{high}\})"
            )
            for group, delta in metrics.get("comparison_deltas", {}).items():
                st.latex(
                    r"\Delta_{\mathrm{band}}("
                    + str(group).replace("_", r"\ ")
                    + r")=" + f"{float(delta):.4f}"
                )
            st.caption(
                "Each bandwidth-band score uses its own session-held-out subset. "
                "Compare bands only when their class coverage and packet/flow counts "
                "are adequate."
            )
        return

    if formula_type == "open_world" or rq == "RQ3":
        sample_unit = (
            "packets"
            if metrics.get("analysis_unit") == "packet"
            else "flows"
        )
        formulas = (
            ("closed_world_macro_f1", r"F_{1,\mathrm{closed}}^{\mathrm{macro}}"),
            ("open_world_macro_f1", r"F_{1,\mathrm{open}}^{\mathrm{macro}}"),
            ("unknown_detection_rate", r"\mathrm{Unknown\ detection}"),
            ("false_positive_rate_unseen", r"\mathrm{Known\ rejection\ rate}"),
        )
        for key, formula in formulas:
            if key in metrics:
                st.latex(formula + r"=" + f"{float(metrics[key]):.4f}")
        st.latex(
            r"\mathrm{Unknown\ detection}="
            r"\frac{\#\{\text{unseen predicted as UNKNOWN}\}}"
            r"\#\{\text{unseen test " + sample_unit + r"}\}"
        )
        st.latex(
            r"\mathrm{Known\ rejection\ rate}="
            r"\frac{\#\{\text{known predicted as UNKNOWN}\}}"
            r"\#\{\text{known test " + sample_unit + r"}\}"
        )
        st.latex(
            r"F_{1,\mathrm{macro}}="
            r"\frac{1}{K}\sum_{k=1}^{K}\frac{2P_kR_k}{P_k+R_k}"
        )
        st.caption(
            "Open-world Macro F1 is the class-wise F1 average over known and UNKNOWN "
            f"labels; the two rates use unseen and known test {sample_unit} respectively."
        )
        return

    if "accuracy" in metrics:
        st.latex(
            r"\mathrm{Accuracy}="
            r"\frac{\sum_{i=1}^{N}\mathbf{1}(y_i=\hat y_i)}{N}"
            r"=" + f"{float(metrics['accuracy']):.4f}"
        )
    if "macro_f1" in metrics:
        st.latex(
            r"\mathrm{Macro\ F1}="
            r"\frac{1}{K}\sum_{k=1}^{K}"
            r"\frac{2P_kR_k}{P_k+R_k}"
            r"=" + f"{float(metrics['macro_f1']):.4f}"
        )
    if "macro_precision" in metrics:
        st.latex(
            r"\mathrm{Macro\ precision}="
            r"\frac{1}{K}\sum_{k=1}^{K}\frac{TP_k}{TP_k+FP_k}"
            r"=" + f"{float(metrics['macro_precision']):.4f}"
        )
    if "macro_recall" in metrics:
        st.latex(
            r"\mathrm{Macro\ recall}="
            r"\frac{1}{K}\sum_{k=1}^{K}\frac{TP_k}{TP_k+FN_k}"
            r"=" + f"{float(metrics['macro_recall']):.4f}"
        )


pages = [
    "Research Overview", "Dataset Explorer", "Network Trace Analysis",
    "Network Fingerprinting", "Packet Extraction",
    "RQ1 - Controlled Evaluation", "RQ2 - Cross-Environment",
    "RQ3 - Open-World", "RQ4 - Traffic Concurrency",
    "RQ5 - Bandwidth Sensitivity", "Full Evaluation",
    "Research Sources and Methodology",
]
st.sidebar.title("Research Laboratory")
requested_view = st.query_params.get("view", "")
requested_pages = {
    "trace": "Network Trace Analysis",
    "evaluation": "Full Evaluation",
    "results": "Full Evaluation",
}
default_page = requested_pages.get(requested_view, pages[0])
if "navigation" not in st.session_state:
    st.session_state.navigation = default_page
page = st.sidebar.radio("Navigation", pages, key="navigation")
st.sidebar.caption("Use the navigation menu or the overview shortcuts to open each analysis.")
dataset_catalog = db.get_datasets()
dataset_options = [int(value) for value in dataset_catalog["id"].tolist()]
valid_dataset_ids = set(dataset_options)
st.session_state.dataset_selector = [
    int(value)
    for value in st.session_state.dataset_selector
    if int(value) in valid_dataset_ids
]
dataset_labels = {
    int(row["id"]): (
        f"#{int(row['id'])} {row['name']} — "
        f"{int(row['packet_count']):,} packets, {int(row['flow_count']):,} flows"
    )
    for _, row in dataset_catalog.iterrows()
}
st.sidebar.multiselect(
    "Datasets to analyze",
    options=dataset_options,
    format_func=lambda value: dataset_labels.get(value, f"Dataset #{value}"),
    key="dataset_selector",
)
st.session_state.selected_dataset_ids = selected_dataset_ids()
st.session_state.dataset_id = (
    st.session_state.selected_dataset_ids[0]
    if len(st.session_state.selected_dataset_ids) == 1
    else None
)
st.sidebar.caption(
    "Select one or more processed datasets. The packet and flow views combine only "
    "the selected dataset IDs."
)
st.sidebar.markdown("---")
st.sidebar.caption("System Status")
df_status = load_flows()
st.sidebar.markdown(f"<span class={'status-ok' if not df_status.empty else 'status-warn'}>Dataset: {'Loaded' if not df_status.empty else 'Not loaded'}</span>", unsafe_allow_html=True)
st.sidebar.markdown("<span class='status-warn'>Extraction: Idle</span>", unsafe_allow_html=True)
experiment_count = db.count_experiments() if selected_dataset_ids() else 0
st.sidebar.markdown(f"<span class={'status-ok' if experiment_count else 'status-warn'}>Models: {'Trained' if experiment_count else 'Not trained'}</span>", unsafe_allow_html=True)

page_flows = df_status
page_packets = load_packets()
render_page_header(page, page_flows, page_packets)
if "ingestion_notice" in st.session_state:
    render_ingestion_summary(st.session_state.pop("ingestion_notice"))

if page == "Research Overview":
    st.subheader("Encrypted Mobile Application Fingerprinting Research Laboratory")
    st.caption("Christopher Smith | Computer Science | Towson University")
    st.write(
        "A reproducible research application for extracting bidirectional encrypted network flows, "
        "engineering fingerprint features, and evaluating application-recognition methods under "
        "heterogeneous and concurrent traffic conditions."
    )
    overview_flows = page_flows
    overview_packets = page_packets
    overview_experiment_count = (
        db.count_experiments()
        if selected_dataset_ids()
        else 0
    )
    metric_columns = st.columns(4)
    metric_columns[0].metric("Captures", overview_packets["file_name"].nunique() if not overview_packets.empty else 0)
    metric_columns[1].metric("Packets loaded", len(overview_packets))
    metric_columns[2].metric("Bidirectional flows", len(overview_flows))
    metric_columns[3].metric("Saved evaluations", overview_experiment_count)

    shortcut_columns = st.columns(4)
    for column, target, label in zip(
        shortcut_columns,
        ["Dataset Explorer", "Network Trace Analysis", "Network Fingerprinting", "Full Evaluation"],
        ["Load captures", "Review packet trace", "Explore flow fingerprints", "Open full evaluation"],
    ):
        column.button(
            label,
            use_container_width=True,
            on_click=navigate_to,
            args=(target,),
        )

    if overview_flows.empty:
        st.info(
            "The counts above start at zero. Load a PCAP, PCAPNG, or CSV dataset "
            "(with or without application labels) to populate formula-based results."
        )
    else:
        render_formula_profile(overview_flows)
        distribution_columns = st.columns(2)
        if "application" in overview_flows:
            application_counts = (
                overview_flows["application"].fillna("Unknown").astype(str)
                .value_counts().rename_axis("Application").reset_index(name="Flows")
            )
            with distribution_columns[0]:
                st.plotly_chart(
                    px.bar(application_counts, x="Application", y="Flows", title="Flows by application"),
                    use_container_width=True,
                )
                st.caption("Each bar counts extracted bidirectional flows with that label; Unknown indicates missing application metadata.")
        if not overview_packets.empty and "protocol" in overview_packets:
            protocol_counts = (
                overview_packets["protocol"].fillna("OTHER").value_counts()
                .rename_axis("Protocol").reset_index(name="Packets")
            )
            with distribution_columns[1]:
                st.plotly_chart(
                    px.bar(protocol_counts, x="Protocol", y="Packets", title="Packets by transport protocol"),
                    use_container_width=True,
                )
                st.caption("Counts reflect IP packets retained by the extractor and grouped as TCP, UDP, or other transport.")

        if not overview_packets.empty:
            captures = sorted(overview_packets["file_name"].dropna().astype(str).unique())
            selected_capture = st.selectbox("Capture for packet-size timeline", captures)
            capture_trace = overview_packets[
                overview_packets["file_name"].astype(str) == selected_capture
            ].copy()
            capture_trace["timestamp"] = pd.to_numeric(capture_trace["timestamp"], errors="coerce")
            capture_trace = capture_trace.dropna(subset=["timestamp"]).sort_values("timestamp")
            if not capture_trace.empty:
                capture_trace["Elapsed time (s)"] = capture_trace["timestamp"] - capture_trace["timestamp"].min()
                if len(capture_trace) > 2000:
                    capture_trace = capture_trace.iloc[::max(1, len(capture_trace) // 2000)]
                st.plotly_chart(
                    px.line(
                        capture_trace,
                        x="Elapsed time (s)",
                        y="packet_length",
                        title=f"Packet size over time — {selected_capture}",
                        labels={"packet_length": "Packet size (bytes)"},
                    ),
                    use_container_width=True,
                )
                st.caption("This line plots extracted IP packet lengths in capture order; long traces are downsampled for display only.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Research objectives**")
        st.markdown("- Reconstruct bidirectional encrypted traffic flows\n- Compare RF, 1D-CNN, and an adapted FOAP-inspired method\n- Measure cross-environment, open-world, concurrency, and bandwidth effects")
    with c2:
        st.markdown("**Research questions**")
        st.markdown("- RQ1: closed-world accuracy and efficiency\n- RQ2: cross-environment generalization\n- RQ3: unseen application detection\n- RQ4: concurrent traffic\n- RQ5: bandwidth sensitivity")
    st.info("All experimentally reproduced metrics are generated only from processed data and saved model runs.")

elif page == "Dataset Explorer":
    tabs = st.tabs(["Sources", "Kaggle API", "Upload / directory", "Inventory", "Quality"])
    with tabs[0]:
        source_links()
        st.warning("The Kaggle Android malware dataset uses binary malware/benign labels and must not be used as an application identity benchmark.")
    with tabs[1]:
        st.write(
            "Paste a Kaggle dataset/competition page link or slug. The Kaggle API "
            "downloads the archive and sends its PCAP, PCAPNG, CSV, ZIP, or RAR files "
            "through the same local extractor as uploaded captures."
        )
        st.caption(
            "Authenticate with Kaggle's supported local API credentials and accept any "
            "dataset or competition rules on Kaggle first."
        )
        sample_choice = st.selectbox(
            "Sample Kaggle capture collection",
            ["Custom URL or slug", *SAMPLE_KAGGLE_DATASETS],
            key="sample_kaggle_dataset",
        )
        if st.session_state.get("last_kaggle_sample") != sample_choice:
            st.session_state.last_kaggle_sample = sample_choice
            if sample_choice in SAMPLE_KAGGLE_DATASETS:
                st.session_state.kaggle_source = SAMPLE_KAGGLE_DATASETS[sample_choice]["url"]
        for sample_name, sample in SAMPLE_KAGGLE_DATASETS.items():
            st.markdown(
                f"[{sample_name}]({sample['url']}) — {sample['description']}"
            )
        resource_type = st.selectbox(
            "Type for a plain slug (URLs auto-detect)",
            ["dataset", "competition"],
            format_func=lambda value: value.title(),
            key="kaggle_resource_type",
        )
        kaggle_source = st.text_input(
            "Kaggle URL or slug",
            key="kaggle_source",
            placeholder="https://www.kaggle.com/datasets/owner/dataset",
        )
        if st.button("Download Kaggle dataset"):
            try:
                kind, slug, downloaded_paths = download_kaggle_paths(
                    kaggle_source, resource_type
                )
                dataset_id = db.register_dataset(
                    f"Kaggle {slug}",
                    "Kaggle API",
                    json.dumps({"resource_type": kind, "slug": slug, "source": kaggle_source}),
                )
                result = process_candidate_paths(
                    dataset_id, [(path, path.name) for path in downloaded_paths], ""
                )
                st.session_state.pending_dataset_ids = [dataset_id]
                st.session_state.ingestion_notice = result
                st.rerun()
            except Exception as exc:
                st.error(f"Kaggle download or processing failed: {exc}")
    with tabs[2]:
        st.write(
            "Upload PCAP/PCAPNG/CSV/ZIP/RAR or enter an existing directory. "
            "Unlabeled CSV files can be analyzed when they provide at least three "
            "numeric networking columns."
        )
        uploaded = st.file_uploader(
            "Traffic files", type=["pcap", "pcapng", "csv", "zip", "rar", "7z", "tar", "tgz"],
            accept_multiple_files=True,
        )
        directory = st.text_input(
            "Dataset directory (optional)",
            "",
            placeholder="./data",
        )
        phone_ip = st.text_input(
            "Smartphone endpoint IP (optional)", key="phone_ip"
        )
        if st.button("Process files", type="primary"):
            candidate_paths = []
            if uploaded:
                temp_dir = Path(tempfile.mkdtemp(prefix="fingerprint_"))
                for upload_index, item in enumerate(uploaded):
                    saved = temp_dir / f"{upload_index:04d}_{Path(item.name).name}"
                    saved.write_bytes(item.getbuffer())
                    candidate_paths.append((saved, Path(item.name).name))
            if directory.strip():
                directory_path = Path(directory).expanduser()
                if directory_path.exists():
                    candidate_paths.extend(
                        (path, path.relative_to(directory_path).as_posix())
                        for path in directory_path.rglob("*")
                        if path.is_file()
                        and is_supported(path)
                        and not any(
                            part.startswith(".extracted_")
                            for part in path.relative_to(directory_path).parts
                        )
                    )
            if not candidate_paths:
                st.error("No supported files found.")
            else:
                dataset_id = db.register_dataset(
                    "Interactive upload",
                    "Local upload/directory",
                    json.dumps([source_name for _, source_name in candidate_paths]),
                )
                result = process_candidate_paths(
                    dataset_id,
                    candidate_paths,
                    phone_ip,
                    st.progress(0),
                )
                st.session_state.pending_dataset_ids = [dataset_id]
                st.session_state.ingestion_notice = result
                st.rerun()
    with tabs[3]:
        df = page_flows
        st.dataframe(df, use_container_width=True, hide_index=True)
    with tabs[4]:
        df = page_flows
        if df.empty:
            st.info("No extracted flows yet.")
        else:
            numeric = df.select_dtypes(include="number")
            missing = numeric.isna().mean().sort_values(ascending=False).to_frame("Missing ratio")
            st.dataframe(missing, use_container_width=True)
            if "application" in df:
                st.plotly_chart(px.bar(df["application"].fillna("Unknown").value_counts().head(30), title="Application distribution"), use_container_width=True)
            if "environment" in df:
                st.plotly_chart(px.bar(df["environment"].fillna("Unknown").value_counts(), title="Environment distribution"), use_container_width=True)

elif page == "Network Trace Analysis":
    packets = page_packets
    flows = page_flows
    if packets.empty:
        empty_trace_metrics = st.columns(2)
        empty_trace_metrics[0].metric("Total packets loaded", 0)
        empty_trace_metrics[1].metric("Total packets traced", 0)
        st.info("No packet records are available. Load a PCAP or PCAPNG in Dataset Explorer first.")
    else:
        capture_names = sorted(packets["file_name"].dropna().astype(str).unique())
        capture_options = ["All captures", *capture_names]
        selected_capture = st.selectbox("Capture", capture_options)
        protocol_options = ["All protocols", *sorted(packets["protocol"].dropna().astype(str).unique())]
        selected_protocol = st.selectbox("Transport protocol", protocol_options)
        endpoint_query = st.text_input("Filter source or destination IP", placeholder="For example, 192.0.2.10")

        trace = packets.copy()
        if selected_capture != "All captures":
            trace = trace[trace["file_name"].astype(str) == selected_capture]
        if selected_protocol != "All protocols":
            trace = trace[trace["protocol"].astype(str) == selected_protocol]
        if endpoint_query.strip():
            endpoint_match = (
                trace["src_ip"].fillna("").astype(str).str.contains(endpoint_query.strip(), regex=False)
                | trace["dst_ip"].fillna("").astype(str).str.contains(endpoint_query.strip(), regex=False)
            )
            trace = trace[endpoint_match]

        trace_metrics = st.columns(5)
        trace_metrics[0].metric("Total packets loaded", len(packets))
        trace_metrics[1].metric("Total packets traced", len(trace))
        trace_metrics[2].metric("TCP", int((trace["protocol"] == "TCP").sum()))
        trace_metrics[3].metric("UDP", int((trace["protocol"] == "UDP").sum()))
        trace_metrics[4].metric("Bytes", int(pd.to_numeric(trace["packet_length"], errors="coerce").fillna(0).sum()))

        if trace.empty:
            st.warning("No packet records match the selected filters.")
        else:
            timeline_tab, records_tab, flow_tab = st.tabs(
                ["Packet timeline", "Packet records", "Bidirectional flows"]
            )
            with timeline_tab:
                trace = trace.copy()
                trace["timestamp"] = pd.to_numeric(trace["timestamp"], errors="coerce")
                trace = trace.dropna(subset=["timestamp"]).sort_values(["file_name", "timestamp"])
                if not trace.empty:
                    trace["Elapsed time (s)"] = trace.groupby("file_name")["timestamp"].transform(
                        lambda values: values - values.min()
                    )
                    st.plotly_chart(
                        px.line(
                            trace,
                            x="Elapsed time (s)",
                            y="packet_length",
                            color="file_name" if selected_capture == "All captures" else "protocol",
                            title="Packet-size timeline",
                            labels={"packet_length": "Packet size (bytes)", "file_name": "Capture"},
                        ),
                        use_container_width=True,
                    )
                    st.caption("Packet lengths are shown by capture time. Filtering changes the plotted records; payload contents are not displayed.")
                protocol_counts = (
                    trace["protocol"].fillna("OTHER").value_counts()
                    .rename_axis("Protocol").reset_index(name="Packets")
                )
                st.plotly_chart(
                    px.bar(protocol_counts, x="Protocol", y="Packets", title="Protocol counts in filtered trace"),
                    use_container_width=True,
                )
                st.caption("The bars summarize the protocol mix for the current capture, protocol, and endpoint filters.")
            with records_tab:
                trace_columns = [
                    "file_name", "packet_index", "timestamp", "src_ip", "src_port",
                    "dst_ip", "dst_port", "protocol", "packet_length",
                    "payload_length", "tcp_flags", "direction", "iat", "flow_key",
                ]
                available_columns = [column for column in trace_columns if column in trace.columns]
                st.dataframe(trace[available_columns], use_container_width=True, hide_index=True)
                st.caption("One row represents an extracted IP packet. Payload bytes are counted but not shown; direction is relative to the configured or inferred phone endpoint.")
            with flow_tab:
                selected_flow_rows = flows
                if selected_capture != "All captures":
                    selected_flow_rows = selected_flow_rows[
                        selected_flow_rows["file_name"].astype(str) == selected_capture
                    ]
                flow_columns = [
                    "file_name", "flow_key", "application", "environment",
                    "packet_count", "total_bytes", "flow_duration", "packet_size_mean",
                    "iat_mean", "burst_count",
                ]
                shown_flow_columns = [column for column in flow_columns if column in selected_flow_rows.columns]
                if selected_flow_rows.empty:
                    st.info("No bidirectional flow met the minimum packet threshold for this capture.")
                else:
                    st.dataframe(selected_flow_rows[shown_flow_columns], use_container_width=True, hide_index=True)
                    if "packet_size_mean" in selected_flow_rows:
                        st.plotly_chart(
                            px.histogram(
                                selected_flow_rows,
                                x="packet_size_mean",
                                nbins=30,
                                title="Flow mean packet-size distribution",
                                labels={"packet_size_mean": "Mean packet size (bytes)"},
                            ),
                            use_container_width=True,
                        )
                        st.caption("This distribution compares flow-level mean packet sizes; it is descriptive, not an application classification result.")

elif page in {"Network Fingerprinting", "Packet Extraction"}:
    df = page_flows
    if df.empty:
        st.info("Load a PCAP, CSV, archive, or dataset directory in Dataset Explorer.")
    else:
        col1, col2, col3 = st.columns(3)
        app_values = ["All"] + sorted(df["application"].dropna().astype(str).unique().tolist())
        env_values = ["All"] + sorted(df["environment"].dropna().astype(str).unique().tolist())
        selected_app = col1.selectbox("Application", app_values)
        selected_env = col2.selectbox("Environment", env_values)
        filtered = df.copy()
        if selected_app != "All":
            filtered = filtered[filtered["application"].astype(str) == selected_app]
        if selected_env != "All":
            filtered = filtered[filtered["environment"].astype(str) == selected_env]
        col3.metric("Matching flows", len(filtered))

        if filtered.empty:
            st.warning("No flows match the selected filters.")
        else:
            seq = filtered.iloc[0].get("sequence")
            if isinstance(seq, dict) and "signed_sizes" in seq:
                sizes = seq["signed_sizes"]
                st.plotly_chart(px.bar(x=list(range(1, 65)), y=sizes, title="Signed packet-size sequence (first 64 packets)", labels={"x": "Packet", "y": "Normalized signed size"}), use_container_width=True)
            if "packet_size_mean" in filtered:
                st.plotly_chart(px.histogram(filtered, x="packet_size_mean", nbins=30, title="Packet-size mean distribution"), use_container_width=True)
            if "iat_mean" in filtered:
                st.plotly_chart(px.histogram(filtered, x="iat_mean", nbins=30, title="Inter-arrival time distribution"), use_container_width=True)
            if "flow_duration" in filtered:
                st.plotly_chart(px.histogram(filtered, x="flow_duration", nbins=30, title="Flow-duration distribution"), use_container_width=True)
            st.dataframe(filtered, use_container_width=True, hide_index=True)

elif page.startswith("RQ"):
    df = page_flows
    if not df.empty:
        render_rq_data_analysis(df, page)
    st.write(
        f"{page} uses its own split rule and required metadata. It saves measured "
        "supervised metrics only when the selected datasets provide the required labels "
        "and experimental fields. Formula profiles are exploratory, not a substitute score."
    )
    formula_results, formula_summary = (
        render_formula_profile(df) if not df.empty else (None, None)
    )
    if formula_results is not None and formula_summary is not None:
        rq_code = page.split(" - ", maxsplit=1)[0]
        if st.button(
            "Save formula-based exploratory result",
            key=f"{rq_code}_formula_result",
        ):
            # Store the relative tier counts and per-flow tier names, but do not write
            # accuracy-like fields: formula tiers have no ground-truth prediction target.
            db.save_experiment(
                f"{page} formula profile",
                f"{rq_code} formula",
                "Dataset-relative traffic profile (not a classifier)",
                {
                    "dataset_ids": selected_dataset_ids(),
                    "feature_columns": formula_summary["feature_columns"],
                    "profile_scope": "relative ranks within the currently loaded dataset",
                },
                {
                    "flow_count": formula_summary["flow_count"],
                    "profiled_flow_count": formula_summary["profiled_flow_count"],
                    "unprofiled_flow_count": formula_summary["unprofiled_flow_count"],
                    "label_count": formula_summary["label_count"],
                    "profile_counts": formula_summary["profile_counts"],
                },
                formula_results["formula_traffic_profile"].fillna("Unprofiled").astype(str).tolist(),
            )
            st.success("Formula-based exploratory result saved; it is not an accuracy score.")
    if df.empty:
        st.info(
            "No flow rows are available. Load a PCAP or CSV with at least three "
            "numeric networking features; labels are not required for formula profiles."
        )
    elif "application" not in df.columns or df["application"].notna().sum() == 0:
        st.warning(
            "Formula-based profiles above do not require labels. Supervised RQ metrics "
            "require application labels; malware/benign is not an application identity label."
        )
    else:
        if page.startswith("RQ1"):
            # RQ1 measures closed-world performance: sessions stay disjoint, while every
            # application class remains represented in the training data.
            trees = st.slider("Random Forest trees", 50, 1000, 300, 50)
            if st.button("Run RQ1 controlled evaluation", type="primary"):
                try:
                    train_df, test_df = split_by_session(df, random_seed=42)
                    result = evaluate_random_forest(
                        train_df, test_df, n_estimators=trees, random_seed=42
                    )
                    db.save_experiment(
                        "RQ1 session-held-out baseline", "RQ1", "Random Forest",
                        {"random_seed": 42, "n_estimators": trees,
                         "train_sessions": int(train_df["session_id"].nunique()) if "session_id" in train_df else len(train_df),
                         "test_sessions": int(test_df["session_id"].nunique()) if "session_id" in test_df else len(test_df)},
                        result.metrics, result.predictions.tolist(),
                    )
                    st.success("RQ1 evaluation completed and saved.")
                    st.json(result.metrics)
                    render_feature_importance(
                        result.metrics, "RQ1 session-held-out baseline"
                    )
                    render_confusion_matrix(
                        result.metrics, "RQ1 session-held-out confusion matrix"
                    )
                    render_experiment_formulas(result.metrics, "classification", "RQ1")
                    packet_df = load_labeled_packets()
                    if packet_df.empty:
                        st.info(
                            "No packet rows could be matched to labeled flows; "
                            "the flow-level RQ1 result is still available."
                        )
                    else:
                        try:
                            packet_train, packet_test = split_by_session(
                                packet_df, random_seed=42
                            )
                            packet_result = evaluate_packet_random_forest(
                                packet_train, packet_test,
                                n_estimators=trees, random_seed=42,
                            )
                            save_packet_experiment(
                                "RQ1 session-held-out packet evaluation",
                                "RQ1",
                                {"random_seed": 42, "n_estimators": trees},
                                packet_result,
                            )
                        except ValueError as exc:
                            st.warning(f"Packet-level RQ1 comparison unavailable: {exc}")
                except Exception as exc:
                    st.error(str(exc))
        elif page.startswith("RQ2"):
            # RQ2 treats one complete environment as the test domain, removes overlapping
            # sessions, and scores only application classes shared by both environments.
            environments = sorted(df["environment"].dropna().astype(str).unique()) if "environment" in df else []
            if len(environments) < 2:
                st.warning("RQ2 needs at least two labeled environments. Environment is read from capture names or CSV metadata.")
            else:
                test_environment = st.selectbox("Test environment", environments)
                trees = st.slider("Random Forest trees", 50, 1000, 300, 50, key="rq2_trees")
                if st.button("Run cross-environment evaluation", type="primary"):
                    try:
                        test_df = df[df["environment"].astype(str) == test_environment].copy()
                        train_df = df[df["environment"].astype(str) != test_environment].copy()
                        if "session_id" in df:
                            test_sessions = set(test_df["session_id"].dropna().astype(str))
                            train_df = train_df[~train_df["session_id"].astype(str).isin(test_sessions)]
                        shared_labels = set(train_df["application"].dropna().astype(str)) & set(test_df["application"].dropna().astype(str))
                        train_df = train_df[train_df["application"].astype(str).isin(shared_labels)]
                        test_df = test_df[test_df["application"].astype(str).isin(shared_labels)]
                        if len(shared_labels) < 2:
                            raise ValueError("The training and test environments must share at least two application classes.")
                        result = evaluate_random_forest(
                            train_df, test_df, n_estimators=trees, random_seed=42
                        )
                        metrics = {**result.metrics, "test_environment": test_environment,
                                   "shared_classes": sorted(shared_labels)}
                        db.save_experiment(
                            f"RQ2 held-out {test_environment}", "RQ2", "Random Forest",
                            {"test_environment": test_environment, "n_estimators": trees,
                             "random_seed": 42, "shared_classes": sorted(shared_labels)},
                            metrics, result.predictions.tolist(),
                        )
                        st.success(f"RQ2 evaluation on {test_environment} completed and saved.")
                        st.json(metrics)
                        render_feature_importance(
                            metrics, f"RQ2 held-out {test_environment}"
                        )
                        render_confusion_matrix(
                            metrics,
                            f"RQ2 confusion matrix — held-out {test_environment}",
                        )
                        render_experiment_formulas(metrics, "classification", "RQ2")
                        packet_df = load_labeled_packets()
                        if packet_df.empty or "environment" not in packet_df:
                            st.info(
                                "No packet rows with environment metadata were matched "
                                "to labeled flows; the flow-level RQ2 result is still available."
                            )
                        else:
                            packet_test = packet_df[
                                packet_df["environment"].astype(str) == test_environment
                            ].copy()
                            packet_train = packet_df[
                                packet_df["environment"].astype(str) != test_environment
                            ].copy()
                            if "session_id" in packet_df:
                                held_out_sessions = set(
                                    packet_test["session_id"].dropna().astype(str)
                                )
                                packet_train = packet_train[
                                    ~packet_train["session_id"].astype(str).isin(
                                        held_out_sessions
                                    )
                                ]
                            packet_shared_labels = (
                                set(packet_train["application"].dropna().astype(str))
                                & set(packet_test["application"].dropna().astype(str))
                            )
                            packet_train = packet_train[
                                packet_train["application"].astype(str).isin(
                                    packet_shared_labels
                                )
                            ]
                            packet_test = packet_test[
                                packet_test["application"].astype(str).isin(
                                    packet_shared_labels
                                )
                            ]
                            try:
                                if len(packet_shared_labels) < 2:
                                    raise ValueError(
                                        "The packet train and test environments must "
                                        "share at least two application classes."
                                    )
                                packet_result = evaluate_packet_random_forest(
                                    packet_train, packet_test,
                                    n_estimators=trees, random_seed=42,
                                )
                                save_packet_experiment(
                                    f"RQ2 held-out {test_environment} packet evaluation",
                                    "RQ2",
                                    {
                                        "test_environment": test_environment,
                                        "random_seed": 42,
                                        "n_estimators": trees,
                                        "shared_classes": sorted(packet_shared_labels),
                                    },
                                    packet_result,
                                    {
                                        **packet_result.metrics,
                                        "test_environment": test_environment,
                                        "shared_classes": sorted(packet_shared_labels),
                                    },
                                )
                            except ValueError as exc:
                                st.warning(f"Packet-level RQ2 comparison unavailable: {exc}")
                    except Exception as exc:
                        st.error(str(exc))
        elif page.startswith("RQ3"):
            # RQ3 withholds selected application labels from training, then uses the
            # maximum Random Forest class probability to reject uncertain test predictions.
            classes = sorted(df["application"].dropna().astype(str).unique()) if "application" in df else []
            if len(classes) < 3:
                st.warning("RQ3 requires at least three application classes: known classes for training plus at least one held-out class.")
            else:
                holdout = st.multiselect("Applications to hold out as unknown", classes)
                threshold = st.slider("Unknown rejection threshold", 0.0, 1.0, 0.6, 0.05)
                if st.button("Run open-world evaluation", type="primary"):
                    try:
                        result, metrics = run_open_world(
                            df, holdout, threshold=threshold, random_seed=42
                        )
                        db.save_experiment(
                            "RQ3 open-world threshold evaluation", "RQ3",
                            "Random Forest open-set threshold",
                            {"held_out_classes": holdout, "threshold": threshold, "random_seed": 42},
                            metrics, result.predictions.tolist(),
                        )
                        st.success("RQ3 evaluation completed and saved.")
                        st.json(metrics)
                        render_feature_importance(
                            metrics, "RQ3 open-world threshold evaluation"
                        )
                        render_confusion_matrix(
                            metrics,
                            "RQ3 open-world confusion matrix",
                        )
                        render_experiment_formulas(metrics, "open_world", "RQ3")
                        packet_df = load_labeled_packets()
                        if packet_df.empty:
                            st.info(
                                "No packet rows could be matched to labeled flows; "
                                "the flow-level RQ3 result is still available."
                            )
                        else:
                            try:
                                packet_result, packet_metrics = run_open_world_packets(
                                    packet_df,
                                    holdout,
                                    threshold=threshold,
                                    random_seed=42,
                                )
                                save_packet_experiment(
                                    "RQ3 open-world packet evaluation",
                                    "RQ3",
                                    {
                                        "held_out_classes": holdout,
                                        "threshold": threshold,
                                        "random_seed": 42,
                                    },
                                    packet_result,
                                    packet_metrics,
                                )
                            except ValueError as exc:
                                st.warning(f"Packet-level RQ3 comparison unavailable: {exc}")
                    except Exception as exc:
                        st.error(str(exc))
        elif page.startswith("RQ4"):
            # RQ4 separates flows by their recorded concurrency tier before making
            # session-held-out splits, so each score belongs to its own subset.
            if "concurrency" not in df or not df["concurrency"].notna().any():
                st.warning("RQ4 requires concurrency metadata (integer active-app count), available in CSV or capture filenames such as `concurrency_3`.")
            else:
                concurrency = pd.to_numeric(df["concurrency"], errors="coerce")
                if st.button("Run concurrency comparison", type="primary"):
                    flow_outcomes = []
                    packet_outcomes = []
                    packet_df = load_labeled_packets()
                    packet_concurrency = (
                        pd.to_numeric(packet_df["concurrency"], errors="coerce")
                        if "concurrency" in packet_df
                        else pd.Series(dtype=float)
                    )
                    for tier, mask in [
                        ("Low (1–2 apps)", concurrency.between(1, 2)),
                        ("High (3+ apps)", concurrency.ge(3)),
                    ]:
                        subset = df[mask].copy()
                        try:
                            train_df, test_df = split_by_session(subset, random_seed=42)
                            result = evaluate_random_forest(train_df, test_df, random_seed=42)
                            metrics = {**result.metrics, "concurrency_group": tier}
                            flow_outcomes.append({
                                "tier": tier,
                                "name": f"RQ4 {tier}",
                                "configuration": {
                                    "concurrency_group": tier,
                                    "random_seed": 42,
                                },
                                "result": result,
                                "metrics": metrics,
                                "analysis_unit": "flow",
                            })
                            if not packet_df.empty:
                                packet_tier = (
                                    packet_concurrency.between(1, 2)
                                    if tier.startswith("Low")
                                    else packet_concurrency.ge(3)
                                )
                                packet_subset = packet_df[packet_tier].copy()
                                try:
                                    packet_train, packet_test = split_by_session(
                                        packet_subset, random_seed=42
                                    )
                                    packet_result = evaluate_packet_random_forest(
                                        packet_train, packet_test, random_seed=42
                                    )
                                    packet_metrics = {
                                        **packet_result.metrics,
                                        "concurrency_group": tier,
                                    }
                                    packet_outcomes.append({
                                        "tier": tier,
                                        "name": f"RQ4 {tier} packet evaluation",
                                        "configuration": {
                                            "concurrency_group": tier,
                                            "random_seed": 42,
                                        },
                                        "result": packet_result,
                                        "metrics": packet_metrics,
                                        "analysis_unit": "packet",
                                    })
                                except ValueError as exc:
                                    st.warning(
                                        f"Packet-level {tier} comparison unavailable: {exc}"
                                    )
                        except ValueError as exc:
                            st.warning(f"{tier}: {exc}")
                    save_tier_comparison(flow_outcomes, "RQ4")
                    save_tier_comparison(packet_outcomes, "RQ4")
                    if packet_df.empty:
                        st.info(
                            "No packet rows could be matched to labeled flows; "
                            "RQ4 flow-level results are still available."
                        )
                    if flow_outcomes:
                        scores = [
                            {
                                "Concurrency": outcome["tier"],
                                "Macro F1": outcome["metrics"]["macro_f1"],
                            }
                            for outcome in flow_outcomes
                        ]
                        st.success("RQ4 results saved.")
                        st.dataframe(pd.DataFrame(scores), use_container_width=True, hide_index=True)
                        st.plotly_chart(px.bar(pd.DataFrame(scores), x="Concurrency", y="Macro F1", title="RQ4 macro F1"), use_container_width=True)
        else:
            # RQ5 uses measured metadata bands (<10, 10-50 inclusive, >50 Mbps);
            # each nonempty band is split and evaluated independently.
            if "bandwidth_mbps" not in df or not df["bandwidth_mbps"].notna().any():
                st.warning("RQ5 requires numeric bandwidth metadata in Mbps, from CSV or the capture filename.")
            else:
                bandwidth = pd.to_numeric(df["bandwidth_mbps"], errors="coerce")
                if st.button("Run bandwidth sensitivity evaluation", type="primary"):
                    flow_outcomes = []
                    packet_outcomes = []
                    packet_df = load_labeled_packets()
                    packet_bandwidth = (
                        pd.to_numeric(packet_df["bandwidth_mbps"], errors="coerce")
                        if "bandwidth_mbps" in packet_df
                        else pd.Series(dtype=float)
                    )
                    for tier, mask in [
                        ("Low (<10 Mbps)", bandwidth.lt(10)),
                        ("Medium (10–50 Mbps)", bandwidth.ge(10) & bandwidth.le(50)),
                        ("High (>50 Mbps)", bandwidth.gt(50)),
                    ]:
                        subset = df[mask].copy()
                        try:
                            train_df, test_df = split_by_session(subset, random_seed=42)
                            result = evaluate_random_forest(train_df, test_df, random_seed=42)
                            metrics = {**result.metrics, "bandwidth_group": tier}
                            flow_outcomes.append({
                                "tier": tier,
                                "name": f"RQ5 {tier}",
                                "configuration": {
                                    "bandwidth_group": tier,
                                    "random_seed": 42,
                                },
                                "result": result,
                                "metrics": metrics,
                                "analysis_unit": "flow",
                            })
                            if not packet_df.empty:
                                packet_tier = (
                                    packet_bandwidth.lt(10)
                                    if tier.startswith("Low")
                                    else packet_bandwidth.le(50)
                                    if tier.startswith("Medium")
                                    else packet_bandwidth.gt(50)
                                )
                                packet_subset = packet_df[packet_tier].copy()
                                try:
                                    packet_train, packet_test = split_by_session(
                                        packet_subset, random_seed=42
                                    )
                                    packet_result = evaluate_packet_random_forest(
                                        packet_train, packet_test, random_seed=42
                                    )
                                    packet_metrics = {
                                        **packet_result.metrics,
                                        "bandwidth_group": tier,
                                    }
                                    packet_outcomes.append({
                                        "tier": tier,
                                        "name": f"RQ5 {tier} packet evaluation",
                                        "configuration": {
                                            "bandwidth_group": tier,
                                            "random_seed": 42,
                                        },
                                        "result": packet_result,
                                        "metrics": packet_metrics,
                                        "analysis_unit": "packet",
                                    })
                                except ValueError as exc:
                                    st.warning(
                                        f"Packet-level {tier} comparison unavailable: {exc}"
                                    )
                        except ValueError as exc:
                            st.warning(f"{tier}: {exc}")
                    save_tier_comparison(flow_outcomes, "RQ5")
                    save_tier_comparison(packet_outcomes, "RQ5")
                    if packet_df.empty:
                        st.info(
                            "No packet rows could be matched to labeled flows; "
                            "RQ5 flow-level results are still available."
                        )
                    if flow_outcomes:
                        scores = [
                            {
                                "Bandwidth": outcome["tier"],
                                "Macro F1": outcome["metrics"]["macro_f1"],
                            }
                            for outcome in flow_outcomes
                        ]
                        st.success("RQ5 results saved.")
                        st.dataframe(pd.DataFrame(scores), use_container_width=True, hide_index=True)
                        st.plotly_chart(px.bar(pd.DataFrame(scores), x="Bandwidth", y="Macro F1", title="RQ5 macro F1"), use_container_width=True)

elif page == "Full Evaluation":
    st.caption("Reference values are manuscript-reported. Independently reproduced results come only from saved runs.")
    evaluation_flows = page_flows
    if evaluation_flows.empty:
        st.info("Load a dataset to generate label-free formula-based traffic results.")
    else:
        render_formula_profile(evaluation_flows, show_details=True)
    reference_data = {
        "RQ1 - Controlled accuracy": pd.DataFrame([
            {"Model": "Random Forest", "Accuracy": 0.784, "Macro F1": 0.771},
            {"Model": "1D-CNN", "Accuracy": 0.826, "Macro F1": 0.814},
            {"Model": "FOAP", "Accuracy": 0.851, "Macro F1": 0.842},
        ]),
        "RQ2 - Cross-environment Macro F1": pd.DataFrame([
            {"Environment": env, "Random Forest": rf, "1D-CNN": cnn, "FOAP": foap}
            for env, rf, cnn, foap in [
                ("Qom", 0.612, 0.648, 0.689),
                ("Tehran", 0.587, 0.629, 0.664),
                ("Baghdad", 0.554, 0.596, 0.631),
            ]
        ]),
        "RQ3 - Open-world": pd.DataFrame([
            {"Model": model, "Closed F1": closed, "Open F1": opened, "Unseen FPR": fpr}
            for model, closed, opened, fpr in [
                ("Random Forest", 0.771, 0.528, 0.342),
                ("1D-CNN", 0.814, 0.573, 0.295),
                ("FOAP", 0.842, 0.718, 0.146),
            ]
        ]),
        "RQ4 - Traffic concurrency": pd.DataFrame([
            {"Model": model, "Low concurrency": low, "High concurrency": high}
            for model, low, high in [
                ("Random Forest", 0.795, 0.618),
                ("1D-CNN", 0.831, 0.654),
                ("FOAP", 0.858, 0.706),
            ]
        ]),
        "RQ5 - Bandwidth sensitivity": pd.DataFrame([
            {"Model": model, "Low bandwidth": low, "Medium bandwidth": medium, "High bandwidth": high}
            for model, low, medium, high in [
                ("Random Forest", 0.684, 0.769, 0.792),
                ("1D-CNN", 0.712, 0.810, 0.834),
                ("FOAP", 0.749, 0.836, 0.855),
            ]
        ]),
    }
    selected_result = st.selectbox("Research question", list(reference_data))
    reported = reference_data[selected_result]
    st.subheader("Reported in Research Manuscript")
    st.dataframe(reported, use_container_width=True, hide_index=True)
    if "Model" in reported.columns:
        reported_plot = reported.melt(id_vars="Model", var_name="Metric", value_name="Score")
        st.plotly_chart(
            px.bar(reported_plot, x="Model", y="Score", color="Metric", barmode="group",
                   title=f"{selected_result} — manuscript reference"),
            use_container_width=True,
        )
        st.caption("Bars show the manuscript-reported reference scores for the selected research question, not measurements from the currently loaded captures.")
    else:
        reported_plot = reported.melt(id_vars="Environment", var_name="Model", value_name="Macro F1")
        st.plotly_chart(
            px.bar(reported_plot, x="Environment", y="Macro F1", color="Model", barmode="group",
                   title=f"{selected_result} — manuscript reference"),
            use_container_width=True,
        )
        st.caption("Bars compare manuscript-reported Macro F1 by environment and model; they are reference values, not independently reproduced results.")

    st.subheader("Independently Reproduced Results")
    experiments_df = db.get_experiments()
    if experiments_df.empty:
        st.info("Not Yet Evaluated.")
    else:
        rows = []
        ordered_experiments = experiments_df.iloc[::-1]
        for run_number, (_, row) in enumerate(ordered_experiments.iterrows(), start=1):
            metrics = row["metrics"]
            rows.append({
                "Run": run_number,
                "Created": row["created_at"],
                "Model": row["model_name"], "RQ": row["rq"],
                **metrics,
                "Accuracy": metrics.get("accuracy"),
                "Macro F1": metrics.get("macro_f1"),
                "Unknown rejection": metrics.get("unknown_rejection_rate"),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        for run_number, (_, row) in enumerate(ordered_experiments.iterrows(), start=1):
            metrics = row["metrics"]
            rq = str(row["rq"] or "").split(" ", maxsplit=1)[0]
            experiment_title = (
                f"Run {run_number}: {row['name']} — {row['model_name']}"
            )
            with st.expander(experiment_title):
                formula_type = render_saved_experiment_chart(
                    metrics, rq, f"Run {run_number}: {row['name']}"
                )
                render_experiment_formulas(metrics, formula_type, rq)

elif page == "Research Sources and Methodology":
    st.subheader("Datasets and research sources")
    source_links()
    st.markdown(
        "**Method safeguards:** session-level train/test splitting; training-only scaling; "
        "no IP addresses or ports in predictive features; explicit provenance; random seed logging; "
        "and no cross-dataset merging without a documented protocol."
    )
    with st.expander("Dataset limitations"):
        st.markdown(
            "- **Label granularity:** packet labels are inherited from their matched "
            "flow. Incorrect or coarse flow labels therefore affect every packet in that flow.\n"
            "- **Capture coverage:** scores depend on the applications, devices, "
            "environments, sessions, and capture conditions actually present. A class "
            "represented by too few independent sessions cannot support a leakage-safe "
            "train/test comparison.\n"
            "- **Uneven samples:** class imbalance, unequal packet counts, and different "
            "capture durations can make aggregate scores favor well-represented sources. "
            "Always compare sample counts and confusion matrices with the headline metric.\n"
            "- **Missing metadata:** environment, concurrency, and bandwidth may be "
            "missing or inferred from capture names. RQ2, RQ4, and RQ5 comparisons are "
            "not valid when the required metadata is absent, inconsistent, or not measured.\n"
            "- **Packet scope:** the extractor retains supported IPv4 TCP/UDP/other IP "
            "packets, not every possible link-layer frame. Packet models use packet "
            "metadata only; encrypted application payloads are not decoded. Repeated "
            "packets from one flow are correlated and are not independent capture sessions.\n"
            "- **Generalization:** feature-importance values and formula-based tiers are "
            "dataset-relative associations. They are sensitive to correlated features, "
            "missing values, dataset composition, and the selected feature set; they do "
            "not establish causation or performance on unseen datasets."
        )

footer_flows = page_flows
footer_packets = page_packets
footer_experiment_count = (
    db.count_experiments()
    if selected_dataset_ids()
    else 0
)
render_page_footer(
    footer_flows,
    footer_packets,
    footer_experiment_count,
)
