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

from src.analysis import (
    build_rq3_packet_comparison,
    choose_packet_size_comparison_column,
    normalize_network_columns,
    per_class_f1_scores,
    profile_traffic_flows,
    rank_packet_columns,
    summarize_packet_timing,
)
from src.database import ResearchDatabase
from src.extraction import extract_pcap, iter_archive_files, is_supported
from src.kaggle import parse_kaggle_resource
from src.models import (
    FEATURE_COLUMNS, evaluate_packet_random_forest, evaluate_random_forest,
    run_open_world_packets, split_by_session,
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

RQ3_MODEL_REFERENCE = pd.DataFrame([
    {"Model": model, "Closed F1": closed, "Open F1": opened, "Unseen FPR": fpr}
    for model, closed, opened, fpr in [
        ("Random Forest", 0.771, 0.528, 0.342),
        ("1D-CNN", 0.814, 0.573, 0.295),
        ("FOAP", 0.842, 0.718, 0.146),
    ]
])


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


def render_chart_explanation(paragraphs, formulas):
    if len(paragraphs) < 3:
        raise ValueError("Research charts require at least three explanation paragraphs.")
    st.markdown("**What this chart shows**")
    for paragraph in paragraphs:
        st.markdown(paragraph)
    if formulas:
        st.markdown("**Formulas represented**")
        for formula in formulas:
            st.latex(formula)


def render_rq_data_analysis(frame, page, packet_frame=None):
    rq_code = page.split(" - ", maxsplit=1)[0]
    packet_frame = packet_frame if packet_frame is not None else pd.DataFrame()
    stories = {
        "RQ1": (
            "RQ1 — Packet-size relationship",
            "Compare packet travel-time gaps with packet length and one reproducibly "
            "selected size-like column. This is the focused three-column baseline.",
        ),
        "RQ2": (
            "RQ2 — Packet timing and capture duration",
            "Follow packet inter-arrival gaps inside each capture, then compare the "
            "first-to-last observed duration across captures.",
        ),
        "RQ3": (
            "RQ3 — Predictions and uncertainty risk",
            "Hold application classes out as unknown, inspect packet predictions, "
            "and quantify model uncertainty without presenting it as calibrated error risk.",
        ),
    }
    story_title, story_intro = stories.get(
        rq_code, (page, "Packet-level research analysis.")
    )
    st.subheader(story_title)
    st.write(story_intro)

    if rq_code == "RQ1":
        if packet_frame.empty:
            st.info("RQ1 needs extracted packet rows for its three-column comparison.")
            return
        random_column = choose_packet_size_comparison_column(
            packet_frame, random_seed=42 + sum(selected_dataset_ids())
        )
        if random_column is None:
            st.info(
                "RQ1 needs an additional numeric size-like column, such as "
                "payload_length, alongside packet_length and iat."
            )
            return
        columns = ["iat", "packet_length"]
        columns.append(random_column)
        if any(column not in packet_frame for column in columns):
            st.warning(
                "RQ1 needs packet inter-arrival time, packet length, and one available "
                "size-like comparison column."
            )
            return
        comparison = packet_frame[columns].apply(
            pd.to_numeric, errors="coerce"
        ).replace([np.inf, -np.inf], np.nan).dropna()
        if comparison.empty:
            st.info("RQ1 found no complete numeric packet rows for these columns.")
            return
        st.write(
            f"RQ1 compares **inter-arrival time**, **packet length**, and the "
            f"seeded selection **{random_column}** using {len(comparison):,} packets."
        )
        chart_frame = comparison.sample(
            n=min(len(comparison), 5000), random_state=42
        )
        hover_columns = [
            column for column in ("application", "file_name")
            if column in packet_frame
        ]
        if hover_columns:
            chart_frame = chart_frame.join(packet_frame[hover_columns])
        st.plotly_chart(
            px.scatter(
                chart_frame,
                x="iat",
                y="packet_length",
                color=random_column,
                hover_data=hover_columns,
                labels={
                    "iat": "Packet inter-arrival time (seconds)",
                    "packet_length": "Packet length (bytes)",
                    random_column: f"Selected size-like column: {random_column}",
                },
                title=f"RQ1 — packet length vs travel-time gap, colored by {random_column}",
            ),
            use_container_width=True,
        )
        render_chart_explanation(
            (
                f"The horizontal axis is packet inter-arrival time in seconds, and the "
                f"vertical axis is packet length in bytes. Point color encodes the "
                f"selected size-like column `{random_column}`.",
                f"Each point is one packet with complete numeric values for all three "
                f"columns. The plot is capped at 5,000 deterministic sample points "
                f"when a capture set is larger.",
                "Clusters or trends show association among these recorded fields. "
                "They do not establish that packet length causes timing differences, "
                "and repeated packets from a capture are correlated observations.",
            ),
            (
                r"x_i=\Delta t_i=t_i-t_{i-1},\qquad y_i=L_i",
                r"\mathrm{color}_i=S_i,\quad "
                "S_i=\\text{selected size-like packet column}",
            ),
        )
        correlation = comparison.corr(method="spearman")
        st.plotly_chart(
            px.imshow(
                correlation,
                text_auto=".2f",
                color_continuous_scale="RdBu",
                zmin=-1,
                zmax=1,
                title="RQ1 — rank correlation across the three selected columns",
            ),
            use_container_width=True,
        )
        render_chart_explanation(
            (
                "Each heatmap cell compares the ranks of one selected packet column "
                "with another: inter-arrival time, packet length, or the selected "
                f"size-like field `{random_column}`.",
                "Values near +1 indicate that larger ranks tend to occur together; "
                "values near −1 indicate that larger ranks in one column tend to "
                "align with smaller ranks in the other.",
                "Rank correlation is less sensitive to measurement scale than raw "
                "covariance, but ties, missing rows, capture mix, and correlated "
                "packets affect interpretation. It is not a causal or classifier score.",
            ),
            (
                r"\rho_s(X,Y)=\operatorname{corr}(\operatorname{rank}(X),"
                r"\operatorname{rank}(Y))",
                r"\rho_s=1-\frac{6\sum_i d_i^2}{n(n^2-1)}"
                r"\quad\text{(no tied ranks)}",
            ),
        )
        ranked_columns = rank_packet_columns(comparison, columns)
        rank_labels = {
            f"{column}_rank_desc": f"{column} rank (descending)"
            for column in columns
        }
        ranked_columns = ranked_columns.rename(columns=rank_labels)
        packet_details = [
            column for column in ("file_name", "packet_index", "application")
            if column in packet_frame
        ]
        if packet_details:
            ranked_columns = ranked_columns.join(
                packet_frame.loc[ranked_columns.index, packet_details]
            )
        top_ranked = ranked_columns.sort_values(
            "packet_length rank (descending)"
        ).head(20)
        st.subheader("Packet and size ranking")
        st.write(
            "Ranks are calculated across all complete packet rows in the selected "
            "datasets. Rank 1 is the largest value; tied values share the same rank. "
            "The chart and table show the 20 packets with the largest packet lengths."
        )
        rank_hover_columns = [
            column for column in (
                "iat rank (descending)",
                f"{random_column} rank (descending)",
                "file_name",
                "packet_index",
                "application",
            )
            if column in top_ranked
        ]
        st.plotly_chart(
            px.bar(
                top_ranked,
                x="packet_length rank (descending)",
                y="packet_length",
                color=random_column,
                hover_data=rank_hover_columns,
                labels={
                    "packet_length rank (descending)": "Packet-length rank",
                    "packet_length": "Packet length (bytes)",
                    random_column: f"Selected size-like column: {random_column}",
                },
                title="RQ1 — largest packets with descending size ranks",
            ),
            use_container_width=True,
        )
        render_chart_explanation(
            (
                "Each bar represents one of the 20 largest complete packet records, "
                "ordered by descending packet length; its color shows the selected "
                f"size-like value `{random_column}`.",
                "Hover details include the other column ranks and capture/label fields "
                "when available. The table below lists the packet's values and ranks "
                "for inter-arrival time, packet length, and the selected size column.",
                "Ranks compare values across the selected dataset set, not within a "
                "single capture. Ties share a rank, and size rankings are descriptive "
                "rather than evidence of application identity or causation.",
            ),
            (
                r"R_j(i)=1+\#\{k:X_{k,j}>X_{i,j}\}",
                r"j\in\{\mathrm{packet\ length},\mathrm{IAT},"
                r"\mathrm{selected\ size\ column}\}",
            ),
        )
        ranked_table_columns = [
            column for column in (
                "file_name",
                "packet_index",
                "application",
                "packet_length",
                f"{random_column}",
                "iat",
                "packet_length rank (descending)",
                f"{random_column} rank (descending)",
                "iat rank (descending)",
            )
            if column in top_ranked
        ]
        st.dataframe(
            top_ranked[ranked_table_columns],
            use_container_width=True,
            hide_index=True,
        )
        size_column = columns[2]
        st.latex(
            r"\Delta t_i=t_i-t_{i-1},\qquad "
            r"\rho_s(X,Y)=\operatorname{Spearman}(X,Y)"
        )
        st.caption(
            f"The third column is selected reproducibly from available size-like "
            f"packet columns (seed {42 + sum(selected_dataset_ids())}); here it is "
            f"`{size_column}`. Rank correlations describe association, not causation. "
            "The scatter uses at most 5,000 deterministic sample points."
        )
        return

    if rq_code == "RQ2":
        timing, summary = summarize_packet_timing(packet_frame)
        if timing.empty or summary.empty:
            st.info("RQ2 needs packet timestamps to review travel-time gaps and capture duration.")
            return
        travel_times = timing[
            timing["_interarrival"].gt(0)
            & np.isfinite(timing["_interarrival"])
        ]
        if travel_times.empty:
            st.info("RQ2 has timestamps but no positive packet inter-arrival gaps.")
            return
        capture_order = summary.sort_values(
            "packets", ascending=False
        ).head(20)["_capture"]
        travel_times = travel_times[travel_times["_capture"].isin(capture_order)]
        if len(travel_times) > 10000:
            travel_times = travel_times.sample(n=10000, random_state=42)
        capture_summary = summary[summary["_capture"].isin(capture_order)]
        if "protocol" in travel_times:
            protocol_mix = (
                travel_times["protocol"].fillna("OTHER").astype(str)
                .value_counts()
                .rename_axis("Protocol")
                .reset_index(name="Positive packet gaps")
            )
            st.plotly_chart(
                px.pie(
                    protocol_mix,
                    names="Protocol",
                    values="Positive packet gaps",
                    hole=0.35,
                    title="RQ2 — protocol share of observed packet travel-time gaps",
                ),
                use_container_width=True,
            )
            render_chart_explanation(
                (
                    "The slices show how positive packet inter-arrival gaps are "
                    "distributed across TCP, UDP, and other transport categories.",
                    "Each count includes only gaps greater than zero; each percentage "
                    "is relative to the positive gaps visible in the selected captures.",
                    "This describes which transports contribute the observed timing "
                    "samples. It does not imply a protocol-specific latency or account "
                    "for packet loss, clock precision, or differing capture conditions.",
                ),
                (
                    r"N_q=\#\{i:\mathrm{protocol}_i=q,\Delta t_i>0\}",
                    r"P(q)=\frac{N_q}{\sum_{q'}N_{q'}}\times100\%",
                ),
            )
        st.write(
            f"RQ2 reviews {len(travel_times):,} positive packet travel-time gaps "
            f"across {len(capture_summary):,} captures."
        )
        scatter_columns = [
            column for column in (
                "_capture", "_elapsed_seconds", "_interarrival",
                "packet_length", "payload_length", "protocol",
            )
            if column in travel_times
        ]
        travel_scatter = travel_times[scatter_columns].copy()
        if "packet_length" in travel_scatter:
            x_column = "packet_length"
            x_label = "Packet length (bytes)"
        else:
            x_column = "_elapsed_seconds"
            x_label = "Elapsed time in capture (seconds)"
        if len(travel_scatter) > 10000:
            travel_scatter = travel_scatter.sample(n=10000, random_state=42)
        hover_columns = [
            column for column in (
                "_capture", "_elapsed_seconds", "payload_length", "protocol",
            )
            if column in travel_scatter and column != x_column
        ]
        scatter_labels = {
            "_capture": "Capture",
            "_elapsed_seconds": "Elapsed time in capture (seconds)",
            "_interarrival": "Packet travel-time gap / inter-arrival (seconds)",
            "packet_length": "Packet length (bytes)",
            "payload_length": "Payload length (bytes)",
            "protocol": "Transport protocol",
        }
        st.plotly_chart(
            px.scatter(
                travel_scatter,
                x=x_column,
                y="_interarrival",
                color="protocol" if "protocol" in travel_scatter else "_capture",
                hover_data=hover_columns,
                labels=scatter_labels,
                title="RQ2 — compare packet travel-time gaps with labeled packet columns",
            ),
            use_container_width=True,
        )
        scatter_equations = (
            (
                r"x_i=L_i,\qquad y_i=\Delta t_i=t_i-t_{i-1}",
                r"\mathrm{color}_i=\mathrm{protocol}_i",
            )
            if x_column == "packet_length"
            else (
                r"x_i=t_i-\min_{j\in c(i)}t_j,\qquad "
                r"y_i=\Delta t_i=t_i-t_{i-1}",
                r"\mathrm{color}_i=\mathrm{protocol}_i",
            )
        )
        render_chart_explanation(
            (
                f"The horizontal axis is {x_label.lower()}, while the vertical axis "
                "is the positive time gap since the preceding packet in that capture.",
                "Point colors distinguish transport protocols. Hover details provide "
                "capture name, elapsed capture time, payload length, and protocol when "
                "those columns are present.",
                "The scatter compares packet size or position within the capture with "
                "each recorded gap. It is descriptive: timestamp gaps are not one-way "
                "network latency or round-trip time.",
            ),
            scatter_equations,
        )
        st.plotly_chart(
            px.box(
                travel_times,
                x="_capture",
                y="_interarrival",
                points=False,
                labels={
                    "_capture": "Capture",
                    "_interarrival": "Inter-arrival time (seconds)",
                },
                title="RQ2 — packet travel-time gaps by capture",
            ),
            use_container_width=True,
        )
        render_chart_explanation(
            (
                "Each box summarizes positive adjacent-packet time gaps within one "
                "capture. The line in the box is the median; the box spans the middle "
                "half of the observed gaps.",
                "Comparing boxes reveals differences in typical timing and spread "
                "between capture files. Captures with very different packet counts "
                "should be interpreted alongside sample counts.",
                "The whiskers and any displayed points reflect the plotting library's "
                "quartile rule; this plot hides individual points to keep dense traces "
                "readable and does not infer path latency.",
            ),
            (
                r"\mathrm{Median}_c=Q_{0.50}(\{\Delta t_i:i\in c,\Delta t_i>0\})",
                r"\mathrm{IQR}_c=Q_{0.75}(\Delta t)-Q_{0.25}(\Delta t)",
            ),
        )
        st.plotly_chart(
            px.line(
                capture_summary.sort_values("elapsed_seconds", ascending=False),
                x="_capture",
                y="elapsed_seconds",
                markers=True,
                hover_data=["packets", "mean_interarrival_seconds"],
                labels={
                    "_capture": "Capture",
                    "elapsed_seconds": "Total observed capture time (seconds)",
                },
                title="RQ2 — overall observed capture duration",
            ),
            use_container_width=True,
        )
        render_chart_explanation(
            (
                "Each marker measures one source capture's observed duration, "
                "computed from its earliest and latest valid packet timestamps. "
                "Captures are ordered from longest to shortest; connecting lines "
                "show this sorted comparison, not chronological time between files.",
                "Packet counts and mean positive gaps are available on hover to help "
                "distinguish long recordings from dense packet activity.",
                "Durations are per-file spans. Summing them does not represent "
                "wall-clock time between separate recordings, and metadata or clock "
                "quality can affect comparisons.",
            ),
            (
                r"T_c=\max_{i\in c}(t_i)-\min_{i\in c}(t_i)",
                r"\overline{\Delta t}_c="
                r"\frac{1}{n_c}\sum_{\substack{i\in c\\\Delta t_i>0}}\Delta t_i",
            ),
        )
        st.latex(
            r"\Delta t_i=t_i-t_{i-1},\qquad "
            r"T_c=\max_{i\in c}(t_i)-\min_{i\in c}(t_i)"
        )
        st.caption(
            "Packet travel time here means the gap between adjacent captured packet "
            "timestamps (inter-arrival time), not one-way latency or round-trip time. "
            "The scatter explicitly labels its columns and compares each gap with "
            f"{x_label.lower()}; hover values include capture, elapsed time, payload "
            "length, and protocol when present. Overall time is each capture's "
            "first-to-last observed packet span."
        )
        return

    if rq_code == "RQ3":
        labels = (
            packet_frame["application"].dropna().astype(str)
            if "application" in packet_frame
            else pd.Series(dtype=str)
        )
        if labels.empty and "application" in frame:
            st.info("No labeled packet rows matched; showing flow-label coverage only.")
            labels = frame["application"].dropna().astype(str)
        if labels.empty:
            st.info("RQ3 prediction risk needs packet rows with labels inherited from flows.")
            return
        class_counts = (
            labels.value_counts().rename_axis("Application label")
            .reset_index(name="Packet rows")
        )
        st.plotly_chart(
            px.bar(
                class_counts,
                x="Application label",
                y="Packet rows",
                title="RQ3 — packet-label coverage before open-world prediction",
            ),
            use_container_width=True,
        )
        render_chart_explanation(
            (
                "The bars count packet rows by application label inherited from their "
                "matched flows. This is coverage information before interpreting an "
                "open-world classifier.",
                "Labels with many packets can dominate aggregate model metrics, while "
                "labels with few independent capture sessions may not support a "
                "reliable holdout.",
                "The chart is not a prediction result or a measure of classifier "
                "accuracy. Unlabeled packets are omitted from this labeled-class count.",
            ),
            (
                r"N_k=\#\{i:y_i=k\}",
                r"\mathrm{Class\ share}_k=\frac{N_k}{\sum_jN_j}",
            ),
        )
        st.latex(
            r"c_i=\max_k p(y=k\mid x_i),\qquad "
            r"r_i=1-c_i,\qquad "
            r"\mathrm{reject}_i=\mathbf{1}[c_i<\tau]"
        )
        st.caption(
            "RQ3 holds selected application labels out as unknown. Prediction risk is "
            "the model's uncertainty score, 1 minus its largest class probability; "
            "it is not a calibrated probability of error. Packet labels are inherited "
            "from matched flows."
        )


def render_confusion_matrix(metrics, title):
    matrix = np.asarray(metrics.get("confusion_matrix", []))
    labels = metrics.get("class_labels", [])
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[0] != matrix.shape[1]:
        return
    if len(labels) != matrix.shape[0]:
        labels = [str(index) for index in range(matrix.shape[0])]
    sample_label = (
        "Packets" if metrics.get("analysis_unit") == "packet" else "Flow rows"
    )
    figure = px.imshow(
        matrix,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        labels={"x": "Predicted class", "y": "Actual class", "color": sample_label},
        title=title,
    )
    st.plotly_chart(figure, use_container_width=True)
    render_chart_explanation(
        (
            "Rows are the actual classes and columns are the model's predicted "
            f"classes. The cell values count {sample_label.lower()} in each actual/"
            "predicted pair.",
            "The diagonal contains correct predictions; off-diagonal cells show which "
            "classes were confused. Read raw counts together with per-class sample "
            "coverage because large classes can dominate the display.",
            "The matrix describes this held-out set only. Class-wise precision and "
            "recall depend on the corresponding row and column totals, and the chart "
            "does not imply performance on a new capture environment.",
        ),
        (
            r"C_{ab}=\#\{i:y_i=a,\hat y_i=b\}",
            r"\mathrm{Accuracy}=\frac{\sum_a C_{aa}}{\sum_{a,b}C_{ab}}",
        ),
    )


def render_rq1_f1_charts(metrics, title):
    score_rows = []
    for key, split in (
        ("training_macro_f1", "Training"),
        ("macro_f1", "Held-out test"),
    ):
        score = metrics.get(key)
        if isinstance(score, (int, float, np.number)) and np.isfinite(score):
            score_rows.append({"Split": split, "Macro F1": float(score)})
    if score_rows:
        st.plotly_chart(
            px.bar(
                pd.DataFrame(score_rows),
                x="Split",
                y="Macro F1",
                color="Split",
                range_y=[0, 1],
                title=f"{title} — Macro F1 by evaluation split",
            ),
            use_container_width=True,
        )
        render_chart_explanation(
            (
                "The bars compare Macro F1 on the training data and the held-out test "
                "data for this RQ1 run.",
                "Macro F1 computes F1 separately for each application class and then "
                "averages the class scores equally, so large classes do not dominate "
                "the average solely by packet count.",
                "Training F1 is measured on data used to fit the model; held-out F1 is "
                "the more relevant estimate for this split. A gap is descriptive and "
                "does not establish performance on a new capture environment.",
            ),
            (
                r"F_{1,k}=\frac{2P_kR_k}{P_k+R_k}",
                r"F_{1,\mathrm{macro}}=\frac{1}{K}\sum_{k=1}^{K}F_{1,k}",
                r"\Delta F_1=F_{1,\mathrm{training}}-F_{1,\mathrm{held\text{-}out}}",
            ),
        )

    confusion = metrics.get("confusion_matrix")
    labels = metrics.get("class_labels")
    if not isinstance(confusion, list) or not isinstance(labels, list):
        return
    matrix = np.asarray(confusion)
    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or matrix.shape[0] != len(labels)
        or matrix.shape[0] == 0
    ):
        return
    class_scores = per_class_f1_scores(confusion, labels)
    st.plotly_chart(
        px.bar(
            class_scores,
            x="application",
            y="f1_score",
            hover_data=["test_packets"],
            range_y=[0, 1],
            labels={
                "application": "Application class",
                "f1_score": "Held-out F1 score",
                "test_packets": "Actual test packets",
            },
            title=f"{title} — held-out F1 by application class",
        ),
        use_container_width=True,
    )
    render_chart_explanation(
        (
            "Each bar shows the held-out F1 score for one application class. Hover "
            "data reports the actual test-packet support for that class.",
            "Class F1 combines precision and recall: precision reflects how many "
            "predictions for the class were correct, while recall reflects how many "
            "actual class packets were found.",
            "The chart is derived from this run's confusion matrix. A class with "
            "little test support can have an unstable score, so read F1 with packet "
            "counts and the confusion matrix.",
        ),
        (
            r"F_{1,k}=\frac{2TP_k}{2TP_k+FP_k+FN_k}",
            r"F_{1,\mathrm{macro}}=\frac{1}{K}\sum_{k=1}^{K}F_{1,k}",
        ),
    )


def render_saved_rq1_f1_charts(dataset_ids):
    if not dataset_ids:
        return
    experiments = db.get_experiments()
    if experiments.empty:
        return

    selected_ids = tuple(sorted(int(value) for value in dataset_ids))
    latest_by_unit = {}
    for _, experiment in experiments.iterrows():
        if str(experiment["rq"] or "").split(maxsplit=1)[0] != "RQ1":
            continue
        configuration = experiment["configuration"]
        saved_ids = configuration.get("dataset_ids")
        if (
            not isinstance(saved_ids, list)
            or tuple(sorted(int(value) for value in saved_ids)) != selected_ids
        ):
            continue
        metrics = experiment["metrics"]
        unit = metrics.get("analysis_unit", "flow")
        if unit not in {"flow", "packet"} or unit in latest_by_unit:
            continue
        latest_by_unit[unit] = (experiment, metrics)

    if not latest_by_unit:
        return
    st.subheader("Saved RQ1 F1 scores for the selected datasets")
    for unit in ("flow", "packet"):
        if unit not in latest_by_unit:
            continue
        experiment, metrics = latest_by_unit[unit]
        render_rq1_f1_charts(
            metrics,
            f"Saved {unit}-level RQ1 run — {experiment['name']}",
        )


def render_rq3_packet_comparison(packet_frame):
    st.subheader("RQ3 — packet rates and deviation from a capture baseline")
    if packet_frame.empty:
        st.info("RQ3 needs packet rows with timestamps and packet lengths.")
        return
    try:
        comparison, excluded_rows = build_rq3_packet_comparison(packet_frame)
    except ValueError as exc:
        st.info(str(exc))
        return
    if excluded_rows:
        st.warning(
            f"Excluded {excluded_rows:,} packet row(s) with missing or invalid "
            "timestamps or packet lengths from this comparison."
        )
    if comparison.empty:
        st.info("No packet rows have the timestamp and packet-length values required for RQ3.")
        return

    st.write(
        "Each capture uses its first valid packet as the reference row. Packet rate "
        "is the reciprocal of the positive gap since the preceding packet; byte rate "
        "divides the current packet length by that same observed gap. Capture elapsed "
        "time is measured from the first packet timestamp. This per-packet byte-rate "
        "proxy is not link capacity or a direct throughput measurement."
    )
    distance_features = ["packet_length"]
    if (
        "payload_length" in comparison
        and comparison["payload_length"].notna().any()
    ):
        distance_features.append("payload_length")
    distance_features.append("interarrival_seconds")
    st.write(
        "The baseline deviation is the Euclidean distance between each packet and "
        "its capture's first packet after scaling "
        f"{', '.join(distance_features)} by that capture's standard deviation. "
        "This is a statistical feature-distance proxy, not geographic distance, "
        "router-hop count, or physical packet travel distance."
    )

    chart_data = comparison.dropna(
        subset=[
            "packet_rate_pps",
            "byte_rate_Bps",
            "baseline_feature_distance",
        ]
    )
    if chart_data.empty:
        st.info(
            "No positive inter-arrival gaps are available for the RQ3 rate chart. "
            "The first packet in each capture is a baseline and has no preceding gap."
        )
    else:
        eligible_chart_rows = len(chart_data)
        if eligible_chart_rows > 10000:
            chart_data = chart_data.sample(n=10000, random_state=42)
        hover_columns = [
            column for column in (
                "dataset_id",
                "file_name",
                "packet_index",
                "payload_length",
                "interarrival_seconds",
                "capture_elapsed_seconds",
                "byte_rate_Bps",
                "packet_rate_pps_rank_desc",
                "byte_rate_Bps_rank_desc",
                "baseline_feature_distance_rank_desc",
            )
            if column in chart_data
        ]
        st.plotly_chart(
            px.scatter(
                chart_data,
                x="capture_elapsed_seconds",
                y="baseline_feature_distance",
                color="packet_rate_pps",
                size="packet_length",
                hover_data=hover_columns,
                color_continuous_scale="Viridis",
                size_max=18,
                labels={
                    "capture_elapsed_seconds": "Elapsed capture time (seconds)",
                    "baseline_feature_distance": (
                        "Standardized feature distance from first packet (proxy)"
                    ),
                    "packet_rate_pps": "Packet rate (packets/second)",
                    "packet_length": "Packet length (bytes)",
                },
                title=(
                    "RQ3 — elapsed capture time vs baseline deviation "
                    "(size and packet rate encoded)"
                ),
            ),
            use_container_width=True,
        )
        render_chart_explanation(
            (
                "Each point is a packet with a positive preceding time gap. The "
                "horizontal position is elapsed capture time and the vertical "
                "position is standardized deviation from the first packet.",
                "Marker size encodes packet length and color encodes packet rate. "
                "Hover details include byte rate, payload size, packet identity, "
                "and descending ranks when those fields are available.",
                "The first packet is excluded from this rate chart because it has no "
                "preceding interval; it remains the baseline used for distance. "
                "Rows are compared within captures, and the deviation score is not "
                "physical network distance or measured end-to-end latency. The "
                "per-packet byte-rate proxy is not link capacity.",
            ),
            (
                r"r_i=\frac{1}{\Delta t_i},\qquad "
                r"r_i\text{ is defined only for }\Delta t_i>0",
                r"B_i=\frac{L_i}{\Delta t_i}\quad\text{bytes/second}",
                r"D_{i,c}=\sqrt{\sum_j"
                r"\left(\frac{x_{i,j}-x_{b(c),j}}{s_{c,j}}\right)^2}",
            ),
        )
    chart_eligible_count = len(
        comparison.dropna(
            subset=[
                "packet_rate_pps",
                "byte_rate_Bps",
                "baseline_feature_distance",
            ]
        )
    )
    st.caption(
        f"The chart includes {chart_eligible_count:,} rows with positive time gaps "
        "and complete baseline features. Rows with zero gaps have undefined rates; "
        "rows missing a distance feature have no baseline distance. The first valid "
        "packet in each capture remains the reference row."
    )

    st.subheader("RQ3 packet speed and deviation ranks")
    rank_choices = {
        "Farthest from first-packet baseline": "baseline_feature_distance_rank_desc",
        "Fastest packet rate": "packet_rate_pps_rank_desc",
        "Highest byte rate": "byte_rate_Bps_rank_desc",
    }
    selected_rank = st.selectbox(
        "Order packet rows by",
        list(rank_choices),
        key="rq3_packet_rank_order",
    )
    rank_column = rank_choices[selected_rank]
    ranked_rows = comparison.sort_values(
        rank_column, ascending=True, na_position="last"
    ).head(20)
    table_columns = [
        column for column in (
            "dataset_id",
            "file_name",
            "packet_index",
            "baseline_packet_index",
            "packet_length",
            "payload_length",
            "interarrival_seconds",
            "capture_elapsed_seconds",
            "packet_rate_pps",
            "packet_rate_pps_rank_desc",
            "byte_rate_Bps",
            "byte_rate_Bps_rank_desc",
            "baseline_feature_distance",
            "baseline_feature_distance_rank_desc",
        )
        if column in ranked_rows
    ]
    ranked_table = ranked_rows[table_columns].rename(columns={
        "dataset_id": "Dataset ID",
        "file_name": "Capture",
        "packet_index": "Packet row",
        "baseline_packet_index": "Baseline packet row",
        "packet_length": "Packet length (bytes)",
        "payload_length": "Payload length (bytes)",
        "interarrival_seconds": "Inter-arrival time (seconds)",
        "capture_elapsed_seconds": "Elapsed capture time (seconds)",
        "packet_rate_pps": "Packet rate (packets/second)",
        "packet_rate_pps_rank_desc": "Packet-rate rank",
        "byte_rate_Bps": "Byte rate (bytes/second)",
        "byte_rate_Bps_rank_desc": "Byte-rate rank",
        "baseline_feature_distance": "Baseline feature distance (proxy)",
        "baseline_feature_distance_rank_desc": "Distance rank",
    })
    st.dataframe(
        ranked_table,
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Rank 1 is the fastest, highest-byte-rate, or farthest-from-baseline row, "
        "depending on the selected ordering. Ranks are calculated within each capture; "
        "ties share a rank. The first packet has no speed rank."
    )


def render_rq3_model_reference_comparison():
    st.subheader("RQ3 model comparison — manuscript reference")
    st.write(
        "The reference chart compares three model families: Random Forest combines "
        "engineered feature splits across decision trees; 1D-CNN learns local patterns "
        "from ordered packet-size and inter-arrival sequences; FOAP uses class-centroid "
        "cosine similarity with a rejection threshold. They differ in both model and "
        "feature representation, so the scores are not an architecture-only comparison."
    )
    st.write(
        "These values are manuscript-reported references, not results measured from "
        "the selected captures. The app's locally reproduced open-world packet runner "
        "currently uses Random Forest; it does not claim locally reproduced CNN or "
        "FOAP open-world scores."
    )
    reference_plot = RQ3_MODEL_REFERENCE.melt(
        id_vars="Model",
        var_name="Metric",
        value_name="Score",
    )
    st.plotly_chart(
        px.bar(
            reference_plot,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            range_y=[0, 1],
            title="RQ3 — reported model scores for open-world prediction",
        ),
        use_container_width=True,
    )
    render_chart_explanation(
        (
            "Each group compares the reported closed-world F1, open-world F1, and "
            "unseen-class false-positive rate for Random Forest, 1D-CNN, and FOAP.",
            "Open-world F1 includes known and UNKNOWN outcomes; unseen-class false "
            "positives here mean known packets incorrectly rejected as UNKNOWN. "
            "Higher F1 and lower false-positive rate have different meanings.",
            "These are fixed manuscript reference values, not a local model bake-off. "
            "A fair local comparison would require the same packet rows, class holdout, "
            "session split, and threshold protocol for each implemented model.",
        ),
        (
            r"F_{1,\mathrm{macro}}=\frac{1}{K}\sum_k"
            r"\frac{2P_kR_k}{P_k+R_k}",
            r"FPR_{\mathrm{unseen}}="
            r"\frac{\#\{\text{known packets predicted UNKNOWN}\}}"
            r"\#\{\text{known test packets}\}",
        ),
    )


def render_packet_risk(metrics, title):
    histogram = metrics.get("packet_risk_histogram")
    by_prediction = metrics.get("packet_risk_by_prediction")
    if metrics.get("analysis_unit") != "packet":
        return
    st.markdown(f"**Prediction confidence and risk — {title}**")
    if isinstance(by_prediction, list) and by_prediction:
        prediction_frame = pd.DataFrame(by_prediction)
        st.plotly_chart(
            px.bar(
                prediction_frame,
                x="predicted_label",
                y="packets",
                labels={
                    "predicted_label": "Predicted application / rejection",
                    "packets": "Packets",
                },
                title=f"{title} — packet prediction counts",
            ),
            use_container_width=True,
        )
        render_chart_explanation(
            (
                "The bars count held-out packets assigned to each final predicted "
                "application label or to the UNKNOWN rejection label.",
                "Known-label predictions are not guaranteed correct; the chart shows "
                "predicted totals, so compare it with the confusion matrix to see which "
                "actual classes contributed those packets.",
                "These counts come from the selected threshold and the session-disjoint "
                "test partition. They are not percentages and should be read alongside "
                "test sample counts.",
            ),
            (
                r"N_k^{pred}=\#\{i:\hat y_i=k\}",
                r"\hat y_i=\mathrm{UNKNOWN}\ \text{if}\ "
                r"\max_k p(y=k\mid x_i)<\tau",
            ),
        )
    if isinstance(histogram, list) and histogram:
        st.plotly_chart(
            px.bar(
                pd.DataFrame(histogram),
                x="risk_interval",
                y="packets",
                labels={
                    "risk_interval": "Uncertainty risk (1 − max class probability)",
                    "packets": "Packets",
                },
                title=f"{title} — packet prediction-risk distribution",
            ),
            use_container_width=True,
        )
        render_chart_explanation(
            (
                "The histogram groups test packets by uncertainty risk, computed as "
                "one minus the highest known-class probability.",
                "A larger count in higher-risk bins means more predictions are near "
                "the selected rejection boundary or have lower maximum class confidence.",
                "The score is not calibrated error probability. Random Forest class "
                "probabilities can be overconfident, so treat this as a relative "
                "uncertainty view rather than a guarantee of correctness.",
            ),
            (
                r"c_i=\max_k p(y=k\mid x_i),\qquad r_i=1-c_i",
                r"H_b=\#\{i:r_i\in[b/10,(b+1)/10)\}",
            ),
        )
    if isinstance(by_prediction, list) and by_prediction:
        st.plotly_chart(
            px.bar(
                pd.DataFrame(by_prediction),
                x="predicted_label",
                y="mean_risk",
                color="high_risk_packet_share",
                hover_data=["packets", "mean_confidence"],
                labels={
                    "predicted_label": "Predicted application / rejection",
                    "mean_risk": "Mean uncertainty risk",
                    "high_risk_packet_share": "Share above rejection cutoff",
                },
                title=f"{title} — mean packet risk by predicted class",
            ),
            use_container_width=True,
        )
        render_chart_explanation(
            (
                "Each bar is the average uncertainty risk among packets assigned to "
                "that predicted application or UNKNOWN.",
                "The color scale shows the share of that predicted group above the "
                "configured risk cutoff. Hover values show packet count and average "
                "maximum-class confidence.",
                "Groups with very few packets can have unstable averages. The chart "
                "describes prediction confidence, not true error rates; consult the "
                "confusion matrix for observed label agreement.",
            ),
            (
                r"\bar r_k=\frac{1}{N_k^{pred}}\sum_{i:\hat y_i=k}r_i",
                r"q_k=\frac{\#\{i:\hat y_i=k,\ r_i>1-\tau\}}{N_k^{pred}}",
            ),
        )
    if isinstance(metrics.get("mean_prediction_risk"), (int, float)):
        st.metric(
            "Mean packet uncertainty risk",
            f"{float(metrics['mean_prediction_risk']):.3f}",
            help="1 − maximum Random Forest class probability; not a calibrated error probability.",
        )
    st.caption(
        "Risk is an uncertainty indicator, not a calibrated probability that a packet "
        "is misclassified. Packets above the configured rejection cutoff are rejected "
        "as UNKNOWN."
    )


def save_packet_experiment(name, rq, configuration, result, metrics=None):
    metrics = metrics or result.metrics
    packet_configuration = {
        **configuration,
        "dataset_ids": configuration.get(
            "dataset_ids", selected_dataset_ids()
        ),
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
    if rq == "RQ1":
        render_rq1_f1_charts(metrics, name)
    render_packet_activity(metrics, name)
    if rq == "RQ3":
        render_packet_risk(metrics, name)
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
    render_chart_explanation(
        (
            "Each bar counts the held-out packets for one inherited application label. "
            "Color indicates the mean packet length for that label.",
            "Hover details add payload length, inter-arrival time, direction shares, "
            "and protocol shares, so differences in packet activity can be compared "
            "alongside class volume.",
            "This is descriptive test-set activity, not an independent sample count "
            "of sessions. Multiple packets from the same flow are correlated, and "
            "labels are inherited from their matched flows.",
        ),
        (
            r"N_a=\#\{p:y_p=a\}",
            r"\bar L_a=\frac{1}{N_a}\sum_{p:y_p=a}L_p",
            r"q_{\mathrm{out},a}="
            r"\frac{\#\{p:y_p=a,d_p=1\}}{N_a}",
        ),
    )
    st.dataframe(activity_frame, use_container_width=True, hide_index=True)
    st.caption(
        "Packet counts, sizes, payload lengths, inter-arrival times, direction, and "
        "protocol shares summarize the labeled test packets for this experiment's "
        "specific split or metadata group."
    )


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
    render_chart_explanation(
        (
            "Each feature row shows the change in held-out Macro F1 after that one "
            "column is shuffled while all other model inputs remain unchanged.",
            "Positive drops indicate that disrupting the feature reduced this model's "
            "score on this test sample. Negative values mean the shuffled score was "
            "higher in these repeated checks.",
            "The color represents normalized tree impurity importance. Correlated "
            "features can share or distort importance, so neither value is causal or "
            "a guarantee of importance on another dataset.",
        ),
        (
            r"I_j=F_{1,\mathrm{macro}}(X)-"
            r"\frac{1}{R}\sum_{r=1}^{R}"
            r"F_{1,\mathrm{macro}}(X_{\mathrm{shuffle}(j,r)})",
            r"G_j=\frac{\mathrm{impurity\ reduction\ attributed\ to}\ j}"
            r"\mathrm{total\ impurity\ reduction}",
        ),
    )
    st.caption(
        "Every available numeric networking feature is used together in the model. "
        "Each bar measures the held-out Macro F1 change when only that feature column "
        "is shuffled; larger positive drops indicate greater predictive contribution. "
        "This is an association measure, not a causal effect."
    )


def render_saved_experiment_chart(metrics, rq, title):
    render_packet_activity(metrics, title)
    if rq == "RQ3":
        render_packet_risk(metrics, title)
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
        render_chart_explanation(
            (
                "Each slice shows the share of saved flow rows assigned to one "
                "formula-derived traffic profile.",
                "The profile labels summarize relative activity from selected numeric "
                "flow features; they are descriptive tiers, not application "
                "predictions or supervised model classes.",
                "Slice size depends on the selected dataset and the rows with enough "
                "valid feature values. Compare the profile counts with source and "
                "capture coverage before interpreting the distribution.",
            ),
            (
                r"N_g=\#\{i:\mathrm{profile}(i)=g\}",
                r"s_g=\frac{N_g}{\sum_hN_h}\times100\%",
            ),
        )
        return "formula"

    if rq == "RQ1":
        render_rq1_f1_charts(metrics, title)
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
                render_chart_explanation(
                    (
                        "The left nodes are actual application classes and the right "
                        "nodes are predicted classes for the held-out environment.",
                        "A link's width is proportional to the number of test rows "
                        "mapped from one actual class to one predicted class. Correct "
                        "flows connect matching labels; off-diagonal flows show errors.",
                        "Only classes shared between training and test environments "
                        "are included. The diagram describes this split and should be "
                        "read with the shared-class set and test sample count.",
                    ),
                    (
                        r"C_{ab}=\#\{i:y_i=a,\hat y_i=b\}",
                        r"N_a=\sum_bC_{ab},\qquad \mathrm{correct}_a=C_{aa}",
                    ),
                )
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
            render_chart_explanation(
                (
                    "The bars compare closed-world Macro F1, open-world Macro F1, "
                    "unknown detection, and known-class rejection for the saved run.",
                    "Closed-world F1 covers known test packets; open-world F1 includes "
                    "the held-out classes recoded as UNKNOWN. The two rejection rates "
                    "use different denominators, shown by their names.",
                    "A higher unknown detection rate may come with more known packets "
                    "rejected. Interpret all bars with the selected threshold, class "
                    "holdout, and packet counts rather than comparing one score alone.",
                ),
                (
                    r"F_{1,\mathrm{open}}^{macro}="
                    r"\frac{1}{K}\sum_k\frac{2P_kR_k}{P_k+R_k}",
                    r"D_{unknown}="
                    r"\frac{\#\{\text{unknown packets rejected}\}}"
                    r"\#\{\text{unknown test packets}\}",
                    r"R_{known}="
                    r"\frac{\#\{\text{known packets rejected}\}}"
                    r"\#\{\text{known test packets}\}",
                ),
            )
            return "open_world"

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
        render_chart_explanation(
            (
                "Each bar displays one finite numeric metric recorded for this saved "
                "experiment.",
                "Metric names come from the saved result and are not normalized to a "
                "shared scale, so the plotted values may represent different "
                "definitions or units.",
                "Use the accompanying saved configuration and experiment formulas to "
                "interpret each bar. This fallback view is descriptive and is not a "
                "substitute for a matching confusion matrix.",
            ),
            (
                r"m_j=\mathrm{saved\ metric}_j",
                r"\mathrm{finite}(m_j)\Rightarrow m_j\text{ is included}",
            ),
        )
    else:
        st.info("This saved experiment contains no numeric result or confusion matrix to chart.")
    return "classification"


def render_experiment_formulas(metrics, formula_type, rq=None):
    st.markdown("**Formulas used for this experiment**")
    if metrics.get("analysis_unit") == "packet":
        feature_symbols = {
            "packet_length": r"L_p",
            "payload_length": r"B_p",
            "iat": r"\Delta t_p",
            "direction": r"d_p",
            "protocol_tcp": r"\mathbf{1}_{TCP}",
            "protocol_udp": r"\mathbf{1}_{UDP}",
            "protocol_other": r"\mathbf{1}_{OTHER}",
        }
        selected_features = [
            feature_symbols[column]
            for column in metrics.get("feature_columns", [])
            if column in feature_symbols
        ]
        st.latex(
            r"x_p=[" + ",".join(selected_features) + r"]"
        )
        st.latex(
            r"\bar L_a=\frac{1}{N_a}\sum_{p\in a}L_p,"
            r"\qquad q_{\mathrm{out},a}="
            r"\frac{\#\{p\in a:d_p=1\}}{N_a}"
        )
        st.caption(
            "Each labeled packet is one sample. Model inputs are the selected feature "
            f"columns: {', '.join(metrics.get('feature_columns', []))}. Addresses, "
            "ports, timestamps, and flow identifiers are excluded."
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
        if metrics.get("analysis_unit") == "packet":
            st.latex(
                r"\bar r=\frac{1}{N}\sum_{i=1}^{N}"
                r"\left(1-\max_k p(y=k\mid x_i)\right)"
                + (
                    f"={float(metrics['mean_prediction_risk']):.4f}"
                    if isinstance(metrics.get("mean_prediction_risk"), (int, float))
                    else ""
                )
            )
            st.latex(
                r"\mathrm{High\ risk\ share}="
                r"\frac{\#\{i:r_i>1-\tau\}}{N}"
                + (
                    f"={float(metrics['high_risk_packet_share']):.4f}"
                    if isinstance(metrics.get("high_risk_packet_share"), (int, float))
                    else ""
                )
            )
        st.caption(
            "Open-world Macro F1 is the class-wise F1 average over known and UNKNOWN "
            f"labels; the two rates use unseen and known test {sample_unit} respectively. "
            "The confidence-derived risk is an uncertainty proxy, not a calibrated error probability."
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
    "Network Fingerprinting", "Packet Extraction", "Architecture & Pipeline",
    "RQ1 - Controlled Evaluation", "RQ2 - Cross-Environment",
    "RQ3 - Open-World Predictions",
    "Full Evaluation", "Methodology", "Conclusion",
]
st.sidebar.title("Research Laboratory")
requested_view = st.query_params.get("view", "")
requested_pages = {
    "trace": "Network Trace Analysis",
    "evaluation": "Full Evaluation",
    "results": "Full Evaluation",
    "architecture": "Architecture & Pipeline",
    "pipeline": "Architecture & Pipeline",
    "rq1": "RQ1 - Controlled Evaluation",
    "rq2": "RQ2 - Cross-Environment",
    "rq3": "RQ3 - Open-World Predictions",
    "methodology": "Methodology",
}
default_page = requested_pages.get(requested_view, pages[0])
requested_page = requested_pages.get(requested_view)
if requested_page is not None:
    st.session_state.navigation = requested_page
    del st.query_params["view"]
elif (
    "navigation" not in st.session_state
    or st.session_state.navigation not in pages
):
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
active_dataset_ids = tuple(st.session_state.selected_dataset_ids)
if st.session_state.get("_active_dataset_ids") != active_dataset_ids:
    st.session_state.pop("_flow_frame_cache", None)
    st.session_state.pop("_packet_frame_cache", None)
    st.session_state._active_dataset_ids = active_dataset_ids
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

    st.subheader("Architecture and research-question guides")
    guide_columns = st.columns(4)
    guide_columns[0].link_button(
        "Architecture map and pipeline",
        "?view=architecture",
        use_container_width=True,
    )
    guide_columns[1].link_button(
        "Review RQ1 — packet columns",
        "?view=rq1",
        use_container_width=True,
    )
    guide_columns[2].link_button(
        "Review RQ2 — packet timing",
        "?view=rq2",
        use_container_width=True,
    )
    guide_columns[3].link_button(
        "Review RQ3 — predictions and risk",
        "?view=rq3",
        use_container_width=True,
    )
    st.caption(
        "The architecture guide maps capture ingestion through packet tracing, "
        "fingerprint analysis, and saved results. RQ1–RQ3 provide detailed reviews "
        "of packet fields, timing measurements, open-world predictions, and interpretation."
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
        st.markdown(
            "- Trace packet sizes, directions, protocols, and inter-arrival times\n"
            "- Compare packet-level and flow-level Random Forest results\n"
            "- Measure environment transfer and open-world prediction uncertainty"
        )
    with c2:
        st.markdown("**Research questions**")
        st.markdown(
            "- RQ1: packet-size and inter-arrival comparison\n"
            "- RQ2: packet travel-time gaps and total capture duration\n"
            "- RQ3: open-world packet predictions and confidence-risk"
        )
    st.info("All experimentally reproduced metrics are generated only from processed data and saved model runs.")
    link_columns = st.columns(2)
    link_columns[0].button(
        "Open packet methodology",
        use_container_width=True,
        on_click=navigate_to,
        args=("Methodology",),
    )
    link_columns[1].button(
        "Open dataset conclusion",
        use_container_width=True,
        on_click=navigate_to,
        args=("Conclusion",),
    )

elif page == "Architecture & Pipeline":
    st.title("Architecture map and packet-analysis pipeline")
    st.write(
        "This page maps how capture files become packet traces, flow fingerprints, "
        "research-question analyses, and saved results. Use the home-page links or "
        "the buttons below to open the detailed RQ1 and RQ2 reviews."
    )

    st.subheader("Architecture mapping diagram")
    architecture_map = r"""
    digraph architecture {
      graph [rankdir=LR, bgcolor="transparent", pad=0.25, nodesep=0.45, ranksep=0.65];
      node [shape=box, style="rounded,filled", fontname="Arial",
            color="#385b85", fillcolor="#eef4ff", margin="0.16,0.10"];
      edge [color="#52677f", arrowsize=0.75];

      sources [label="Capture and tabular sources\nPCAP · PCAPNG · CSV"];
      ingest [label="Dataset Explorer\nvalidation · provenance"];
      extract [label="Packet extraction\nIPv4 metadata · timestamps"];
      records [label="Stored records\npackets · bidirectional flows"];
      select [label="Dataset selection\nsession-local frame cache"];
      trace [label="Packet tracing\nlength · payload · protocol · direction · IAT"];
      fingerprint [label="Network fingerprinting\nflow size · timing · direction features"];
      rq1 [label="RQ1\npacket-column comparison"];
      rq2 [label="RQ2\npacket gaps · capture duration"];
      models [label="Supervised analysis\nsession/environment splits"];
      results [label="Results and charts\nformulas · saved runs · conclusion"];

      sources -> ingest -> extract -> records -> select;
      select -> trace;
      select -> fingerprint;
      trace -> rq1;
      trace -> rq2;
      fingerprint -> models;
      rq1 -> results;
      rq2 -> results;
      models -> results;
    }
    """
    st.graphviz_chart(architecture_map, use_container_width=True)
    st.caption(
        "The diagram separates packet-level observations from aggregated flow "
        "fingerprints. IP addresses, ports, capture timestamps, and identifiers are "
        "retained for trace review but excluded from predictive feature inputs."
    )

    st.subheader("Processing pipeline")
    pipeline_diagram = r"""
    digraph pipeline {
      graph [rankdir=TB, bgcolor="transparent", pad=0.25, nodesep=0.35, ranksep=0.45];
      node [shape=box, style="rounded,filled", fontname="Arial",
            color="#39745b", fillcolor="#effaf3", margin="0.18,0.11"];
      edge [color="#52677f", arrowsize=0.75];

      input [label="1. Select capture or CSV data"];
      parse [label="2. Extract supported IP packet metadata"];
      derive [label="3. Derive packet timing and bidirectional flows"];
      select [label="4. Select datasets and validate labels / sessions"];
      questions [label="5. Run RQ1 column review or RQ2 timing review"];
      features [label="6. Build leakage-aware packet / flow features"];
      evaluate [label="7. Fit and evaluate on held-out data"];
      report [label="8. Show charts, formulas, limitations, and saved results"];

      input -> parse -> derive -> select -> questions -> features -> evaluate -> report;
    }
    """
    st.graphviz_chart(pipeline_diagram, use_container_width=True)

    st.subheader("Packet tracing and network fingerprinting")
    st.markdown(
        "**Packet tracing** follows the supported packets recorded in a capture. "
        "For each packet, this app exposes metadata such as timestamp, packet length, "
        "payload length, protocol, direction, source capture, and inter-arrival time. "
        "These observations do not decode encrypted application payloads.\n\n"
        "**Network fingerprinting** summarizes observable traffic patterns—such as "
        "packet sizes, timing gaps, and direction—into flow or packet features. "
        "Experiments compare or classify those patterns; they do not prove application "
        "identity from encryption contents or establish causation."
    )
    review_columns = st.columns(2)
    review_columns[0].markdown("**RQ1 review**")
    review_columns[0].write(
        "Compare inter-arrival time, packet length, and one selected size-like field. "
        "Review the scatter plot and rank-correlation heatmap, then interpret the "
        "session-held-out model separately from correlation."
    )
    review_columns[0].link_button(
        "Open detailed RQ1 review",
        "?view=rq1",
        use_container_width=True,
    )
    review_columns[1].markdown("**RQ2 review**")
    review_columns[1].write(
        "Compare positive adjacent-packet time gaps across captures, inspect labeled "
        "packet columns in the scatter plot, and review each capture's observed "
        "first-to-last duration. These gaps are not one-way latency or RTT."
    )
    review_columns[1].link_button(
        "Open detailed RQ2 review",
        "?view=rq2",
        use_container_width=True,
    )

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
            "Upload PCAP/PCAPNG captures (including .cap, extensionless, or gzip-compressed "
            "captures), CSV, or supported archives, or enter an existing directory. "
            "Captures are recognized by extension or file signature. Unlabeled CSV files "
            "can be analyzed when they provide at least three numeric networking columns."
        )
        uploaded = st.file_uploader(
            "Traffic files",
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
            unsupported_uploads = []
            if uploaded:
                temp_dir = Path(tempfile.mkdtemp(prefix="fingerprint_"))
                for upload_index, item in enumerate(uploaded):
                    saved = temp_dir / f"{upload_index:04d}_{Path(item.name).name}"
                    saved.write_bytes(item.getbuffer())
                    source_name = Path(item.name).name
                    if is_supported(saved):
                        candidate_paths.append((saved, source_name))
                    else:
                        unsupported_uploads.append(source_name)
            if unsupported_uploads:
                st.warning(
                    "Skipped unsupported upload(s): "
                    + ", ".join(unsupported_uploads)
                )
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
                st.error(
                    "No supported files found. Choose a PCAP/PCAPNG capture, CSV, "
                    "or supported archive. If a large upload did not appear in the "
                    "file list, process it from the Dataset directory instead."
                )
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
    labeled_packet_df = load_labeled_packets()
    packet_analysis_df = (
        labeled_packet_df if not labeled_packet_df.empty else page_packets
    )
    render_rq_data_analysis(df, page, packet_analysis_df)
    if page.startswith("RQ1"):
        render_saved_rq1_f1_charts(selected_dataset_ids())
    if page.startswith("RQ3"):
        render_rq3_packet_comparison(page_packets)
        render_rq3_model_reference_comparison()
    if df.empty:
        st.info(
            "No flow rows are available for supervised experiments. Load labeled "
            "captures to compare application predictions."
        )
    elif "application" not in df.columns or df["application"].notna().sum() == 0:
        st.warning(
            "The packet charts above are descriptive and do not require labels. "
            "Supervised RQ metrics require application labels; malware/benign is not "
            "an application identity label."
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
                        {"dataset_ids": selected_dataset_ids(),
                         "random_seed": 42, "n_estimators": trees,
                         "train_sessions": int(train_df["session_id"].nunique()) if "session_id" in train_df else len(train_df),
                         "test_sessions": int(test_df["session_id"].nunique()) if "session_id" in test_df else len(test_df)},
                        result.metrics, result.predictions.tolist(),
                    )
                    st.success("RQ1 evaluation completed and saved.")
                    st.json(result.metrics)
                    render_rq1_f1_charts(
                        result.metrics, "RQ1 session-held-out baseline"
                    )
                    render_feature_importance(
                        result.metrics, "RQ1 session-held-out baseline"
                    )
                    render_confusion_matrix(
                        result.metrics, "RQ1 session-held-out confusion matrix"
                    )
                    render_experiment_formulas(result.metrics, "classification", "RQ1")
                    packet_df = labeled_packet_df
                    if packet_df.empty:
                        st.info(
                            "No packet rows could be matched to labeled flows; "
                            "the flow-level RQ1 result is still available."
                        )
                    else:
                        try:
                            size_column = choose_packet_size_comparison_column(
                                packet_df,
                                random_seed=42 + sum(selected_dataset_ids()),
                            )
                            if size_column is None:
                                raise ValueError(
                                    "No additional numeric packet-size-like column "
                                    "is available beside packet_length."
                                )
                            rq1_columns = ["packet_length", "iat", size_column]
                            packet_model_columns = [
                                column for column in (
                                    "application", "session_id", "file_name",
                                    *rq1_columns,
                                )
                                if column in packet_df
                            ]
                            packet_model_frame = packet_df[
                                packet_model_columns
                            ].copy()
                            packet_train, packet_test = split_by_session(
                                packet_model_frame, random_seed=42
                            )
                            packet_result = evaluate_packet_random_forest(
                                packet_train, packet_test,
                                n_estimators=trees, random_seed=42,
                            )
                            save_packet_experiment(
                                "RQ1 session-held-out packet evaluation",
                                "RQ1",
                                {
                                    "random_seed": 42,
                                    "n_estimators": trees,
                                    "comparison_columns": rq1_columns,
                                },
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
                            {"dataset_ids": selected_dataset_ids(),
                             "test_environment": test_environment, "n_estimators": trees,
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
                        packet_df = labeled_packet_df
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
            classes = (
                sorted(
                    labeled_packet_df["application"]
                    .dropna()
                    .astype(str)
                    .unique()
                )
                if not labeled_packet_df.empty
                and "application" in labeled_packet_df
                else []
            )
            if len(classes) < 3:
                st.warning(
                    "RQ3 requires matched labeled packet rows from at least three "
                    "application classes: known classes for training plus a held-out "
                    "class. Check that the selected PCAP dataset has extracted flows "
                    "with application labels."
                )
            else:
                holdout = st.multiselect("Applications to hold out as unknown", classes)
                threshold = st.slider("Unknown rejection threshold", 0.0, 1.0, 0.6, 0.05)
                run_rq3 = st.button("Run open-world evaluation", type="primary")
                if run_rq3:
                    try:
                        if not holdout:
                            raise ValueError(
                                "Select at least one application class to hold out as unknown."
                            )
                        packet_result, packet_metrics = run_open_world_packets(
                            labeled_packet_df,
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
                        st.success("RQ3 packet evaluation completed and saved.")
                    except ValueError as exc:
                        st.error(str(exc))
                else:
                    prior_experiments = db.get_experiments()
                    selected_ids = tuple(
                        sorted(int(value) for value in selected_dataset_ids())
                    )
                    saved_result = None
                    for _, experiment in prior_experiments.iterrows():
                        if str(experiment["rq"] or "").split(maxsplit=1)[0] != "RQ3":
                            continue
                        saved_configuration = experiment["configuration"]
                        saved_ids = saved_configuration.get("dataset_ids")
                        saved_metrics = experiment["metrics"]
                        if (
                            isinstance(saved_ids, list)
                            and tuple(sorted(int(value) for value in saved_ids))
                            == selected_ids
                            and saved_metrics.get("analysis_unit") == "packet"
                        ):
                            saved_result = experiment
                            break
                    if saved_result is not None:
                        st.success("Loaded the latest saved RQ3 packet analysis for this dataset selection.")
                        render_saved_experiment_chart(
                            saved_result["metrics"],
                            "RQ3",
                            str(saved_result["name"]),
                        )
                        render_experiment_formulas(
                            saved_result["metrics"], "open_world", "RQ3"
                        )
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
        "RQ3 - Open-world": RQ3_MODEL_REFERENCE.copy(),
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
        if selected_result.startswith("RQ1"):
            reference_formulas = (
                r"\mathrm{Accuracy}=\frac{\sum_kC_{kk}}{\sum_{a,b}C_{ab}}",
                r"F_{1,\mathrm{macro}}=\frac{1}{K}\sum_k"
                r"\frac{2P_kR_k}{P_k+R_k}",
            )
            reference_detail = (
                "The grouped bars compare the manuscript-reported accuracy and "
                "Macro F1 values for each model.",
                "Accuracy weights every test example equally, while Macro F1 gives "
                "each application class equal weight after computing its F1.",
                "These fixed reference numbers are not recalculated from the currently "
                "selected packet data and should not be treated as a direct local run.",
            )
        else:
            reference_formulas = (
                r"F_{1,\mathrm{macro}}=\frac{1}{K}\sum_k"
                r"\frac{2P_kR_k}{P_k+R_k}",
                r"F_{1,\mathrm{open}}^{macro}="
                r"\frac{1}{K'}\sum_{k\in\mathcal{K}\cup\{UNKNOWN\}}"
                r"\frac{2P_kR_k}{P_k+R_k}",
                r"FPR_{\mathrm{unseen}}="
                r"\frac{FP_{\mathrm{unseen}}}{FP_{\mathrm{unseen}}+TN_{\mathrm{unseen}}}",
            )
            reference_detail = (
                "The grouped bars compare reported model scores across the selected "
                "RQ and its applicable metrics.",
                "For RQ2, Macro F1 is grouped by environment. For RQ3, the bars "
                "distinguish closed-world and open-world F1 from unseen-class false "
                "positive rate.",
                "The plotted values come from the manuscript reference table. They "
                "are context for interpreting results, not independent measurements "
                "of the selected captures.",
            )
        render_chart_explanation(reference_detail, reference_formulas)
    else:
        reported_plot = reported.melt(id_vars="Environment", var_name="Model", value_name="Macro F1")
        st.plotly_chart(
            px.bar(reported_plot, x="Environment", y="Macro F1", color="Model", barmode="group",
                   title=f"{selected_result} — manuscript reference"),
            use_container_width=True,
        )
        st.caption("Bars compare manuscript-reported Macro F1 by environment and model; they are reference values, not independently reproduced results.")
        render_chart_explanation(
            (
                "Each group represents one manuscript-reported environment, with one "
                "Macro F1 bar for each compared model.",
                "The columns in the original table are reshaped only for plotting; "
                "each bar retains the model and environment pairing from that table.",
                "These fixed references are not computed from the currently selected "
                "captures and are shown only as contextual benchmark values.",
            ),
            (
                r"F_{1,\mathrm{macro}}=\frac{1}{K}\sum_k"
                r"\frac{2P_kR_k}{P_k+R_k}",
                r"P_k=\frac{TP_k}{TP_k+FP_k},\qquad"
                r"R_k=\frac{TP_k}{TP_k+FN_k}",
            ),
        )

    st.subheader("Independently Reproduced Results")
    experiments_df = db.get_experiments()
    if not experiments_df.empty:
        saved_rq_codes = (
            experiments_df["rq"].fillna("").astype(str).str.split().str[0]
        )
        experiments_df = experiments_df[
            ~saved_rq_codes.str.match(r"^RQ\d+")
            | saved_rq_codes.isin({"RQ1", "RQ2", "RQ3"})
        ]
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

elif page == "Methodology":
    st.title("Packet-tracing methodology")
    st.write(
        "Each extracted packet retains a timestamp, packet length, payload length, "
        "transport, direction, inter-arrival gap, source capture, and matched flow key. "
        "The RQ pages then use different subsets of those observations to answer "
        "different questions."
    )
    methodology_links = st.columns(3)
    for column, target, label in zip(
        methodology_links,
        (
            "RQ1 - Controlled Evaluation",
            "RQ2 - Cross-Environment",
            "RQ3 - Open-World Predictions",
        ),
        ("Open RQ1", "Open RQ2", "Open RQ3"),
    ):
        column.button(
            label,
            use_container_width=True,
            on_click=navigate_to,
            args=(target,),
        )

    st.subheader("Packet trace fields")
    st.markdown(
        "- `timestamp`: capture timestamp in seconds; used to order packets and "
        "calculate observed time gaps.\n"
        "- `packet_length`: complete extracted IP packet length in bytes.\n"
        "- `payload_length`: payload byte count; it is a second, distinct size measure.\n"
        "- `iat`: gap from the preceding captured packet in the same source capture; "
        "the first packet has no preceding gap and is stored as zero.\n"
        "- `direction` and `protocol`: packet direction relative to the configured or "
        "inferred phone endpoint, and the TCP/UDP/other transport category.\n"
        "- Packet application labels and environment metadata are inherited from the "
        "matching flow by dataset ID, capture filename, and flow key."
    )

    st.subheader("RQ1 — compare packet size and travel-time columns")
    st.write(
        "RQ1 uses packet length, inter-arrival time, and one reproducibly selected "
        "available size-like column (currently `payload_length`). It shows a scatter "
        "plot and a Spearman-correlation heatmap, then trains the packet baseline with "
        "those same three columns and a session-disjoint split."
    )
    st.latex(
        r"\Delta t_i=t_i-t_{i-1},\qquad "
        r"\rho_s(X,Y)=\operatorname{Spearman}(X,Y)"
    )
    st.latex(
        r"X_i=[L_i,\Delta t_i,S_i],\qquad "
        "S_i=\\text{selected size-like packet column}"
    )
    st.caption(
        "The selected third column is reproducible for a selected dataset set. "
        "Correlation describes association only; it does not establish that packet "
        "size causes a timing gap."
    )

    st.subheader("RQ2 — inspect packet gaps and total observed time")
    st.write(
        "RQ2 groups packet timestamps by source capture, charts positive inter-arrival "
        "gaps, and compares each capture's total observed time window. The separate "
        "cross-environment classifier is supplemental to this timing analysis."
    )
    st.latex(
        r"\Delta t_i=t_i-t_{i-1},\qquad "
        r"\overline{\Delta t}_c="
        r"\frac{1}{n_c}\sum_{\substack{i\in c\\\Delta t_i>0}}\Delta t_i"
    )
    st.latex(
        r"T_c=\max_{i\in c}(t_i)-\min_{i\in c}(t_i)"
    )
    st.caption(
        "These timestamps provide inter-arrival gaps and capture duration. They do not "
        "measure one-way network latency or round-trip time."
    )

    st.subheader("RQ3 — predict labels and report uncertainty risk")
    st.write(
        "RQ3 holds selected application classes out of training, predicts individual "
        "packets from the remaining known classes, and rejects low-confidence outputs "
        "as UNKNOWN. The page shows prediction coverage, packet-rate/deviation "
        "comparisons, rankings, and model references."
    )
    st.latex(
        r"c_i=\max_k p(y=k\mid x_i),\qquad r_i=1-c_i"
    )
    st.latex(
        r"\hat y_i=\begin{cases}"
        r"\mathrm{UNKNOWN},&c_i<\tau\\"
        r"\arg\max_k p(y=k\mid x_i),&c_i\ge\tau"
        r"\end{cases}"
    )
    st.latex(
        r"\mathrm{Unknown\ detection\ rate}="
        r"\frac{\#\{\text{held-out packets predicted UNKNOWN}\}}"
        r"\#\{\text{held-out unknown packets}\}"
    )
    st.caption(
        "The risk score is an uncertainty proxy, not a calibrated probability of "
        "misclassification. Packet labels are inherited from flow labels."
    )

    st.subheader("RQ3 — packet rate and first-packet deviation")
    st.write(
        "RQ3 and Conclusion compare each packet within its source capture. They use the "
        "first valid packet as the reference row, compute packet and byte rates only "
        "for positive timestamp gaps, and ranks feature-space deviation from that "
        "reference. The distance is a statistical packet-feature proxy, not an actual "
        "network path measurement."
    )
    st.latex(
        r"r_i=\frac{1}{\Delta t_i}\ \mathrm{packets/s},\qquad "
        r"B_i=\frac{L_i}{\Delta t_i}\ \mathrm{bytes/s},\quad \Delta t_i>0"
    )
    st.latex(
        r"D_{i,c}=\sqrt{\sum_j"
        r"\left(\frac{x_{i,j}-x_{b(c),j}}{s_{c,j}}\right)^2},\qquad "
        r"E_{i,c}=t_i-t_{b(c)}"
    )
    st.caption(
        "The first packet has no preceding gap, so its rates are undefined. "
        "The standardized feature distance compares packet length, payload length "
        "when available, and inter-arrival time against the first packet of that "
        "capture. It cannot infer geographic distance, router hops, or physical "
        "propagation delay."
    )

    st.subheader("Split and interpretation safeguards")
    st.markdown(
        "- Every packet from a capture session stays on the same side of a train/test "
        "split.\n"
        "- Predictive packet features exclude IP addresses, ports, capture timestamps, "
        "and row identifiers.\n"
        "- Flow-level and packet-level runs are stored separately and must not be "
        "compared as identical analysis units.\n"
        "- Each saved run records its dataset IDs, feature columns, split settings, "
        "metrics, and predictions.\n"
        "- Manuscript reference values remain separate from results reproduced from "
        "the selected captures."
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
            "- **Missing metadata:** environment may be missing or inferred from capture "
            "names. RQ2's cross-environment comparison is not valid when this metadata "
            "is absent or inconsistent.\n"
            "- **Packet scope:** the extractor retains supported IPv4 TCP/UDP/other IP "
            "packets, not every possible link-layer frame. Packet models use packet "
            "metadata only; encrypted application payloads are not decoded. Repeated "
            "packets from one flow are correlated and are not independent capture sessions.\n"
            "- **Generalization:** feature-importance values and formula-based tiers are "
            "dataset-relative associations. They are sensitive to correlated features, "
            "missing values, dataset composition, and the selected feature set; they do "
            "not establish causation or performance on unseen datasets."
        )
    with st.expander("Research datasets and sources"):
        source_links()

elif page == "Conclusion":
    st.title("Dataset conclusion and RQ1–RQ3 comparison")
    selected_ids = selected_dataset_ids()
    if not selected_ids:
        st.info("Select one or more processed datasets in the sidebar to build this conclusion.")
    else:
        selected_dataset_rows = dataset_catalog[
            dataset_catalog["id"].isin(selected_ids)
        ]
        dataset_names = selected_dataset_rows["name"].fillna("Unnamed dataset").astype(str)
        st.write(
            f"The current selection contains **{len(selected_ids)} dataset(s)**: "
            f"{', '.join(dataset_names.tolist())}. All packet and flow summaries below "
            "are recalculated from those selected dataset IDs."
        )
        st.subheader("Dataset records")
        for _, dataset_row in selected_dataset_rows.iterrows():
            source_name = (
                str(dataset_row["source"])
                if pd.notna(dataset_row["source"]) and str(dataset_row["source"]).strip()
                else "not recorded"
            )
            st.markdown(
                f"- **{dataset_row['name']}** — source: {source_name}; "
                f"{int(dataset_row['packet_count']):,} packet rows; "
                f"{int(dataset_row['flow_count']):,} flow rows."
            )
        with st.expander("Dataset provenance"):
            for _, dataset_row in selected_dataset_rows.iterrows():
                st.markdown(f"**{dataset_row['name']}**")
                st.code(str(dataset_row["provenance"] or "No provenance recorded."))

        packet_count = len(page_packets)
        flow_count = len(page_flows)
        capture_count = (
            int(page_packets["file_name"].nunique())
            if not page_packets.empty and "file_name" in page_packets
            else 0
        )
        packet_lengths = (
            pd.to_numeric(page_packets["packet_length"], errors="coerce")
            if "packet_length" in page_packets
            else pd.Series(dtype=float)
        )
        packet_lengths = packet_lengths[
            np.isfinite(packet_lengths)
        ]
        packet_bytes = int(packet_lengths.sum()) if not packet_lengths.empty else 0
        timing_rows, capture_times = summarize_packet_timing(page_packets)
        positive_iat = (
            timing_rows.loc[
                timing_rows["_interarrival"].gt(0), "_interarrival"
            ]
            if not timing_rows.empty
            else pd.Series(dtype=float)
        )
        labeled_packets = load_labeled_packets()
        labeled_packet_count = len(labeled_packets)
        application_count = (
            int(labeled_packets["application"].nunique())
            if not labeled_packets.empty and "application" in labeled_packets
            else 0
        )

        st.subheader("Packet trace overview")
        overview_metrics = st.columns(5)
        overview_metrics[0].metric("Packets traced", f"{packet_count:,}")
        overview_metrics[1].metric("Captures", f"{capture_count:,}")
        overview_metrics[2].metric("Flows reconstructed", f"{flow_count:,}")
        overview_metrics[3].metric("Labeled packets", f"{labeled_packet_count:,}")
        overview_metrics[4].metric("Application labels", f"{application_count:,}")
        st.markdown(
            f"The selected data contain **{packet_count:,} extracted packet records** "
            f"across **{capture_count:,} source captures**, with **{flow_count:,} "
            f"reconstructed bidirectional flows**. The extracted packet lengths sum to "
            f"**{packet_bytes:,} bytes**. "
            + (
                f"The median positive inter-arrival gap is "
                f"**{positive_iat.median():.6f} seconds**."
                if not positive_iat.empty
                else "No positive inter-arrival gaps are available."
            )
        )
        if not capture_times.empty:
            st.write(
                f"Across the selected captures, the summed first-to-last observed "
                f"capture span is **{capture_times['elapsed_seconds'].sum():.3f} seconds**. "
                "This is the sum of capture windows, not wall-clock elapsed time between "
                "separate recordings."
            )

        if not page_packets.empty:
            packet_chart_columns = st.columns(2)
            chart_packets = page_packets
            if len(chart_packets) > 50000:
                chart_packets = chart_packets.sample(n=50000, random_state=42)
            with packet_chart_columns[0]:
                st.plotly_chart(
                    px.histogram(
                        chart_packets,
                        x="packet_length",
                        nbins=40,
                        title="Selected dataset — packet-length distribution",
                        labels={"packet_length": "Packet length (bytes)"},
                    ),
                    use_container_width=True,
                )
                render_chart_explanation(
                    (
                        "The histogram groups selected packet rows into packet-length "
                        "bins and shows how often each byte length occurs.",
                        "Its shape can expose common packet sizes, spread, and long "
                        "tails; the plotted sample is capped at 50,000 rows for display "
                        "when the selected dataset is larger.",
                        "This is a packet-level description of the selected captures. "
                        "Repeated packets from the same flow are correlated, and the "
                        "histogram does not identify application causation.",
                    ),
                    (
                        r"H_b=\#\{p:L_p\in b\}",
                        r"\widehat{f}(b)=\frac{H_b}{N\,\mathrm{width}(b)}",
                    ),
                )
            if "protocol" in page_packets:
                protocol_counts = (
                    page_packets["protocol"].fillna("OTHER").value_counts()
                    .rename_axis("Protocol").reset_index(name="Packets")
                )
                with packet_chart_columns[1]:
                    st.plotly_chart(
                        px.bar(
                            protocol_counts,
                            x="Protocol",
                            y="Packets",
                            title="Selected dataset — traced packets by protocol",
                        ),
                        use_container_width=True,
                    )
                    render_chart_explanation(
                        (
                            "Each bar counts extracted packet rows by recorded protocol "
                            "for the currently selected dataset IDs.",
                            "The counts describe the extractor's supported packet "
                            "records, not every frame on the original link. Missing or "
                            "unrecognized protocol values are grouped as OTHER.",
                            "Compare both counts and shares: a larger class can dominate "
                            "counts simply because more packets were captured for it.",
                        ),
                        (
                            r"N_q=\#\{p:\mathrm{protocol}(p)=q\}",
                            r"s_q=\frac{N_q}{\sum_jN_j}",
                        ),
                    )
            if not labeled_packets.empty and "application" in labeled_packets:
                application_counts = (
                    labeled_packets["application"].fillna("Unlabeled").astype(str)
                    .value_counts().rename_axis("Application")
                    .reset_index(name="Matched packets")
                )
                st.plotly_chart(
                    px.bar(
                        application_counts,
                        x="Application",
                        y="Matched packets",
                        title="Matched packet rows by inherited application label",
                    ),
                    use_container_width=True,
                )
                render_chart_explanation(
                    (
                        "Bars count packet rows matched to each inherited application "
                        "label across the selected datasets.",
                        "Labels originate from matched flow records, so every packet "
                        "from a labeled flow inherits that flow's application label.",
                        "Treat these as labeled packet volumes rather than independent "
                        "session totals; flows and captures can contribute unequal "
                        "numbers of correlated packets.",
                    ),
                    (
                        r"N_a=\#\{p:\mathrm{label}(p)=a\}",
                        r"s_a=\frac{N_a}{\sum_jN_j}",
                    ),
                )
            if not capture_times.empty:
                duration_chart = capture_times.sort_values(
                    "elapsed_seconds", ascending=False
                ).head(30)
                st.plotly_chart(
                    px.bar(
                        duration_chart,
                        x="_capture",
                        y="elapsed_seconds",
                        hover_data=["packets", "mean_interarrival_seconds"],
                        title="Observed packet-trace duration by capture",
                        labels={
                            "_capture": "Capture",
                            "elapsed_seconds": "Observed duration (seconds)",
                        },
                    ),
                    use_container_width=True,
                )
                render_chart_explanation(
                    (
                        "Each bar gives the first-to-last observed timestamp span for "
                        "one source capture; the figure displays up to 30 longest spans.",
                        "Hover values provide packet count and mean positive "
                        "inter-arrival gap, enabling duration comparisons alongside "
                        "capture volume and timing cadence.",
                        "The span is bounded by observed packet timestamps. It is not "
                        "network latency, and summing capture spans does not represent "
                        "wall-clock time between separate recordings.",
                    ),
                    (
                        r"T_c=\max_{i\in c}(t_i)-\min_{i\in c}(t_i)",
                        r"\overline{\Delta t}_c="
                        r"\frac{1}{n_c}\sum_{\substack{i\in c\\\Delta t_i>0}}\Delta t_i",
                    ),
                )
        else:
            st.info(
                "The selected data contain no extracted packet rows. CSV-only datasets "
                "can still contribute flow features, but not packet-trace charts."
            )

        render_rq3_packet_comparison(page_packets)

        st.subheader("RQ1–RQ3 results for the selected datasets")
        selected_dataset_key = tuple(sorted(int(value) for value in selected_ids))
        experiments = db.get_experiments()
        current_runs = {}
        if not experiments.empty:
            for _, experiment in experiments.iterrows():
                rq_code = str(experiment["rq"] or "").split(maxsplit=1)[0]
                if rq_code not in {"RQ1", "RQ2", "RQ3"}:
                    continue
                configuration = experiment["configuration"]
                configured_ids = configuration.get("dataset_ids")
                if not isinstance(configured_ids, list):
                    continue
                if tuple(sorted(int(value) for value in configured_ids)) != selected_dataset_key:
                    continue
                existing = current_runs.get(rq_code)
                unit = experiment["metrics"].get("analysis_unit", "flow")
                existing_unit = (
                    existing["metrics"].get("analysis_unit", "flow")
                    if existing is not None
                    else None
                )
                if existing is None or (
                    unit == "packet" and existing_unit != "packet"
                ):
                    current_runs[rq_code] = experiment

        comparison_rows = []
        for rq_code, score_key, score_name in (
            ("RQ1", "macro_f1", "Macro F1"),
            ("RQ2", "macro_f1", "Cross-environment Macro F1"),
            ("RQ3", "open_world_macro_f1", "Open-world Macro F1"),
        ):
            experiment = current_runs.get(rq_code)
            if experiment is None:
                comparison_rows.append({
                    "Research question": rq_code,
                    "Analysis unit": "Not run for this selection",
                    "Score": None,
                    "Score meaning": score_name,
                    "Test samples": None,
                })
                continue
            metrics = experiment["metrics"]
            comparison_rows.append({
                "Research question": rq_code,
                "Analysis unit": metrics.get("analysis_unit", "flow"),
                "Score": metrics.get(score_key),
                "Score meaning": score_name,
                "Test samples": metrics.get("test_samples"),
            })
        comparison_frame = pd.DataFrame(comparison_rows)
        st.dataframe(comparison_frame, use_container_width=True, hide_index=True)
        score_frame = comparison_frame.dropna(subset=["Score"])
        if not score_frame.empty:
            st.plotly_chart(
                px.bar(
                    score_frame,
                    x="Research question",
                    y="Score",
                    color="Score meaning",
                    hover_data=["Analysis unit", "Test samples"],
                    range_y=[0, 1],
                    title="Saved RQ scores — selected dataset(s)",
                ),
                use_container_width=True,
            )
            render_chart_explanation(
                (
                    "Each bar displays the most relevant saved score for one research "
                    "question, matched to the exact selected dataset IDs.",
                    "RQ1 and RQ2 use closed-world Macro F1, while RQ3 uses open-world "
                    "Macro F1 with an UNKNOWN class. Hover data identifies analysis "
                    "unit and test sample count.",
                    "Because test populations and definitions differ, these scores "
                    "summarize three separate questions and must not be interpreted as "
                    "a common-model leaderboard.",
                ),
                (
                    r"F_{1,\mathrm{macro}}=\frac{1}{K}\sum_k"
                    r"\frac{2P_kR_k}{P_k+R_k}",
                    r"F_{1,\mathrm{open}}^{macro}="
                    r"\frac{1}{K'}\sum_{k\in\mathcal{K}\cup\{UNKNOWN\}}"
                    r"\frac{2P_kR_k}{P_k+R_k}",
                ),
            )
        st.caption(
            "Scores are matched to the exact selected dataset IDs. RQ1/RQ2 closed-world "
            "Macro F1 and RQ3 open-world Macro F1 answer different questions and use "
            "different test populations; the bars are a summary, not a leaderboard."
        )
        render_rq3_model_reference_comparison()

        st.subheader("Interpretation")
        for rq_code, description in (
            ("RQ1", "packet-size and inter-arrival relationship"),
            ("RQ2", "packet travel-time gaps and total capture duration"),
            ("RQ3", "open-world packet predictions and uncertainty risk"),
        ):
            experiment = current_runs.get(rq_code)
            if experiment is None:
                st.markdown(
                    f"- **{rq_code}:** no saved run is tied to exactly the selected "
                    f"dataset IDs, so {description} remains unmeasured for this selection."
                )
                continue
            metrics = experiment["metrics"]
            configuration = experiment["configuration"]
            if rq_code == "RQ1":
                columns = configuration.get(
                    "comparison_columns", metrics.get("feature_columns", [])
                )
                detail = (
                    f"selected columns {', '.join(columns)}; "
                    f"Macro F1 {metrics.get('macro_f1', 0):.3f}."
                )
            elif rq_code == "RQ2":
                detail = (
                    f"held-out environment {configuration.get('test_environment', 'not recorded')}; "
                    f"Macro F1 {metrics.get('macro_f1', 0):.3f} across "
                    f"{metrics.get('test_samples', 0):,} test samples."
                )
            else:
                detail = (
                    f"open-world Macro F1 {metrics.get('open_world_macro_f1', 0):.3f}; "
                    f"unknown detection {metrics.get('unknown_detection_rate', 0):.3f}; "
                    f"mean packet risk "
                    f"{metrics.get('mean_prediction_risk', float('nan')):.3f}."
                )
            st.markdown(f"- **{rq_code} — {description}:** {detail}")

        if len(current_runs) < 3:
            st.info(
                "This overview describes the selected trace, but a complete three-RQ "
                "comparison needs saved RQ1, RQ2, and RQ3 runs for this exact dataset "
                "selection. Run the missing experiments before drawing a combined conclusion."
            )
        else:
            st.write(
                "Taken together, the selected trace's packet-length and timing patterns "
                "describe the observations available to RQ1; RQ2 tests how those timing "
                "patterns vary across capture windows and held-out environments; RQ3 "
                "measures whether the packet model rejects held-out application classes "
                "and how uncertain its predictions are. Interpret any difference in "
                "scores alongside each RQ's split, selected features, test count, and "
                "label coverage—not as evidence that one question or model is universally superior."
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
