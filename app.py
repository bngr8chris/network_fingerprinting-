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
from src.models import (
    FEATURE_COLUMNS, evaluate_random_forest, foap_similarity_classify,
    run_open_world, split_by_session, train_random_forest,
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


def source_links():
    st.page_link("https://data.mendeley.com/datasets/96jwzrp7fd/1", label="ITC-Net-MingledApp / Qom")
    st.page_link("https://data.mendeley.com/datasets/9frgkybxhn/1", label="Tehran 1")
    st.page_link("https://data.mendeley.com/datasets/4b9xpz4gd3/1", label="Tehran 2")
    st.page_link("https://data.mendeley.com/datasets/zsffy3j9y6/1", label="Iraq")
    st.page_link("https://data.mendeley.com/datasets/23v73hh7r5/1", label="Supplementary code")
    st.page_link("https://www.kaggle.com/competitions/android-malware-detection/data", label="Android Malware Detection (binary malware labels)")


def load_flows():
    if st.session_state.dataset_id is None:
        return pd.DataFrame()
    return db.get_flows(st.session_state.dataset_id)


def load_packets():
    if st.session_state.dataset_id is None:
        return pd.DataFrame()
    return db.get_packets(st.session_state.dataset_id)


def navigate_to(page_name):
    st.session_state.navigation = page_name


def render_page_header(current_page, flows, packets):
    source_files = set()
    for frame in (flows, packets):
        if "file_name" in frame:
            source_files.update(frame["file_name"].dropna().astype(str))
    file_list = sorted(source_files)
    if st.session_state.dataset_id is None:
        dataset_info = "No dataset loaded"
        file_info = "Counts remain at zero until data is loaded."
    else:
        dataset_info = f"Dataset #{st.session_state.dataset_id}"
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
        ("IP packets", len(packets)),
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


pages = [
    "Research Overview", "Dataset Explorer", "Network Trace Analysis",
    "Network Fingerprinting",
    "Packet Extraction", "Machine Learning",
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
st.sidebar.markdown("---")
st.sidebar.caption("System Status")
df_status = load_flows()
st.sidebar.markdown(f"<span class={'status-ok' if not df_status.empty else 'status-warn'}>Dataset: {'Loaded' if not df_status.empty else 'Not loaded'}</span>", unsafe_allow_html=True)
st.sidebar.markdown("<span class='status-warn'>Extraction: Idle</span>", unsafe_allow_html=True)
experiments = db.get_experiments()
visible_experiments = (
    experiments if st.session_state.dataset_id is not None else pd.DataFrame()
)
st.sidebar.markdown(f"<span class={'status-ok' if not visible_experiments.empty else 'status-warn'}>Models: {'Trained' if not visible_experiments.empty else 'Not trained'}</span>", unsafe_allow_html=True)

page_flows = load_flows()
page_packets = load_packets()
render_page_header(page, page_flows, page_packets)

if page == "Research Overview":
    st.subheader("Encrypted Mobile Application Fingerprinting Research Laboratory")
    st.caption("Christopher Smith | Computer Science | Towson University")
    st.write(
        "A reproducible research application for extracting bidirectional encrypted network flows, "
        "engineering fingerprint features, and evaluating application-recognition methods under "
        "heterogeneous and concurrent traffic conditions."
    )
    overview_flows = load_flows()
    overview_packets = load_packets()
    overview_experiments = (
        db.get_experiments()
        if st.session_state.dataset_id is not None
        else pd.DataFrame()
    )
    metric_columns = st.columns(4)
    metric_columns[0].metric("Captures", overview_packets["file_name"].nunique() if not overview_packets.empty else 0)
    metric_columns[1].metric("IP packets", len(overview_packets))
    metric_columns[2].metric("Bidirectional flows", len(overview_flows))
    metric_columns[3].metric("Saved evaluations", len(overview_experiments))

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
        st.write("Install the Kaggle CLI/API credentials in environment variables or `~/.kaggle/kaggle.json`.")
        competition = st.text_input("Competition or dataset slug", "android-malware-detection")
        if st.button("Download Kaggle dataset"):
            if not os.getenv("KAGGLE_USERNAME") or not os.getenv("KAGGLE_KEY"):
                st.error("Configure KAGGLE_USERNAME and KAGGLE_KEY, or use ~/.kaggle/kaggle.json.")
            else:
                from kaggle.api.kaggle_api_extended import KaggleApi
                destination = Path("./data/kaggle")
                destination.mkdir(parents=True, exist_ok=True)
                api = KaggleApi()
                api.authenticate()
                api.competition_download_files(competition, path=str(destination), quiet=False)
                st.success(f"Downloaded competition files to {destination}")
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
        directory = st.text_input("Dataset directory", "./data")
        phone_ip = st.text_input("Smartphone endpoint IP (optional)")
        if st.button("Process files", type="primary"):
            candidate_paths = []
            if uploaded:
                temp_dir = Path(tempfile.mkdtemp(prefix="fingerprint_"))
                for item in uploaded:
                    saved = temp_dir / item.name
                    saved.write_bytes(item.getbuffer())
                    candidate_paths.append(saved)
            if directory:
                directory_path = Path(directory)
                if directory_path.exists():
                    candidate_paths.extend(
                        p for p in directory_path.rglob("*")
                        if p.is_file() and is_supported(p)
                    )
            if not candidate_paths:
                st.error("No supported files found.")
            else:
                dataset_id = db.register_dataset(
                    "Interactive upload",
                    "Local upload/directory",
                    json.dumps([str(p) for p in candidate_paths]),
                )
                progress = st.progress(0)
                packet_count = 0
                flow_count = 0
                for index, path in enumerate(candidate_paths):
                    try:
                        if path.suffix.lower() in {".zip", ".rar", ".7z", ".tar", ".tgz"}:
                            pcaps = list(iter_archive_files(path))
                        else:
                            pcaps = [(path, path.name)]
                        for pcap_path, archive_name in pcaps:
                            if pcap_path.suffix.lower() == ".csv":
                                frame = normalize_network_columns(pd.read_csv(pcap_path))
                                for feature in FEATURE_COLUMNS:
                                    if feature in frame:
                                        frame[feature] = pd.to_numeric(
                                            frame[feature], errors="coerce"
                                        )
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
                                        "file_name": archive_name,
                                        "flow_key": f"csv-{row_index}",
                                        "application": str(row[label]) if label and pd.notna(row[label]) else None,
                                        "environment": str(row["environment"]) if "environment" in row and pd.notna(row["environment"]) else None,
                                        "bandwidth_mbps": float(bandwidth_value) if pd.notna(bandwidth_value) else None,
                                        "concurrency": int(concurrency_value) if pd.notna(concurrency_value) else None,
                                        "session_id": str(row["session_id"]) if "session_id" in row and pd.notna(row["session_id"]) else f"csv-{pcap_path.stem}-{row_index // 100}",
                                        "packet_count": int(packet_count_value) if pd.notna(packet_count_value) else 0,
                                        "total_bytes": int(total_bytes_value) if pd.notna(total_bytes_value) else 0,
                                        "features": features,
                                        "sequence": {"signed_sizes": [0.0] * 64, "normalized_iat": [0.0] * 64},
                                    })
                                db.insert_flows(dataset_id, feature_records)
                                flow_count += len(feature_records)
                                db.log_extraction(
                                    dataset_id, archive_name, "success", 0, len(feature_records)
                                )
                            else:
                                packets, flows = extract_pcap(
                                    pcap_path,
                                    phone_ip or None,
                                    source_name=archive_name,
                                )
                                db.insert_packets(dataset_id, packets)
                                db.insert_flows(dataset_id, flows)
                                packet_count += len(packets)
                                flow_count += len(flows)
                                db.log_extraction(
                                    dataset_id, archive_name, "success", len(packets), len(flows)
                                )
                    except Exception as exc:
                        db.log_extraction(dataset_id, path.name, "failed", error=str(exc))
                    progress.progress((index + 1) / len(candidate_paths))
                st.session_state.dataset_id = dataset_id
                st.success(f"Processed {packet_count:,} packets and {flow_count:,} flows.")
    with tabs[3]:
        df = load_flows()
        st.dataframe(df, use_container_width=True, hide_index=True)
    with tabs[4]:
        df = load_flows()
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
    packets = load_packets()
    flows = load_flows()
    if packets.empty:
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

        trace_metrics = st.columns(4)
        trace_metrics[0].metric("Matching packets", len(trace))
        trace_metrics[1].metric("TCP", int((trace["protocol"] == "TCP").sum()))
        trace_metrics[2].metric("UDP", int((trace["protocol"] == "UDP").sum()))
        trace_metrics[3].metric("Bytes", int(pd.to_numeric(trace["packet_length"], errors="coerce").fillna(0).sum()))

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
    df = load_flows()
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

elif page == "Machine Learning":
    df = load_flows()
    st.write(
        "Train on actual extracted feature rows. Random Forest and FOAP use "
        "session-aware splits; the CNN currently uses a stratified flow-level split."
    )
    model_choice = st.selectbox("Model", ["Random Forest", "1D-CNN", "FOAP-inspired"])
    seed = st.number_input("Random seed", 0, 999999, 42)
    if model_choice == "Random Forest":
        estimators = st.slider("Trees", 50, 1000, 300, 50)
        if st.button("Train Random Forest", type="primary"):
            try:
                result = train_random_forest(df, n_estimators=estimators, random_seed=int(seed))
                db.save_experiment("RF session train/test", "RQ1", "Random Forest",
                                   {"n_estimators": estimators, "random_seed": int(seed)},
                                   result.metrics, random_seed=int(seed))
                st.success("Random Forest training completed.")
                st.json(result.metrics)
                if result.model is not None:
                    importances = sorted(zip(FEATURE_COLUMNS, result.model.feature_importances_), key=lambda x: x[1], reverse=True)
                    importance_df = pd.DataFrame(importances, columns=["Feature", "Importance"])
                    st.plotly_chart(px.bar(importance_df.head(15), x="Importance", y="Feature", orientation="h", title="Feature importance"), use_container_width=True)
            except Exception as exc:
                st.error(str(exc))
    elif model_choice == "FOAP-inspired":
        threshold = st.slider("Unknown similarity threshold", 0.0, 1.0, 0.75)
        st.caption("Adapted FOAP-inspired implementation: time segmentation and centroid similarity, not a faithful reproduction of an unavailable original implementation.")
        if st.button("Run FOAP-inspired classification", type="primary"):
            try:
                result = foap_similarity_classify(df, random_seed=int(seed), similarity_threshold=threshold)
                db.save_experiment("FOAP-inspired session train/test", "RQ1", "FOAP-inspired",
                                   {"similarity_threshold": threshold, "random_seed": int(seed)},
                                   result.metrics, result.predictions.tolist(), int(seed))
                st.success("FOAP-inspired evaluation completed.")
                st.json(result.metrics)
            except Exception as exc:
                st.error(str(exc))
    else:
        st.caption("Three-block 1D-CNN with 32/64/128 filters, batch normalization, ReLU, global pooling, and dropout.")
        epochs = st.slider("Epochs", 1, 100, 10)
        if st.button("Train 1D-CNN", type="primary"):
            try:
                from src.cnn import train_cnn
                result = train_cnn(df, epochs=epochs, random_seed=int(seed))
                db.save_experiment("1D-CNN session train/test", "RQ1", "1D-CNN",
                                   {"epochs": epochs, "batch_size": 32, "random_seed": int(seed)},
                                   result.metrics, result.predictions.tolist() if result.predictions is not None else [], int(seed))
                st.success("1D-CNN training completed.")
                st.json(result.metrics)
                hist = result.history
                if "loss" in hist:
                    st.plotly_chart(go.Figure([
                        go.Scatter(y=hist["loss"], name="Training loss"),
                        go.Scatter(y=hist.get("val_loss", []), name="Validation loss"),
                    ]).update_layout(title="CNN training and validation loss"), use_container_width=True)
            except Exception as exc:
                st.error(str(exc))

elif page.startswith("RQ"):
    df = load_flows()
    st.write(
        "Each run trains a Random Forest on the currently loaded labeled flows and saves "
        "its measured result when labels and experiment requirements are available. "
        "Formula-based traffic profiles are also available without labels."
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
                    "dataset_id": st.session_state.dataset_id,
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
                    except Exception as exc:
                        st.error(str(exc))
        elif page.startswith("RQ4"):
            # RQ4 separates flows by their recorded concurrency tier before making
            # session-held-out splits, so each score belongs to its own subset.
            if "concurrency" not in df or not df["concurrency"].notna().any():
                st.warning("RQ4 requires concurrency metadata (integer active-app count), available in CSV or capture filenames such as `concurrency_3`.")
            else:
                concurrency = pd.to_numeric(df["concurrency"], errors="coerce")
                st.plotly_chart(px.histogram(concurrency.dropna(), title="Loaded concurrency counts"), use_container_width=True)
                if st.button("Run concurrency comparison", type="primary"):
                    scores = []
                    for tier, mask in [
                        ("Low (1–2 apps)", concurrency.between(1, 2)),
                        ("High (3+ apps)", concurrency.ge(3)),
                    ]:
                        subset = df[mask].copy()
                        try:
                            train_df, test_df = split_by_session(subset, random_seed=42)
                            result = evaluate_random_forest(train_df, test_df, random_seed=42)
                            metrics = {**result.metrics, "concurrency_group": tier}
                            db.save_experiment(
                                f"RQ4 {tier}", "RQ4", "Random Forest",
                                {"concurrency_group": tier, "random_seed": 42}, metrics,
                                result.predictions.tolist(),
                            )
                            scores.append({"Concurrency": tier, "Macro F1": metrics["macro_f1"]})
                        except ValueError as exc:
                            st.warning(f"{tier}: {exc}")
                    if scores:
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
                st.plotly_chart(px.histogram(bandwidth.dropna(), title="Loaded bandwidth values (Mbps)"), use_container_width=True)
                if st.button("Run bandwidth sensitivity evaluation", type="primary"):
                    scores = []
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
                            db.save_experiment(
                                f"RQ5 {tier}", "RQ5", "Random Forest",
                                {"bandwidth_group": tier, "random_seed": 42}, metrics,
                                result.predictions.tolist(),
                            )
                            scores.append({"Bandwidth": tier, "Macro F1": metrics["macro_f1"]})
                        except ValueError as exc:
                            st.warning(f"{tier}: {exc}")
                    if scores:
                        st.success("RQ5 results saved.")
                        st.dataframe(pd.DataFrame(scores), use_container_width=True, hide_index=True)
                        st.plotly_chart(px.bar(pd.DataFrame(scores), x="Bandwidth", y="Macro F1", title="RQ5 macro F1"), use_container_width=True)

elif page == "Full Evaluation":
    st.caption("Reference values are manuscript-reported. Independently reproduced results come only from saved runs.")
    evaluation_flows = load_flows()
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
        for run_number, (_, row) in enumerate(experiments_df.iloc[::-1].iterrows(), start=1):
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
        reproduced = pd.DataFrame(rows)
        st.dataframe(reproduced, use_container_width=True, hide_index=True)
        evaluation_columns = st.columns(2)
        scored_runs = reproduced[
            pd.to_numeric(reproduced["Macro F1"], errors="coerce").notna()
        ]
        with evaluation_columns[0]:
            if not scored_runs.empty:
                st.plotly_chart(
                    px.bar(
                        scored_runs,
                        x="Model",
                        y="Macro F1",
                        color="RQ",
                        barmode="group",
                        title="Reproduced macro F1 by model and research question",
                    ),
                    use_container_width=True,
                )
                st.caption("Macro F1 is shown per supervised run; compare only runs evaluated on compatible data and protocols.")
            else:
                st.info("No saved supervised run has a Macro F1 score yet.")
        with evaluation_columns[1]:
            metric_history = reproduced[
                reproduced[["Accuracy", "Macro F1"]].notna().any(axis=1)
            ]
            available_metrics = [name for name in ("Accuracy", "Macro F1") if name in metric_history]
            if not metric_history.empty and available_metrics:
                st.plotly_chart(
                    px.line(
                        metric_history,
                        x="Run",
                        y=available_metrics,
                        color="RQ",
                        markers=True,
                        title="Saved evaluation metric history",
                    ),
                    use_container_width=True,
                )
                st.caption("The line follows saved-run order, not a controlled learning curve; each run may use a different experiment configuration.")
            else:
                st.info("No saved run has supervised accuracy or Macro F1 metrics yet.")

elif page == "Research Sources and Methodology":
    st.subheader("Datasets and research sources")
    source_links()
    st.markdown(
        "**Method safeguards:** session-level train/test splitting; training-only scaling; "
        "no IP addresses or ports in predictive features; explicit provenance; random seed logging; "
        "and no cross-dataset merging without a documented protocol."
    )

footer_flows = load_flows()
footer_packets = load_packets()
footer_experiments = (
    db.get_experiments()
    if st.session_state.dataset_id is not None
    else pd.DataFrame()
)
render_page_footer(
    footer_flows,
    footer_packets,
    len(footer_experiments),
)
