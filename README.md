# Encrypted Mobile Application Fingerprinting Research Laboratory

A runnable Streamlit research application for ingesting network captures, reconstructing
bidirectional flows, engineering fingerprints, and training Random Forest, 1D-CNN, and
FOAP-inspired classifiers.

## Requirements

- Python 3.11+
- Optional: Kaggle API credentials
- Optional: RAR/7z system support may require the corresponding Python packages

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Configure `KAGGLE_USERNAME`, `KAGGLE_KEY`, `DATA_ROOT`, and `DATABASE_PATH` as needed.

## Run

```bash
streamlit run app.py
```

Open the Streamlit URL shown in the terminal. **Research Overview** is the home dashboard:
it summarizes capture, IP packet, flow, and saved-evaluation counts and plots application
and protocol distributions plus a selected capture's packet-size timeline. Its shortcuts
and the sidebar navigation open the other analysis views. Before a dataset is loaded, the
overview counters and footer statistics start at zero. The page header shows the selected
view, dataset ID, and source filenames; the footer clearly repeats file, packet, flow, and saved-run
counts and includes the creator attribution.

Load data in **Dataset Explorer**. PCAP and PCAPNG captures are supported, along with
ZIP, 7z, TAR/TGZ, RAR, and CSV inputs. CSV labels may use a `label`, `class`,
`application`, or `target` column. When ingesting PCAP, an optional phone endpoint IP
can be supplied; otherwise the extractor infers an endpoint from private IP addresses.

**Network Trace Analysis** provides capture, protocol, and endpoint filters; a packet-size
timeline; protocol counts; an extracted packet table; and the bidirectional flows derived
from the selected capture. Packet payload bytes are counted but not displayed. **Network
Fingerprinting** and **Packet Extraction** provide flow-level packet-size, inter-arrival,
duration, and signed-sequence views. **Full Evaluation** keeps manuscript reference
scores distinct from results produced from the loaded data. **Methodology** documents
the packet-tracing formulas, and **Conclusion** summarizes the selected captures and
compares matching RQ1–RQ3 runs. Changing the selected dataset IDs reloads the flow and
packet frames and redraws the packet charts against that selection.

To open the full evaluation directly after starting the app, visit
`http://localhost:8501/?view=evaluation` (the older `?view=results` link remains supported).
The Research Overview home page also links to the architecture map and pipeline, and to
the detailed RQ1, RQ2, and RQ3 reviews. These views can be opened directly at
`http://localhost:8501/?view=architecture` (or `?view=pipeline`),
`http://localhost:8501/?view=rq1`, `http://localhost:8501/?view=rq2`, and
`http://localhost:8501/?view=rq3`.
For faster page transitions, the selected flow and packet tables are reused within the
current Streamlit session instead of being reloaded for every page; processing new data
invalidates those session-local frames.

## Kaggle API

1. Create an API token in Kaggle account settings.
2. Save it as `~/.kaggle/kaggle.json`, or set `KAGGLE_USERNAME` and `KAGGLE_KEY`.
3. Open the Kaggle tab in Dataset Explorer and enter the competition or dataset slug.

The Android Malware Detection competition has malware/benign labels, not application
identity labels. It is not merged with mobile application benchmarks.

## Capture processing and feature definitions

The extractor records IPv4 packets containing TCP, UDP, or another IP transport. Non-IP
frames are skipped. It records packet timestamp, endpoints and ports, protocol, packet
length, TCP flags, payload length, direction, inter-arrival time, and normalized flow key.
Flows are bidirectional (both endpoint directions share a key) and are emitted after at
least one supported packet. A capture filename can provide application, environment,
bandwidth, and concurrency metadata. Packet and flow rows retain the PCAP filename;
archive entries retain their relative path within the source archive.

Flow features currently include:

- Packet count, total bytes, average packet size, packet-size population standard
  deviation, minimum, maximum, and 25th/50th/75th percentiles.
- Inbound/outbound packet counts and outbound share (`outbound / packet_count`), relative
  to the configured or inferred phone endpoint.
- Inter-arrival-time mean, population standard deviation, and median; duration is the
  last packet timestamp minus the first.
- Burst count uses gaps greater than one second as burst boundaries. Burst duration is
  the sum of each burst's first-to-last timestamp span; burst ratio divides that by the
  flow duration.
- A 64-position signed packet-size sequence is normalized by the largest absolute packet
  size in the flow. A 64-position inter-arrival sequence is normalized by the largest
  inter-arrival time.
- TCP, UDP, other-transport, and UDP-port-443 indicators. The port-443 indicator is a
  QUIC traffic heuristic; it does not decode or verify QUIC.

Only the selected feature columns are used for application models. IP addresses and
ports are retained for trace review but excluded from predictive features. These
definitions describe the implemented feature calculations, not protocol-level payload
inspection.

### Label-free formula results

Formula-based results do not require application labels. The analyzer accepts at least
three numeric columns from `packet_count`, `total_bytes`, `flow_duration`,
`packet_size_mean`, `iat_mean`, and `burst_count`. Common CSV aliases such as `packets`,
`bytes`, `duration`, `mean_packet_size`, and `mean_iat` are normalized to the corresponding
feature names. Rows with fewer than three usable values remain in the output as
unprofiled rather than being silently dropped.

For each recognized feature, the analyzer calculates a percentile rank within the
currently loaded dataset. It averages those ranks into a formula activity score; the
`iat_mean` rank is reversed so shorter inter-arrival times contribute higher activity.
One-third and two-thirds quantiles divide eligible scores into lower, middle, and higher
relative activity tiers. If every score is equal, rows receive a Similar activity tier.
The analyzer also calculates packets per second as `packet_count / flow_duration` when
duration is positive, and bytes per packet as `total_bytes / packet_count` when packet
count is positive.

These are transparent formula-derived traffic profiles, not application identity
predictions, classifier probabilities, or accuracy metrics. Their ranking depends on
the other rows loaded at the same time, missing values, ties, feature correlations, and
the selected columns. The result cannot establish correctness without independent labels.
Each RQ page presents and can save the same formula profile when supervised requirements
are unmet; saved formula profiles are clearly marked as exploratory and are not given
accuracy or F1 values.

## Research safeguards

- RQ, tabular Random Forest, and FOAP-inspired train/test splits are session-aware where
  session identifiers are available. The CNN's current stratified flow split is not
  session-disjoint; interpret those results accordingly.
- For tabular models, missing feature values are imputed from training-set medians and
  feature scaling is fitted only on training rows.
- IP addresses and ports are excluded from predictive features.
- CSV and PCAP metadata remain in provenance fields.
- Manuscript reference values are labeled separately from reproduced runs.
- No reproduced performance is fabricated in the absence of a real run.

## Model experiments

The **Machine Learning** page can run and save three labeled-flow experiments:

- **Random Forest:** trains on engineered flow features; configurable tree count and
  random seed. The Machine Learning page reports accuracy, macro precision/recall/F1,
  confusion matrix, and sample counts. The RQ evaluation runner additionally records
  training time, peak Python-tracked training memory, and per-flow inference time.
- **1D-CNN:** consumes the 64-position signed-size and normalized-inter-arrival sequences.
  The model has three Conv1D blocks (32/64/128 filters), batch normalization, ReLU,
  global-average pooling, dropout, and a softmax output. It reports classification
  metrics and plots training/validation loss when available. Its current 75/25 split is
  stratified by application at the flow level, not grouped by session.
- **FOAP-inspired:** compares each test flow with a class centroid using cosine
  similarity, maps cosine similarity from `[-1, 1]` to `[0, 1]`, and applies a configurable
  unknown-rejection threshold. It is an adaptation, not a faithful reproduction of an
  unavailable original FOAP implementation.

## Research-question evaluations

The sidebar exposes RQ1, RQ2, and RQ3 as separate research-question pages. Each produces
distinct packet-level charts with explanatory paragraphs and the formulas represented
by each chart. RQ3 combines the open-world prediction-risk analysis with packet-rate,
baseline-deviation, ranking, and model-reference charts. Supervised packet runs save
their configuration, metrics, and predictions separately from supplementary flow-level
results.

- **RQ1 — Packet-column comparison:** compares packet inter-arrival time (`iat`), packet
  length (`packet_length`), and a reproducibly selected available size-like column
  (currently `payload_length`). Its scatter plot and Spearman-correlation heatmap show
  how the three columns relate. A ranked packet table and chart show the 20 largest
  packets and their descending ranks across the selected size and timing columns. RQ1
  also charts training versus held-out Macro F1 and held-out F1 by application class.
  The packet Random Forest uses only those three selected columns and keeps capture
  sessions disjoint between training and test.
- **RQ2 — Packet timing:** charts protocol share, packet travel-time gaps against labeled
  packet columns, gap distributions by capture, and total observed capture duration as a
  line graph. Duration is calculated as the last timestamp minus the first timestamp.
  The existing cross-environment classifier remains supplementary and requires at least
  two labeled environments and two shared application classes.
- **RQ3 — Open-world packet predictions and risk:** withholds selected application
  labels as unknown and rejects low-confidence packet predictions. It shows predicted
  packet labels and confidence-derived risk summaries alongside open-world scores.
  The RQ3 page and Conclusion calculate per-capture packet/s and bytes/s from positive
  inter-arrival gaps, rank packets by rate, and compare packet-size/timing vectors with
  each capture's first packet using standardized feature distance. This is a statistical
  deviation proxy, not physical network distance or end-to-end latency. Packet labels
  are inherited from matched flows. The RQ3 page and Conclusion also show the
  manuscript-reference comparison of Random Forest, 1D-CNN, and FOAP; only the
  Random-Forest open-world packet runner is locally reproduced by this application.

RQ1's feature comparison reports rank associations, not causal effects. RQ2's packet
travel time means inter-arrival time between captured packets, not one-way latency or
round-trip time. RQ3 defines uncertainty risk as `1 - max(class probability)`; this
score is not calibrated as a probability of an error. For open-world classification, a
packet is rejected when its maximum known-class probability is below the selected
threshold. The RQ3 feature-distance comparison uses the first packet of each capture as
its reference row and standardizes packet length, payload length (when available), and
inter-arrival time by within-capture standard deviations. It cannot infer geographic
distance, hop count, or physical packet propagation from packet sizes and timestamps.

Flow-level models use available numeric networking features together. Their held-out
feature charts compare columns by repeatedly shuffling one column at a time and
measuring the Macro F1 decrease; the chart also reports normalized Random Forest
impurity importance. These are predictive associations, not causal effects.

Packet-level models use one extracted IP packet per sample. Packet labels and RQ metadata
are inherited from the matching flow using dataset, source-file, and flow identifiers.
Packet features can include length, payload length, inter-arrival time, direction, and
TCP/UDP/other-transport indicators; IP addresses, ports, timestamps, and identifiers are
not predictive inputs. Packet-level train/test splits keep all packets from a capture
session together. Packet results are saved separately from flow results, so their sample
counts and scores must not be compared as if they were the same unit of analysis. If
packet rows cannot be matched to labeled flows or do not support a leakage-safe split,
the app reports why packet evaluation was unavailable.

RQ3 needs at least three application classes. Use multiple labeled capture sessions per
class to provide viable held-out sessions. Insufficient coverage is reported rather
than filled with reference or synthetic results.

For classification evaluations, accuracy is the share of correct predictions; macro
precision, recall, and F1 are calculated across classes with zero-division values set to
zero. The saved confusion matrix and sample counts are included with the results. The
**Full Evaluation** page shows manuscript-reported reference tables separately from
each saved run's chart, per-column comparison, and displayed metric formulas. Runs can
differ in data, analysis unit, split, and configuration, so results should only be
compared when their protocols and samples are compatible.

### Dataset limitations

- Packet-level labels are inherited from the matching flow. A coarse or incorrect flow
  label is therefore repeated across that flow's packets.
- Results reflect only the captured applications, devices, environments, sessions, and
  conditions. Classes without sufficient independent capture sessions cannot support a
  leakage-safe split.
- Class imbalance, unequal packet counts, and different capture durations can distort
  aggregate metrics. Interpret them alongside test sample counts and confusion matrices.
- Environment metadata may be missing or inferred from filenames, which can invalidate
  RQ2's cross-environment comparison. Verify its source and consistency before
  interpreting the result.
- Packet experiments cover supported extracted IP packets and packet metadata; they do
  not decode encrypted payloads or represent every link-layer frame. Packets from the
  same flow are correlated and are not independent capture sessions.
- Per-column importance and formula-based tiers are dataset-relative associations.
  Correlated features, missing values, and dataset composition can change their values;
  neither measure establishes causality or guarantees generalization to unseen datasets.

`sample_data/sample_flows.csv` is a small synthetic smoke-test fixture, not research data,
and does not contain enough classes/sessions to run every RQ. Do not report its metrics.

## Testing

```bash
pytest -q
```

PCAP and PCAPNG extraction tests generate temporary captures with Scapy and cover TCP,
UDP/QUIC, endpoint direction and timing, non-IP frame filtering, and empty captures.
The tests also check flow feature arithmetic (byte totals, packet-size statistics,
direction share, inter-arrival time, duration, burst metrics, and normalized sequences)
and verify classification accuracy and macro-F1 against their confusion-matrix
calculations.

## Detailed user guide

This section explains how to work through the application from a fresh start, how to
interpret each page, and what the application has actually measured. The intended users
are researchers, students, and engineers who need to inspect encrypted traffic metadata
and reproduce a clearly described application-classification experiment. The application
is a local exploratory research instrument. It is not a production traffic-monitoring service, an
intrusion detection appliance, or a replacement for a general-purpose packet analyzer.

### Research Overview: the home dashboard

Research Overview is the landing page and a short status summary, not an experiment. Its
four counts are derived from the currently selected dataset where a dataset has been
selected: distinct capture filenames in the packet table, extracted IP packet rows,
bidirectional flow rows, and saved experiment records. The saved-experiment count comes
from the shared experiment table, which is not restricted to the active dataset. Treat
that count as the number of stored runs, not necessarily the number of runs on the
currently selected capture.

The application-distribution chart counts flow rows by their application label. Missing
labels are grouped as Unknown. A large Unknown bar does not mean the classifier
successfully detected an unknown application; it means a label was absent at ingestion.
The RQ3 unknown detector instead uses explicit held-out classes and an inference
threshold. These concepts are different and should not be conflated.

The protocol chart counts the extracted packet rows by their recorded transport category.
The packet-size line chart is limited to one selected capture and displays packet length
against elapsed capture time. The displayed series may be downsampled for very long
captures; downsampling affects only the chart and does not remove rows from the database.
The application and protocol charts summarize the current loaded flow and packet data.
They do not calculate accuracy, validate labels, or establish that a class can be
distinguished.

Four home-page shortcuts and the sidebar radio menu open the dataset, trace, fingerprint,
and evaluation pages. If the app is opened with `?view=evaluation` or its older
`?view=results` alias in a fresh session, Full Evaluation is selected directly.
`?view=trace` selects Network Trace Analysis. The shortcuts update the sidebar selection
through Streamlit callbacks, so the selected view and visible page remain synchronized.
The home page also links to **Architecture & Pipeline**, **RQ1**, **RQ2**, and **RQ3**.
Their `?view=architecture`, `?view=rq1`, `?view=rq2`, and `?view=rq3` links open those
guides directly. Architecture & Pipeline maps data ingestion through packet tracing,
fingerprint features, evaluation, and reporting. The research-question reviews explain
packet fields, timing measurements, open-world predictions, and how to interpret the
experiments.

### Dataset Explorer: choosing and preparing data

Dataset Explorer groups input and quality controls into tabs. Sources lists research data
links. The Kaggle tab provides a download helper that uses Kaggle credentials already
configured on the machine. Upload / directory accepts supported uploaded files and scans
the configured directory recursively for supported files. Inventory presents stored flow
rows. Quality presents numeric missingness and available application or environment
distributions.

The user must have authorization to read and analyze every capture. A filename or source
link is not proof of permission. Prefer a research dataset with explicit terms that allow
the intended analysis. Do not upload or publish personal traffic without the required
consent and review. For shared machines, consider who can read the working directory,
database, and uploaded capture files.

The uploader accepts files regardless of suffix, then validates supported content.
PCAP and PCAPNG are recognized by file signature as well as common suffixes, including
`.pcap`, `.pcapng`, `.cap`, `.dmp`, `.dump`, extensionless captures, and gzip-compressed
PCAP/PCAPNG.
Supported tabular/archive suffixes include `.csv`, `.zip`, `.rar`, `.7z`, `.tar`,
`.tgz`, and `.tar.gz`. Archives are expanded into a sibling directory whose name begins
with `.extracted_`; supported packet captures and CSVs inside are processed. Other files
in an archive are ignored. CSV input is interpreted as already extracted flow features;
it is not packet data and does not create packet-level records. A CSV archive can include
feature rows and metadata, but it does not reconstruct the original packets.

An upload is copied into a temporary local directory before processing. An existing
directory can be scanned in addition to uploads in the same submission. Avoid pointing
the scanner at a very large filesystem root: recursive discovery can take substantial
time and may include captures outside the intended study. Keep datasets organized in
dedicated directories and review the discovered files before processing. A repeated
submission inserts another dataset and additional rows; it does not automatically
deduplicate prior records.

If processing a file fails, the extraction log records the failure and the available
error text. Other files may still be processed. An overall success message includes
counts for successful PCAP/PCAPNG and CSV rows; use the extraction log and dataset
inventory to identify individual failures. A valid capture with no supported IPv4
packet records produces no packet or flow rows. A CSV with no supported numeric feature
values can also yield zero flow rows.

### Input labels, metadata, and provenance

The project separates labels and capture metadata from predictive features. For CSV
inputs, the first available recognized label column is chosen from `label`, `class`,
`application`, and `target`. If the file contains more than one candidate, inspect the
column order and confirm which one the ingestion code will select. The selected value is
stored as the flow's application label. It is not automatically checked against a
taxonomy or known app catalog.

PCAP capture metadata is inferred from the filename. The current parser recognizes the
environment tokens Qom, Tehran, Baghdad, and Iraq; concurrency names such as
`concurrency_3`, `concurrent-2`, or `conc3`; and bandwidth tokens with low, medium, or
high followed by a numeric amount. Application names are inferred from names beginning
with `app` or `application` followed by a separator and an identifier that ends at a
separator. These rules are intentionally simple. They do not read experiment metadata
from packet payloads and may not recognize every lab's naming convention.

For example, a file named `app_video_qom_low_10_concurrency_2.pcap` can supply the
application identifier `video`, environment Qom, bandwidth 10 Mbps, and concurrency
count 2. Confirm that the numeric value in a bandwidth token truly means Mbps; the
filename parser does not infer a unit conversion. A filename such as
`app-video-qom-10mbps.pcap` may not be parsed in the way intended because the parser
expects its supported token patterns. Rename a local copy according to a consistent
scheme or provide the metadata using a CSV if it is important to the experiment.

The upload process records source/provenance information for a dataset, and each flow
stores its source filename, metadata, session identifier, key, features, and sequence.
Each packet stores its source filename and packet index. The database does not currently
retain full serialized packet bytes, original payloads, or a lossless copy of the input
capture. Keep original PCAP/PCAPNG files separately if they must be archived or
reprocessed.

### Dataset Explorer quality checks

Use the Inventory tab to inspect flow labels and metadata before modelling. Confirm that
the intended classes are present, that labels are spelled consistently, that expected
environments are not blank, and that session IDs distinguish independent capture
sessions. Duplicate or near-duplicate captures can create misleadingly optimistic
evaluation scores if they receive different session identifiers.

The Quality tab reports missingness for numeric columns and distributions for available
application and environment columns. Missingness is a diagnostic only; it does not
repair the source rows. It cannot determine whether a missing value is expected, whether
two labels are semantically equivalent, or whether the capture duration is sufficient.
Review ranges and data units as part of study preparation. A bandwidth value of `10`
could mean 10 Mbps only if the input convention says so.

The database contains packet, flow, experiment, dataset, and extraction-log tables.
Flow JSON objects are expanded into columns when read, which makes feature fields
available to the charts and model code. If a column is not in the model's allowlisted
feature set, it is not added to model inputs simply because it appears in the CSV.
Conversely, an allowlisted feature with an inconsistent unit can still enter the model;
the application does not infer or reconcile units across datasets.

The `sample_data/sample_flows.csv` file is a synthetic smoke-test fixture. It is useful
for verifying that CSV import and basic charts work, but it is deliberately not a
research result. It may not satisfy the class, session, or metadata coverage required
for a research question. Do not use any score obtained from that fixture as evidence
about real application fingerprints.

### Network Trace Analysis: packet-level review

Network Trace Analysis begins with stored packet records. The capture selector can show
one filename or all packet rows. The protocol selector narrows the rows to TCP, UDP, or
another available category. The endpoint text field performs a literal substring search
over either source or destination IP. It does not interpret CIDR notation, resolve
hostnames, or apply a regular expression. An empty field leaves all endpoints included.

The summary cards recalculate the matching packet count, TCP count, UDP count, and total
packet bytes after the filters are applied. The bytes are the sum of recorded packet
lengths, not payload bytes and not unique application bytes. Ethernet framing and
protocol headers contribute to the recorded packet length for Ethernet captures.
Capture formats and link types can vary, so compare size distributions only when the
measurement conventions are compatible.

The Packet timeline tab plots packet lengths against elapsed time within each capture.
When all captures are selected, the elapsed clock begins at the first packet of each
capture and series are distinguished by filename. This is useful for visual timing
comparisons, but it does not imply that different captures began simultaneously. The
protocol-count bar chart reflects the filters active on the page. A filter that selects
only TCP will naturally make the protocol chart show TCP only.

The Packet records tab includes file, packet index, timestamp, source and destination IP
and ports, protocol, packet length, payload length, TCP flags, direction, inter-arrival
time, and normalized flow key where available. Packet index refers to position in the
input capture, not the row's position after filtering. Non-IP frames are skipped by the
extractor, so packet indices can have gaps. This is an extracted metadata trace rather
than a decoded full packet view. The payload contents are intentionally not displayed.

Direction is relative to the configured endpoint or the private IP endpoint inferred
from packet frequency. A positive direction means the selected phone IP is the source;
a negative direction means it is the destination or that no source match was found.
Automatic inference can choose the wrong private endpoint in captures with multiple
clients, NAT, routers, virtual machines, or unusual topologies. Set the endpoint
explicitly and compare the resulting directions with independent capture knowledge.
Direction-sensitive sequence features inherit any mistake in endpoint selection.

The Bidirectional flows tab joins packet directions using the pair of endpoint IPs,
endpoint ports, and transport label. It shows the derived flow key, metadata, packet
count, total bytes, duration, mean size, mean inter-arrival time, and burst count where
those fields exist. The extractor emits a flow row for a supported tuple even if it
contains only one packet; duration and interval features for such a flow are zero. A
capture with no supported IPv4 packets cannot produce flow rows. The flow-size histogram
is a descriptive summary and does not identify which application generated any flow.

### Network Fingerprinting and Packet Extraction

These pages share a filtered flow view. Select an application or environment, or leave
the selector at All. Matching flow count appears alongside the controls. If the filter
combination produces no rows, the page reports that rather than drawing a chart from
empty data. This filter supports interactive inspection and does not rerun an experiment.

For the first matching flow, the signed-size chart presents up to 64 normalized packet
positions. The sign indicates direction relative to the phone endpoint and the magnitude
represents packet size relative to the largest absolute packet in the flow. A positive
value means the phone endpoint sent the packet; a negative value means it received it.
Zero padding represents sequence positions without a recorded packet, not necessarily a
zero-byte packet. The current interface selects the first matching flow rather than
letting the user choose a specific flow in the chart; use the displayed table to inspect
other records.

The packet-size mean, inter-arrival time, and flow-duration histograms describe the
distribution across matching flows. They are useful for noticing broad differences and
outliers, but they do not prove that the features are stable across sessions or
environments. A histogram depends on binning and sample count. Compare the underlying
rows, labels, and capture conditions before drawing conclusions.

Packet Extraction is retained as a companion entry point for inspecting the extracted
flow-level view. It does not expose raw payload bytes or reconstruct application
messages. The packet-level inventory belongs in Network Trace Analysis. If a complete
protocol decode is required, use a dedicated analyzer on an authorized original
capture, while respecting the project's privacy and data-retention policies.

## Model and experiment guide

The application separates three activities that are easy to confuse: extracting
observations, fitting a classifier, and evaluating a research question. Extracting a
flow does not train a model. Training a classifier does not automatically produce a
research-quality test. A saved run records the inputs that the corresponding page
currently knows, but the investigator remains responsible for confirming label quality,
capture independence, and comparability of conditions.

### Predictive inputs and excluded fields

The tabular models use the `FEATURE_COLUMNS` allowlist in `src/models.py`. It includes
counts, byte totals, size summaries, direction statistics, inter-arrival summaries,
duration, burst summaries, and transport indicators. It intentionally excludes
`src_ip`, `dst_ip`, `src_port`, `dst_port`, packet timestamp, filename, environment,
bandwidth, concurrency, flow key, and session ID. Excluding endpoint identifiers reduces
the risk that a model memorizes fixed addresses or ports instead of learning traffic
shape. Context fields can still be used to define a test protocol or stratify analysis;
they are not automatically classifier features.

This exclusion is not a guarantee against every form of leakage. If the same capture
session is divided between training and testing, many flow features can be correlated
even without endpoint columns. If application labels correlate perfectly with capture
time, environment, or device configuration, a model might exploit that structure
indirectly. Session-aware splitting is therefore important for the tabular evaluation
paths. It is also important to keep the limitations of the CNN split in mind: its
current flow-level stratified split does not group records by session.

The model preparation code treats labels as strings, removes rows without labels, and
requires enough labeled examples for each retained class. The supervised preparation
helper drops classes with fewer than two flows and requires at least two usable classes.
For tabular feature preparation, numeric conversion is attempted, positive and negative
infinity are treated as missing, and missing values are filled with medians computed from
training rows. A feature absent from the source data is not invented; a model run still
needs at least one shared feature column.

### Random Forest behavior

Random Forest is used for the RQ pages and is available on Machine Learning. The model
uses the configured number of trees, a fixed or selected random seed, balanced class
weights, and scikit-learn's parallel jobs setting. Tabular inputs are standardized using
a scaler fit on training data and then transformed for the test data. Tree ensembles
usually do not require standardization, but this implementation applies it consistently
with its tabular preprocessing path.

For Machine Learning's Random Forest workflow, `train_random_forest` first creates its
own session-grouped split, then fits, predicts, and returns accuracy, macro precision,
macro recall, macro F1, a confusion matrix, labels, and sample counts. The page exposes
the tree-count control and random seed. The confusion matrix uses the union of true and
predicted labels, sorted for stable reporting. The feature-importance bar chart shows
the top fifteen feature importances from the fitted Random Forest. Importance indicates
how the model used variables in that particular fitted estimator; it is not causal
evidence, does not establish that a feature is robust across datasets, and can be
distributed among correlated features.

The RQ evaluation helper receives explicit training and test frames instead of making
the split itself. It fits its imputer medians and scaler from training data only,
performs the training, records elapsed training time, and estimates peak memory with
Python's `tracemalloc`. `tracemalloc` is not a measurement of total process resident
memory or every allocation made by native libraries. Inference time is the mean
prediction time in milliseconds per test flow in that run. Timing depends on hardware,
background load, dataset size, and software versions; compare it only under a documented
setup.

### 1D-CNN behavior

The sequence classifier takes 64 positions, each with two channels: signed normalized
packet size and normalized inter-arrival time. Convolution blocks use filter counts of
32, 64, and 128, with kernel sizes 5, 5, and 3. Each block applies batch normalization
and ReLU; global average pooling reduces the sequence representation, dropout is applied
at rate 0.3, and a dense softmax layer emits class probabilities. Training uses Adam and
sparse categorical cross-entropy, with the selected epoch count and a batch size of 32
from the UI.

The current CNN training function creates a 75/25 stratified random split of flow rows
using application labels. It does not call the session-splitting helper. As a result,
flows from the same capture session can appear in both subsets when the input contains
multiple flows per session. The CNN's reported score may therefore be more optimistic
than a session-held-out estimate. For strict comparison with RQ1, change the CNN
evaluation implementation to accept session-disjoint train and test data before
interpreting the score as leakage-safe. The current model page reports its split
limitations explicitly rather than claiming that it is session-disjoint.

CNN training reserves 20 percent of the training portion for validation. The validation
set is used to report loss and metrics during training; the held-out test portion is
used for the final predictions. The page plots training and validation loss when those
histories are present. A decreasing training loss alongside increasing validation loss
can indicate overfitting, but a loss curve alone does not establish external validity.
Accuracy, macro precision, macro recall, macro F1, class balance, test-set construction,
and confidence behavior should be reviewed together.

### FOAP-inspired centroid behavior

The FOAP-inspired method is a lightweight baseline implemented in this repository. It
does not claim to reproduce an external paper's private or unavailable code. It uses
the tabular feature preparation and session-grouped split, scales features from training
data, and computes one mean feature vector for each known training class. For each test
row it calculates cosine similarity between the scaled row and each class centroid.
The best similarity is transformed from the cosine range `[-1, 1]` to `[0, 1]` using
`(similarity + 1) / 2`. The highest transformed score selects a class; if the score is
below the user-specified threshold, the output becomes `<UNKNOWN>`.

The transformed similarity is a deterministic score, not a calibrated probability.
Consequently, a threshold of 0.75 should not be read as a 75 percent probability that
the prediction is correct. Its value depends on scaling, feature distributions, class
centroids, and the scoring adaptation. Threshold sweeps and held-out data are needed
before selecting a deployment threshold. The method is offered for comparative research
and teaching, not as evidence that the original FOAP method has been reproduced.

### RQ1 — controlled closed-world evaluation

RQ1 is the baseline closed-world experiment. It calls the session splitting helper on
the loaded labeled flow frame, preserving disjoint capture sessions between training
and testing. Up to forty candidate group splits are attempted with the requested test
fraction and random seed; a split is accepted only when the training data include all
classes present in the filtered input and at least two training classes. If no suitable
split is found, the page reports that more labeled sessions or improved coverage are
required.

The run trains the Random Forest on the training frame and evaluates it on the held-out
frame. The UI offers a tree-count setting and saves the seed, tree count, train-session
count, test-session count, metrics, and predictions. When no `session_id` column exists,
row positions act as distinct groups, which prevents identical row membership but does
not establish that records came from independent real-world sessions. Meaningful
session-level evaluation requires genuine session identifiers.

The packet comparison is deliberately narrower: it plots `packet_length`, `iat`, and
one seeded selection from available size-like columns (currently `payload_length`) and
reports their Spearman correlations. The packet-level Random Forest uses that same
three-column set; it does not silently add direction or protocol features to RQ1.

RQ1 answers a limited question: how does this model perform on a session-held-out split
from this labeled dataset under the selected configuration? It does not answer whether
the model generalizes across environments, device versions, network providers, capture
tools, or unseen applications. Those require separate study design and, where possible,
additional independently collected data.

### RQ2 — held-out environment evaluation

RQ2 chooses one value from the environment column as the test environment. All other
environment values form the initial training pool. The code then removes training
sessions whose identifiers also occur in the selected test environment, finds
application labels shared by both sides, and restricts both frames to those labels. At
least two shared classes are needed to fit the Random Forest.

This design estimates cross-environment generalization only for classes observed in
both the training and test environments. It does not evaluate unseen application
detection. It also depends on the correctness of environment metadata: a filename parsed
as Tehran when it was actually recorded elsewhere will misstate the split. Before
running RQ2, inspect environment counts and class coverage in Dataset Explorer. If
multiple sessions or applications are absent from one environment, the report may be
unstable or the evaluation may refuse to run.

Report the selected test environment, training environments, shared application set,
session counts, tree count, and random seed alongside any RQ2 metric. Do not compare
environment scores without checking that the class set and capture protocol are
comparable. A lower score can reflect a genuine domain shift, but it can also reflect
small test size, label mismatch, device differences, or extraction artifacts.

RQ2's packet charts are separate from that classifier: they show positive adjacent
packet timestamp gaps by capture and each capture's first-to-last observed duration.
These are inter-arrival and capture-window measurements, not one-way latency or
round-trip time.

### RQ3 — open-world evaluation

RQ3 requires at least three application classes in the loaded data: at least two classes
to remain known for training and at least one class to hold out as unknown. The user
selects held-out class labels and chooses a rejection threshold. The code trains the
Random Forest using known classes, obtains the maximum predicted class probability for
each test row, and replaces predictions below threshold with `<UNKNOWN>`.

The result reports closed-world macro F1 over known test examples, open-world macro F1
over combined known and unknown test examples, unknown detection rate, and the
false-positive rate for known examples. Unknown detection rate is the share of held-out
unknown test rows assigned `<UNKNOWN>`. The false-positive rate is the share of known
test rows assigned `<UNKNOWN>`. These metrics describe class rejection under the
chosen split and threshold; they do not prove that every truly novel application will be
rejected.

The packet RQ3 charts also show final predicted-label counts and the distribution of
`1 - max(class probability)` by predicted label. This confidence-derived risk is an
uncertainty indicator, not a calibrated probability of error.

The implementation removes training rows whose sessions overlap known-test sessions or
unknown sessions where session identifiers are present. This guard helps avoid direct
session leakage between training and test. It cannot detect duplicated content with
different session IDs. The threshold is based on Random Forest class probabilities and
can be sensitive to calibration. A full threshold analysis should preserve the same
held-out split while reporting multiple thresholds, rather than choosing a threshold
after inspecting a single test outcome.

### Full Evaluation: reported and reproduced evidence

Full Evaluation contains two distinct evidence sections. The manuscript-reference section
uses fixed values embedded in the application and displays them by selected research
question. They are labeled as reported reference values. Selecting a different dataset
does not recompute or validate those references. Do not cite them as results reproduced
by the current local run.

The independently reproduced section reads experiment records from SQLite. It shows
saved model and RQ identifiers, timestamps, all saved metrics, and available
configuration-derived fields. The grouped bar chart shows macro F1 by model and RQ
where that metric exists. The line chart orders saved runs chronologically and plots
accuracy and macro F1 for comparison. Runs may use different data, sessions, labels,
class sets, thresholds, or tree counts. The history chart is not a learning curve and
should not be interpreted as a controlled performance trend.

Each saved run is a record of what the application executed, not a guarantee that the
experiment has been externally reviewed. Keep a separate protocol record describing
capture provenance, inclusion and exclusion rules, label verification, hardware,
software versions, and any manual preprocessing. The database currently stores
configuration, metrics, predictions, seed, and creation time, but it does not archive
the fitted model object or all original input files.

### Understanding evaluation metrics

For a set of test observations, accuracy is the number of correct predictions divided
by the number of test observations. It can be dominated by a common class when class
frequencies are uneven. Macro precision is calculated by computing precision for each
class and taking an unweighted mean. Macro recall does the same for recall. Macro F1
computes the F1 score for each class and averages those class scores; it is not
necessarily equal to the harmonic mean of macro precision and macro recall. In the
implemented metrics, a class with a zero denominator contributes zero rather than
raising an exception.

The confusion matrix makes class-level errors visible. Its rows represent true labels
and its columns represent predicted labels according to the accompanying sorted
`class_labels` list. A matrix entry on the diagonal is a correct prediction; an
off-diagonal entry is a confusion between those labels. Read the label ordering with
the matrix rather than assuming an order. The matrix may include an `<UNKNOWN>` column
for an open-world result.

Training sample count and test sample count describe the data passed to that evaluation.
They do not necessarily represent distinct sessions; use the stored session counts or
the RQ split protocol for that. Timing measures can vary by machine and runtime. Peak
traced memory omits some native allocations. Never compare a single timing value
without reproducing the conditions and recording the environment.

The open-world false-positive rate and unknown detection rate answer different
questions. A threshold can increase unknown detection by rejecting more predictions,
but that can also increase known-class false rejections. Report both quantities with
the threshold and class definitions. Macro F1 for open-world data depends on how
`<UNKNOWN>` is treated as a class and on the number of held-out examples. Include
support counts when communicating the result.

### Worked feature example

Consider four packets in one flow with sizes 100, 200, 100, and 300 bytes, at times
1.00, 1.10, 1.50, and 2.00 seconds. Suppose the configured phone endpoint is the source
for packets one, three, and four, and the destination for packet two. The total is
700 bytes; the mean size is 175 bytes; the population standard deviation is the square
root of the average squared difference from 175. The outbound share is three divided
by four, or 0.75.

The three inter-arrival values are 0.10, 0.40, and 0.50 seconds. Their mean is one
third of a second, their median is 0.40 seconds, and their population standard
deviation is computed around that mean. The flow duration is 2.00 minus 1.00, or
1.00 second. None of the gaps exceeds the one-second burst threshold, so this is one
burst; its duration is one second and its burst ratio is one. If the largest packet is
300 bytes, the first four signed normalized sizes are approximately 0.333, -0.667,
0.333, and 1.0. If the largest inter-arrival is 0.50 seconds, the first four
normalized inter-arrival values are 0.0, 0.2, 0.8, and 1.0.

This example explains the arithmetic, not a claim that every trace has these values.
Real captures have different link headers, packet sizes, timestamp precision,
retransmissions, and flow composition. The project's tests use generated captures to
assert the implemented values on known inputs, while researchers should still inspect
their own capture characteristics.

## Data storage, session state, and provenance

The application uses SQLite through `ResearchDatabase`. The default path is
`./research.db`; `DATABASE_PATH` can point at a different database. The database is
created if it does not exist. Keep the database in a directory with appropriate access
controls, include it in backups when its records matter, and avoid committing a
database containing sensitive capture metadata unless publication is intended.

The schema has five logical tables:

- `datasets` stores a dataset name, source description, provenance text, and ingestion
  time. A new processing submission registers a new dataset record.
- `packets` stores extracted packet metadata, dataset ID, filename, packet index,
  timestamp, endpoints, protocol, packet and payload lengths, flags, direction,
  inter-arrival time, and flow key.
- `flows` stores one row per eligible flow, with dataset ID, filename, flow key, labels
  and capture metadata, session ID, packet count, byte total, and JSON feature and
  sequence fields.
- `experiments` stores the run name, research question, model, JSON configuration,
  metrics, predictions, timestamp, and random seed.
- `extraction_log` stores per-file success or failure status and available packet, flow,
  and error details.

Database rows are append-oriented. The interface does not provide a complete dataset
deletion or experiment deletion workflow. Before rerunning an ingestion, decide whether
another copy of the dataset is useful. If you need a clean research database, point
`DATABASE_PATH` at a new path and ingest the intended files again. Do not edit the
database manually while Streamlit is running.

The active dataset ID is held in Streamlit session state after processing a batch. Flow
and packet queries use that ID when it exists. In a fresh session with no active dataset
selection, the database accessors can return records across all datasets. This makes an
existing database visible, but it can also combine past and current rows in the overview.
Check the current run's dataset and the filename column before interpreting a chart. The
experiment table is global: saved evaluations are shown regardless of the active
dataset.

PCAP session IDs are generated from the resolved capture path using a truncated SHA-256
digest. Reprocessing the same path yields the same derived ID, while copying identical
bytes to another path yields a different ID. This is a path-based convenience rather
than a verified capture-session identity. If the study requires reliable session
grouping, preserve stable session IDs in a labeled CSV or define them through a
documented preprocessing step. A path hash does not detect duplicated traffic content.

For CSV rows, a provided `session_id` is used where present. When it is absent, the
ingestion code assigns a generated identifier based on the CSV stem and groups row
indices in blocks of one hundred. That fallback is only an ingestion convenience; it
does not establish that each block is a real independent session. Do not claim a
session-held-out experiment is scientifically independent when its groups were
constructed from row order rather than capture provenance.

## Preparing a reproducible study

### Define the question before choosing data

Write down the target label, unit of analysis, and intended generalization claim before
processing a large dataset. Decide whether one row represents a flow, a capture, a
device, or a session. The current classifiers operate on flow rows, while the
session-aware split treats session IDs as groups. If the experimental claim is
generalization to another phone, network, location, or app version, choose the group
field that actually represents that unit and verify that the split excludes it.

Decide how unknown applications will be defined. A missing label is not an unknown
class. For RQ3, unknowns are classes that have labels in the dataset but are explicitly
held out from model training. Record which classes are known, which are held out, and
how the threshold will be selected. If threshold selection uses test results, the
reported test result is no longer an unbiased final estimate.

Define evaluation inclusion and exclusion rules. Examples include minimum packet
counts, minimum number of sessions per class, handling of captures with multiple app
labels, exclusion of failed processing rows, and treatment of overlapping sessions.
The application enforces some technical prerequisites, such as a minimum flow length,
but it cannot decide whether a flow is scientifically eligible.

### Keep metadata meaningful

Use stable application names. Avoid labels that accidentally encode environment or
capture date, such as `appA_qom_monday`, if the target is application identity. Store
environment and collection conditions in their dedicated fields. Inspect the class
distribution before training; severe imbalance can make accuracy uninformative.

Use stable session IDs that map to genuinely independent capture sessions. All flows
from one recording should normally share the same session ID when the goal is to
generalize beyond that recording. If each flow receives a unique session ID, a
session-grouped split may behave like a row split and fail to prevent leakage. If
multiple sessions share one ID, they are forced into the same partition, which can
reduce training or test coverage.

Keep numeric metadata numeric. For CSV, include a `session_id` column and the exact
label field you intend to use. Environment metadata should consistently identify the
capture domain when reproducing RQ2.

### Preserve a run record outside the app

For each reported result, preserve the original capture source, checksums if required by
your lab, preprocessing commands, software environment, label mapping, session
definition, random seed, tree count or threshold, and the exact evaluation protocol.
The database stores the settings passed by the current UI, but it does not preserve
every decision or the original data. Include version-control revision and environment
details in a paper, lab notebook, or reproducibility archive.

Do not treat the number displayed in a metric card as a complete result. Include the
class set, sample counts, session counts, confusion matrix, and uncertainty appropriate
to the study. A single split can vary with its random seed. Repeated splits or nested
validation may be needed for stable performance estimates, but those procedures are
not automatically run by the current RQ pages.

## Troubleshooting guide

### The app starts but the page is empty

An empty Research Overview is expected when there are no packet or flow rows. Load a
capture or CSV through Dataset Explorer. If records already exist in `research.db`,
check whether the app is using the expected `DATABASE_PATH` and whether the active
session has selected a dataset. The page title and sidebar indicate the selected
section; use the navigation controls instead of assuming that an empty view is a server
failure.

### Streamlit reports an exception while changing views

Use the sidebar radio menu or a home-page shortcut. The home shortcuts set the
navigation state from a button callback before the page reruns, which avoids modifying
the radio state after the widget has already been instantiated. If a browser tab has
stale state, reload the page and select the target in the sidebar. Check the Streamlit
terminal output for a traceback and report the full exception, Streamlit version, and
page action. A deprecation warning about a layout argument is not itself a page-load
exception.

### A PCAP is accepted but produces no flows

Check whether the capture contains IPv4 packets with supported layers and whether any
bidirectional endpoint/port/protocol tuple can be reconstructed. IPv6 packets
are not extracted by the current IPv4-only parser. Non-IP frames are skipped. A capture
can therefore be readable but yield no packet rows or no eligible flows. Confirm that
the file extension matches its actual format and that the capture is not truncated.

### Packet counts differ from a packet analyzer

The extractor counts only records that its parser recognizes as IPv4. A general packet
analyzer may count Ethernet control frames, IPv6, malformed frames, duplicate packets,
or additional encapsulations that this app does not expose. Packet length includes the
Scapy packet representation available for the frame. Differences in link-layer
encapsulation or snap length can affect observed bytes. Compare the same input file,
filters, interface, and counting definition before treating the totals as inconsistent.

### Directions look reversed or every packet looks inbound

Automatic endpoint inference counts appearances of private IPv4 addresses and selects
the most frequent. It is not a device-identification algorithm. Supply the phone IP in
Dataset Explorer when it is known. Then inspect packet source and destination columns.
If the endpoint is not present in the capture, a direction cannot be inferred reliably.
Direction-sensitive sequence signs and outbound share will inherit an incorrect
endpoint choice.

### Metadata fields are blank or unexpected

Filename parsing uses limited token patterns. Check spelling, separators, and position
of each token, and confirm the units. Environment is recognized only for the supported
environment names. A filename can contain multiple plausible application tokens, and
the parser selects the first matching expression. For more complex metadata, use a CSV
with explicit columns or extend the parser and its tests before using the field in a
research question.

### CSV ingestion creates no flow rows

CSV ingestion expects already computed flow features. Confirm that at least one numeric
column name exactly matches an allowed feature in `FEATURE_COLUMNS`. Column names are
lowercased, but spaces and alternate spellings are not automatically normalized.
Confirm that the label is in a recognized column and that values are not all missing.
Rows without any recognized numeric feature are skipped. CSV input does not create
packet records, so the packet timeline will remain empty for a CSV-only dataset.

### A model or RQ page refuses to run

Read the warning or error displayed on the page. Tabular classification needs at least
two labeled classes and enough rows and sessions for its split. RQ2 needs at least two
shared application classes across environments. RQ3 needs known and held-out classes.
Add data only when it is valid for the study; do not duplicate or synthesize records
merely to suppress a warning.

If the page reports that it could not create a session-disjoint split, inspect distinct
session IDs per class. A class represented by only one session cannot appear on both
sides while keeping sessions separate. More independent sessions are generally more
useful than more flows from the same recording.

### Training metrics do not match the evaluation dashboard

Machine Learning, RQ pages, and Full Evaluation can contain different run types.
Machine Learning Random Forest and FOAP-inspired helpers create their own splits.
The CNN currently creates a stratified flow-level split. RQ pages use their specific
protocols and save records in a shared table. Full Evaluation also displays fixed
manuscript-reference values. Compare run name, model, RQ, timestamp, configuration,
class set, and split before comparing scores.

### The evaluation page shows manuscript values but no reproduced runs

Manuscript values are static references included in the UI. Reproduced results appear
only after a run has completed and saved successfully. Use an RQ page or Machine
Learning, verify that it reports completion, then revisit Full Evaluation. A reference
bar is not evidence that the current data were processed or the experiment was run.

### Memory or runtime is unexpectedly high

Large captures can create many Python packet objects and database rows. Begin with a
small authorized sample, select a dedicated input directory, and avoid ingesting the
same tree repeatedly. Random Forest training time scales with input size and tree count.
CNN training can require a compatible TensorFlow installation and more memory than the
tabular models. If an optional package is unavailable, the affected functionality may
fail explicitly. Record resource limits and hardware when reporting timing.

## Validation and tests

The test suite includes unit and workflow tests for database round trips, bidirectional
flow construction, sequence shape, grouped splitting, classifier execution, open-world
metrics, and extraction. The five PCAP-focused cases generate temporary test captures
rather than relying on private or externally supplied traffic. They cover a TCP capture
with filename metadata, UDP traffic on port 443, configured endpoint direction and
timing, PCAPNG mixed with a non-IP frame, and an empty PCAP file.

The generated TCP capture checks the packet-to-flow association and core feature
arithmetic: payload length and flags, byte total, mean, standard deviation, min/max and
quartiles, inbound/outbound counts, outbound fraction, inter-arrival mean/standard
deviation/median, start/end timestamps, duration, burst count/duration/ratio, transport
indicators, and normalized signed-size and timing sequences. The workflow tests verify
that session IDs do not overlap across a grouped split, that classification metrics
remain in valid ranges, and that accuracy and macro F1 agree with calculations derived
from the confusion matrix.

Run the suite from the repository root with `pytest -q`. A passing test run verifies
the tested examples and invariants; it does not verify every possible link-layer type,
malformed capture, filename convention, dataset size, model version, or experimental
design. Add a small regression test whenever an extraction rule, feature formula,
split policy, or saved metric changes.

Before a release, a useful manual smoke test is to start the Streamlit application,
load a small generated or authorized capture, inspect the packet and flow tabs, follow
each home shortcut, and open Full Evaluation. Check both the populated and empty-data
states. Confirm that the reported dataset and evaluation counts are understandable and
that any visible chart caption accurately describes its population and filters.

## Interpretation limits and responsible use

The application extracts metadata and does not decrypt encrypted traffic. Packet
length, timing, endpoint, direction, and transport patterns can nevertheless be
sensitive. They may reveal usage patterns or device behavior even when payload content
is unavailable. Treat packet and flow metadata as potentially identifying. Limit access,
retention, and sharing to what the research protocol permits.

Application labels must be independently verified. Capture filenames and CSV labels
are trusted input values; this project does not authenticate them. A label error can
reduce a score or create an apparent distinction that is an artifact of collection.
If a model's output is used outside exploratory research, evaluate it on independent
data, review false positives and false negatives, and document uncertainty.

The current implementation is intentionally a research workflow, not an online
classifier. It does not expose a production prediction API, perform model versioning,
monitor drift, or provide a policy engine. It does not automatically balance classes
except for the Random Forest's class-weight setting. It does not provide cross-validation
confidence intervals or statistical significance tests. Those analyses require explicit
protocols and should not be inferred from a single saved run.

No experiment can establish general application-identification performance from one
dataset alone. Collection technology, packet offload, NAT, operating-system scheduling,
VPN use, app version, background traffic, and network quality can change observed
features. State these conditions when reporting results. A model can learn collection
artifacts even when IP and port columns are excluded.

### Responsible data handling checklist

- Confirm that capture collection and analysis are authorized.
- Avoid uploading real-user captures to shared or public locations without approval.
- Store raw files and the SQLite database under appropriate local access controls.
- Document any endpoint IPs entered and avoid including them in reports unless needed.
- Review whether flow metadata can identify a person, device, place, or routine.
- Keep original capture files only as long as required by the approved protocol.
- Use synthetic fixtures for software tests and demonstrations.
- Do not describe a port-based UDP heuristic as protocol decoding.
- Report the exact split, class set, configuration, and sample counts.
- Distinguish references, synthetic fixtures, and reproduced measurements in every
  presentation.

## Frequently asked questions

### Does this application recover encrypted messages?

No. The extractor reads packet headers and sequence-level metadata. It records payload
lengths but does not show or save payload content in the packet table. It does not
decrypt application protocols, reconstruct HTTP requests, or infer message semantics.
The fingerprinting workflow is based on observable metadata such as sizes and timing.

### Does one row in the packet table equal one flow?

No. The packet table has one row per recognized IPv4 packet. A flow groups packets with
the same unordered endpoint pair, including ports and transport category. One flow can
contain many packet rows, and one capture can contain many flows. Every recognized
endpoint/port/protocol group with at least one packet is emitted in the flow table.

### Are separate TCP connections merged?

The flow key uses addresses, ports, and protocol. It does not include TCP connection
start/end markers or TCP sequence numbers. Reuse of the same four-tuple within a capture
can therefore combine packets that a transport-layer connection tracker might treat as
separate sessions. If connection epochs matter, that behavior should be addressed in
the extraction logic and tested against the intended capture types.

### Is UDP port 443 proof of QUIC?

No. The `quic_indicator` is true for a UDP flow with source or destination port 443.
It is a convenient port heuristic and may include other UDP traffic. The implementation
does not parse QUIC headers, version negotiation, connection IDs, or encryption state.
Use a protocol-aware dissector if a verified QUIC label is required.

### Does `OTHER` mean a specific application protocol?

No. `OTHER` means the packet had an IPv4 layer but was neither identified as TCP nor
UDP by the current Scapy layer checks. It is a broad transport bucket, not a complete
protocol classification.

### Why is the CNN result not comparable to RQ1?

The CNN uses a stratified split over individual flow rows. RQ1 uses a grouped
session-disjoint split. If multiple flows belong to one session, the CNN can see
related flows in both training and test data. A direct score comparison mixes model
differences with evaluation-protocol differences. To make a fair comparison, evaluate
each model on the exact same train and test session sets.

### Why can a valid file have packets but no flows?

The extractor creates a packet record and a flow row for each supported IPv4 packet
group, including groups with a single packet. Such a short flow has zero duration and
zero inter-arrival summaries. A capture with no supported IPv4 packets produces neither.

### How are archives processed?

The supported archive handlers extract contents to a local hidden sibling directory.
The application then walks that directory and yields files ending in `.pcap` or
`.pcapng`. Other files are not treated as captures. Extraction can take time and needs
enough disk space. Avoid archives from untrusted sources and inspect contents with
appropriate security controls before processing.

### Can I use the application as a packet capture tool?

No. It reads files selected by the user; it does not capture from a live network
interface. Capture collection should be performed with a separately approved and
configured tool. The current app also does not retain raw packet bytes for later
replay.

### Where are experiment results stored?

The SQLite database at `DATABASE_PATH` stores configuration, metrics, and prediction
JSON for saved runs. The model objects themselves are not serialized by the current
experiment pages. Back up the database if you need run history, and preserve the source
captures and software environment separately.

## Glossary

**Application label:** The class name the model is trained to predict, usually supplied
through a CSV label column or inferred from a capture filename.

**Bidirectional flow:** A group of packets sharing the same two endpoint addresses,
ports, and transport category regardless of which endpoint sent each packet.

**Capture:** One PCAP or PCAPNG file as provided to the ingestion workflow. A capture is
not necessarily an independent experimental session.

**Concurrency:** Metadata representing the number of active applications during a
capture, when supplied. It is not computed from packet overlap by the current app.

**Environment:** A named collection condition such as Qom, Tehran, Baghdad, or Iraq,
when recognized from metadata.

**Feature:** A numeric characteristic of a flow used as an input to a tabular model,
such as mean packet size or flow duration.

**Flow key:** The normalized unordered pair of endpoint addresses and ports plus the
transport category. It joins packets in both directions.

**Macro F1:** The unweighted average of per-class F1 scores. Each class contributes
equally regardless of how many examples it has.

**Open-world evaluation:** A protocol that includes application classes excluded from
training and measures whether the model rejects them as unknown.

**PCAPNG:** A packet-capture file format that can carry capture metadata and multiple
interfaces. The parser reads recognized packets but does not expose every format
metadata field through the UI.

**Session:** A group identifier used to keep related flows together during a
session-disjoint split. Its validity depends on how the source data assigned it.

**Test set:** Observations reserved for model evaluation. A test set is only independent
to the extent that the split policy and session metadata make it independent.

**Unknown rejection threshold:** The minimum classifier score required to keep a
prediction as a known class in an open-world or centroid-based workflow.

## Suggested reporting template

When documenting an experiment, provide enough information for another researcher to
understand what was evaluated without relying on a screenshot. A compact report can
include:

1. Research question and intended generalization claim.
2. Dataset name, source, capture formats, and number of captures.
3. Label source, label cleaning rules, and classes included.
4. Session definition and counts of independent sessions per class.
5. Environment, concurrency, and bandwidth metadata definitions.
6. Extraction version, endpoint selection rule, and minimum flow packet count.
7. Feature columns and sequence representation used by the model.
8. Model family and hyperparameters, including random seed.
9. Train/test split protocol and any class exclusions.
10. Counts of train/test flows and sessions, plus class distribution.
11. Accuracy, macro precision, macro recall, macro F1, and confusion matrix.
12. For RQ3, unknown threshold, held-out classes, unknown detection rate, and known
    false-positive rate.
13. For timing studies, hardware, software versions, and measurement caveats.
14. Limitations, potential leakage, and differences from manuscript references.

Report both successful and failed experiment attempts when they affect the study design.
If a page refused to run due to missing class or session coverage, do not silently
discard that fact. If a result is omitted from a chart because its metric is absent,
explain why. Reproducible reporting includes negative and incomplete outcomes, not only
the most favorable score.
