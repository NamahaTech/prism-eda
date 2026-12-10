# Prism EDA Public API and Architecture

Date: 2026-06-13

Status: Living public contract. Implemented behavior is tracked in
`docs/implementation-status.md`; planned APIs remain subject to alpha changes.

## 1. Naming and releases

- PyPI distribution: `prism-eda`
- Python package: `prism_eda`
- Base install: `pip install prism-eda`
- Gemini/Gemma-assisted investigation: `pip install prism-eda[ai-gemini]`
- Ollama-assisted investigation: `pip install prism-eda[ai-ollama]`
- Image dataset profiling is included in the base install and uses Pillow.
- Python support: 3.10 and newer
- License: MIT

The base install contains deterministic loading, cataloging, analysis, evidence,
and reporting. The `ai-gemini` extra adds an optional LLM-assisted investigator
(LangGraph + the `google-genai` SDK) that plans over the deterministic tools
without changing the deterministic result contract.

## 2. Public API principles

### Annotation ownership boundary

`prism_eda.annotations` is an explicitly imported sibling subsystem for editing,
not a new `Dataset.analyze()` goal. `AnnotationProject.create/open` owns a local
project. Typed `Episode`, `Stream`, `Object`, and `Annotation` records are edited
through validated, transactional operations. Only `project.profile()` returns
the existing `AnalysisResult` contract (`annotation_profile`).

`models.py` defines records and display-pixel geometry; `project.py` validates
episode graphs; `store.py` owns SQLite transactions/history; `media.py` handles
bounded local inspection and telemetry reads; `exchange.py` owns native exports;
`lerobot.py` owns robotics format mappings; `recordings.py` attaches controls;
`windows.py` derives explicit sub-episodes; `tracks.py` exposes derived box
interpolation; `video_stats.py` computes disclosed RGB estimates; `quality.py`
creates evidence. `server.py` and packaged `assets/` provide the optional local
editor over the same public operations. The server binds loopback and requires
a per-session capability; it is not a multi-user service.

Annotation creation/edits explicitly persist user work. This does not relax
the existing rule that analysis itself writes nothing. Media stays read-only;
cropping and export require explicit calls and new destinations. No provider SDK
or model inference participates. Annotation records are not added to the
assisted-analysis registry. The base package never imports this subsystem.

Native schema version 1 is explicit; unsupported versions fail closed. Time is
episode-relative seconds, intervals are half-open, and each stream maps source
time via scale plus offset. Images use EXIF-oriented display coordinates. Export
adapters state what standard trainers consume and preserve other labels in a
sidecar. See `docs/usage_docs/annotations.md` for current format/version limits.

`AnnotationProject.import_images` / `export_images` dispatch to `annotations/formats/`.
`common.py` owns image-plane checks, image copies, loss accounting and portable
sidecars; `coco.py`, `yolo.py`, and `cvat.py` own their external schemas. Imports
commit once with a revision check; exports stage a new directory. Optional YAML
parsing is imported only for YOLO input. No video extraction is implicit.
`import_cvat_video` / `export_cvat_video` delegate to `formats/cvat_video.py`,
which owns bounded FFprobe timestamp indexing and one-camera track conversion.
`geometry.py` owns bounded mask order/RLE conversion and skeleton schemas;
`cvat_shapes.py` shares XML geometry and skeleton metadata across both CVAT modes.
Keypoint geometry accepts names, edges, visibility, optional bbox/instance_geometry
and a validated optional flip_idx permutation. These are additive schema-v1 fields.

### Shared principles

- Loading, analysis, transformation planning, reporting, and AI orchestration are
  separate concerns.
- No public analysis function mutates user DataFrames.
- No analysis writes files unless an explicit export method is called.
- Long operations expose events rather than printing or prompting from core code.
- Results are typed and JSON-serializable.
- Numeric claims are represented as evidence before they become prose.
- Sampling, assumptions, failures, and uncertainty are part of the result, not
  hidden implementation details.
- Convenience functions delegate to the same session API and return the same
  result types.

## 3. Loading and datasets

```python
import pandas as pd
import prism_eda as pe

dataset = pe.load(frame)
dataset = pe.load("customers.parquet")
dataset = pe.load(["customers.csv", "orders.parquet"])
dataset = pe.load("data/", recursive=False)
dataset = pe.load(
    {"customers": customers_df, "orders": orders_df},
    names={"customers.csv": "customers"},
)
```

Proposed signature:

```python
def load(
    source: DataSource,
    *,
    recursive: bool = False,
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    names: Mapping[str, str] | None = None,
    read_options: Mapping[str, object] | None = None,
) -> Dataset:
    ...
```

`DataSource` accepts a pandas DataFrame, a path, a sequence of paths, a mapping of
table names to DataFrames or paths, or an existing `Dataset`.

`Dataset` owns source metadata, table handles, fingerprints, inferred schema, and
cached deterministic evidence. It does not copy a caller's DataFrame unless an
operation requires a safe internal representation. The non-mutation guarantee
still applies.

Image datasets use a sibling session because a directory of images is not a
table collection:

```python
images = pe.load_images("images/train/", recursive=True)
result = images.profile()

result = pe.profile_images("images/train/", label_strategy="directory")
```

`ImageDataset` owns discovered image paths, an optional common root, and the
labels *and* splits derived from the directory layout (`root/split/label/file`).
Its result still returns the standard `AnalysisResult`; the catalog represents
the analyzed image manifest so existing JSON and HTML exports remain compatible.

Image reports embed base64 thumbnails of the flagged files. Those live in report
**artifacts**, never in evidence, and `ImageDataset` is deliberately absent from
the assisted-analysis tool registry — raw pixels must never reach a model
provider, in line with the privacy boundary that already forbids sending raw cell
values. `thumbnails=False` omits them entirely.

Important methods:

```python
dataset.tables
dataset.catalog()
dataset.analyze(...)
dataset.classification(...)
dataset.regression(...)
dataset.time_series(...)
dataset.clustering(...)
dataset.anomaly_detection(...)
dataset.discover_schema(...)
```

## 4. Analysis context and configuration

The session API accepts explicit context instead of relying on a growing list of
loosely related keyword arguments.

```python
context = pe.AnalysisContext(
    goal="anomaly_detection",
    entity_id="person_id",
    timestamp="observed_at",
    groups=["region"],
    domain_notes="Historical health screening records",
)

config = pe.AnalysisConfig(
    mode="standard",
    random_seed=42,
    sampling="auto",
    allow_insufficient_evidence=False,
)

result = dataset.analyze(context=context, config=config)
```

Core configuration:

- `mode`: `quick`, `standard`, or `deep`;
- `sampling`: `auto`, `disabled`, or an explicit sampling policy;
- `random_seed`: stable by default;
- `allow_insufficient_evidence`: when false, conclusions are withheld below the
  recipe's sufficiency threshold; when true, best-effort conclusions remain
  visibly qualified;
- task-specific options such as expected contamination;
- callback/event subscribers;
- fairness configuration, disabled by default.

Disabling sampling does not mean every algorithm becomes valid at every scale.
An operation may still return `not_applicable` or fail with a resource-focused
error when its assumptions or safe execution bounds are violated.

## 5. Deterministic analysis

Generic session API:

```python
result = dataset.analyze(
    goal="anomaly_detection",
    context={"entity_id": "person_id"},
    mode="standard",
)
```

Typed task methods:

```python
result = dataset.profile(
    detail="standard",          # or "full" to raise the wide-data caps
    mode="standard",
    sampling="auto",
)

result = dataset.anomaly_detection(
    table="events",
    target=None,
    mode="deep",
    sampling="auto",
    expected_contamination=0.02,
)

result = dataset.classification(
    target="churned",
    table="customers",
    max_categories=50,
    mode="standard",
)

result = dataset.discover_schema(
    max_key_columns=2,
    mode="standard",
)

image_result = pe.profile_images(
    "images/",
    mode="standard",
    label_strategy="directory",
    near_duplicate_threshold=4,
    thumbnails=True,
)
```

`discover_schema`, `anomaly_detection`, `classification`, `regression`,
`time_series`, `clustering`, and `profile_images` are implemented.
Schema discovery returns candidate keys and relationships, not declared
constraints. Anomaly detection returns statistical review candidates, not
confirmed anomaly labels; `expected_contamination` is an optional review-sizing
assumption, not a confirmed prevalence estimate. Classification returns
target-readiness, association, leakage, local-overlap, split-guidance, and
diagnostic probe-model evidence; it does not return a production model object.
Regression returns target-shape, censoring, association, redundancy, leakage,
residual, influence, and support evidence for one numeric target. Its probes are
diagnostic fits, so every residual-derived claim is model-conditional and
labelled as such; a weak probe means a linear model finds little, not that the
target is unlearnable. It does not return a production model object either.
Time series returns time-axis, coverage, panel, decomposition, autocorrelation,
stationarity, change-point, outlier, intermittency, history, and validation-plan
evidence for one value column. Hygiene claims are computed on the raw rows;
structural claims are computed on a regularized reconstruction and disclosed as
such. It returns no forecast.
Clustering returns feature-admission, geometry, tendency, search, stability,
sensitivity, and — only when tendency and stability both hold — candidate segment
evidence. `no_meaningful_structure` is a first-class result rather than a
failure, and no output claims a best k or exposes cluster assignments.
Image profiling returns metadata,
quality, duplicate, leakage, loader-trap, and per-label evidence; near-duplicate
and quality flags are candidates for review, not confirmed removal instructions.
Image leakage and per-label checks depend on the directory layout, so a flat
folder of images yields neither. See
`docs/implementation-plan.md` for algorithms, thresholds, sampling behavior,
limitations, and the detailed roadmap.

Convenience functions:

```python
result = pe.anomaly_detection(df, mode="standard")
result = pe.classification(df, target="churned")
result = pe.regression(df, target="monthly_revenue")
result = pe.time_series(df, value="orders", entity_id="store", horizon=28)
result = pe.clustering(df, features=["spend", "visits"])
result = pe.discover_schema("data/", recursive=True)
result = pe.profile_images("images/train/")
```

Convenience functions call `load()` and the corresponding `Dataset` method. They
must not maintain a second implementation path.

## 6. Results, evidence, and status

```python
result.status
result.summary
result.findings
result.evidence
result.artifacts
result.assumptions
result.warnings
result.failures
result.sampling
result.transformation_plan
```

Run statuses:

- `completed`: required stages completed;
- `completed_with_warnings`: useful result with optional failures or caveats;
- `insufficient_evidence`: evidence did not support defensible conclusions;
- `no_meaningful_structure`: analysis found no stable signal or structure;
- `failed`: a foundational stage failed.

Every finding references one or more stable evidence IDs. Evidence includes its
scope, algorithm, parameters, sample size, seed, uncertainty, assumptions, and
artifact references. Severity and confidence remain separate fields.

An optional metric failure creates a structured `AnalysisFailure` and the run
continues. A loader, schema normalization, catalog, or required recipe-stage
failure aborts the run.

## 7. Export and rendering

```python
result.to_html("report.html")
result.to_json("report.json")

html = result.render_html()
payload = result.model_dump(mode="json")
```

PDF is an optional extra (`pdf`: reportlab and matplotlib):

```python
result.to_pdf("report.pdf", title="...", subtitle="...", detailed_tables=80)
data = result.render_pdf()
```

`render_html()` / `to_html()` and the PDF methods all take `branding=`; the HTML
methods and the PDF methods take `title=`. The PDF renderer lives in
`reporting/pdf.py` and `reporting/pdf_charts.py` and is imported only when a PDF
is requested, so the core never imports reportlab or matplotlib.

HTML is self-contained by default. Core static visualizations use semantic HTML,
CSS, and inline SVG. There is no interactive-chart option: the `interactive`
argument and the `plotly` extra were removed in 2.0.0 because they never
rendered anything.

### Branding

Who a report says it is from is one value, `prism_eda.Branding`, read by every
template through the shared `_brand_head.html` and `_brand_mast.html` partials:

```python
result.to_html("report.html", branding=False)                 # unbranded
result.to_html("report.html", branding=Branding(name="Acme")) # custom
prism_eda.set_default_branding(False)                         # process-wide
```

`branding` is keyword-only on `render_html()` / `to_html()` of `AnalysisResult`,
`ComparisonResult`, and `FeaturePlanResult`, and on the renderer functions in
`prism_eda.reporting.renderer`. `None` resolves to the process default, `False`
to `Branding.none()`, `True` to `Branding.prism()`. Two contracts follow from
it and are tested for every report:

- With branding off, the rendered document does not contain the product name
  in any casing, and embeds no logo, favicon, or gradient.
- Nothing that lands in an `AnalysisResult` — summaries, findings, evidence
  descriptions, warnings, metadata — names the product, so the JSON output is
  neutral without a switch. New recipes must keep it that way.

## 7a. Deep exploration and sources

```python
result = pe.explore(source, include=..., exclude=..., hints=..., config=...,
                    callbacks=..., progress=..., checkpoints=..., **options)
result = dataset.explore(...)
```

`source` is anything `load()` accepts, a `Dataset`, a `Source`, or a sequence of
sources. The result is an `AnalysisResult` with `goal == "exploration"`.

Public names: `explore`, `ExploreConfig`, `Hints`, `ColumnHint`,
`MemoryCheckpoints`, `ClickHouseSource`, `PostgresSource`, `FrameSource`,
`SourceLimits` (top level); `Source`, `TableInfo`, `ColumnInfo`, `ColumnStats`,
`SourceError`, `SourceTimeout`, `select_tables`, `normalise_value`
(`prism_eda.sources`); `CheckpointStore`, `Progress` (`prism_eda.exploration`).

Contracts:

- A source is read-only, answers each question with one bounded query on its
  own connection, and compares values in the canonical form of
  `sources.base.normalise_value`, sampled with `value_hash`. Those two functions
  are reproduced in every SQL dialect and pinned by tests; changing them means
  changing every dialect in the same commit.
- Full-table evidence and sample-based evidence are kept apart by
  `metadata["basis"]`. A database estimate is never presented as exact.
- A failing table or step is recorded and the run continues. Only a run in
  which no source can be listed raises.
- The `progress` callback may raise to cancel; event `callbacks` may not.
- Checkpoints are JSON keyed by the configuration; a checkpoint that cannot be
  read is recomputed, never an error.
- Relationships are found from values. Names are consulted only to break the
  small-integer tie described in the exploration guide.

## 8. Sampling and 10-million-row behavior

The execution planner classifies metrics as:

- streaming exact;
- mergeable approximate;
- bounded sample;
- full-materialization;
- quadratic or combinatorial.

Cheap counts, null summaries, extrema, and compatible aggregations should use all
rows or chunked execution. Expensive association, probe-model, local-neighbor,
and visualization operations may use deterministic samples in `auto` mode.

Every sampled result records:

- source row count;
- sampled row count;
- strategy and strata;
- seed;
- reason sampling was selected;
- known limitations;
- whether the user overrode automatic behavior.

Reports show a prominent warning when any decision-relevant evidence was sampled.

## 9. Transformation plans

Analysis may recommend changes but never applies them automatically.

```python
plan = result.transformation_plan
plan.to_dict()
```

A plan contains ordered declarative operations such as type coercion, null
handling, category consolidation, date normalization, or row review. Each step
references the evidence that motivated it and includes risk, expected impact,
preconditions, and whether human approval is required.

Applying plans and generating pandas source code are outside the initial release.

## 10. Events and callbacks

Core events include:

- `RunStarted`;
- `StageStarted` and `StageCompleted`;
- `ProgressUpdated`;
- `SamplingSelected`;
- `WarningRaised`;
- `MetricFailed`;
- `QuestionAsked`;
- `EvidenceCreated`;
- `RunCompleted` and `RunFailed`.

```python
def on_event(event: pe.Event) -> None:
    print(event.kind, event.message)

result = dataset.analyze(
    goal="anomaly_detection",
    callbacks=[on_event],
)
```

The optional terminal adapter subscribes to events and handles questions. Core
analysis never calls `input()` or assumes a notebook, terminal, or GUI.

## 11. Assisted analysis (`ai-gemini` / `ai-ollama` extras)

Implemented. The investigator plans over the deterministic tools; it does not
change the result contract — `run()` returns the same `AnalysisResult`.

```python
from prism_eda.assisted_analysis import Investigator, GeminiProvider

investigator = Investigator(
    dataset,
    provider=GeminiProvider.from_env(),   # reads GEMINI_API_KEY
    privacy=None,                          # optional PrivacyPolicy
    callbacks=[...],                       # optional event observers
    max_steps=8,
)
session = investigator.start(goal="classification", context={"target": "churned"})
result = session.run()
```

`GeminiProvider` defaults to a small Gemma model and uses a portable
prompted-JSON protocol, so it works with both Gemma and Gemini models. A
deterministic `FakeProvider` drives the same flow offline for tests and docs. Any
backend can be supported by implementing the `LLMProvider.decide` method.

`OllamaProvider(model=..., endpoint="http://localhost:11434")` implements the same
interface using Python's standard-library HTTP transport and the shared JSON
protocol. Configure it once as the investigator's provider; every session uses
that endpoint for decisions and interpretation. `from_env()` reads `OLLAMA_HOST`
and `OLLAMA_MODEL`. The `ai-ollama` extra installs orchestration dependencies but
no provider SDK. HTTP responses/retries/timeouts are bounded; redirects and
ambient proxies are disabled. No endpoint or response body is added to reports.

Hard contract (enforced in code):

- The agent may choose only registered deterministic tools. It cannot execute
  arbitrary Python and never receives raw rows — tools return aggregate summaries.
- Every reported finding must cite real evidence IDs; uncited findings are dropped
  during a validation step before synthesis.
- `insufficient_evidence` is a valid terminal status; if the model cannot converge
  within `max_steps`, the run falls back to the deterministic findings gathered so
  far and records a warning.
- The session is held in memory and is re-runnable.

Deferred (see the implementation status): critique/clarification nodes, an
interactive question/answer loop, an asynchronous `astart`/`arun` API, and
cross-process resume. The orchestration is a LangGraph state machine.

## 12. Privacy API

```python
from prism_eda.privacy import ColumnPolicy, PrivacyPolicy

privacy = PrivacyPolicy(
    default="allow",
    columns={
        "name": ColumnPolicy("alias"),
        "email": ColumnPolicy("exclude"),
        "diagnosis_notes": ColumnPolicy("redact"),
    },
    send_column_names=True,
)
```

Policy actions:

- `allow`: aggregates and approved values may be included;
- `redact`: preserve type or shape while removing content;
- `alias`: replace values with stable keyed-HMAC aliases;
- `exclude`: omit the column from model context.

Relationship discovery and joins happen locally. Raw values are not sent by
default. Keyed aliases are considered only when aggregates cannot represent the
needed relationship evidence. HMAC keys stay in memory and are never included in
reports, logs, or provider requests.

Column and table names may be sent by default because they provide important
semantic context. Users can alias or exclude them, and documentation must clearly
describe provider payload categories and Gemini data-handling implications.

## 12a. Feature engineering (`prism_eda.features`)

A second pillar alongside the analysis recipes, not a ninth prism-ray. It
returns engineered data as well as a report, so like `Dataset.compare()` it
bypasses `Dataset.analyze()` and has its own result type rather than pretending
to be an `AnalysisResult`.

Public surface:

- `FeatureSet(entity=, time=, reference_time=, target=)` — the session.
  `@feature`, `@derive`, `@opaque` register definitions; `window(name, days=)`
  or `window(name, last_k=)` declares a reusable window; `all` is the
  whole-history window. Declaration order is the output contract order.
- `FeatureSet.plan(source, *, table=, verify=True, ...) -> FeaturePlan`. Tracing
  happens here, not at decoration time, because a feature may legitimately
  branch on the schema and the schema is not known before a frame is in hand.
- `FeaturePlan.execute(frame) -> DataFrame`, `.run(frame) -> FeatureRun`,
  `.diagnose(frame) -> FeaturePlanResult`, `.contract() -> FeatureContract`,
  `.verify(frame)`, `.verify_against(fn, frame)`, `.explain()`.
- `pe.features(source, feature_set, ...)` and `Dataset.features(feature_set)`
  both return a `FeatureRun` (`.features` frame plus `.report`).

Invariants specific to this module:

1. Feature functions are **traced, never parsed**. Data-dependent branching
   raises with an explanation; schema-dependent branching is supported.
2. The op algebra is closed. Anything outside it is an `@fs.opaque` node, which
   is correct but unplanned, never an approximation that nearly fits.
3. Verification is on by default and **raises**; the unoptimised reference
   executor is right by definition.
4. Verification samples whole entities, never rows: a feature reads an entity's
   whole history, so dropping rows changes the computation rather than
   sampling it.
5. Measured wall-clock time is never banked as evidence. An evidence id hashes
   its value, and a duration would make lineage unreproducible; cost is
   reported as run metadata, and the cost *finding* is computed from static
   operation weights instead.
6. Declared output order is part of the contract and is checked, not assumed.
7. Join keys will be proposed and require confirmation; the planner does not
   join on an inferred key (invariant 10 of the core list).

## 13. Package layout

```text
src/prism_eda/
  __init__.py
  api.py
  artifacts.py
  dataset.py
  config.py
  events.py
  results.py
  exceptions.py
  catalog/
    loaders.py
    models.py
    fingerprints.py
    relationships.py
    profiling.py
  evidence/
    models.py
  analysis/
    _limits.py              # per-detail-level caps for chart/association work
    _numeric.py             # histogram binning + modality, shared by recipes
    profile.py              # orchestration: evidence, findings, result
    quality_checks.py       # data-quality defect detectors (issues)
    distributions.py        # shape labels, family fitting, per-column charts
    associations.py         # association matrix, alerts, scatters, missingness
    schema_discovery.py
    anomaly.py
    classification.py
    _regression.py          # shared sampling, target resolution, feature groups
    regression.py           # orchestration: findings, artifacts, verdict
    regression_target.py    # target shape, censoring spikes, transformations
    regression_signal.py    # association, redundancy/VIF, leakage screen
    regression_probe.py     # probes, residuals, influence, review rows
    feature_importance.py   # forest importance for regression + classification:
                            # permutation vs impurity, sentinel noise floor
    _timeseries.py          # frequency inference, raw vs regularized series
    timeseries.py           # orchestration: horizon, validation plan, verdict
    timeseries_index.py     # frequency, gaps, duplicates, panel coverage
    timeseries_structure.py # STL, ACF/PACF, ADF+KPSS agreement
    timeseries_events.py    # change points, outliers, intermittency
    _clustering.py          # feature admission, matrix build, stable rounding
    clustering.py           # orchestration: the structure gate, verdict
    clustering_readiness.py # scale, redundancy, geometry, Hopkins tendency
    clustering_search.py    # k-sweep, resampling stability, sensitivity
    clustering_segments.py  # segment profiles, medoids, PCA projection
  sources/                  # where exploration reads from
    base.py                 # the Source contract, canonical values, the hash
    frames.py               # FrameSource: pandas, and the reference behaviour
    clickhouse.py           # ClickHouseSource (clickhouse extra)
    postgres.py             # PostgresSource (postgres extra)
    _sql.py                 # helpers shared by the SQL sources
  exploration/              # the explore() recipe
    config.py               # ExploreConfig, Hints, Progress, CheckpointStore
    engine.py               # orchestration, checkpoints, result assembly
    tables.py               # per-table profile: full-table stats + row sample
    relationships.py        # value-based relationship discovery, domains
    network.py              # links between records, reach, components, fan-out
    hints.py                # label, entity, timestamp and amount sections
    checkpoint.py           # JSON (de)serialisation of run state
  transformations/
    models.py
  reporting/
    _columns.py             # one-cell column summaries shared by HTML and PDF
    pdf.py                  # PDF renderer (pdf extra)
    pdf_charts.py           # matplotlib charts for the PDF
    renderer.py
    sections.py             # the ordered section list: nav, anchors, numbering
    charts.py               # dependency-free inline SVG
    templates/
  privacy/                  # allow/redact/alias/exclude policy for AI payloads
    models.py
  assisted_analysis/        # optional, the ai-gemini extra
    investigator.py         # Investigator / InvestigationSession (public entry)
    graph.py                # LangGraph flow: intake -> agent loop -> finalize
    state.py                # graph state (no raw rows, no keys)
    tools.py                # deterministic tool registry the model may call
    providers/
      base.py               # provider-neutral interface + neutral types
      _protocol.py          # portable prompted-JSON render/parse
      gemini.py             # GeminiProvider (google-genai)
      fake.py               # FakeProvider (deterministic, offline)
```

The deterministic core must never import LangChain, LangGraph, or a provider SDK.
The assisted layer consumes public dataset and evidence interfaces just like any
other client.

## 14. Initial dependency policy

Core dependencies should be limited to packages that support the 0.1 contract:

- pandas;
- NumPy;
- PyArrow;
- scikit-learn;
- Jinja2;
- a typed model/validation library if its value justifies the dependency.

Matplotlib, Seaborn, tqdm, Plotly, LangChain, LangGraph, and Gemini SDK packages
should not be unconditional core dependencies. Progress uses events; core charts
use HTML/CSS/SVG; AI integrations live in extras. reportlab and matplotlib are
the `pdf` extra and are imported only by `reporting/pdf*.py`;
`clickhouse-connect` and `psycopg` are the `clickhouse` and `postgres` extras
and are imported only inside the source that needs them, at connection time.

## 15. Testing contract

- synthetic datasets encode known anomalies, leakage, imbalance, duplicates,
  missingness patterns, key relationships, and insufficient-evidence cases;
- property tests cover non-mutation, deterministic sampling, serialization, and
  evidence-reference integrity;
- algorithm tests verify behavior and limitations rather than brittle exact
  rankings where stochastic models are involved;
- report tests use structural assertions and visual snapshots;
- package tests build the wheel and install it into a clean environment;
- optional-extra tests prove the core imports without Plotly or AI dependencies;
- scale tests exercise chunked inputs and sampled expensive operations without
  requiring a 10-million-row fixture in every CI job.
