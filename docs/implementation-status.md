# Implementation Status

Last updated: 2026-12-09 (experimental local robotics annotation)

This file is the living scope ledger. Update it whenever a capability is added,
removed, or materially re-scoped.

## Implemented

### Robotics annotation (experimental)

- Explicit `prism_eda.annotations` leaf package; existing EDA imports and
  behavior remain independent of editing, video, and training dependencies.
- Typed episodes, streams, object identities, temporal/spatial annotations,
  parent/child validation, display-oriented pixel geometry, and clock mappings.
- Local browser UI for manual image/video labels, boxes, rotated boxes,
  polygons, brush masks, keypoints/skeletons, OCR transcription, activity spans,
  events, captions, nested tasks, and Q&A. Numeric geometry editing is available;
  per-vertex drag handles and model-based tracking are not implemented.
- SQLite atomic batches and durable undo/redo; capability-protected loopback
  server with bounded requests and media byte-range streaming.
- Local LeRobot v2/v3 import, v2.1/v3.0 export, explicit GR00T modality mappings,
  exact recorded-control retention, task language assignment, and sidecars for
  annotations standard trainers do not consume.
- Explicit sub-episode derivation, lazy media references, bounded telemetry
  preview, sampled RGB statistics, and native portable export/import.
- Standard evidence-backed annotation coverage/integrity reports, synthetic
  two-camera demo, and real upstream LeRobot loader/batching verification.

Still required before production qualification: hundreds-of-hours and
mask-heavy scale benchmarks, broader real-robot data tests, GR00T GPU training,
exact VFR editing, spatial edit handles, and richer quality diagnostics.
AI assistance, collaboration, depth/audio editing,
and ROS/MCAP ingestion remain future work. Details and contracts:
`docs/usage_docs/annotations.md`.

### Foundation

- Python 3.10+ package using Hatchling and a `src` layout
- DataFrame, CSV, Parquet, Excel (via the `excel` extra), path-list, named
  mapping, and directory loading
- Optional recursive directory discovery
- Dataset and table fingerprints
- Physical and initial semantic column typing
- Framework-neutral events and callbacks
- Stable evidence IDs, findings, warnings, failures, sampling records, and
  artifacts
- Explicit JSON and self-contained HTML export
- Static responsive report design without CDNs or JavaScript requirements
- Declarative transformation recommendations

### Baseline profile

- Dataset/table shape and memory summaries
- Missingness, distinctness, duplicates, constants, top values, and robust
  numeric summaries including quantiles, skewness, kurtosis, zero/negative/
  infinite counts, and per-column memory
- Initial semantic-role candidates
- Prioritized findings with evidence lineage, split into **issues** (data-quality
  defects) and **alerts** (true-but-not-broken observations) via
  `Finding.category`
- Data-quality detectors: case/whitespace label variants, disguised missing
  values (text placeholders and repeated negative sentinels), numbers stored as
  text, mixed Python types, text dates, mixed date layouts, ambiguous day/month
  order, placeholder and implausible dates, future-dated rows, reversed
  start/end date pairs, duplicate columns, unnamed columns, and mangled
  duplicate headers — all computed on every row, never sampled
- Per-column distribution shape labels, and best-fit distribution family
  (Normal, Log-normal, Exponential, Gamma, Weibull, Uniform, Beta, Poisson)
  selected by AIC with explicit abstention and no p-values
- Mixed-type association matrix (Spearman/Pearson, bias-corrected Cramér's V,
  correlation ratio) with per-pair method recorded
- Scatter interactions: ranked highlight pairs plus a pre-rendered explorer
- Missingness bars and pairwise co-missingness structure
- Head/tail sample rows and duplicate-row groups
- `detail="standard" | "full"` budgets, with every truncation reported as a
  warning and on the page

### Schema discovery

- Minimal single-column and composite candidate keys
- Mode-based key-width and sampling budgets
- Typed/name-aware inclusion-dependency search
- One-to-one and one-to-many candidate cardinality
- Orphan and unreferenced-parent counts
- Candidate confidence and sampling disclosure
- Layered inline SVG ER diagram with entity cards, PK/FK roles, routed
  relationships, confidence badges, and one/many cardinality marks

### Anomaly detection

- Optional rare-label summary when a target is supplied
- Univariate robust numeric tail candidates using IQR and modified z-score style
  evidence
- Multivariate robust-scaled numeric candidate scores
- Isolation Forest ranked review candidates with deterministic seed-stability
  disclosure
- Local Outlier Factor ranked review candidates where row count and
  dimensionality are suitable
- Detector agreement evidence across ranked anomaly review sets
- Optional expected-contamination parameter for review sizing
- Conditional numeric anomaly candidates for surprising feature combinations
- Rare categorical value candidates
- Metric-table report artifact for candidate anomaly signals
- Evidence-linked findings and non-mutating review recommendations

### Classification

- Target validation, class counts, entropy, majority/minority rates, and
  imbalance ratio
- Duplicate feature signatures with conflicting labels
- Numeric target association using eta-squared
- Categorical target association using Cramer's V
- Class-conditional missingness gaps
- High-cardinality feature risk
- Deterministic leakage candidates from exact copies, target-name overlap, and
  highly predictive value rules (`deterministic_leakage_screen_v2`, reachable on
  imbalanced targets; near-perfect rules escalate to `critical`)
- Identifier-like features flagged for exclusion instead of generic
  high-cardinality risk; high-cardinality risk limited to categorical/text
- Leakage-screened logistic-regression diagnostic probe with fold-local
  preprocessing and cross-validated separability metrics
- Tree-based feature importance over the same screened feature set (see
  **Feature importance** below)
- Cross-validated hard-example candidates from probe errors
- Leakage-screened nearest-neighbor class-overlap candidates, with deterministic
  local label-disagreement review rows
- Context-aware group/time split guidance from `entity_id` and `timestamp`
- Class-balance and feature-signal report artifacts

### Regression

- `regression()` / `Dataset.regression()` public API for one numeric target
- Target summary, shape label, and `log1p`/`sqrt`/Yeo-Johnson candidates whose
  skew reduction is **measured on the data**, with abstention when none helps
- Value-spike scan for censoring, floors, defaults, and zero inflation in an
  otherwise continuous target; round-number heaping scan
- Feature association measured three ways (Pearson, Spearman, binned eta-squared)
  so a curved relationship is not reported as no relationship
- Redundant-pair detection with VIF and design condition number reported as
  measurements, never thresholded against a universal VIF cutoff
- Deterministic leakage screen: affine copies of the target, near-perfect
  univariate fit, and shared **name tokens** (never raw substrings)
- Leakage-screened cross-validated Ridge and Huber probes against a median
  baseline; the robust-versus-conventional gap on the typical row distinguishes
  weak features from a few distorting rows
- Tree-based feature importance over the same screened feature set (see
  **Feature importance** below)
- Residual shape with a KS *distance* and no p-value; binned residual spread with
  Breusch-Pagan; conditional bias per fitted decile
- Scale-normalized, peer-relative subgroup error concentration
- OLS leverage and Cook's distance, with a ranked review-row table carrying
  per-row reasons and robust feature deviations
- Weak-support scan for genuine holes in the target range and feature gaps
- Context-aware group/time split guidance from `entity_id` and `timestamp`
- Report sections (rows to review, residuals, target shape) plus new
  residual-scatter and diverging conditional-bias charts
- `assess_regression` registered in the assisted-analysis tool registry

### Feature importance

Shared by the regression and classification recipes (`analysis/feature_importance.py`),
running on the feature groups those recipes already screened for leaks,
identifiers, and over-wide categoricals.

- Random forest fitted on a deterministic 75/25 hold-out of the screened
  features, with the recipe's own linear probe refit on the identical split so
  the two scores are comparable
- Importance measured twice: held-out permutation (no cardinality bias) and the
  forest's own impurity, with impurity summed from one-hot dummies back onto the
  source column so both name columns the user actually has
- Sentinel-calibrated noise floor: three manufactured noise columns — gaussian,
  uniform, and a shuffled copy of the widest real feature — ride along in the
  same fit, and the floor is the best any reached *plus its own spread*
- Skill gate: no importance is reported at all when the forest fails to beat a
  dummy baseline, recorded as a `feature_importance_no_signal` warning; for a
  classifier the margin also has to exceed 2.5 standard errors of balanced
  accuracy under the no-relationship null, so a noise label is refused on every
  seed
- Findings: impurity/permutation disagreement, a forest materially out-scoring
  the linear probe (an alert — curved data is true, not broken), and a single
  column recovering nearly all of the full model's score, measured by refitting
  on that column alone
- Transformation plan: a drop list for below-floor columns that **excludes any
  column with a near-interchangeable partner**, since permutation splits credit
  between such a pair, plus review steps for the biased and dominant columns
- Own row caps (25k/50k/100k by mode) and permutation repeats (3/5/10), with a
  `SamplingRecord` when the cap bites
- Report section *What drives the target* with paired permutation/impurity bars,
  the floor marked, and every figure behind the chart in an expandable table

### Time series

- `time_series()` / `Dataset.time_series()` public API taking `value`, optional
  `timestamp` (inferred when unambiguous), `entity_id`, and `horizon`
- Frequency inference from the modal gap, tolerant of gaps and duplicates where
  `pd.infer_freq` returns `None`; calendar frequencies matched by range
- Hygiene checks computed on the **raw** rows, structural analysis on a
  regularized reconstruction disclosed as a `SamplingRecord` plus a warning
- Entity-aware duplicate-timestamp detection, with conflicting values counted
- Unrecorded periods and blank periods reported separately, as contiguous blocks
- Irregular-spacing scan against the dominant interval
- Per-entity panel coverage, absolute seasonal-history floor, relative imbalance,
  and **panel composition changes** so a total whose membership changes is not
  read as a change in demand
- STL decomposition with variance-share trend and seasonal strength, plus the
  day-of-week seasonal profile
- ACF/PACF with confidence band and candidate seasonal periods from local peaks
- ADF **and** KPSS with the four-way agreement/disagreement classification
  reported rather than resolved to one verdict
- Level and variance change points via Theil-Sen-detrended binary segmentation,
  gated on the step exceeding the series' own noise
- Temporal outliers on the STL remainder against an interquartile fence, with
  interpolated periods and change-point neighbourhoods excluded, and the list
  suppressed when the flag rate indicates changing spread rather than anomalies
- Syntetos-Boylan intermittent-demand classification, only when zeros are present
- History-versus-horizon adequacy and an expanding-window backtest plan
- Leakage-safe lagged cross-correlation, marking which lags are usable at
  forecast time
- Report sections (the series, trend and seasonality, memory and stationarity,
  coverage) with new series-line, ACF-stem, and seasonal-profile charts
- `analyze_time_series` registered in the assisted-analysis tool registry

### Clustering

- `clustering()` / `Dataset.clustering()` public API with optional `features`
- Feature admission with a stated reason for every exclusion (identifier,
  constant, all-missing, datetime, high-cardinality, feature cap)
- Numeric-only distance; categorical columns profile the groups instead, and the
  report says so rather than one-hot encoding them into a Euclidean space
- Scale-ratio, redundancy, exact- and near-duplicate scans
- PCA intrinsic dimensionality and a percentile-based distance-contrast measure
  that detects concentration without being destroyed by one near-duplicate pair
- Repeated Hopkins cluster tendency with mean, range, and an explicit band
- k-sweep with silhouette, Calinski-Harabasz, Davies-Bouldin, and inertia, plus
  **resampling stability** (adjusted Rand index between two independently
  clustered overlapping subsamples) as the check that can fail
- A candidate k only where separation and stability agree; no "best k" claim
- Sensitivity to standardizing and to one-feature-out dominance
- Segment profiles gated behind tendency *and* stability: sizes, distinguishing
  features in standard deviations, category mix with lift, medoid rows, and
  per-segment silhouette
- Redundant twins deduplicated within a segment description; a categorical that
  differentiates no segment reported as its own finding
- `NO_MEANINGFUL_STRUCTURE` as a first-class outcome with no segments or
  embedding produced
- Faceted PCA projection (one panel per group) and a k-sweep chart
- Geometry-based algorithm guidance; `assess_clustering` in the AI tool registry

### Image dataset profile

- `ImageDataset`, `load_images()`, and `profile_images()` public API
- Recursive image-folder discovery with glob-style include/exclude filters
- Directory-derived labels *and* splits (`root/split/label/file`), so the split
  folder is not mistaken for a class
- Decode validation with unreadable/corrupt file evidence
- Dimension, aspect-ratio, megapixel, format, mode, animation, EXIF, and
  orientation summaries
- Exact duplicate groups via SHA-256 file hashes
- Perceptual near-duplicate candidates via average/difference image hashes, with
  deterministic hash-window blocking for larger analyzed sets
- Train/validation/test split leakage and conflicting-label detection from
  duplicate groups that cross a cohort boundary
- Loader traps: EXIF rotation (including orientations that transpose width and
  height), extension/encoding mismatch, greyscale stored in colour mode, used
  alpha channels, and truncated-but-decodable files
- Lightweight visual-quality flags for very dark, very bright, low-contrast,
  low-sharpness, and low-entropy imagesw
- Robust outlier candidates for file size, resolution, and aspect ratio, with a
  mean-absolute-deviation fallback so uniform datasets still surface odd files
- Per-label dimension and brightness profiles, plus deviating-label findings
- Embedded base64 thumbnail contact sheets for flagged images (duplicates shown
  as pairs), a width-against-height scatter, a brightness histogram, and class
  balance bars — all offline and self-contained; `thumbnails=False` opts out
- Label imbalance findings, metric-table artifacts, HTML/JSON export, sampling
  disclosure, and evidence-linked review recommendations

### Report quality

- Findings ordered by severity (`critical` > `high` > `medium` > `low`) across
  every recipe so reports lead with what blocks a decision
- Decision-first summaries (classification readiness verdict, top anomaly signal)
- Univariate anomaly tails gated on genuine extremity; conditional-anomaly
  findings capped to the strongest pairs
- One-to-one and one-to-many relationship candidates require key-name agreement
  or strong parent-coverage, suppressing coincidental ID-range overlap;
  relationship titles name their tables/columns

### Deep exploration (`explore()`)

- `prism_eda.sources`: the `Source` contract with `FrameSource`,
  `ClickHouseSource` and `PostgresSource`; read-only, one bounded query per
  connection, per-query time/thread/memory limits, retry on dropped connections
- Canonical value form and a shared hash (first eight bytes of MD5) reproduced
  in ClickHouse, Postgres and pandas, pinned by tests and by parity tests
  against live servers
- Per-table profile: full-table statistics pushed down to the database; a
  deterministic row sample for distributions, associations, format checks,
  weekday-by-hour activity and example rows; timelines with gap detection
- Value-based relationship discovery across columns of one table, across
  tables and across sources: hash sample, screen, verify; coverage with a
  Wilson interval and a row-weighted figure; identifier groups; format-mismatch
  findings; the stricter rule and `possible` tier for small integers
- Link networks: counterparty coverage, degree distributions, 2- and 3-step
  reach from sampled records, onward-link and reciprocity rates, connected
  groups (exact to a million rows, estimated above), fan-out between
  identifiers
- Optional hints (label, entity, timestamp, amount)
- Progress reporting with cancel-by-raise, and JSON checkpoints for resuming
- Dedicated HTML report template and a PDF renderer (`pdf` extra)

### Branding

- Public `Branding` dataclass plus `set_default_branding()` /
  `get_default_branding()`; keyword-only `branding=` on every `render_html()` /
  `to_html()` and renderer function
- `branding=False` leaves no product name (any casing), logo, favicon, gradient
  or footer in the document; asserted for all eight recipes, the feature-plan
  report and the comparison report
- Result text (findings, evidence, warnings, summaries) never names the
  product, asserted against the JSON of every result
- Comparison report template (`comparison_report.html`), previously missing
- The same switch on `render_pdf()` / `to_pdf()`: cover logo and name, page
  footer, and document author

### Privacy

- `PrivacyPolicy`/`ColumnPolicy` allow/redact/alias/exclude controls with keyed
  HMAC aliasing, now lint-clean, type-clean, and tested
- Wired into the AI-assisted layer: governs the dataset overview / schema
  description sent to a provider; raw values withheld by default

### AI-assisted investigation (`ai-gemini` / `ai-ollama` extras)

- `assisted_analysis/` leaf package; the deterministic core imports no LLM library
- Provider-neutral `LLMProvider` interface with neutral request/decision types
- `GeminiProvider` over the `google-genai` SDK using a portable prompted-JSON
  protocol (works with Gemma and Gemini; default model `gemma-4-31b-it`)
- `OllamaProvider` for configurable local/remote Ollama endpoints, native chat
  JSON decisions and text interpretation; `ai-ollama` extra requires no Google SDK.
  Mocked wire-contract and session/privacy tests cover bounded failures; real
  model quality/performance qualification remains user/environment dependent.
- `FakeProvider` for deterministic, offline tests and docs
- Deterministic tool registry the model may call (`list_tables`, `describe_table`,
  `profile_dataset`, `discover_schema`, `detect_anomalies`,
  `assess_classification`); tools return compact summaries, never raw rows
- LangGraph flow: intake → bounded agent/tool loop → citation validation →
  synthesis; returns the standard `AnalysisResult`
- Evidence-citation validation drops any finding that doesn't cite real evidence;
  `insufficient_evidence` and non-convergence fallback handled
- Event emission through the existing callback system; report footer shows AI
  provenance
- Tests: FakeProvider flow, citation rejection, privacy, insufficient/unknown-tool
  paths, mocked-SDK provider, and core-import isolation (no LLM deps leak in)

### Engineering

- Ruff, mypy, pytest, coverage configuration, and CI for Python 3.10–3.13
- Python 3.10 support through an internal `_compat.StrEnum` backport; suite
  also run against pandas 2.3 / numpy 2.2
- Wheel/sdist build and packaged-template verification
- CI wheel-install smoke test that imports the built wheel into a clean
  environment and renders a report from the packaged template
- Signal-quality regression tests (leakage on imbalanced targets, numeric vs
  high-cardinality, identifier exclusion, univariate/conditional gating,
  spurious one-to-one suppression) and edge-case tests (all-null, single-row,
  mixed dtype, single-class)
- Product research, architecture, maintainer, roadmap, handoff, and feature
  documentation

### Feature engineering (`prism_eda.features`)

- `FeatureSet` session with `@feature` / `@derive` / `@opaque` decorators and
  named windows (`days=`, `last_k=`, and the whole-history `all`)
- Feature functions are **traced**, not parsed: they are executed once at plan
  time with symbolic proxies, so the planner holds an exact record of the
  operations rather than an interpretation of the source
- Closed eight-family op algebra: normalisation/predicates, per-entity as-of
  windows, filtered aggregates, safe division and log derivations, ordered ops
  (`lag`, `lead`, `diff`, `run_length_max`, last-k), per-entity distribution
  shape (`mode_count`, `entropy`, `top_share`, `distinct_ratio`), time
  flooring, and a finiteness guard
- Structural common-subexpression elimination: a node's id hashes its op,
  params and children's ids, so identical subexpressions collapse at
  construction regardless of which feature produced them
- Vectorised pandas executor that evaluates every entity at once and builds
  each expensive physical artifact once — the sort order, the grouper, each
  normalised column, each window mask. Measured 112x against the per-entity
  Python loop on 20k accounts with 15 features, every value identical
- Unoptimised reference executor as the correctness oracle
- Point-in-time correctness via `reference_time=`: every window, including
  `all`, ends at the declared decision moment
- Always-on sampled verification against the reference executor, raising on
  any disagreement; entities are sampled, never rows
- `verify_against(fn)` oracle mode for porting existing hand-written feature
  code one feature at a time
- Exportable contract: declared output order, per-feature defaults, and the
  source columns derived from the expression tree
- Feature-plan report with duplicate-definition, redundancy, constant-feature,
  fallback, target-leakage, future-row and cost-concentration detectors, each
  calibrated to stay silent on a clean feature set
- `pe.features()` / `Dataset.features()` returning a `FeatureRun` (the
  engineered frame plus its `FeaturePlanResult`)

## Next

### Anomaly detection improvements

- Rare categorical combinations

### Classification improvements

- Opt-in fairness coverage
- Train/test comparison when both are supplied

### Time-series improvements

- Per-entity structural analysis for panels, capped, alongside the aggregate
- Multiple seasonal periods at once (weekly *and* yearly on daily data)
- Holiday and calendar-effect regressors as candidate explanations for outliers
- Sub-daily timezone and DST handling beyond reporting the index timezone

### Clustering improvements

- Density methods (DBSCAN/HDBSCAN) run rather than only suggested, so points can
  be left unassigned instead of forced into the nearest centroid
- Gower distance or k-prototypes for genuinely mixed-type data
- Hierarchical linkage with a dendrogram, so groups can be read as a merge order
  rather than one partition
- Per-segment stability, so a report can say which individual groups reproduce

### Regression improvements

- Quantile-regression probe for targets where the conditional median is the
  quantity of interest
- Interaction screening, so a group-specific slope is distinguished from a
  group-specific intercept
- Partial-dependence style summaries for the strongest non-linear features
- Grouped permutation importance, so a set of correlated columns is scored
  together rather than splitting credit and each looking useless

### Image dataset improvements

- Optional deep visual embeddings for stronger near-duplicate and semantic
  outlier review (two photographs of the same object are not caught by
  perceptual hashes)
- Label-file joins for COCO/YOLO/classification manifests, so leakage and
  per-label checks work without a directory layout
- Per-channel mean/std normalization constants
- Domain-specific image quality profiles for OCR, medical imaging, and remote
  sensing

### Feature engineering improvements

- Polars executor over the same semantic IR
- Cross-table features, with join keys proposed and requiring confirmation
- A serving path: keyed state artifact plus a single-entity execution path, so
  one definition drives both a training backfill and an online request

### Exploration improvements

- Composite-key relationships across database tables
- A sketch-based first pass so relationships covering well under 2% of a
  column are not missed by screening
- Reach in both directions, and weighted links (amounts, counts)
- Sources for other engines (MySQL, BigQuery, DuckDB) against the same contract
- PDF layouts for the recipe-specific sections of the other recipes

## Later

- Chunked CSV execution and a general execution planner
- Functional dependencies and denormalization analysis
- Assisted-analysis follow-ups: critique/clarification nodes, an interactive
  question/answer loop, async `astart`/`arun`, and additional provider adapters
- Extending the privacy policy into a fuller model-payload builder (beyond the
  overview/schema description it governs today)
- Persistent investigation checkpoints
- Additional DataFrame backends (database tables are already read in place by
  `explore()`; the other recipes still need pandas)

## Known technical debt

- The shared report template will eventually benefit from recipe-specific partials
  as more report types are added.
- Baseline profiling is eager and should move behind reusable metric stages before
  large-scale chunked execution.
- Public result models use dataclasses; schema-version and migration policy must be
  defined before 1.0.
- Method-level performance benchmarks are not yet part of CI.

### Image annotation interchange

Implemented experimental COCO boxes/single polygons/RLE masks/crowd flags/keypoints,
YOLO detect/segment/pose, and CVAT image masks/skeletons plus video-track interchange.
Python and local-browser APIs share atomic imports and explicit loss reports with
native sidecars. CVAT video uses actual presentation timestamps and preserves
persistent identities and visibility/keyframe flags. See `usage_docs/annotation-formats.md`.
Multipart COCO polygons, YOLO OBB, filtered CVAT frame remapping and
production-scale qualification remain unimplemented.
