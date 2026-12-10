# Changelog

All notable changes to Prism EDA will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project intends to follow semantic versioning once its public API
stabilizes.

## [Unreleased]

### Fixed

- Assisted-analysis recipe and interpretation prose now omit findings involving
  restricted columns, closing a column-name leak after tool execution for all providers.

### Added

- Optional `OllamaProvider` and `ai-ollama` extra: configure an endpoint/model once
  per investigator for all sessions, or use `OLLAMA_HOST` / `OLLAMA_MODEL`.
  Native chat decisions and text interpretation reuse privacy/evidence controls,
  with bounded HTTP requests and sanitized errors; no server startup or model pulls.

- Mask and skeleton interchange: COCO compressed/uncompressed RLE import, RLE
  export, crowd flags and keypoints; CVAT masks/skeletons; YOLO pose. Native
  keypoints preserve names, topology, visibility and optional instance regions.
- CVAT video-track import/export with real frame timestamps, object identities,
  outside/keyframe flags, native sidecars and local browser controls. Bounded
  indexing and explicit conversion losses are documented in the format guide.

- Experimental COCO, Ultralytics YOLO detection/segmentation, and CVAT for images
  adapters with atomic imports, explicit conversion-loss handling, portable
  native sidecars, and local browser controls. Supported shapes and limitations
  are documented in `docs/usage_docs/annotation-formats.md`. Optional
  `annotation-io` extra adds safe YAML parsing for YOLO imports.

- Experimental `prism_eda.annotations` package and `prism-annotate` CLI: local
  browser editing of image regions, video keyframes, object identities, nested
  activities, events, captions, manual OCR, and grounded Q&A.
- Versioned native projects with SQLite transactions, persistent undo/redo,
  stale-edit rejection, explicit portable exports, and media references.
- Local LeRobot v2.0/v2.1/v3.0 ingestion, v2.1/v3.0 export, validated GR00T
  modality mappings, recorded-control preservation, and language mapping.
- Synchronized camera/telemetry previews, explicit sub-episode derivation,
  sampled RGB normalization statistics with disclosure, and annotation reports.
- A synthetic two-camera demo and an upstream LeRobot 0.4.2 loader/batching
  verification script. GPU policy training and large-scale qualification are
  not claimed. See `docs/usage_docs/annotations.md` for supported boundaries.

Existing EDA APIs and dependencies are unchanged. FFmpeg is an external runtime
requirement for video inspection, statistics, cropping, and demo generation;
it is never invoked during ordinary EDA imports or analysis.

## [2.0.0] - 2026-11-19

A major release. It widens what the library can be installed on (Python 3.10),
makes every report white-labellable, and removes two things that never worked.
Read **Breaking changes** before upgrading from 1.x.

### Breaking changes

- **`to_html(..., interactive=True)` is removed**, on `AnalysisResult` and
  `ComparisonResult`. The flag never produced an interactive chart: it only
  appended a "Plotly is not installed" note when the import failed, and did
  nothing at all when it succeeded. Passing it now raises `TypeError`. Drop the
  argument; the report is unchanged.
- **The `plotly` extra is removed.** Nothing in the library imported Plotly for
  any purpose other than the check above. `pip install "prism-eda[plotly]"` no
  longer resolves an extra; install `prism-eda` on its own.
- **`prism_eda.reporting.renderer._data_uri` is gone.** It was private, but
  tests outside the project patched it to simulate a missing logo. Images are
  now resolved by `prism_eda.branding.Branding`.
- **Text that named the product inside results is now neutral**, because
  findings and evidence travel into other people's reports. The clustering
  scale finding's recommendation reads "This analysis standardizes before
  clustering" and the transformation-plan heading reads "The data has not been
  modified". The finding's id is unchanged (ids hash the title and evidence,
  not the recommendation). The internal noise-sentinel column prefix changed
  from `__prism_sentinel` to `__noise_sentinel`.
- **A classifier must now clear its own sampling error before feature
  importance is reported** (see *Fixed*). Targets with very weak signal on a
  small table that previously got a "What drives the label" section may now get
  the `feature_importance_no_signal` warning instead.
- The `<link rel="icon">` tag no longer carries `type="image/png"`, because a
  custom favicon need not be a PNG. Anything matching the old tag verbatim
  needs updating.

### Added: deep exploration, database sources, PDF

- **`pe.explore()`: deep exploration of multi-table data and whole databases.**
  One call profiles every table, finds the columns that hold the same
  identifiers, and measures the networks those links form. It accepts anything
  `load()` does, a `Dataset` (`dataset.explore()`), or one or more database
  sources, and returns an ordinary `AnalysisResult` with
  `goal == "exploration"`. Guide: `docs/usage_docs/exploration.md`.
- **Database sources** (`prism_eda.sources`): `ClickHouseSource` and
  `PostgresSource` read tables in place. Row counts, missing and blank values,
  distinct counts, ranges, quantiles, most frequent values and rows per period
  are computed by the database over every row; only bounded samples are
  fetched. Every query is read-only, has a time limit, and runs on its own
  connection that is closed straight after. `SourceLimits` sets the per-query
  time, thread and memory limits. `FrameSource` presents DataFrames through
  the same contract. New extras: `clickhouse` (`clickhouse-connect`) and
  `postgres` (`psycopg`); drivers are imported only when a source connects.
  Guide: `docs/usage_docs/database-sources.md`.
- **Relationships found by value, not by name**, in one table, across tables
  and across databases. Values are compared in a canonical form (trimmed,
  ASCII lower-cased, leading zeros removed), so an integer column and a
  zero-padded text column holding the same account numbers match. Each pair
  reports the share of distinct values covered with a 95% interval, a
  row-weighted share, and the reverse share. Related columns are grouped into
  identifier groups with a reference column where one is unique.
- **Relationships within a table.** Two columns of one table that share
  identifiers (sender and receiver) are reported as a link, which schema
  discovery has never done.
- **Link networks.** For each link: how many counterparties exist in the data
  by distinct value and by row, counterparty distributions in both directions,
  how far 2- and 3-step paths reach from sampled records, onward-link and
  reciprocity rates, and connected groups. Measured on sampled records with
  all of their rows, with every walk capped and the cap reported when hit.
  Fan-out between identifier columns shows values shared more widely than
  assumed.
- **A stricter rule for small integers.** Serial ids and counters overlap by
  coincidence, so short all-digit values need a unique target and 90% coverage,
  are never related serial-to-serial, and stay in a separate `possible` tier
  unless the names share a word root. Names are used for nothing else.
- **Format-mismatch findings.** Two related columns that write the same values
  differently (leading zeros, case, surrounding spaces) raise one high-severity
  finding: a plain equality join between them matches nothing.
- **Timelines with gap detection**, counted over every row, for the busiest
  date columns of each table.
- **Optional hints** (`label`, `entity`, `timestamp`, `amount`) add sections
  that would be noise if guessed: what separates labelled rows, where labelled
  records sit in the link network, activity per entity, and round-figure
  heaping of amounts.
- **Progress, cancelling and resuming.** A `progress` callback receives a
  monotonic fraction and may raise to cancel. A `checkpoints` store receives
  each finished table, the relationship stage and the link stage as JSON, and a
  later run with the same settings loads them instead of recomputing.
  `MemoryCheckpoints` is provided; any object with `load` and `save` works.
- **Failure isolation.** A table that cannot be read, a column whose statistics
  fail, or a step that times out is recorded and the run continues.
- **PDF reports.** `render_pdf()` and `to_pdf()` on `AnalysisResult` (new `pdf`
  extra: reportlab and matplotlib) produce a document with a cover, a contents
  page with page numbers and a bookmark outline, a summary, findings, and one
  section per table, with `title`, `subtitle`, `detailed_tables` and `branding`
  arguments. The full layout covers exploration and the baseline profile; other
  recipes render their summary, findings and column statistics.
- **An HTML report for exploration** (`exploration_report.html`), in the same
  self-contained, no-network form as the other reports.
- `render_html()` and `to_html()` take `title=` to replace the report heading.
- New public names: `explore`, `ExploreConfig`, `Hints`, `ColumnHint`,
  `MemoryCheckpoints`, `ClickHouseSource`, `PostgresSource`, `FrameSource`,
  `SourceLimits`.
- `examples/bank_data.py`: a synthetic bank with known properties, used by the
  exploration tests and the guide.
- Parity tests that compare the ClickHouse and Postgres sources with
  `FrameSource` on the same data. They run only when
  `PRISM_TEST_CLICKHOUSE_URL` / `PRISM_TEST_POSTGRES_DSN` point at a server,
  and work in a throwaway database or schema they create and drop.

### Packaging note

- The `dist/` directory is build output and is not part of the repository. A
  `prism_eda-1.0.1` wheel that sat there locally had been built from code newer
  than the `v1.0.1` tag; it was never a release artefact and has been replaced
  by the 2.0.0 build.

### Added

- **Python 3.10 support.** The minimum is now 3.10 (was 3.11), and CI runs
  3.10 through 3.13. The only 3.11-only constructs were `enum.StrEnum` and
  `datetime.UTC`; a small internal `_compat.StrEnum` backport keeps enum
  members formatting as their value on 3.10 exactly as they do on 3.11+. The
  suite is also exercised against pandas 2.3 / numpy 2.2, the versions a 3.10
  deployment is likely to carry.
- **Branding control on every report.** A new public `Branding` dataclass
  (`name`, `name_accent`, `tagline`, `logo`, `favicon`, `footer`,
  `show_spectrum`) decides the product name, logo, favicon, decorative gradient
  and footer line. Every render and export method — `render_html()` and
  `to_html()` on `AnalysisResult`, `ComparisonResult` and `FeaturePlanResult`,
  and the `prism_eda.reporting` renderer functions — takes a keyword-only
  `branding=` argument: `False` renders none of it, a `Branding` substitutes
  your own, `None` (the default) uses the process default.
- **`set_default_branding()` / `get_default_branding()`** switch branding once
  for a whole process, so an integrator does not have to thread an argument
  through every call site. `set_default_branding(False)` is all it takes to
  ship unbranded reports.
- **Unbranded means unbranded.** With branding off, the rendered document does
  not contain the product name in any casing — title, masthead, footer, body
  copy, CSS, or embedded assets — and carries no logo, favicon, or gradient.
  This is asserted for every recipe's report, the feature-plan report and the
  comparison report, and for the JSON result.
- **A comparison report.** `compare_datasets(...).render_html()` now renders:
  both sides named in the masthead, row and column counts side by side, and one
  card per shared column with the dual histogram or dual bar chart on a shared
  axis above a statistics table.
- **Shared-grain detection in schema discovery.** A column combination that
  identifies rows in three or more tables is reported once as a shared grain
  (`conformed_key` evidence, a *Shared grains* report section ahead of the key
  list) instead of as a web of pairwise relationships, and relationships
  between two tables that both sit on a shared grain are suppressed. This
  shipped in the code after 1.0.1 without a changelog entry.

- **`prism_eda.features`: a feature-engineering planner.** Feature code forces
  a choice between modularity and speed — write each feature as its own
  function and every function re-scans the frame; hand-fuse them and you lose
  the modularity. This module makes the trade unnecessary: features stay
  separate and a planner shares the expensive work between them.
- **Feature functions are traced, not parsed.** Each is executed once at plan
  time with symbolic proxies, recording an exact expression tree. Parsing
  pandas source was rejected because sharing a grouper between two features
  requires *proving* they group identically, which is free from a recorded
  operation and unsound to extract from arbitrary Python. The cost is that
  data-dependent branching cannot work, and it raises with an explanation
  pointing at `@fs.opaque`; schema-dependent branching, which is what real
  feature code does, is supported.
- **Common-subexpression elimination falls out of construction.** A node's id
  hashes its operation, parameters and its children's ids, so two features that
  reached the same subexpression reach the same node with no analysis pass.
- **Vectorised across entities, which is where the time is.** The planner does
  not speed up the per-entity loop, it removes it, and builds each expensive
  physical artifact once — the sort order, the grouper, each normalised column,
  each window mask. **112x** against the loop on 20k accounts with 15 features,
  every value identical. Aggregate fusion on top of a shared grouper was
  measured at 1.05x and elementwise fusion made things *slower*, so neither is
  attempted.
- **Point-in-time correctness via `reference_time=`.** Without it a lookback
  ends at the entity's newest row, which is right at serving time and quietly
  wrong for a backfill. With it, every window including `all` ends at the
  decision moment, and prism reports rows the extract should never have
  contained.
- **Verification on every build, raising on disagreement.** The same features
  are computed a second way — one entity at a time, no sharing — and compared
  at a relative `1e-9`. A planner that silently returns different numbers than
  the code it replaced is worse than no planner. Entities are sampled, never
  rows: a feature reads an entity's whole history, so dropping rows would
  change the computation rather than sample it.
- **`verify_against(fn)` for migration**, a deliberately separate claim: a plan
  agreeing with its own reference executor says nothing about whether it agrees
  with the hand-written code it replaces.
- **An exportable contract** carrying declared output order, per-feature
  defaults, and the source columns read — derived from the expression tree, so
  the declared read set cannot drift from what the code touches. A permuted
  output frame is a contract violation, because a model consuming a vector by
  position cannot detect one.
- **A feature-plan report** with duplicate-definition, redundancy,
  constant-feature, fallback, target-leakage, future-row and cost-concentration
  detectors. Each was calibrated against a clean feature set and produces
  nothing on it.
- **Cost is measured; the cost finding is not.** The timing-based version of
  that detector fired on clean data the first time the suite ran under load.
  Wall-clock time is a property of the machine, so it is reported as run
  metadata and never banked as evidence — an evidence id hashes its value, and
  a duration in there makes lineage unreproducible. The finding uses static
  operation weights instead.
- **`account_transactions()` in `examples/sample_data.py`**, with 30% of rows
  falling after the decision they are attached to, repeating amounts, clustered
  failures and single-transaction accounts — so the guide's claims are asserted
  against it rather than described.
- **Tree-based feature importance** in `regression()` and `classification()`.
  A random forest is fitted on the same leakage-screened feature set the
  recipe's linear probe uses, and its features are ranked two ways: held-out
  **permutation** importance and the forest's own **impurity** importance, with
  impurity summed from one-hot dummies back onto the source column so both name
  columns the user actually has. Impurity alone is inflated for high-cardinality
  columns and would rank a random reference code above a real driver;
  permutation alone would hide why that happens. Their disagreement is reported.
- **The noise floor is measured, not chosen.** Three sentinel columns —
  gaussian, uniform, and a shuffled copy of the widest real feature — ride along
  in the same fit, and the floor is the best score any of them reached *plus its
  own run-to-run spread*. A feature clears it only when its own worst repeat
  still beats that. Sentinels appear in the report's figures table so the reader
  can see the floor was measured.
- **No ranking at all from a model with no skill.** When the forest fails to
  beat a dummy baseline on held-out rows, no importance evidence is produced,
  the report has no section, and a `feature_importance_no_signal` warning says
  why. An ordering of noise is worse than nothing.
- **Three findings**, each guarded to stay silent on clean data: a column
  ranking high in sample and losing to noise out of it; a forest materially
  out-scoring the linear probe on the same split (an *alert* — curved data is
  true, not broken); and one column recovering nearly all of the full model's
  score, measured by refitting on that column alone rather than inferred from a
  share of importance.
- **A drop list in the transformation plan** for columns that lost to noise,
  which **excludes any column with a near-interchangeable partner** — permutation
  splits credit between such a pair, so dropping both would lose real signal.
  Review steps accompany the biased and dominant columns. Nothing is applied.
- **New report section, *What drives the target***, with paired permutation and
  impurity bars, the sentinel floor drawn on the same axis as the permutation
  bars, and every figure behind the chart in an expandable table. Placed after
  the review rows in the regression report and after the findings in the
  classification report.
- **`feature_signal()` sample table**, outside `load_sample()` so no existing
  captured documentation output changes. Its target is a non-monotonic step in
  tenure times a plan multiplier, so a straight line reaches R² 0.12 where a
  forest reaches 0.99; it also carries two high-cardinality decoys, a redundant
  pair, and two honestly weak columns.

### Changed

- The report stylesheet moved into a shared `_report_styles.html` partial so
  report templates cannot drift into looking like different products. The
  existing report renders byte-identically apart from an added CSS comment.
- The identity parts of the report templates (title, favicon, masthead block)
  moved into shared `_brand_head.html` / `_brand_mast.html` partials, so the
  three report templates cannot disagree about who a report is from.
- The feature-plan report's footer now leads with "Every number on this page
  was computed locally from your data." and puts the brand line beneath it,
  matching the other reports.
- The "goal is not implemented" error no longer quotes a version number.
- `model_dump(mode=...)` errors no longer name the product.
- `classification.py` now selects its probe feature groups in the orchestrator
  and passes them into `_classification_probe_evidence`, so the logistic probe
  and the importance stage demonstrably share one screen and one exclusion list.

### Fixed

- **`compare_datasets(...).render_html()` raised `TemplateNotFound`.** The
  renderer loaded a `comparison_report.html` that was never added to the
  package. The template now exists (see *Added*).
- **The feature-plan report had no logo or favicon.** It asked for the assets
  by a path that did not exist, and a missing asset degrades silently by
  design, so nothing reported it.
- **A coin-flip label could get a feature-importance ranking.** The gate that
  stops a skill-less forest from producing a ranking compared balanced accuracy
  with the baseline using a fixed 0.02 margin. On a hold-out of about a hundred
  rows, balanced accuracy moves by more than twice that from sampling alone, so
  a pure-noise binary target cleared the gate on roughly half of all random
  seeds. The margin must now also exceed 2.5 standard errors of balanced
  accuracy under the hypothesis that predictions are unrelated to the label.
  Regression is unchanged.
- `features` was missing from `prism_eda.api.__all__`.

### Removed

- The `interactive` argument of `to_html()` and the `plotly` extra (see
  *Breaking changes*).

## [1.0.1] - 2026-08-09

### Changed

- Version bump only, to publish the 1.0.0 code to PyPI under a fresh version
  number. No behaviour change from 1.0.0.

## [1.0.0] - 2026-08-09

### Added

- **Clustering recipe.** `pe.clustering(source, features=...)` and
  `Dataset.clustering()` answer whether a table has group structure before
  describing any groups. Feature admission states a reason for every exclusion;
  scale ratio, redundancy, exact and near duplicates, PCA intrinsic
  dimensionality, and distance concentration cover the geometry; a repeated
  Hopkins statistic covers tendency; and a k-sweep reports silhouette,
  Calinski–Harabasz, Davies–Bouldin and inertia alongside **resampling
  stability** — the adjusted Rand index between two independently clustered
  overlapping subsamples. Sensitivity to standardizing and to dropping each
  feature is reported. `assess_clustering` joins the assisted-analysis registry.
- **`NO_MEANINGFUL_STRUCTURE` is a first-class outcome.** Segment profiles are
  produced only when cluster tendency *and* resampling stability both hold. On
  uniform noise the run reports no structure and produces no segments and no
  embedding — the most persuasive parts of the report are exactly the ones
  withheld, because they look identical computed from noise. No output claims a
  best k; `candidate_k` is labelled a candidate everywhere it appears.
- **Categorical columns never enter the clustering distance.** One-hot Euclidean
  asserts that every pair of categories is equally far apart and weights a
  five-category column five times a two-category one. They are used instead to
  describe the groups formed without them, and a categorical that differentiates
  no segment is itself reported as a finding.
- **Two clustering charts:** a k-sweep line chart showing silhouette against
  stability, and the PCA projection drawn as **small multiples, one panel per
  group**. Past three groups no categorical palette can keep every pair
  distinguishable under colour-vision deficiency when every pair is on screen at
  once, so faceting removes the question rather than losing to it. The two
  colours used were validated with the palette checker.
- **`customer_segments()` sample table**, with four latent groups plus an
  identifier, a constant column, a 1,653x scale spread, a perfectly redundant
  pair, duplicate rows, and missingness. Standalone, so no existing documented
  output changes.
- **Time-series recipe.** `pe.time_series(source, value=...)` and
  `Dataset.time_series(value)` answer whether a series can be forecast and what
  is in it. The time column is inferred when unambiguous; `entity_id` enables
  panel handling and `horizon` is optional. Frequency comes from the modal gap
  between observations, so it survives the gaps that make `pd.infer_freq` return
  `None`, and calendar frequencies are matched by range. Checks cover duplicate
  timestamps (entity-aware), unrecorded versus blank periods as contiguous
  blocks, irregular spacing, per-entity panel coverage, STL trend and seasonal
  strength, ACF/PACF, ADF **and** KPSS, level and variance change points,
  temporal outliers, Syntetos–Boylan intermittency, history versus horizon,
  lagged cross-correlation restricted to forecast-usable lags, and an
  expanding-window backtest plan. `analyze_time_series` joins the
  assisted-analysis tool registry.
- **Absence is reported in the two forms it takes.** A period with no row is a
  collection failure; a period with a row and a blank value is a measurement
  failure. They are counted separately and reported as contiguous blocks, so a
  nine-day outage reads as an outage rather than as "1.2% of rows missing".
- **Panel composition changes are surfaced.** Totalling an unbalanced panel
  produces a level shift the day an entity joins, which every downstream check
  would otherwise read as a change in demand. Prism counts the contributing
  series per period and raises an issue when that number moves.
- **Stationarity reports both tests and their disagreement.** ADF and KPSS have
  opposite null hypotheses, so running one answers half the question. The
  four-way outcome distinguishes `trend_stationary` (de-trend) from
  `difference_stationary` (difference) — a distinction neither test makes alone.
- **Three time-series charts:** `series_line_svg` (breaks the line at gaps rather
  than drawing across them, and marks change points), `acf_stems_svg`, and
  `seasonal_profile_svg`.
- **`daily_orders()` / `daily_orders_single()` sample tables**, a three-store
  daily panel with a nine-day outage, duplicate timestamps, a short-history
  store, a level shift, promotion spikes, and blank values. Standalone, so no
  existing documented output changes.
- **Regression readiness recipe.** `pe.regression(source, target)` and
  `Dataset.regression(target)` assess whether a numeric target can support a
  regression. It screens leakage (affine copies of the target, near-perfect
  univariate fit, shared name tokens), detects censoring at a cap and zero
  inflation through repeated values in an otherwise continuous target, measures
  feature association three ways so a curve is not reported as no relationship,
  reports redundant pairs with VIF and the design condition number, and runs two
  leakage-screened cross-validated probes — Ridge and Huber — against a median
  baseline. Residual shape (a KS *distance*, never a p-value), binned residual
  spread with Breusch–Pagan, conditional bias per fitted decile, scale-normalized
  subgroup error, OLS leverage/Cook's distance with a ranked review-row table,
  weak-support ranges, and group/time split guidance follow from the probes and
  are labelled model-conditional throughout. The report gains **Rows to review**,
  **Residuals**, and **Target shape** sections, and `assess_regression` joins the
  assisted-analysis tool registry.
- **Skew is an alert, not a defect.** The regression recipe never files target
  shape as a data-quality issue, and instead of asserting that a skewed target
  should be log-transformed it *measures* what `log1p`, `sqrt`, and Yeo–Johnson
  each do to the skew and names only the one that measurably helps — abstaining
  when none does. On the sample data the reflexive `log1p` answer overcorrects
  into left skew and is correctly rejected.
- **Two residual charts.** `residual_scatter_svg` (residual against fitted, with
  the zero rule and a per-bin spread band) and `conditional_bias_svg` (mean
  residual per fitted bin, diverging from zero). Both are dependency-free inline
  SVG. The residual scatter sets its vertical axis from a robust range and pins
  extreme points to the edge with a ring and an on-chart count, so a handful of
  enormous residuals cannot compress everything else into an unreadable strip —
  and is not silently dropped either.
- **`subscriptions()` sample table** in `examples/sample_data.py`, with a planted
  affine leak, a per-plan revenue ceiling, a collinear pair, tenure-scaled noise,
  and two influential rows. It is deliberately *not* part of `load_sample()`, so
  no existing documented output changes.

### Changed

- `statsmodels>=0.14` is now a core dependency, used for the Breusch–Pagan
  heteroscedasticity statistic and OLS influence diagnostics in regression, and
  for STL decomposition, ACF/PACF, and the ADF/KPSS pair in time series.

### Fixed

- **Reference tables rendered twice on the time-series report.** The list of
  goals that defer their metric tables lived in two places — `sections.py` and
  the template — and only one was updated, so the tables rendered both before
  and after the findings with duplicate `id` attributes that silently broke
  every anchor. `tests/test_report_sections.py` now covers all eight goals from
  a single list and asserts that no section renders twice and that the page
  order matches the navigation; previously it parametrized over a hardcoded five
  and checked only that anchors existed.
- **Clustering evidence IDs were not reproducible.** scikit-learn's k-means
  reduces in parallel, so identical labels could yield an inertia differing in
  the sixteenth significant digit, and hashing that into the evidence ID
  produced a different ID on every run. Clustering metrics are now rounded to
  twelve significant digits before being banked.
- **Time-series diagnostics that fired on clean data.** Four guards were needed
  for detectors that otherwise report on every series. Binary segmentation chops
  a smooth trend into a staircase of "regime changes", so change points are found
  on a **Theil–Sen** detrended series — least squares is dragged by the very
  steps and spikes being looked for, returning a *negative* slope for a series
  that is genuinely rising — and a shift must move the level by more than the
  series' own noise. Outliers use an interquartile fence rather than a MAD-scaled
  z, which a robust STL fit inflates by a factor that varies with the fit.
  Interpolated periods and change-point neighbourhoods are excluded from outlier
  scoring, because both manufacture spikes that are pure artifact. And above a 2%
  flag rate the series has a changing spread rather than outliers, so the list is
  suppressed and the rate reported instead.
- **Warnings section could scroll horizontally on a phone.** Warning codes and
  sampling strategies are long snake_case identifiers with no break
  opportunities, so a 46-character token pushed the page wider than a 360px
  viewport. `.notice` now breaks mid-token.
- **Pre-existing `compare.py` type error and `test_compare.py` lint errors.**
  `config.mode.value` assumed the narrowed type that `AnalysisConfig.__post_init__`
  produces while the declared type stays `AnalysisMode | str`; it now re-wraps the
  way every other recipe does.
- **Diagnostics that fired on clean data.** Three regression checks were
  reporting on well-behaved datasets and have been guarded. Cook's `4/n` rule
  flags a few percent of rows in any fit, so review rows now require decisive
  influence rather than merely clearing the screen. Equal-width binning always
  leaves thin bins in a bell curve's tails, so a weak-support gap now requires
  real mass on both sides of it. Subgroup error is scaled by each group's own
  target spread *and* compared against sibling levels, because raw error tracks
  target magnitude and a grouping column that predicts the target shrinks
  within-group spread — so the naive comparison flagged either the largest group
  or every group at once.
- **Leakage name matching no longer uses raw substrings.** A target named `y`
  matched inside `x1_copy`. Name evidence is now taken from whole name tokens of
  at least three characters.
- **Issues and alerts are separate channels.** `Finding` gains a `category`
  field (`quality_issue` | `observation`) and `prism_eda.evidence.models` gains
  `split_findings()`. Data-quality defects and true-but-not-broken observations
  are no longer filed in one list, and the HTML report renders them as separate
  **Issues** and **Alerts** sections. Existing recipes are unchanged: the field
  defaults to `quality_issue`.
- **Data-quality detectors in the baseline profile.** The profile now finds
  case/whitespace variants of the same label, disguised missing values (text
  placeholders such as `N/A` and `unknown`, plus repeated negative sentinels like
  `-999` in otherwise non-negative columns), numbers stored as text, mixed Python
  types in one column, dates stored as text, mixed date layouts, ambiguous
  day/month ordering, placeholder and implausible dates, future-dated rows,
  reversed start/end date pairs, duplicate columns, unnamed columns, and mangled
  duplicate headers. All are computed over every row — the profile's quality
  claims are exact counts, never sampled estimates.
- **Distribution shape and family fitting.** Every numeric column gets a
  plain-language shape label (bell-shaped, right-skewed with a long tail,
  bimodal, uniform, zero-inflated, count-like, near-constant) and, where one
  fits, a named distribution family: Normal, Log-normal, Exponential, Gamma,
  Weibull, Uniform, Beta, or Poisson. Fit quality is reported as a
  Kolmogorov-Smirnov *distance* and never as a p-value, because the parameters
  are estimated from the same data; continuous families are selected by AIC so a
  more flexible family cannot win on flexibility alone; and the fit abstains
  ("no standard family fits well") rather than naming the least-bad option.
- **Correlations, interactions, missing structure, and sample rows.** The profile
  measures every usable column pair with the statistic that suits its types —
  Spearman rho (with Pearson alongside) for numeric pairs, bias-corrected
  Cramér's V for categorical pairs, the correlation ratio for mixed pairs —
  records which was used per pair, and renders the matrix as a heatmap. It adds
  ranked scatter plots with a selector for any other numeric pair, per-column
  missingness bars with a pairwise co-missingness view, and head/tail sample rows
  with duplicate-row examples.
- **`detail="standard" | "full"`** on `profile()` / `Dataset.profile()`, choosing
  the budget for charts, correlation width, scatter pairs and points, sampled
  rows, and sample size. Every limit that truncates output records an
  `AnalysisWarning` and says so on the page.
- **Per-column statistics** now include `p5`, `p95`, `skewness`, `kurtosis`,
  `zero_count`, `negative_count`, and `infinite_count`, and `ColumnCatalog` gains
  `memory_bytes`. Infinities are counted and then excluded from every summary
  statistic, so one bad value no longer turns `min`/`max` into ±inf and `mean`
  into NaN.
- **Report navigation.** Reports gain a sticky section bar. `reporting/sections.py`
  owns the ordered section list that drives the navigation, the anchors, and the
  section numbering, so the three cannot drift apart.

- **Brand logo in reports.** The masthead and favicon now use the Prism EDA
  logo, base64-embedded from `prism_eda/reporting/assets/` so reports stay
  single offline files. The assets are stored at roughly 3x their display size
  rather than at full resolution, and a missing asset degrades the masthead
  instead of failing the render. Regenerate with
  `python scripts/build_logo_assets.py <logo.png>`.
- **Release workflow** (`.github/workflows/release.yml`) publishing to PyPI via
  Trusted Publishing (OIDC), with a TestPyPI rehearsal path and a check that the
  git tag matches `__version__`. CI now also runs `twine check --strict` and
  asserts the packaged binary assets survive the build.
- `CONTRIBUTING.md` and `SECURITY.md`.

### Changed

- **Packaging metadata modernised.** The version is single-sourced from
  `prism_eda.__version__`, the license uses the PEP 639 SPDX expression
  (`license = "MIT"` plus `license-files`) instead of the deprecated table and
  classifier, and the project gains keywords, richer URLs, `Typing :: Typed`,
  and an explicit sdist file list. README links are now absolute so they resolve
  on PyPI, and the README documents installation and the optional extras.
- **Column detail is now cards, not a table row per column.** The shared
  per-table section renders one card per column — type, tags, a two-column stat
  grid, a chart, and a "More details" expander — with a name/type filter. All
  five report types get the new layout; the baseline profile additionally fills
  the charts with histograms, category-frequency bars, and timelines.
- **Reports no longer carry product copy.** The heading is the dataset being
  profiled rather than a tagline, the masthead records the source path, and the
  footer note is a single line.
- `scipy` is now a declared dependency. It was already installed transitively via
  scikit-learn; the profile depends on it directly for distribution fitting.
- `ColumnCatalog.top_values` keeps 10 values rather than 5, so a column's
  frequency chart shows a shape.

- **Classification neighborhood-disagreement diagnostics.** The classification
  recipe now identifies rows surrounded by differently labelled nearest
  neighbors after excluding leakage, identifier-like, and high-cardinality
  features. It reports deterministic local-overlap evidence, review rows, a
  finding, and a non-mutating review recommendation; it is explicitly a signal
  for label ambiguity, class overlap, or missing features, not a model score or
  proof that a label is wrong.
- **Image dataset profiling.** New `ImageDataset`, `load_images()`, and
  `profile_images()` APIs profile image folders without forcing them through the
  tabular loader. The recipe reports unreadable files, dimensions and
  aspect-ratio spread, formats/modes/animation, EXIF/orientation presence,
  directory-label balance, exact SHA-256 duplicates, perceptual near-duplicate
  candidates, file-size outliers, and lightweight visual-quality flags for dark,
  bright, low-contrast, low-sharpness, and low-entropy images. Results use the
  standard `AnalysisResult`, evidence lineage, metric-table artifacts,
  transformation recommendations, sampling records, JSON export, and
  self-contained HTML report.
- **Train/test leakage detection for images.** Labels *and* splits are inferred
  from the `root/split/label/file` layout, so a duplicate or near-duplicate that
  crosses a split is reported as a `critical` finding — it inflates every metric
  you report without changing the model. The same check across labels catches a
  single image filed under two classes.
- **Loader traps.** Images that decode cleanly but reach a pipeline changed:
  non-default EXIF orientation (orientations 5-8 also swap width and height),
  file extensions that disagree with the actual encoding, greyscale images stored
  in three identical colour channels, used alpha channels, and truncated files —
  which are now profiled and reported rather than discarded as unreadable.
- **Per-label breakdown.** Dimension and brightness statistics are computed per
  label, and labels that do not look like the rest of the dataset are called out,
  so collection bias in one class is not averaged away.
- **The image report shows the images.** Flagged files are rendered as embedded
  base64 thumbnail contact sheets, with duplicate candidates paired side by side,
  alongside a width-against-height scatter, a brightness histogram, and class
  balance bars. Reports stay single, portable, offline files. `thumbnails=False`
  turns the pictures off without changing the findings. Thumbnails are stored in
  artifacts, never in evidence, and image datasets are not exposed to the
  optional AI layer: raw pixels never reach a model provider.

### Fixed

- Image profiling no longer reports a readable file as corrupt when Pillow merely
  *warns* about it. Pillow warns rather than raises on recoverable defects such
  as a corrupt EXIF block, and those warnings were being turned into decode
  failures, which would have called ordinary JPEGs unreadable.
- Robust outlier scoring for images no longer goes blind on a uniform dataset.
  When most images share one size the MAD and the IQR are both zero, and the
  previous scale returned no outliers at all — hiding the single panorama among
  the thumbnails in exactly the case where it matters most. The scale now falls
  back to the mean absolute deviation.
- **Interactive ER diagram.** The schema-discovery report's ERD is now a real
  interactive diagram (embedded, vendored Cytoscape.js — reports stay fully
  offline): drag table cards to rearrange with edges following, smooth
  scroll-zoom and pan, click a table to focus its relationships, click an edge
  for cardinality/confidence detail, and toggle tables to declutter.
  Relationship endpoints carry explicit `1`/`N` labels, and the legend now has
  a dedicated cardinality group explaining the notation. With JavaScript
  unavailable the report degrades to the previous static SVG with a visible
  notice.
- **Categorical columns show their categories.** The column profile's
  "Range / shape" cell now renders the top values of categorical and boolean
  columns with their share of rows (plus a "+N more · top 5 cover X% of rows"
  note), instead of the unhelpful "No numeric range".
- **Column warnings are visible in reports.** `ColumnCatalog.warnings`
  (half-missing, constant, and the new high-cardinality warning) render as
  amber chips next to the column's type.

### Changed

- **Categorical inference has an absolute cardinality cap.** A text column is
  categorical when it has ≤ 50 distinct values, or ≤ 5% distinct up to a cap
  of 200 distinct values. Previously the 5% rule alone could label name-like
  columns with tens of thousands of distinct values as categorical on large
  tables; such columns are now `text`. Columns that stay categorical with
  more than 100 distinct values get a high-cardinality warning.
- Polished the report logo into a geometrically exact prism mark and added it
  as the report favicon.

- **Row-centric anomaly review.** Anomaly detection now leads with the rows
  themselves instead of one finding per detector. A new cross-detector
  *consensus* (`anomaly_consensus_review` evidence) ranks rows by how many
  independent checks agree, and carries each flagged row's actual values, the
  per-column contribution vs. the typical baseline, and a plain-language *why*
  ("Salary 10,000,000 is 40× the typical 250,000"; conditional anomalies read as
  "unusual for its peer group"). The redundant per-detector findings
  (multivariate / Isolation Forest / LOF / conditional / agreement) now feed the
  consensus rather than each becoming its own finding.
- **AI investigator now adds a real interpretation layer — not a reword.** After
  the tool loop gathers deterministic evidence, a new grounded *interpretation*
  pass asks the model for the judgment statistics can't supply: a plain-English
  **semantic read of each column** (meaning / likely unit / caveat), **business-term
  naming of inferred relationships** (schema goal — e.g. *"Each order is placed by
  one customer"*), a **root-cause narrative** tying the findings together, and
  **prioritized next steps**. Each is a small focused prompt, reasoned in prose (JSON-mode degrades
  small models), grounded only in the gathered evidence and privacy-gated column
  aggregates, and allowed to **abstain** rather than fabricate — column reads that
  name a column we never disclosed are dropped. It renders as a visibly distinct
  "AI interpretation" panel so the added value is obvious versus the deterministic
  sections. Providers gained a `respond()` text endpoint (`FakeProvider` is
  scriptable via `responses=`); a provider without one simply yields no layer.
- **Opt-in richer LLM context.** The interpretation pass sends column *aggregates*
  (type, range, missingness, cardinality) always, but the actual category
  **labels/value samples** only when `PrivacyPolicy(allow_raw_values=True)` — off
  by default, preserving the strict "no raw values to the LLM" boundary unless you
  opt in.
- **Schema report overhaul — from a flat dump to a navigable map.** The schema
  graph now runs a lightweight FK-graph analysis: each table is classified
  (hub / dimension / fact / junction / bridge) from its referenced-by and
  references degree, and PageRank ranks structural importance — so the report
  leads with a synthesized **verdict** ("X and Y are the hubs — referenced by N
  of M tables") and role-tagged summary chips instead of an undifferentiated
  list. The **ER diagram is now interactive** (progressive-enhancement vanilla
  JS, still a single self-contained file with a static fallback): scroll/pinch to
  zoom (zoom-to-cursor), drag to pan, fit-to-screen, click a table to focus and
  dim the rest, toggle tables to declutter, and click "+N more" to open a popover
  with the full inferred-key-role list. Edges encode confidence (dashed, weight
  binned high/medium/low) with the evidence breakdown in the tooltip. The
  **candidate-relationships** table gained parent/child dropdown filters, a
  confidence sort, confidence badges, and a sticky header so a large schema's
  relationships are readable by pair instead of one long scroll. The whole report
  is now responsive.
- **Report recipe indicator.** The masthead's misleading Profile/Schema/…
  tab strip (which implied a multi-page app) is replaced by a single non-clickable
  recipe pill naming the current report.
- **Per-method evidence behind every review row.** Each consensus row now
  carries an `explanations` block so a *multivariate* tag is backed by the full
  per-column joint-deviation profile (every column's distance from its own
  typical value, not just the dominant spike) and a *conditional* tag by the
  peer group it stands out from — the condition bin, the peer band (median and
  middle 50%), and where the row's own value sits. The conditional detector's
  evidence was extended with that peer-band context. The report renders these as
  a per-column σ chart and a peer-group strip, so a "multivariate outlier" is
  actually shown to be multivariate instead of collapsing to one univariate bar.
- **Synthesized verdict headline** (`metadata["verdict"]`): one plain-language
  sentence leading with the strongest reframing — a two-population split when
  present, otherwise the row-review count with a concrete example — surfaced as
  the report's hero.
- **Redesigned HTML report.** A refraction-themed design system (verdict-led
  hero, dataset stat strip, severity-ruled findings with confidence meters,
  collapsible deep sections, self-contained system-font typography) and an
  Agreement filter (All / 2+ / 3+ / 4+ checks) on the review table via a small
  amount of progressive-enhancement inline JavaScript — the file stays a single
  self-contained document and the rows are server-rendered, so it degrades
  cleanly with JavaScript disabled.
- **Distribution-shape diagnostics** (`anomaly_distribution_shape` evidence):
  per-column histogram and box summary, plus a robust two-population (regime
  split) detector that reports "looks like two populations" instead of
  mislabelling a bimodal column's upper cluster as tail outliers.
- **Inline-SVG charts in the HTML report** (no JavaScript, fully self-contained):
  per-column histograms with box strips and flagged values marked, a scatter of
  the most relevant numeric pair with flagged rows highlighted, per-row "why"
  bars, and a flagged-rows table with the unusual cells highlighted.
- Finding *summaries* now carry only counts and rates — never raw cell values —
  so the AI-assisted investigator can forward them to an LLM without leaking
  data; exact values stay in evidence and the locally-rendered charts. The
  investigator prompt also forbids speculating about columns or relationships no
  tool surfaced.
- **Excel input support** (`.xlsx`, `.xlsm`, `.xls`) for file, list, mapping, and
  directory loading. The Excel engine is an optional extra
  (`pip install "prism-eda[excel]"`); loading an Excel file without it raises a
  clear `DataLoadError`, so CSV/Parquet users need no extra dependency. The first
  sheet is read by default; choose another with
  `read_options={"excel": {"sheet_name": ...}}`.
- **Optional AI-assisted investigation** (`prism_eda.assisted_analysis`, behind
  the `ai-gemini` extra): an LLM plans and explains an analysis by calling only
  Prism's deterministic tools. The model never sees raw data, never runs code,
  and every reported finding is dropped unless it cites real evidence. Returns
  the standard `AnalysisResult`.
  - Provider-neutral `LLMProvider` interface; `GeminiProvider` over the
    `google-genai` SDK using a portable prompted-JSON protocol that works with
    both Gemma and Gemini models (default `gemma-4-31b-it`).
  - `FakeProvider` for deterministic, offline tests and documentation examples.
  - Deterministic tool registry (`list_tables`, `describe_table`,
    `profile_dataset`, `discover_schema`, `detect_anomalies`,
    `assess_classification`) returning compact, privacy-filtered summaries.
  - LangGraph flow: intake → bounded agent/tool loop → evidence-citation
    validation → synthesis, with `insufficient_evidence` and non-convergence
    fallback handling.
  - `PrivacyPolicy` now governs the dataset overview/schema description sent to a
    provider; raw cell values are withheld by default and HMAC/API keys never
    leave memory.
  - Report footer shows AI provenance (provider, model, tool-call count).
  - `GeminiProvider` retries transient API errors (429/5xx/timeouts) with
    exponential backoff and otherwise raises a clean `ProviderError` instead of a
    raw SDK traceback. Excel "no default style" reader warnings are suppressed.
- Usage documentation for the AI-assisted layer and privacy controls.
- Initial `prism_eda` package and session-based public API.
- DataFrame, CSV, Parquet, multi-table mapping, and directory loading.
- Deterministic dataset fingerprints and baseline table/column catalogs.
- Evidence-linked findings and declarative transformation recommendations.
- Self-contained Jinja2 HTML reports and machine-readable JSON exports.
- Framework-neutral progress and lifecycle events.
- Minimal single-column and composite candidate-key discovery.
- Typed, name-aware candidate foreign-key relationships with orphan analysis.
- Structured report artifacts and a self-contained candidate schema graph.
- Layered ER diagram rendering with table cards, inferred PK/FK roles, routed
  relationships, confidence badges, and one/many cardinality marks.
- Deterministic anomaly-detection diagnostics with univariate, multivariate,
  conditional, rare-category, and optional label-summary evidence.
- Isolation Forest, Local Outlier Factor, detector-agreement, and seed-stability
  anomaly evidence with optional expected-contamination review sizing.
- Deterministic classification diagnostics with target balance, association,
  missingness-by-class, high-cardinality, conflicting-label, and leakage
  evidence.
- Leakage-screened classification probe diagnostics with fold-local
  preprocessing, cross-validated separability metrics, and hard-example review
  candidates.
- Generic metric-table artifacts in HTML reports.
- Detailed implementation plan and roadmap handoff documentation.
- Identifier-like classification features are now flagged for exclusion instead
  of being mislabeled as generic high-cardinality risks.
- Findings are now ordered by severity (`critical` first) across every recipe so
  reports lead with what blocks a decision.
- Decision-first summaries for classification ("not ready to model …") and
  anomaly detection (top candidate signal) instead of a raw finding count.
- `critical` finding severity and report badge for confirmed-style leakage.
- Privacy `PrivacyPolicy`/`ColumnPolicy` controls are now tested.

### Fixed

- Target-leakage detection no longer misses near-perfect value rules on
  imbalanced targets. The screen previously required an accuracy above
  `majority_rate + 0.15`, which exceeds 1.0 for imbalanced data and made the
  most common leakage case undetectable (`deterministic_leakage_screen_v2`).
- High-cardinality risk is no longer reported for ordinary numeric columns; only
  genuine categorical/text columns can carry encoding-cardinality risk.
- Univariate anomaly tails only become findings when a value is genuinely
  extreme or the tail is heavy, instead of flagging the ordinary tail every
  numeric column has.
- Conditional-anomaly findings are capped to the strongest pairs rather than
  emitting one per ordered feature combination.
- One-to-one relationship candidates now require real key-name agreement, so
  coincidental ID-range overlap between unrelated unique columns is suppressed.
- Relationship finding titles now name the participating tables and columns.
- Fixed lint and type errors in the privacy module.
- Spurious one-to-many relationship candidates driven purely by ID-range overlap
  are now suppressed when they lack name similarity and adequate parent coverage.
