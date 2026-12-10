# Prism EDA Agent Handoff

This file is the shortest path for another engineering agent to continue the
project safely. Read it before changing public behavior, then follow the linked
documents for detail.

## Project intent

Prism EDA is a Python-first, task-aware exploratory data analysis library. Its
central rule is that deterministic local tools produce evidence; optional AI may
later plan and explain analysis, but it does not invent numeric truth.

## Current implementation

- Distribution: `prism-eda`
- Import package: `prism_eda`
- Supported Python: 3.10+
- Deep exploration (`pe.explore`) over DataFrames, ClickHouse and Postgres:
  per-table profile pushed down to the database, value-based relationship
  discovery (including within one table), link networks, HTML and PDF reports
- Implemented recipes: baseline profile, schema discovery, anomaly detection,
  classification, regression, time series, clustering, image dataset profile
- Optional AI-assisted investigation via the `ai-gemini` and `ai-ollama` extras
  (`prism_eda.assisted_analysis`): an LLM plans over the deterministic tools only
- All eight prism-rays on the README roadmap now ship
- `prism_eda.features`: a feature-engineering planner (batch path). Modular
  feature functions, traced rather than parsed, executed with shared physical
  artifacts, verified against an unoptimised oracle on every build

See [implementation status](docs/implementation-status.md) for the exact ledger.

## Commands

```bash
source .venv/bin/activate
pip install -e '.[test,dev]'
ruff check .
ruff format --check .
mypy src/prism_eda
pytest --cov=prism_eda --cov-report=term-missing
python -m build
```

## Architectural invariants

1. Public analysis never mutates caller DataFrames.
2. Analysis writes no files until an explicit export method is called.
3. Findings cite stable evidence IDs.
4. Severity and confidence are separate fields.
5. Sampling is deterministic, recorded, and visible in reports.
6. Low evidence may produce `insufficient_evidence` or
   `no_meaningful_structure`; do not force a conclusion.
7. Optional metric failures are recorded and analysis continues. Foundational
   loading, catalog, or required-stage failures abort the run.
8. Core code does not import Plotly, LangChain, LangGraph, or model-provider SDKs.
9. Reports remain useful without JavaScript, CDNs, or optional visualization
   packages.
10. Inferred keys, anomalies, and relationships are candidates until confirmed by
    the user or domain constraints.

## Source invariants

Every `Source` must hold these, and a change that breaks one is a bug even if
every test still passes:

1. **Read-only.** No statement that creates, alters or writes.
2. **Bounded.** Every query has a time limit; every answer has a size cap.
3. **One connection per question**, closed straight after. Nothing is held
   across a long step.
4. **Comparable.** Canonical values and the sampling hash are identical on
   every backend. `tests/test_sources.py` pins them and
   `tests/test_database_sources.py` checks parity with `FrameSource` on live
   servers (set `PRISM_TEST_CLICKHOUSE_URL` / `PRISM_TEST_POSTGRES_DSN`). If
   you change `normalise_value` or `value_hash`, change every SQL dialect in
   the same commit and run the parity tests.
5. **An estimate is labelled.** A distinct count or quantile the database
   estimated is marked as such; full-table and sample-based evidence carry
   different `basis` metadata.

## Module ownership

- `api.py`: top-level convenience functions only; delegate to `Dataset`.
- `dataset.py`: session object and recipe dispatch.
- `image_dataset.py`: sibling session for image folders — path discovery, and
  the label/split inferred from the directory layout. A directory of images is
  not a table collection, so it does not go through `catalog/`.
- `annotations/formats/`: explicit image interchange adapters (COCO, YOLO,
  CVAT). Imports validate then commit once; exports retain a portable native
  sidecar and report conversion loss. Never silently flatten tracks or masks.
- `catalog/`: loading, fingerprints, column catalog, keys, and relationships.
- `sources/`: where `explore()` reads from. `base.py` is the contract every
  source implements, plus the two functions that make values comparable across
  backends (`normalise_value`, `value_hash`). `frames.py` is both the pandas
  source and the reference behaviour the SQL sources are tested against;
  `clickhouse.py` and `postgres.py` push each question down as SQL. Drivers are
  imported inside the methods that connect, never at module import.
- `exploration/`: the `explore()` recipe. `engine.py` orchestrates and owns
  checkpoints and result assembly; `tables.py` profiles one table (full-table
  statistics from the source, everything else from a row sample);
  `relationships.py` finds columns that share identifiers; `network.py`
  profiles links between records; `hints.py` holds the sections that need a
  caller's knowledge; `checkpoint.py` turns run state into JSON and back. It
  reuses `analysis/quality_checks.py`, `distributions.py` and `associations.py`
  on the row sample rather than reimplementing them.
- `analysis/`: task recipes that turn deterministic computations into evidence,
  findings, artifacts, warnings, and statuses. The baseline profile is split by
  question: `quality_checks.py` (is anything *wrong*?), `distributions.py` (what
  shape is each column?), `associations.py` (how do columns relate, and what is
  missing together?), with `profile.py` orchestrating. `_limits.py` holds the
  per-detail caps; `_numeric.py` holds binning/modality shared with `anomaly.py`.
  Regression is split the same way: `regression_target.py` (what shape is the
  thing being predicted?), `regression_signal.py` (what carries signal, and what
  is leaking or merely duplicated?), `regression_probe.py` (what happens when a
  model is actually fitted?), with `regression.py` orchestrating and
  `_regression.py` holding the shared sampling, table resolution, and feature
  selection every stage must agree on. Time series follows the same split:
  `timeseries_index.py` (is the time axis trustworthy?),
  `timeseries_structure.py` (what shape does the series have?),
  `timeseries_events.py` (what happened along the way?), with `timeseries.py`
  orchestrating and `_timeseries.py` holding frequency inference and the
  raw-versus-regularized distinction described below.
  `feature_importance.py` is shared by the regression *and* classification
  recipes: it never selects features, it takes the groups the calling recipe
  already screened, so the columns a tree ranks are provably the columns that
  recipe's linear probe trained on. Clustering likewise:
  `clustering_readiness.py` (is this even clusterable?),
  `clustering_search.py` (what structure is there, and does it reproduce?),
  `clustering_segments.py` (what are the groups?), with `clustering.py`
  orchestrating the gate described below and `_clustering.py` holding feature
  admission and the matrix build.
- `features/`: the feature planner. A second pillar alongside the analysis
  recipes rather than a ninth prism-ray, because it produces engineered data as
  well as an account of it, and so follows `Dataset.compare()` in returning its
  own result type instead of an `AnalysisResult`. Split by stage: `algebra.py`
  (what an author writes), `ir.py` (the immutable nodes and the structural hash
  that makes common-subexpression elimination automatic), `tracing.py` (running
  a feature function with symbolic proxies to record it, never parsing its
  source), `featureset.py` (the session and declaration order), `planner`-side
  execution in `executors/` (`reference.py` is the slow oracle,
  `pandas_exec.py` the vectorised one), `verify.py` (planner soundness and
  migration fidelity, deliberately separate claims), `contract.py`,
  `diagnostics.py`, and `results.py`. The core never imports it.
- `annotations/`: experimental local robotics annotation engine and browser
  editor, explicitly imported and independent of core EDA. `models.py` defines
  versioned records; `project.py` validates graph edits; `store.py` owns atomic
  persistence/history; `server.py` serves loopback assets; `lerobot.py` maps
  recorded episodes without inventing controls. Media stays read-only. Source
  clocks, display coordinates, label provenance, and lossy export boundaries
  must remain explicit. See `docs/usage_docs/annotations.md` for current limits.
- `evidence/`: provider-neutral evidence and finding contracts.
- `artifacts.py`: structured report artifacts such as schema graphs.
- `reporting/pdf.py` and `pdf_charts.py`: the PDF renderer (the `pdf` extra).
  Imported only when a PDF is asked for. `build_story()` returns the flowables
  before layout and is what tests inspect: fonts are embedded as subsets, so
  text in a finished PDF cannot be found by a byte search. `_columns.py` holds
  the one-cell column summaries the HTML and PDF reports share.
- `reporting/`: the shared self-contained renderer. `sections.py` owns which
  sections a report has, in what order — the navigation, the anchors, and the
  numbering all read from that one list, so they cannot drift apart. Add a
  section there and in the template together, and `tests/test_report_sections.py`
  will hold the two in agreement.
- `transformations/`: declarative recommendations; no automatic mutation.
- `branding.py`: who a report says it is from. One `Branding` value feeds every
  template through the `_brand_head.html` / `_brand_mast.html` partials, and
  every render/export method takes `branding=`. Never write the product name
  into a template, a finding, an evidence description, a warning, or a summary:
  `tests/test_branding.py` renders every report with `branding=False` and fails
  on the word in any casing, and checks each result's JSON the same way.
- `_compat.py`: backports for the oldest supported Python (3.10). Import
  `StrEnum` from here, never from `enum`.
- `results.py`: stable result object and explicit exports.
- `privacy/`: allow/redact/alias/exclude controls for AI-assisted payloads.
- `assisted_analysis/`: optional LLM layer (providers, deterministic tool
  registry, LangGraph flow, investigator). Depends on the core one-way; the core
  never imports it. Lives behind the `ai-gemini` or `ai-ollama` extras.

## Documentation discipline

Every feature change must update documentation in the same change:

- User-visible behavior: update `README.md` or a focused guide in `docs/`.
- Public API or ownership boundary: update `docs/public-api-and-architecture.md`.
- Completed/planned scope: update `docs/implementation-status.md`.
- Algorithm, thresholds, assumptions, or limitations: update the relevant feature
  guide.
- Release-facing behavior: update `CHANGELOG.md`.

Do not postpone documentation into a future cleanup task.

## Testing expectations

- Add synthetic fixtures with known pathologies or relationships.
- Assert evidence lineage, not only prose.
- Test non-mutation and deterministic behavior where applicable.
- Test JSON and HTML output when adding a new artifact or result field.
- A new report template goes in `GOALS` in `tests/test_branding.py`.
- Run visual QA in a browser for report layout changes, including a mobile width.
- For PDF layout changes, render a report and look at the pages
  (`pdftoppm -r 60 -png report.pdf pages/p`); the tests check content, not
  layout.
- Build the wheel and confirm packaged templates/assets are included.

## A detector that never stays quiet is not a detector

Several standard diagnostics report *something* on every dataset. Any new check
must be tested against clean, well-specified data and produce nothing. Three
guards in the regression recipe exist only for this reason, and the reasoning
generalizes:

- Cook's `4/n` is a screening convention that flags a few percent of rows in any
  fit. Review rows therefore require decisive influence, not merely clearing it.
- Equal-width bins always leave thin bins in a bell curve's tails, so a
  weak-support gap requires real mass on *both* sides.
- Absolute error scales with target magnitude, and a grouping column that
  predicts the target shrinks within-group spread. Subgroup error is therefore
  scaled by each group's own spread *and* compared against sibling levels rather
  than the overall rate.

Name-matching heuristics need the same care: a substring test makes a target
called `y` "leak" into `x1_copy`, so name evidence comes from whole tokens of at
least three characters.

Exploration needed three:

- Small integers overlap by coincidence: a serial `id` is "contained" in every
  other serial, and a `duration_ms` fits inside any id range. Short all-digit
  values are therefore held to stricter evidence (a unique target, 90%
  coverage, never serial against serial) and are never promoted above
  `possible` on values alone. A shared word root in the names lifts a pair to
  `likely`; that is the only use of names in relationship discovery. Do not
  loosen this to make a known foreign key show up: `examples/bank_data.py`
  carries an `audit_log.id` that must stay unreported.
- A quiet timeline has empty periods everywhere. A gap is reported only in a
  dense series (20 or more periods, a typical period of 20 or more rows), for
  three or more consecutive empty periods with a busy period on both sides.
- "Numbers stored as text" is a defect for a measure and a non-event for an
  account number, where text is what keeps the leading zeros. The check is
  suppressed for identifier-like columns. A "tables that stop earlier than the
  rest" finding was removed for the same reason: it fired on every dimension
  table whose date column is an attribute (an opening date), not an event.

The time-series recipe needed four guards for the same reason:

- Binary segmentation chops a smooth trend into a staircase of "level shifts",
  so change points are found on a **Theil–Sen** detrended series (least squares
  is dragged by the very steps and spikes being looked for) and a shift must
  move the level by more than the series' own noise.
- A MAD-scaled z on a robust STL remainder is inflated by a factor that varies
  with the fit, so outliers use an interquartile fence instead.
- Interpolated periods and the neighbourhood of a change point are excluded from
  outlier scoring; both manufacture spikes that are pure artifact.
- Above a 2% flag rate the series has a changing spread rather than outliers, so
  the list is suppressed and the rate reported.

## Feature importance measures its own noise floor

A tree ranks whatever it is handed, so an importance chart is another output
that looks equally convincing computed from noise. Two gates stand in front of
it, and neither is a threshold someone picked:

- The forest must beat a dummy baseline on held-out rows before *any* importance
  is reported. Below that there is no section and a warning says why. A ranking
  read off a model that cannot predict is an ordering of noise.
- "Beat noise" is calibrated by three sentinel columns — gaussian, uniform, and
  a shuffled copy of the widest real feature — handed to the same fit. The floor
  is the best any of them reached **plus its own run-to-run spread**, and a
  feature clears it only when its own worst repeat still beats that. The spread
  belongs on both sides: a bare mean of three draws is itself noisy, and without
  it a random three-level categorical cleared the floor about as often as not.

The first gate's margin is not a constant for classifiers. Balanced accuracy on
a hundred held-out rows moves by several points from sampling alone, so a fixed
0.02 over the baseline let a coin-flip label through on about half of all seeds.
The margin must also exceed 2.5 standard errors of balanced accuracy under the
null that predictions are unrelated to the label (`_skill_margin`). The null,
not the observed recalls, so a separable target with three minority rows in the
hold-out is not refused for having few of them.

Two measures, not one, and for a reason. Impurity importance is inflated for
high-cardinality columns; permutation on held-out rows is not. Reporting only
impurity ranks a random reference code above a real driver. What the two cannot
do is separate a decoy from a real driver masked by a stronger feature — both
land at a similar multiple of the sentinels' impurity — so that finding reports
the *measurement* (high in sample, beaten by noise out of it) and names masking
as a possible cause rather than asserting cardinality.

Three related rules. Share of importance is not a soft-leak detector: on the
clean `y = 2*x1 + 3*x2` frame the coefficients alone give x1 four times x2's
importance, and a share-based rule fired on it — the suite's clean-data test
caught that. The claim is measured instead, by refitting the forest on the top
feature alone and asking whether it recovers nearly all of the full model. And
permutation splits credit between correlated columns, so a column with a
near-interchangeable partner never reaches the drop list. Importance is rounded
before banking (`_stable`) for the same reason the clustering metrics are.

## Clustering gates its own most persuasive output

A segment profile — sizes, distinguishing features, example rows, a scatter of
coloured blobs — looks exactly as convincing computed from uniform noise as from
real groups, and k-means will never refuse. So `clustering.py` produces one only
when two independent checks agree: the data shows cluster tendency against
uniform points in its own bounding box, **and** a partition reproduces on
resampled subsamples. Otherwise the run ends in `NO_MEANINGFUL_STRUCTURE` with
no segments and no embedding. Do not relax that gate to make a report look
fuller; the empty result is the feature.

Two related rules. Categorical columns never enter the distance — one-hot
Euclidean asserts every pair of categories is equally far apart — and are used to
describe the groups afterwards instead. And no output claims a best k;
`candidate_k` is labelled a candidate everywhere it appears.

Clustering metrics are rounded to 12 significant digits before being banked
(`_clustering.stable`). scikit-learn's k-means reduces in parallel, so identical
labels can yield an inertia differing in the last bit, which would otherwise
produce a new evidence ID on every run.

## Two representations of a time series, and they are not interchangeable

The raw rows are what the data contains — duplicated timestamps, absent periods,
uneven spacing. The regular grid is a reconstruction. **Every hygiene claim runs
on the raw rows**, because those are exact statements about defects and a
duplicate that has already been collapsed cannot be counted. Decomposition,
autocorrelation, and stationarity can only run on the grid, so they are computed
on the reconstruction and every result derived from it is disclosed as such via
a `SamplingRecord` plus an on-page warning. Do not quietly move a hygiene check
onto the grid.

## Important limitations

- Pandas is the only in-memory backend. `explore()` reads ClickHouse and
  Postgres in place; every other recipe needs the data loaded.
- `explore()` compares single columns only (no composite keys), follows links
  in the origin → destination direction only, and can miss a relationship that
  covers well under 2% of a column's values, because screening looks up 256
  values per column.
- Canonical matching lower-cases ASCII only: that is the one behaviour
  ClickHouse, Postgres and Python can be made to share.
- Postgres distinct counts above five million rows are the planner's
  `n_distinct` and need a recent `ANALYZE`; exact quantiles and distinct pair
  counts are not computed above that size.
- Exact connected groups are computed up to a million rows; above that they are
  estimated by walking from sampled records.
- The PDF has a full layout for exploration and the baseline profile only; other
  recipes get summary, findings and column statistics. Text is DejaVu Sans, so
  scripts outside Latin, Greek and Cyrillic render as boxes in the PDF.
- Profile data-quality checks scan every row and never sample; correlations,
  scatters, and distribution fitting sample above the `detail` budget and record
  it. Do not quietly extend sampling to the quality checks: those are exact
  claims about defects.
- Distribution fitting reports a KS *distance*, never a p-value, because the
  parameters are estimated from the same data. Continuous families are chosen by
  AIC so a more flexible family cannot win on flexibility alone.
- CSV inputs are currently loaded eagerly; chunked execution is still planned.
- Schema discovery considers at most 12 likely columns per table and key width is
  capped at three.
- Non-string column names are profiled but skipped by schema discovery with a
  warning.
- Automated functional-dependency discovery is not implemented. Schema
  discovery still skips relationships within one table; `explore()` is the
  recipe that finds them.
- Persistent AI sessions are not implemented.
- Image profiling reads pixels only through Pillow: no deep embeddings, so
  near-duplicates are perceptual-hash candidates and semantic duplicates (the
  same object photographed twice) are not detected.
- Image labels and splits are inferred from directory names only; annotation
  files (COCO/YOLO/CSV manifests) are not read.
- Image evidence is not exposed to the assisted-analysis tool registry, and
  thumbnails live in artifacts rather than evidence. Keep it that way: raw
  pixels must never reach a model provider.
- Regression probes are Ridge and Huber only. A weak probe means a *linear*
  model finds little, not that the target is unlearnable.
- Feature importance uses a random forest and one deterministic hold-out split,
  not cross-validation, because permutation cost scales with rows, features, and
  repeats together. It describes that forest on those rows.
- The forest is required by the choice to report impurity alongside permutation:
  `HistGradientBoosting` exposes no `feature_importances_`. Do not swap it
  without dropping that half of the finding.
- The impurity-bias finding only fires when the real signal is weak enough for a
  wide column to reach the top of the impurity ranking. On a strong model
  impurity concentrates on the real drivers and the finding stays quiet, which
  is correct.
- Permutation splits credit between correlated features, so two interchangeable
  columns both score near zero. The drop list excludes them; nothing else
  compensates for it.
- Regression leverage and Cook's distance come from an OLS fit on the screened
  design, capped at 30 features, and inherit its assumptions.
- Regression censoring is inferred from repeated values, so a genuinely popular
  price point is indistinguishable from a cap without domain confirmation.
- Regression review rows carry actual/predicted values and per-row feature
  values. Those live in evidence for the local report only; the assisted-analysis
  layer sends the model just the recipe summary and finding text, never rows.
- Time-series frequency is the dominant *observed* spacing, not a declared
  schedule; a series that changes cadence is forced onto one grid.
- Panel structural analysis runs on the aggregate only. Per-entity decomposition
  is not implemented; coverage is reported per entity instead.
- Duplicate timestamps are averaged when the grid is built. That is right for a
  rate and arguably wrong for a count, which is why the duplicate finding asks
  for resolution at source rather than choosing silently.
- ADF and KPSS both lose power on short series, so a `stationary` verdict on a
  few dozen observations is weak evidence, not reassurance.
- Clustering searches with k-means only, so elongated, nested, or
  density-varying structure scores poorly and is still real. Other algorithms
  are suggested, never run.
- Clustering distance is numeric-only; categorical columns describe groups but
  never form them.
- The clustering embedding is a PCA projection offered as a visual aid, drawn as
  small multiples because past three groups no categorical palette keeps every
  pair distinguishable under colour-vision deficiency.

## Key documents

- [Product research brief](docs/product-research-brief.md)
- [Public API and architecture](docs/public-api-and-architecture.md)
- [Maintainer guide](docs/maintainer-guide.md)
- [Schema discovery guide](docs/schema-discovery.md)
- [Implementation status](docs/implementation-status.md)
