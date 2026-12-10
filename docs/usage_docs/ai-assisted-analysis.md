# AI-assisted investigation

The recipes in the rest of this guide are fully deterministic — you choose which
one to run. The **assisted layer** adds an optional LLM "investigator" that
decides *which deterministic tools to run* to reach a goal you state in plain
terms, then writes up the findings.

The crucial design point: **the model never sees your raw data and never runs
code.** It can only call Prism's registered, deterministic tools (the same
recipes documented elsewhere), and every finding it reports is **dropped unless
it cites real evidence** those tools produced. The AI plans and explains; it never
invents numbers.

> This is an optional extra. Install it with `pip install "prism-eda[ai-gemini]"`.
> The deterministic core never imports any LLM library.

## Install

```bash
pip install "prism-eda[ai-gemini]"
```

This adds LangGraph (the orchestration state machine) and the Google
`google-genai` SDK. Get a Google AI Studio API key and expose it:

```bash
export GEMINI_API_KEY="your-key"
```

## A first investigation

```python
import prism_eda as pe
from prism_eda.assisted_analysis import Investigator, GeminiProvider
from examples.sample_data import load_sample

dataset = pe.load(load_sample())

investigator = Investigator(dataset, provider=GeminiProvider.from_env())
session = investigator.start(
    goal="classification",
    context={"target": "churned", "domain_notes": "Monthly subscriptions."},
)
result = session.run()

print(result.status)
print(result.summary)
for finding in result.findings:
    print(f"[{finding.severity}] {finding.title} — cites {finding.evidence_ids}")

result.to_html("investigation.html")
```

`result` is the **same `AnalysisResult`** the deterministic recipes return — so
`status`, `findings`, `evidence`, `to_html()`, and `to_json()` all work exactly as
in [Results & evidence](results-and-evidence.md). The report footer shows it was
produced by the AI engine, with the provider and model.

## What it produces (reproducible example)

Because real LLM output varies run to run, the example below uses the built-in
**`FakeProvider`** — a deterministic, offline stand-in that drives the very same
flow with no network or API key. It's what powers the test suite, and it's the
best way to see the shape of a result:

```python
import prism_eda as pe
from prism_eda.assisted_analysis import Investigator, FakeProvider
from examples.sample_data import load_sample

dataset = pe.load(load_sample())
result = Investigator(dataset, provider=FakeProvider()).start(
    goal="classification", context={"target": "churned"}
).run()

print(result.status)
print(result.summary)
for f in result.findings:
    print(f"[{f.severity}] {f.title}  cites={list(f.evidence_ids)}")
print(result.metadata)
```

```text
completed
customers.churned: not ready to model. Top issue — Potential target leakage: exit_survey_sent. 4 prioritized finding(s) (1 critical, 1 high, 2 medium).
[critical] Potential target leakage: exit_survey_sent  cites=['ev_0b5b3e6d53fc6712']
[high] Identifier-like feature: customer_id  cites=['ev_e8b87a561ecfdf7f']
[medium] Weak classification separability in customers  cites=['ev_501376985e1008f1']
[medium] Probe hard examples in customers  cites=['ev_bc6a7fdd2276077c']
{'engine': 'assisted', 'provider': 'fake', 'model': 'fake-deterministic', 'tool_calls': 1, 'uncited_findings_dropped': 0, 'converged': True}
```

Notice `tool_calls` and `uncited_findings_dropped` in the metadata — the layer
records how many tools the model ran and how many proposed findings it threw away
for failing citation validation.

## How it works

```text
  intake ──▶ agent step ──▶ (tool call?) ──▶ run deterministic tool ──┐
                 ▲                                                     │
                 └──────────────── loop, banking evidence ◀───────────┘
                 │
            (finish?) ──▶ validate citations ──▶ synthesize AnalysisResult
```

1. **Intake** announces the run and gathers a privacy-safe dataset overview.
2. **Agent step** asks the provider for its next decision. If it asks to call a
   tool, Prism runs that *deterministic* tool, banks the evidence it produced, and
   loops. The loop is bounded by `max_steps`.
3. When the model decides to finish, **citation validation** keeps only the
   findings that cite evidence IDs which actually exist; the rest are dropped.
4. **Synthesis** assembles the standard `AnalysisResult`.
5. **Interpretation** — a grounded value-add pass runs over the gathered evidence
   (see below).

### The interpretation layer (what the AI adds over the stats)

Statistics already own detection, magnitude, and confidence — restating them is
where an LLM adds nothing. So after the evidence is gathered, a separate
interpretation pass asks the model for the judgment a number can't give, as small
focused prompts reasoned in prose:

- **Semantic column reads** — what each column most likely means, its likely unit,
  and any data-quality caveat.
- **Relationship naming** (schema-discovery goal) — each inferred foreign key
  described in plain business terms, e.g. *orders → customers: "Each order is
  placed by exactly one customer."* Only the highest-confidence candidates are
  named, so a hub-heavy schema with hundreds of candidates stays readable.
- **A root-cause narrative** — what the findings mean *together* and the most
  likely cause or action.
- **Prioritized next steps** — concrete follow-up analyses.

Each is grounded only in the gathered evidence plus privacy-gated column
aggregates, and may **abstain** rather than fabricate (a column read that names a
column that was never disclosed is dropped). The result renders as a distinct
"AI interpretation" panel. By default the model sees column *aggregates* only;
set `PrivacyPolicy(allow_raw_values=True)` to also share category labels / value
samples for stronger semantic inference. A provider that doesn't implement the
`respond()` text endpoint simply yields no interpretation layer.

The orchestration is a [LangGraph](https://langchain-ai.github.io/langgraph/)
state machine; you don't interact with it directly.

### The tools the model may call

The model's entire action space is this fixed registry — nothing else is
possible:

| Tool | Wraps |
|------|-------|
| `list_tables` | Catalog overview (table names, shapes, columns) |
| `describe_table` | Column types, roles, missingness for one table |
| `profile_dataset` | [`profile()`](profile.md) |
| `discover_schema` | [`discover_schema()`](schema-discovery.md) |
| `detect_anomalies` | [`anomaly_detection()`](anomaly-detection.md) |
| `assess_classification` | [`classification()`](classification.md) |

Each tool returns a **compact, aggregate summary** (never raw rows) for the model
to reason over, plus the citable evidence it generated.

## Goals

`start(goal=...)` accepts the same goals as the deterministic recipes —
`"profile"`, `"schema_discovery"`, `"anomaly_detection"`, `"classification"` — and
their aliases. Provide task details through `context` (see
[Context & configuration](context-and-config.md)):

```python
investigator.start(
    goal="anomaly_detection",
    context={"target": "label", "domain_notes": "Card transactions; review fraud."},
)
```

## Configuration

```python
Investigator(
    dataset,
    provider=GeminiProvider.from_env(),
    privacy=None,        # PrivacyPolicy; see the privacy guide
    callbacks=[...],     # event observers, as in events-and-progress.md
    max_steps=8,         # max tool calls before the run must conclude
)
```

### Choosing a model

`GeminiProvider` defaults to a small, fast Gemma model (generous rate limits, good
for iteration). Override it, or use a larger Gemini model for harder reasoning:

```python
GeminiProvider.from_env(model="gemma-4-31b-it")     # default: small & fast
GeminiProvider.from_env(model="gemini-2.5-flash")   # larger, stronger reasoning
GeminiProvider.from_env(temperature=0.0)            # steadier tool use
```

To see which model ids your key can access:

```python
print(GeminiProvider.from_env().available_models())
```

### Reliability

Transient API failures (HTTP 429/500/503, timeouts) are retried automatically
with exponential backoff (`max_retries=3`, `retry_backoff=2.0` by default). If the
provider still can't respond, Prism raises a clear `ProviderError` (importable
from `prism_eda.assisted_analysis`) telling you to retry or switch models — rather
than surfacing a raw SDK traceback. A persistent 500 usually means the model is
momentarily overloaded; retrying or moving to `gemini-2.5-flash` typically clears
it.

```python
GeminiProvider.from_env(model="gemma-4-31b-it", max_retries=5, retry_backoff=3.0)
```

Prism talks to the model through a portable **prompted-JSON protocol** rather than
native function-calling, so small open models like Gemma — which don't reliably
support function-calling — work just as well as Gemini models.

## Guarantees

The assisted layer keeps the same trust contract as the rest of Prism:

- **No raw data leaves your machine by default.** Tools send aggregate summaries
  and (per your [privacy policy](privacy.md)) column names — never cell values.
- **The model cannot run code.** Its only actions are the registered tools above.
- **Every finding is evidence-backed.** Uncited or fabricated claims are dropped
  before they reach the result; the count is recorded in `metadata`.
- **"I don't know" is a valid answer.** If the evidence supports nothing, the
  result status is `insufficient_evidence` rather than a forced conclusion.
- **It degrades gracefully.** If the model can't converge within `max_steps`, the
  run falls back to the deterministic findings it already gathered and flags this
  with a warning.
- **Determinism where it counts.** The evidence and recipe results are
  deterministic; only the model's narration varies between runs.

## Ollama: configure the endpoint once

Install the optional local-provider extra (no Google SDK required):

```bash
pip install 'prism-eda[ai-ollama]'
```

Use an already-running Ollama server and an already-installed model. Replace the
model name below with one available on your server:

```python
import prism_eda as pe
from prism_eda.assisted_analysis import Investigator, OllamaProvider

provider = OllamaProvider(
    endpoint="http://localhost:11434",
    model="your-installed-model",
    timeout=120,
    max_output_tokens=2048,
)
investigator = Investigator(pe.load("data.csv"), provider=provider)
session = investigator.start("profile")
result = session.run()
result.to_html("investigation.html")

# Subsequent sessions on this investigator use the same endpoint and model.
next_session = investigator.start("schema_discovery")
```

`endpoint` is the HTTP(S) server base URL, optionally with a reverse-proxy path
prefix, without `/api/chat` or `/v1`. No process-global session configuration is
changed. Separate investigators can use different endpoints and models. Setting
up a provider makes no network call. Only running an investigation sends requests.
The library does not start Ollama, pull models, or fall back to a cloud provider.

Alternatively, set `OLLAMA_HOST` and `OLLAMA_MODEL` and use
`OllamaProvider.from_env()`. Explicit `endpoint=` and `model=` override those
variables. `OLLAMA_HOST` accepts a bare `localhost:11434`; the constructor requires
an explicit HTTP(S) URL. A model must always be supplied; there is no automatic
model selection. The default endpoint is `http://localhost:11434`.

The adapter uses Ollama's native non-streaming `/api/chat` endpoint: JSON mode
for investigation decisions, free text for the optional interpretation pass.
Both use privacy-filtered aggregate context and evidence validation. Findings
involving excluded, aliased or redacted columns are omitted from model-facing
recipe/interpretation prose; recipe summaries become generic when any column is
restricted. Full original findings and evidence remain in the local result.
Column descriptions continue to use the configured aliases/redaction.
A remote endpoint receives that context on the configured server; local hosting
does not change the privacy policy. Raw rows and annotation media are not sent.
User-supplied goals and domain notes are included, so do not put secrets in them.

Requests have a per-attempt socket timeout (120 seconds by default), a 4 MiB
response cap and at most two retries on connection failures, timeouts or transient
HTTP errors. `max_retries=0` disables retries. Invalid/empty responses and permanent
HTTP errors fail with `ProviderError`; model reply/error bodies and the endpoint
are excluded from its message. Interpretation failure still degrades to no AI
interpretation, as with other providers. No retries occur for malformed model
decisions. Local models must follow the prompted JSON protocol reliably; model
quality and speed vary, and no specific model's accuracy is guaranteed.

`temperature`, `max_output_tokens`, `timeout`, `max_retries`, `retry_backoff`, and
`keep_alive` can be configured on the provider. `keep_alive="5m"` follows Ollama's
usual retention window; `keep_alive=0` requests unloading after each response,
which saves idle RAM but may increase latency across tool calls. Redirects and
environment proxies are disabled; contact the intended HTTP(S) endpoint directly.
Authenticated gateways and the OpenAI-compatible Ollama API are not implemented.

See the [official Ollama chat API](https://docs.ollama.com/api/chat) for the wire
contract. Tests use mocked HTTP responses, including failure cases and complete
investigation sessions; running a real model is not part of the automated suite.

## Bringing your own provider

`GeminiProvider`, `OllamaProvider`, and `FakeProvider` implement a tiny `LLMProvider`
interface — given a `DecisionRequest`, return a `ProviderDecision`. To support a
different backend, implement that one method:

```python
from prism_eda.assisted_analysis import LLMProvider, ProviderDecision

class MyProvider(LLMProvider):
    name = "my-llm"
    model = "my-model"

    def decide(self, request) -> ProviderDecision:
        ...  # call your LLM, return the next ProviderDecision
```

Everything upstream — the graph, tools, validation, reporting — is unchanged.

## Privacy

What reaches the provider is governed by a `PrivacyPolicy`. See the dedicated
[privacy guide](privacy.md) for the controls (allow / redact / alias / exclude),
the defaults, and how to keep sensitive columns out of model context.
