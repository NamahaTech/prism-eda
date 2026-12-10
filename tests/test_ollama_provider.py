"""Ollama wire contract and investigation integration, without running a server."""

import io
import json
from unittest.mock import Mock
from urllib.error import HTTPError, URLError

import pandas as pd
import pytest

pytest.importorskip("langgraph")

from prism_eda.assisted_analysis import Investigator, OllamaProvider, ProviderError
from prism_eda.assisted_analysis.providers.base import DecisionRequest
from prism_eda.privacy import ColumnPolicy, PrivacyPolicy


def response(text, **extra):
    return io.BytesIO(
        json.dumps({"message": {"content": text}, "done": True, **extra}).encode()
    )


def provider(monkeypatch, replies, **kwargs):
    opener = Mock()
    opener.open.side_effect = replies
    monkeypatch.setattr(
        "prism_eda.assisted_analysis.providers.ollama.build_opener",
        lambda *args: opener,
    )
    return OllamaProvider(model="installed-model", retry_backoff=0, **kwargs), opener


def test_native_chat_contract_and_text_mode(monkeypatch):
    p, transport = provider(
        monkeypatch,
        [
            response('{"action":"call_tool","tool":"list_tables","arguments":{}}'),
            response("Grounded explanation"),
        ],
        endpoint="http://local-model:11434/prefix/",
        timeout=8,
        keep_alive=0,
    )
    decision = p.decide(
        DecisionRequest(goal="profile", dataset_overview="safe", tools=())
    )
    assert decision.tool_calls[0].tool == "list_tables"
    assert p.respond("explain the evidence") == "Grounded explanation"
    requests = [c.args[0] for c in transport.open.call_args_list]
    assert all(
        r.full_url == "http://local-model:11434/prefix/api/chat" for r in requests
    )
    first, second = [json.loads(r.data) for r in requests]
    assert first["format"] == "json" and "format" not in second
    assert first["stream"] is False and first["keep_alive"] == 0
    assert first["options"] == {"temperature": 0.1, "num_predict": 2048}
    assert first["model"] == "installed-model"
    assert second["messages"] == [{"role": "user", "content": "explain the evidence"}]
    assert transport.open.call_args.kwargs["timeout"] == 8


def test_environment_and_no_construction_network(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "localhost:12345")
    monkeypatch.setenv("OLLAMA_MODEL", "my-local-model")
    p = OllamaProvider.from_env()
    assert p.endpoint == "http://localhost:12345" and p.model == "my-local-model"
    p = OllamaProvider.from_env(endpoint="https://my-server", model="other")
    assert p.endpoint == "https://my-server" and p.model == "other"
    monkeypatch.delenv("OLLAMA_MODEL")
    with pytest.raises(ValueError, match="installed Ollama model"):
        OllamaProvider.from_env()


@pytest.mark.parametrize(
    "endpoint",
    [
        "file:///tmp/model",
        "localhost:11434",
        "http://u:secret@host",
        "http://host?token=secret",
        "http://host/#fragment",
        "http://host:bad",
    ],
)
def test_invalid_endpoint(endpoint):
    with pytest.raises(ValueError):
        OllamaProvider(model="m", endpoint=endpoint)


@pytest.mark.parametrize(
    "code,attempts", [(404, 1), (401, 1), (302, 1), (503, 3), (429, 3)]
)
def test_http_failures_are_bounded_and_sanitized(monkeypatch, code, attempts):
    p, transport = provider(
        monkeypatch,
        [
            HTTPError(
                "http://secret", code, "private text", {}, io.BytesIO(b"private body")
            )
            for _ in range(3)
        ],
    )
    with pytest.raises(ProviderError, match=f"{attempts} attempt") as error:
        p.respond("private prompt")
    assert transport.open.call_count == attempts
    assert "private" not in str(error.value) and "secret" not in str(error.value)


def test_transient_recovery(monkeypatch):
    p, transport = provider(monkeypatch, [URLError("offline"), response("ok")])
    assert p.respond("hello") == "ok"
    assert transport.open.call_count == 2


@pytest.mark.parametrize(
    "raw",
    [
        b"not JSON",
        b"[]",
        b'{"error":"private text"}',
        b'{"done":false,"message":{"content":"partial"}}',
        b'{"done":true,"message":{"content":""}}',
        b"x" * (4 * 1024 * 1024 + 1),
    ],
)
def test_invalid_responses_do_not_retry(monkeypatch, raw):
    p, transport = provider(monkeypatch, [io.BytesIO(raw)])
    with pytest.raises(ProviderError):
        p.respond("hello")
    assert transport.open.call_count == 1


def test_bad_decision_and_truncated_generation(monkeypatch):
    p, _ = provider(
        monkeypatch,
        [response('{"action":"unknown"}'), response("partial", done_reason="length")],
    )
    with pytest.raises(ProviderError, match="invalid investigation decision"):
        p.decide(DecisionRequest(goal="profile", dataset_overview="", tools=()))
    with pytest.raises(ProviderError, match="max_output_tokens"):
        p.respond("hello")


@pytest.mark.parametrize("action", ["exclude", "redact", "alias"])
def test_sessions_use_ollama_and_preserve_privacy_and_data(monkeypatch, action):
    bodies = []
    decision_count = 0

    def open_request(request, **kwargs):
        nonlocal decision_count
        body = json.loads(request.data)
        bodies.append(body)
        if "format" not in body:
            return response("")  # optional interpretation abstains
        decision_count += 1
        if decision_count % 2:
            return response(
                '{"action":"call_tool","tool":"profile_dataset","arguments":{}}'
            )
        return response(
            '{"action":"finish","summary":"Profile reviewed","findings":[]}'
        )

    p, transport = provider(monkeypatch, [])
    transport.open.side_effect = open_request
    frame = pd.DataFrame(
        {
            "amount": [1, 2, 3, 4],
            "private_id": ["secret-a", "secret-b", "secret-c", "secret-d"],
        }
    )
    before = frame.copy(deep=True)
    inv = Investigator(
        frame,
        provider=p,
        privacy=PrivacyPolicy(columns={"private_id": ColumnPolicy(action)}),
    )
    for _ in range(2):
        result = inv.start("profile").run()
        assert result.metadata["provider"] == "ollama"
        assert result.metadata["model"] == "installed-model"
        assert result.evidence
        assert "localhost:11434" not in json.dumps(result.to_dict())
        assert "ollama" in result.render_html().lower()
    pd.testing.assert_frame_equal(frame, before)
    payload = json.dumps(bodies)
    assert "secret-a" not in payload and "private_id" not in payload


def test_redirects_are_refused():
    from prism_eda.assisted_analysis.providers.ollama import _NoRedirects

    assert (
        _NoRedirects().redirect_request(None, None, 302, "", {}, "http://other") is None
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout": 0},
        {"timeout": float("inf")},
        {"max_retries": -1},
        {"max_retries": 11},
        {"max_output_tokens": 0},
        {"temperature": float("nan")},
        {"retry_backoff": -1},
        {"keep_alive": None},
    ],
)
def test_invalid_request_limits(kwargs):
    with pytest.raises(ValueError):
        OllamaProvider(model="m", **kwargs)


def test_ollama_does_not_need_google_or_ollama_sdk():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules['google.genai'] = None
sys.modules['ollama'] = None
from prism_eda.assisted_analysis import OllamaProvider, Investigator
provider = OllamaProvider(model='installed')
assert provider.name == 'ollama'
""",
        ],
        check=True,
    )


def test_restricted_recipe_prose_remains_in_local_findings():
    import prism_eda as pe
    from prism_eda.assisted_analysis.tools import build_tool_registry

    dataset = pe.load(
        pd.DataFrame({"private_id": ["a", "b", "c"], "amount": [1, 2, 3]})
    )
    output = build_tool_registry()["profile_dataset"].run(
        dataset, PrivacyPolicy(send_column_names=False), {}
    )
    assert "private_id" not in json.dumps(output.summary)
    assert any("private_id" in f.title for f in output.findings)
    assert any("private_id" in e.scope.columns for e in output.evidence)
