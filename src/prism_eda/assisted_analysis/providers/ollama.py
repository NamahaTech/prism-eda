"""Ollama native HTTP provider; no SDK, model downloads, or service startup."""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from prism_eda.assisted_analysis.providers._protocol import (
    parse_decision,
    render_prompt,
)
from prism_eda.assisted_analysis.providers.base import (
    DecisionRequest,
    LLMProvider,
    ProviderDecision,
    ProviderError,
)

_TRANSIENT = {408, 429, 500, 502, 503, 504}
_RESPONSE_LIMIT = 4 * 1024 * 1024


class _NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


class OllamaProvider(LLMProvider):
    """Use a preinstalled model at an explicitly configured Ollama server.

    ``endpoint`` is the server base URL, not ``/api/chat`` or an OpenAI URL.
    The provider is configured once and reused by Investigator sessions. Requests
    are non-streaming, time out after ``timeout`` seconds per attempt, and retry
    transient failures at most ``max_retries`` times. No API keys are required.
    HTTP redirects and environment proxy routing are disabled. Remote endpoints
    receive the same privacy-filtered context as any other provider.
    """

    name = "ollama"

    def __init__(
        self,
        *,
        model: str,
        endpoint: str = "http://localhost:11434",
        temperature: float = 0.1,
        max_output_tokens: int = 2048,
        timeout: float = 120.0,
        max_retries: int = 2,
        retry_backoff: float = 0.5,
        keep_alive: str | int = "5m",
    ) -> None:
        parsed = urlsplit(endpoint)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("endpoint must be an HTTP(S) base URL without credentials")
        # Validate malformed ports before the first request.
        _ = parsed.port
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Specify an installed Ollama model")
        if type(max_output_tokens) is not int or max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be a positive integer")
        if type(max_retries) is not int or not 0 <= max_retries <= 10:
            raise ValueError("max_retries must be an integer between 0 and 10")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        if not math.isfinite(retry_backoff) or not 0 <= retry_backoff <= 60:
            raise ValueError("retry_backoff must be finite and between 0 and 60")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if not isinstance(keep_alive, str) and type(keep_alive) is not int:
            raise ValueError("keep_alive must be an Ollama duration string or integer")
        self.model = model
        self.endpoint = endpoint.rstrip("/")
        self._timeout = timeout
        self._max_retries = max_retries
        self._retry_backoff = retry_backoff
        self._options = {"temperature": temperature, "num_predict": max_output_tokens}
        self._keep_alive = keep_alive
        self._opener = build_opener(ProxyHandler({}), _NoRedirects())

    @classmethod
    def from_env(cls, *, model: str | None = None, **kwargs: Any) -> OllamaProvider:
        """Read OLLAMA_HOST and OLLAMA_MODEL; explicit arguments take precedence."""
        endpoint = kwargs.pop("endpoint", None) or os.environ.get(
            "OLLAMA_HOST", "http://localhost:11434"
        )
        if "://" not in endpoint:
            endpoint = "http://" + endpoint
        return cls(
            model=model if model is not None else os.environ.get("OLLAMA_MODEL", ""),
            endpoint=endpoint,
            **kwargs,
        )

    def decide(self, request: DecisionRequest) -> ProviderDecision:
        text = self._generate(render_prompt(request), json_mode=True)
        try:
            return parse_decision(text)
        except (ValueError, TypeError, AttributeError, KeyError):
            raise ProviderError(
                "Ollama returned an invalid investigation decision"
            ) from None

    def respond(self, prompt: str) -> str:
        """Free-text interpretation, through the same endpoint and privacy boundary."""
        return self._generate(prompt, json_mode=False)

    def _generate(self, prompt: str, *, json_mode: bool) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": self._options,
            "keep_alive": self._keep_alive,
        }
        if json_mode:
            payload["format"] = "json"
        request = Request(
            self.endpoint + "/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        reason = "request failed"
        for attempt in range(self._max_retries + 1):
            try:
                with self._opener.open(request, timeout=self._timeout) as response:
                    raw = response.read(_RESPONSE_LIMIT + 1)
                if len(raw) > _RESPONSE_LIMIT:
                    raise ProviderError("Ollama response exceeded the 4 MiB limit")
                data = json.loads(raw)
                if not isinstance(data, dict) or data.get("error"):
                    raise ProviderError("Ollama returned an invalid or error response")
                message = data.get("message")
                text = message.get("content") if isinstance(message, dict) else None
                if (
                    data.get("done") is not True
                    or not isinstance(text, str)
                    or not text.strip()
                ):
                    raise ProviderError(
                        "Ollama returned an incomplete or empty response"
                    )
                if data.get("done_reason") == "length":
                    raise ProviderError(
                        "Ollama exhausted max_output_tokens; increase the limit"
                    )
                return text
            except HTTPError as error:
                code = error.code
                error.close()
                reason = f"HTTP {code}"
                if code not in _TRANSIENT:
                    break
            except (URLError, TimeoutError, OSError):
                reason = "connection or timeout error"
            except (ValueError, UnicodeError):
                raise ProviderError("Ollama returned invalid JSON") from None
            if attempt < self._max_retries:
                time.sleep(min(60, self._retry_backoff * (2**attempt)))
        raise ProviderError(
            f"Ollama request failed after {attempt + 1} attempt(s): {reason}. "
            "Check the endpoint, installed model, and timeout."
        ) from None
