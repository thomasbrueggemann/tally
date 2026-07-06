"""Configuration + factory for the locally hosted LLM.

Targets any OpenAI-compatible local server (MLX's ``mlx_lm.server``, LM Studio,
Ollama's OpenAI shim, vLLM, …). litellm routes ``openai/<model>`` to the
OpenAI client, so pointing ``base_url`` at the local server is all it takes.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import PrivateAttr, SecretStr

from openhands.sdk import LLM


class _ForcingLLM(LLM):
    """An ``LLM`` that injects a per-call ``tool_choice`` so a small local model
    cannot slip out of the agentic protocol by answering in prose.

    The OpenHands agent step calls ``completion`` without a ``tool_choice``, so
    the provider defaults to ``"auto"`` and a weak model is free to reply in text.
    ``_tool_choice`` is consulted before every completion and returns the choice
    to force (e.g. ``{"type": "function", "function": {"name": "report"}}``) or
    ``None`` to leave the provider default in place. Only native tool calling
    honors this — the SDK strips ``tool_choice`` for prompt-mocked FC — so we skip
    injection when ``native_tool_calling`` is off.
    """

    _tool_choice: Callable[[], object | None] | None = PrivateAttr(default=None)

    def completion(self, messages, tools=None, **kwargs):  # type: ignore[override]
        if (
            self._tool_choice is not None
            and tools
            and self.native_tool_calling
            and "tool_choice" not in kwargs
        ):
            choice = self._tool_choice()
            if choice is not None:
                kwargs["tool_choice"] = choice
        return super().completion(messages, tools=tools, **kwargs)

# litellm provider prefixes we leave untouched; anything else is treated as a
# local model name served over the OpenAI-compatible protocol.
_KNOWN_PROVIDERS = {
    "openai", "azure", "anthropic", "ollama", "openrouter", "gemini", "vertex_ai",
    "groq", "mistral", "deepseek", "together_ai", "fireworks_ai", "bedrock",
    "cohere", "xai", "perplexity", "huggingface", "watsonx", "databricks",
}


def _env(*names: str, default: str | None = None) -> str | None:
    for n in names:
        v = os.getenv(n)
        if v:
            return v
    return default


def _preflight_reason(e: Exception, cfg: "LLMConfig") -> str:
    """Turn a litellm exception into an actionable one-line cause."""
    name = type(e).__name__.lower()
    msg = str(e)
    low = msg.lower()
    if "authentication" in name or "invalid api key" in low or "401" in msg or "no api key" in low:
        return "invalid/missing API key — pass --api-key (or set TALLY_API_KEY / OPENAI_API_KEY)"
    if "notfound" in name or ("model" in low and any(s in low for s in ("not found", "does not exist", "no such", "unknown model"))):
        return f"model '{cfg.normalized_model()}' not available at the endpoint — pass --model"
    if "connection" in name or "refused" in low or "timeout" in low or "timed out" in low:
        return f"cannot connect to {cfg.base_url} — is the server running?"
    if "ratelimit" in name or "429" in msg:
        return "rate limited by the endpoint (HTTP 429)"
    return f"{type(e).__name__}: {msg[:160]}"


@dataclass
class LLMConfig:
    model: str = "openai/local-model"
    base_url: str = "http://localhost:8000/v1"
    api_key: str = "local"
    native_tool_calling: bool = True
    temperature: float = 0.0
    max_output_tokens: int = 2048
    timeout: int = 180
    num_retries: int = 2

    @classmethod
    def from_env(cls) -> "LLMConfig":
        return cls(
            model=_env("TALLY_MODEL", "LLM_MODEL", default=cls.model),  # type: ignore[arg-type]
            base_url=_env("TALLY_BASE_URL", "LLM_BASE_URL", "OPENAI_BASE_URL", default=cls.base_url),  # type: ignore[arg-type]
            api_key=_env("TALLY_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY", default=cls.api_key),  # type: ignore[arg-type]
        )

    def normalized_model(self) -> str:
        """Ensure a litellm provider prefix; local servers speak the OpenAI API.

        A bare name (``qwen2.5-coder:7b``) or a HuggingFace-style id with a slash
        (``mlx-community/Qwen2.5-Coder-7B-Instruct-4bit``) both get an ``openai/``
        prefix so litellm routes them to the OpenAI-compatible client. We only
        leave the model untouched if it already names a known litellm provider.
        """
        first = self.model.split("/", 1)[0].lower()
        if first in _KNOWN_PROVIDERS:
            return self.model
        return f"openai/{self.model}"

    def display_model(self) -> str:
        """The model name as configured, for human-facing output.

        Unlike :meth:`normalized_model`, this never adds an ``openai/`` routing
        prefix — a local model like ``Qwen3.6-27B-MLX-4bit-MTP`` isn't served by
        OpenAI, so labelling it that way in the PR comment is misleading.
        """
        return self.model

    def preflight(self, timeout: float = 20.0) -> tuple[bool, str]:
        """Validate the endpoint *and* auth/model before fanning out to N agents.

        Returns ``(ok, detail)``. First a cheap reachability probe (catches a
        server that isn't running), then a 1-token completion that surfaces the
        real blockers — a bad API key or an unknown model — so we don't discover
        them only after dozens of subagents have each failed.
        """
        import urllib.error
        import urllib.request

        url = self.base_url.rstrip("/") + "/models"
        try:
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {self.api_key}"})
            urllib.request.urlopen(req, timeout=min(timeout, 6)).close()
        except urllib.error.HTTPError:
            pass  # server answered (even 401/404) → it's up; let the completion judge
        except Exception as e:
            return False, f"cannot reach {self.base_url} — is the server running? ({type(e).__name__})"

        try:
            import litellm

            litellm.completion(
                model=self.normalized_model(),
                base_url=self.base_url,
                api_key=self.api_key,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=1,
                timeout=timeout,
                num_retries=0,
                drop_params=True,
            )
            return True, "ok"
        except Exception as e:
            return False, _preflight_reason(e, self)

    def list_models(self, timeout: float = 8.0) -> list[str]:
        """Return the model ids the endpoint advertises via ``GET /models``.

        Used to offer an interactive pick-list. Returns ``[]`` on any failure
        (endpoint doesn't expose /models, auth required, etc.) so the caller can
        fall back to a free-text prompt.
        """
        import json
        import urllib.request

        url = self.base_url.rstrip("/") + "/models"
        try:
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {self.api_key}"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read() or b"{}")
        except Exception:
            return []
        items = data.get("data") if isinstance(data, dict) else data
        if not isinstance(items, list):
            return []
        ids = [m.get("id") for m in items if isinstance(m, dict) and m.get("id")]
        return sorted(str(i) for i in ids)

    def build(
        self,
        usage_id: str,
        temperature: float | None = None,
        tool_choice: Callable[[], object | None] | None = None,
    ) -> LLM:
        """Construct the per-subagent LLM.

        ``tool_choice`` is an optional zero-arg callable consulted before every
        completion; when supplied (and native tool calling is on) it forces the
        model to call a specific tool instead of answering in prose. Servers that
        don't implement ``tool_choice`` simply ignore it (``drop_params`` guards
        against a hard error), so the subagent's nudge/salvage fallback still
        applies — this is a strict tightening, never a new failure mode.
        """
        params = dict(
            usage_id=usage_id,
            model=self.normalized_model(),
            base_url=self.base_url,
            api_key=SecretStr(self.api_key),
            native_tool_calling=self.native_tool_calling,
            # A retry of a protocol-dropping subagent passes a higher temperature
            # here: at temperature 0 the same prompt is deterministic, so a plain
            # re-run would reproduce the exact same non-answer.
            temperature=self.temperature if temperature is None else temperature,
            max_output_tokens=self.max_output_tokens,
            timeout=self.timeout,
            num_retries=self.num_retries,
            # Local models rarely support these; let litellm drop unknown params.
            drop_params=True,
            reasoning_effort="none",
            caching_prompt=False,
        )
        if tool_choice is None or not self.native_tool_calling:
            return LLM(**params)
        llm = _ForcingLLM(**params)
        llm._tool_choice = tool_choice
        return llm
