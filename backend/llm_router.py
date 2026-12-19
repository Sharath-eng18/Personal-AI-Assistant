"""Hybrid LLM Router using Groq (cloud primary) with Ollama (local fallback)."""

from collections.abc import Generator, Sequence
import os
from pathlib import Path
import threading
from typing import Any

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=_PROJECT_ROOT / ".env", override=False)

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"
DEFAULT_CLOUD_MODEL = "llama-3.1-8b-instant"
DEFAULT_LOCAL_MODEL = "llama3.2:3b"
DEFAULT_LLM_MODE = "hybrid"
VALID_LLM_MODES = ("hybrid", "cloud", "local")

_FALLBACK_ERRORS = (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    APIError,
)


def _close_stream(stream: Any) -> None:
    close_fn = getattr(stream, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def _sanitize_messages(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip unsupported keys such as 'name' (Groq rejects messages[].name with 400)."""
    sanitized: list[dict[str, Any]] = []
    for msg in messages:
        clean = {k: v for k, v in msg.items() if k not in {"name", "tool_name"}}
        sanitized.append(clean)
    return sanitized


class HybridLLMRouter:
    """Routes OpenAI-compatible chat requests between Groq cloud and local Ollama."""

    def __init__(
        self,
        api_key: str | None = None,
        mode: str | None = None,
        cloud_model: str | None = None,
        local_model: str | None = None,
        ollama_base_url: str | None = None,
    ) -> None:
        load_dotenv(dotenv_path=_PROJECT_ROOT / ".env", override=False)

        raw_key = api_key if api_key is not None else os.getenv("GROQ_API_KEY", "")
        self.groq_api_key = raw_key.strip()

        raw_mode = (
            mode if mode is not None else os.getenv("LLM_MODE", DEFAULT_LLM_MODE)
        ).strip().lower()
        if raw_mode not in VALID_LLM_MODES:
            print(
                f"[LLM Router] Unknown LLM_MODE='{raw_mode}', defaulting to '{DEFAULT_LLM_MODE}'."
            )
            raw_mode = DEFAULT_LLM_MODE

        self.cloud_model = (
            cloud_model
            if cloud_model is not None
            else os.getenv("CLOUD_MODEL", DEFAULT_CLOUD_MODEL)
        ).strip() or DEFAULT_CLOUD_MODEL

        self.local_model = (
            local_model
            if local_model is not None
            else os.getenv("LOCAL_MODEL", DEFAULT_LOCAL_MODEL)
        ).strip() or DEFAULT_LOCAL_MODEL

        self.ollama_base_url = (
            ollama_base_url
            if ollama_base_url is not None
            else os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)
        ).strip() or DEFAULT_OLLAMA_BASE_URL

        self.cloud_client: OpenAI | None = (
            OpenAI(
                base_url=GROQ_BASE_URL,
                api_key=self.groq_api_key,
                timeout=8.0,
                max_retries=0,
            )
            if self.groq_api_key
            else None
        )
        self.local_client = OpenAI(
            base_url=self.ollama_base_url,
            api_key="ollama",
            timeout=60.0,
        )

        self._lock = threading.Lock()
        self._mode = raw_mode
        self._last_provider: str | None = None

    @property
    def mode(self) -> str:
        with self._lock:
            return self._mode

    def set_mode(self, mode: str) -> str:
        normalized = mode.strip().lower()
        if normalized not in VALID_LLM_MODES:
            raise ValueError(
                f"Invalid LLM mode '{mode}'. Expected one of: {', '.join(VALID_LLM_MODES)}."
            )
        with self._lock:
            self._mode = normalized
        print(f"[LLM Router] Switched LLM_MODE to '{normalized}'.")
        return normalized

    @property
    def last_provider(self) -> str | None:
        with self._lock:
            return self._last_provider

    def _set_last_provider(self, provider: str) -> None:
        with self._lock:
            self._last_provider = provider

    @property
    def active_provider(self) -> str:
        """Return the last provider used, or the expected default for current mode."""
        with self._lock:
            if self._last_provider is not None:
                if self._mode == "local":
                    return "ollama"
                if self._mode == "cloud":
                    return "groq"
                return self._last_provider
            if self._mode == "cloud":
                return "groq"
            if self._mode == "hybrid" and self.cloud_client is not None:
                return "groq"
            return "ollama"

    def get_status(self) -> dict[str, Any]:
        """Return router mode, active provider, and configured model details."""
        mode = self.mode
        return {
            "mode": mode,
            "provider": self.active_provider,
            "last_provider": self.last_provider,
            "cloud_configured": self.cloud_client is not None,
            "cloud_model": self.cloud_model,
            "local_model": self.local_model,
        }

    def describe_active_model(self) -> str:
        """Return a short human-readable label for CLI banners."""
        mode = self.mode
        if mode == "cloud":
            return f"groq/{self.cloud_model}"
        if mode == "local":
            return f"ollama/{self.local_model}"
        if self.cloud_client is not None:
            return f"hybrid (groq/{self.cloud_model} -> ollama/{self.local_model})"
        return f"hybrid (ollama/{self.local_model}; no GROQ_API_KEY)"

    def _call_chat(
        self,
        client: OpenAI,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        temperature: float,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
        return client.chat.completions.create(**kwargs)

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
    ) -> tuple[Any, str]:
        """Execute a non-streaming (or tool-calling) chat completion and return (response, provider)."""
        clean_messages = _sanitize_messages(messages)
        mode = self.mode

        if mode == "local":
            response = self._call_chat(
                self.local_client, self.local_model, clean_messages, tools, temperature
            )
            self._set_last_provider("ollama")
            return response, "ollama"

        if mode == "cloud":
            if self.cloud_client is None:
                raise RuntimeError(
                    "LLM_MODE is 'cloud' but GROQ_API_KEY is not configured."
                )
            response = self._call_chat(
                self.cloud_client, self.cloud_model, clean_messages, tools, temperature
            )
            self._set_last_provider("groq")
            return response, "groq"

        # hybrid mode
        if self.cloud_client is None:
            print(
                f"[LLM Router] GROQ_API_KEY not set; falling back to local Ollama ({self.local_model})."
            )
            response = self._call_chat(
                self.local_client, self.local_model, clean_messages, tools, temperature
            )
            self._set_last_provider("ollama")
            return response, "ollama"

        try:
            response = self._call_chat(
                self.cloud_client, self.cloud_model, clean_messages, tools, temperature
            )
            self._set_last_provider("groq")
            return response, "groq"
        except _FALLBACK_ERRORS as exc:
            print(
                f"[LLM Router] Groq failed ({type(exc).__name__}: {exc}); "
                f"falling back to local Ollama ({self.local_model})."
            )
            response = self._call_chat(
                self.local_client, self.local_model, clean_messages, tools, temperature
            )
            self._set_last_provider("ollama")
            return response, "ollama"

    def _stream_from(
        self,
        client: OpenAI,
        model: str,
        provider: str,
        messages: list[dict[str, Any]],
        temperature: float,
    ) -> Generator[tuple[str, str], None, None]:
        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            stream=True,
        )
        marked_provider = False
        try:
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                token = delta.content if delta is not None else None
                if token:
                    if not marked_provider:
                        self._set_last_provider(provider)
                        marked_provider = True
                    yield token, provider
        finally:
            _close_stream(stream)

    def chat_stream(
        self,
        messages: Sequence[dict[str, Any]],
        temperature: float = 0.2,
    ) -> Generator[tuple[str, str], None, None]:
        """Stream (token, provider) tuples with automatic Groq-to-Ollama fallback."""
        clean_messages = _sanitize_messages(messages)
        mode = self.mode

        if mode == "local":
            yield from self._stream_from(
                self.local_client,
                self.local_model,
                "ollama",
                clean_messages,
                temperature,
            )
            return

        if mode == "cloud":
            if self.cloud_client is None:
                raise RuntimeError(
                    "LLM_MODE is 'cloud' but GROQ_API_KEY is not configured."
                )
            yield from self._stream_from(
                self.cloud_client,
                self.cloud_model,
                "groq",
                clean_messages,
                temperature,
            )
            return

        # hybrid mode
        if self.cloud_client is None:
            print(
                f"[LLM Router] GROQ_API_KEY not set; falling back to local Ollama ({self.local_model})."
            )
            yield from self._stream_from(
                self.local_client,
                self.local_model,
                "ollama",
                clean_messages,
                temperature,
            )
            return

        yielded_any = False
        groq_gen = self._stream_from(
            self.cloud_client,
            self.cloud_model,
            "groq",
            clean_messages,
            temperature,
        )
        try:
            for token, provider in groq_gen:
                yielded_any = True
                yield token, provider
            return
        except _FALLBACK_ERRORS as exc:
            _close_stream(groq_gen)
            if yielded_any:
                print(
                    f"[LLM Router] Groq stream interrupted mid-response ({type(exc).__name__}: {exc})."
                )
                raise
            print(
                f"[LLM Router] Groq stream failed ({type(exc).__name__}: {exc}); "
                f"falling back to local Ollama ({self.local_model})."
            )
        finally:
            _close_stream(groq_gen)

        yield from self._stream_from(
            self.local_client,
            self.local_model,
            "ollama",
            clean_messages,
            temperature,
        )
