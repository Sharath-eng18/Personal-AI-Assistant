"""Hybrid LLM Router using Groq (cloud primary) with Ollama (local fallback)."""

from collections.abc import Generator, Sequence
import os
from pathlib import Path
import threading
import time
from typing import Any

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    NotFoundError,
    OpenAI,
    RateLimitError,
)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=_PROJECT_ROOT / ".env", override=False)

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"
DEFAULT_CLOUD_MODEL = "llama-3.1-8b-instant"
DEFAULT_LOCAL_MODEL = "llama3.2:3b"
DEFAULT_CLOUD_VISION_MODEL = "qwen/qwen3.8-27b"
DEFAULT_LOCAL_VISION_MODEL = "minicpm-v"
DEFAULT_CLOUD_STT_MODEL = "whisper-large-v3-turbo"
DEFAULT_STT_VOCAB_PROMPT = (
    "Jarvis, Spotify, GitHub, Gmail, VS Code, Python, Ollama, Groq, Hyderabad"
)
DEFAULT_CLOUD_TTS_MODEL = "canopylabs/orpheus-v1-english"
DEFAULT_CLOUD_TTS_VOICE = "troy"
DEFAULT_LLM_MODE = "hybrid"
DEFAULT_STT_MODE = "hybrid"
DEFAULT_TTS_MODE = "local"
VALID_LLM_MODES = ("hybrid", "cloud", "local")
VALID_STT_MODES = ("hybrid", "cloud", "local")
VALID_TTS_MODES = ("local", "hybrid", "cloud")
STT_TIMEOUT_SECONDS = 6.0
TTS_TIMEOUT_SECONDS = 5.0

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


def _is_model_not_found_error(exc: Exception) -> bool:
    """Return True when Ollama reports that the requested model is not pulled."""
    if isinstance(exc, NotFoundError):
        return True
    if getattr(exc, "status_code", None) == 404:
        return True
    msg = str(exc).lower()
    return "not found" in msg or "does not exist" in msg


def _build_vision_messages(
    prompt: str,
    image_b64: str,
    history: Sequence[dict[str, Any]] | None = None,
    system_prompt: str | None = None,
) -> list[dict[str, Any]]:
    """Build OpenAI-compatible multimodal messages for a vision query."""
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    if history:
        for msg in history:
            role = msg.get("role")
            if role not in {"user", "assistant"}:
                continue
            content = msg.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            messages.append({"role": role, "content": content})

    image_url = (
        image_b64
        if image_b64.startswith("data:")
        else f"data:image/jpeg;base64,{image_b64}"
    )
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": image_url},
                },
            ],
        }
    )
    return messages


class HybridLLMRouter:
    """Routes OpenAI-compatible chat requests between Groq cloud and local Ollama."""

    def __init__(
        self,
        api_key: str | None = None,
        mode: str | None = None,
        cloud_model: str | None = None,
        local_model: str | None = None,
        cloud_vision_model: str | None = None,
        local_vision_model: str | None = None,
        stt_mode: str | None = None,
        cloud_stt_model: str | None = None,
        tts_mode: str | None = None,
        cloud_tts_model: str | None = None,
        cloud_tts_voice: str | None = None,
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

        raw_stt_input = (
            stt_mode if stt_mode is not None else os.getenv("STT_MODE", "")
        ).strip().lower()
        if not raw_stt_input:
            raw_stt_mode = "local" if raw_mode == "local" else DEFAULT_STT_MODE
        elif raw_stt_input not in VALID_STT_MODES:
            print(
                f"[STT Router] Unknown STT_MODE='{raw_stt_input}', defaulting to '{DEFAULT_STT_MODE}'."
            )
            raw_stt_mode = DEFAULT_STT_MODE
        else:
            raw_stt_mode = raw_stt_input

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

        self.cloud_vision_model = (
            cloud_vision_model
            if cloud_vision_model is not None
            else os.getenv("CLOUD_VISION_MODEL", DEFAULT_CLOUD_VISION_MODEL)
        ).strip() or DEFAULT_CLOUD_VISION_MODEL

        self.local_vision_model = (
            local_vision_model
            if local_vision_model is not None
            else os.getenv("LOCAL_VISION_MODEL", DEFAULT_LOCAL_VISION_MODEL)
        ).strip() or DEFAULT_LOCAL_VISION_MODEL

        self.cloud_stt_model = (
            cloud_stt_model
            if cloud_stt_model is not None
            else os.getenv("CLOUD_STT_MODEL", DEFAULT_CLOUD_STT_MODEL)
        ).strip() or DEFAULT_CLOUD_STT_MODEL

        raw_tts_mode = (
            tts_mode if tts_mode is not None else os.getenv("TTS_MODE", DEFAULT_TTS_MODE)
        ).strip().lower()
        if raw_tts_mode not in VALID_TTS_MODES:
            print(
                f"[TTS Router] Unknown TTS_MODE='{raw_tts_mode}', defaulting to '{DEFAULT_TTS_MODE}'."
            )
            raw_tts_mode = DEFAULT_TTS_MODE

        self.cloud_tts_model = (
            cloud_tts_model
            if cloud_tts_model is not None
            else os.getenv("CLOUD_TTS_MODEL", DEFAULT_CLOUD_TTS_MODEL)
        ).strip() or DEFAULT_CLOUD_TTS_MODEL

        self.cloud_tts_voice = (
            cloud_tts_voice
            if cloud_tts_voice is not None
            else os.getenv("CLOUD_TTS_VOICE", DEFAULT_CLOUD_TTS_VOICE)
        ).strip() or DEFAULT_CLOUD_TTS_VOICE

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
        self._stt_mode = raw_stt_mode
        self._tts_mode = raw_tts_mode
        self._last_provider: str | None = None
        self._last_stt_provider: str | None = None
        self._last_stt_latency_ms: int | None = None
        self._last_tts_provider: str | None = None

    @property
    def mode(self) -> str:
        with self._lock:
            return self._mode

    @property
    def stt_mode(self) -> str:
        with self._lock:
            return self._stt_mode

    def set_stt_mode(self, mode: str) -> str:
        normalized = mode.strip().lower()
        if normalized not in VALID_STT_MODES:
            raise ValueError(
                f"Invalid STT mode '{mode}'. Expected one of: {', '.join(VALID_STT_MODES)}."
            )
        with self._lock:
            self._stt_mode = normalized
        print(f"[STT Router] Switched STT_MODE to '{normalized}'.")
        return normalized

    @property
    def last_stt_provider(self) -> str | None:
        with self._lock:
            return self._last_stt_provider

    @property
    def last_stt_latency_ms(self) -> int | None:
        with self._lock:
            return self._last_stt_latency_ms

    def _set_last_stt(self, provider: str, latency_ms: int | None = None) -> None:
        with self._lock:
            self._last_stt_provider = provider
            if latency_ms is not None:
                self._last_stt_latency_ms = latency_ms

    @property
    def tts_mode(self) -> str:
        with self._lock:
            return self._tts_mode

    def set_tts_mode(self, mode: str) -> str:
        normalized = mode.strip().lower()
        if normalized not in VALID_TTS_MODES:
            raise ValueError(
                f"Invalid TTS mode '{mode}'. Expected one of: {', '.join(VALID_TTS_MODES)}."
            )
        with self._lock:
            self._tts_mode = normalized
        print(f"[TTS Router] Switched TTS_MODE to '{normalized}'.")
        return normalized

    @property
    def last_tts_provider(self) -> str | None:
        with self._lock:
            return self._last_tts_provider

    def _set_last_tts(self, provider: str) -> None:
        with self._lock:
            self._last_tts_provider = provider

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
            "cloud_vision_model": self.cloud_vision_model,
            "local_vision_model": self.local_vision_model,
            "stt_mode": self.stt_mode,
            "cloud_stt_model": self.cloud_stt_model,
            "last_stt_provider": self.last_stt_provider,
            "last_stt_latency_ms": self.last_stt_latency_ms,
            "tts_mode": self.tts_mode,
            "cloud_tts_model": self.cloud_tts_model,
            "cloud_tts_voice": self.cloud_tts_voice,
            "last_tts_provider": self.last_tts_provider,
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

    def _missing_local_vision_message(self) -> str:
        return (
            f"The local vision model {self.local_vision_model} is not installed. "
            f"Please run ollama pull {self.local_vision_model} and try again."
        )

    def chat_vision(
        self,
        prompt: str,
        image_b64: str,
        history: list[dict[str, Any]] | None = None,
        system_prompt: str | None = None,
        temperature: float = 0.2,
    ) -> tuple[str, str]:
        """Run a multimodal vision query and return (response_text, provider)."""
        messages = _build_vision_messages(
            prompt=prompt,
            image_b64=image_b64,
            history=history,
            system_prompt=system_prompt,
        )
        mode = self.mode

        if mode == "local":
            try:
                response = self._call_chat(
                    self.local_client,
                    self.local_vision_model,
                    messages,
                    tools=None,
                    temperature=temperature,
                )
            except _FALLBACK_ERRORS as exc:
                if _is_model_not_found_error(exc):
                    self._set_last_provider("ollama")
                    return self._missing_local_vision_message(), "ollama"
                raise
            self._set_last_provider("ollama")
            return (response.choices[0].message.content or "").strip(), "ollama"

        if mode == "cloud":
            if self.cloud_client is None:
                raise RuntimeError(
                    "LLM_MODE is 'cloud' but GROQ_API_KEY is not configured."
                )
            response = self._call_chat(
                self.cloud_client,
                self.cloud_vision_model,
                messages,
                tools=None,
                temperature=temperature,
            )
            self._set_last_provider("groq")
            return (response.choices[0].message.content or "").strip(), "groq"

        # hybrid mode
        if self.cloud_client is None:
            print(
                f"[LLM Router] GROQ_API_KEY not set; falling back to local Ollama vision ({self.local_vision_model})."
            )
            try:
                response = self._call_chat(
                    self.local_client,
                    self.local_vision_model,
                    messages,
                    tools=None,
                    temperature=temperature,
                )
            except _FALLBACK_ERRORS as exc:
                if _is_model_not_found_error(exc):
                    self._set_last_provider("ollama")
                    return self._missing_local_vision_message(), "ollama"
                raise
            self._set_last_provider("ollama")
            return (response.choices[0].message.content or "").strip(), "ollama"

        try:
            response = self._call_chat(
                self.cloud_client,
                self.cloud_vision_model,
                messages,
                tools=None,
                temperature=temperature,
            )
            self._set_last_provider("groq")
            return (response.choices[0].message.content or "").strip(), "groq"
        except _FALLBACK_ERRORS as exc:
            print(
                f"[LLM Router] Groq vision failed ({type(exc).__name__}: {exc}); "
                f"falling back to local Ollama vision ({self.local_vision_model})."
            )
            try:
                response = self._call_chat(
                    self.local_client,
                    self.local_vision_model,
                    messages,
                    tools=None,
                    temperature=temperature,
                )
            except _FALLBACK_ERRORS as local_exc:
                if _is_model_not_found_error(local_exc):
                    self._set_last_provider("ollama")
                    return self._missing_local_vision_message(), "ollama"
                raise
            self._set_last_provider("ollama")
            return (response.choices[0].message.content or "").strip(), "ollama"

    def chat_vision_stream(
        self,
        prompt: str,
        image_b64: str,
        history: list[dict[str, Any]] | None = None,
        system_prompt: str | None = None,
        temperature: float = 0.2,
    ) -> Generator[tuple[str, str], None, None]:
        """Stream (token, provider) tuples for a multimodal vision query with fallback."""
        messages = _build_vision_messages(
            prompt=prompt,
            image_b64=image_b64,
            history=history,
            system_prompt=system_prompt,
        )
        mode = self.mode

        def _stream_local_vision() -> Generator[tuple[str, str], None, None]:
            try:
                yield from self._stream_from(
                    self.local_client,
                    self.local_vision_model,
                    "ollama",
                    messages,
                    temperature,
                )
            except _FALLBACK_ERRORS as exc:
                if _is_model_not_found_error(exc):
                    self._set_last_provider("ollama")
                    yield self._missing_local_vision_message(), "ollama"
                    return
                raise

        if mode == "local":
            yield from _stream_local_vision()
            return

        if mode == "cloud":
            if self.cloud_client is None:
                raise RuntimeError(
                    "LLM_MODE is 'cloud' but GROQ_API_KEY is not configured."
                )
            yield from self._stream_from(
                self.cloud_client,
                self.cloud_vision_model,
                "groq",
                messages,
                temperature,
            )
            return

        # hybrid mode
        if self.cloud_client is None:
            print(
                f"[LLM Router] GROQ_API_KEY not set; falling back to local Ollama vision ({self.local_vision_model})."
            )
            yield from _stream_local_vision()
            return

        yielded_any = False
        groq_gen = self._stream_from(
            self.cloud_client,
            self.cloud_vision_model,
            "groq",
            messages,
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
                    f"[LLM Router] Groq vision stream interrupted mid-response ({type(exc).__name__}: {exc})."
                )
                raise
            print(
                f"[LLM Router] Groq vision stream failed ({type(exc).__name__}: {exc}); "
                f"falling back to local Ollama vision ({self.local_vision_model})."
            )
        finally:
            _close_stream(groq_gen)

        yield from _stream_local_vision()

    def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        language: str | None = "en",
        prompt: str | None = None,
    ) -> tuple[str, str]:
        """Transcribe in-memory WAV bytes via Groq Whisper and return (text, provider)."""
        stt_mode = self.stt_mode
        if stt_mode == "local":
            raise RuntimeError("STT_MODE is 'local'; use local faster-whisper.")

        if self.cloud_client is None:
            if stt_mode == "cloud":
                raise RuntimeError(
                    "STT_MODE is 'cloud' but GROQ_API_KEY is not configured."
                )
            print(
                "[STT Router] GROQ_API_KEY not set; falling back to local faster-whisper."
            )
            raise RuntimeError("GROQ_API_KEY is not configured.")

        vocab_prompt = (
            prompt
            if prompt is not None
            else os.getenv("STT_VOCAB_PROMPT", DEFAULT_STT_VOCAB_PROMPT)
        ).strip()

        kwargs: dict[str, Any] = {
            "model": self.cloud_stt_model,
            "file": (filename, audio_bytes, "audio/wav"),
            "response_format": "text",
            "temperature": 0.0,
            "timeout": STT_TIMEOUT_SECONDS,
        }
        if language:
            kwargs["language"] = language
        if vocab_prompt:
            kwargs["prompt"] = vocab_prompt

        t0 = time.perf_counter()
        try:
            result = self.cloud_client.audio.transcriptions.create(**kwargs)
        except _FALLBACK_ERRORS as exc:
            if stt_mode == "hybrid":
                print(
                    f"[STT Router] Groq STT failed ({type(exc).__name__}: {exc}); "
                    "falling back to local faster-whisper."
                )
            raise

        latency_ms = int(round((time.perf_counter() - t0) * 1000))
        if isinstance(result, str):
            text = result.strip()
        else:
            text = str(getattr(result, "text", result) or "").strip()

        self._set_last_stt("groq", latency_ms)
        return text, "groq"

    def synthesize_speech(
        self,
        text: str,
        voice: str | None = None,
        response_format: str = "wav",
    ) -> tuple[bytes, str]:
        """Synthesize speech via Groq Orpheus API and return (wav_bytes, provider)."""
        tts_mode = self.tts_mode
        if tts_mode == "local":
            raise RuntimeError("TTS_MODE is 'local'; use local kokoro-onnx.")

        if self.cloud_client is None:
            if tts_mode == "cloud":
                raise RuntimeError(
                    "TTS_MODE is 'cloud' but GROQ_API_KEY is not configured."
                )
            print(
                "[TTS Router] GROQ_API_KEY not set; falling back to local kokoro-onnx."
            )
            raise RuntimeError("GROQ_API_KEY is not configured.")

        effective_voice = (voice or self.cloud_tts_voice or DEFAULT_CLOUD_TTS_VOICE).strip()
        try:
            response = self.cloud_client.audio.speech.create(
                model=self.cloud_tts_model,
                voice=effective_voice,
                input=text,
                response_format=response_format,
                timeout=TTS_TIMEOUT_SECONDS,
            )
        except _FALLBACK_ERRORS as exc:
            if tts_mode == "hybrid":
                print(
                    f"[TTS Router] Groq Orpheus failed ({type(exc).__name__}: {exc}); "
                    "falling back to local kokoro-onnx."
                )
            raise

        audio_bytes = getattr(response, "content", None)
        if audio_bytes is None:
            read_fn = getattr(response, "read", None)
            audio_bytes = read_fn() if callable(read_fn) else b""

        self._set_last_tts("groq")
        return bytes(audio_bytes), "groq"
