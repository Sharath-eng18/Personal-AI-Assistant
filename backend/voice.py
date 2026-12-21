"""Hybrid STT (Groq Whisper + faster-whisper) and Hybrid TTS (kokoro-onnx + Groq Orpheus)."""

import io
import os
from pathlib import Path
import queue
import re
import sys
import threading
import time
from typing import Any, Callable, Iterator
from urllib.parse import urlparse
import wave

import av
from dotenv import load_dotenv
import emoji
import numpy as np
import sounddevice as sd
import soundfile as sf

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
KOKORO_MODEL_DIR = _PROJECT_ROOT / "models" / "kokoro"
KOKORO_MODEL_CANDIDATES = ("kokoro-v1.0.int8.onnx", "kokoro-v1.0.onnx")
KOKORO_VOICES_FILENAME = "voices-v1.0.bin"
KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/kokoro-v1.0.int8.onnx"
)
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/voices-v1.0.bin"
)

STT_MODEL_SIZE = "base.en"
STT_SAMPLE_RATE = 16000
DEFAULT_STT_MODE = "hybrid"
DEFAULT_CLOUD_STT_MODEL = "whisper-large-v3-turbo"
DEFAULT_STT_MIN_DURATION_SEC = 0.4
DEFAULT_STT_MIN_RMS = 0.008
DEFAULT_STT_SILENCE_MS = 600
DEFAULT_STT_VOCAB_PROMPT = (
    "Jarvis, Spotify, GitHub, Gmail, VS Code, Python, Ollama, Groq, Hyderabad"
)

DEFAULT_TTS_MODE = "local"
DEFAULT_CLOUD_TTS_MODEL = "canopylabs/orpheus-v1-english"
DEFAULT_CLOUD_TTS_VOICE = "troy"
DEFAULT_KOKORO_VOICE = "af_heart"
DEFAULT_KOKORO_SPEED = 1.05
TTS_VOICE = DEFAULT_KOKORO_VOICE
TTS_SAMPLE_RATE = 24000
_PLAYBACK_BLOCK_SAMPLES = 1024  # ~42 ms at 24 kHz for responsive manual stop
POST_SPEECH_COOLDOWN_SECONDS = 0.3

_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_MARKDOWN_OTHER_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_RAW_URL_RE = re.compile(r"https?://[^\s<>()]+")
_LIST_DASH_RE = re.compile(r"(?m)^\s*[-+]\s+")
_MARKDOWN_CHARS_RE = re.compile(
    r"[*_~`#>\uff0a\u2217\u204e\u2731\u2022\u2023\u25e6\u25aa\u25ab\u25b8\u25ba\u00b7]+"
)
_WHITESPACE_RE = re.compile(r"\s+")
_HALLUCINATION_PUNCT_RE = re.compile(r"[^\w\s]+")
_DEV_ABBREV_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bPRs\b", re.IGNORECASE), "pull requests"),
    (re.compile(r"\bPR\b", re.IGNORECASE), "pull request"),
    (re.compile(r"\bAPIs\b", re.IGNORECASE), "A P Is"),
    (re.compile(r"\bAPI\b", re.IGNORECASE), "A P I"),
    (re.compile(r"\bCPU\b", re.IGNORECASE), "C P U"),
    (re.compile(r"\bGPU\b", re.IGNORECASE), "G P U"),
    (re.compile(r"\bURLs\b", re.IGNORECASE), "U R Ls"),
    (re.compile(r"\bURL\b", re.IGNORECASE), "U R L"),
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

_HALLUCINATION_EXACT = frozenset(
    {
        "",
        "thank you",
        "thanks for watching",
        "thank you for watching",
        "you",
        "bye",
        "goodbye",
        "subtitles by",
        "subtitles by the amara org community",
        "mbc",
        "mbc news",
        "applause",
        "music",
    }
)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    lowered = raw.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    return default


def play_wake_chime(blocking: bool = False) -> None:
    """Play a soft ~120 ms dual-tone rising chime (587 Hz -> 880 Hz) when wake word fires."""
    if not _env_bool("WAKE_CHIME_ENABLED", True):
        return

    sr = 24000
    tone_len = int(sr * 0.055)  # 55 ms each + 10 ms gap = 120 ms total
    gap_len = int(sr * 0.010)
    t = np.linspace(0.0, 0.055, tone_len, endpoint=False, dtype=np.float32)
    env = np.sin(np.pi * np.linspace(0.0, 1.0, tone_len, dtype=np.float32))
    tone1 = 0.14 * env * np.sin(2.0 * np.pi * 587.33 * t)
    tone2 = 0.14 * env * np.sin(2.0 * np.pi * 880.0 * t)
    gap = np.zeros(gap_len, dtype=np.float32)
    chime = np.concatenate([tone1, gap, tone2]).astype(np.float32)
    try:
        sd.play(chime, samplerate=sr, blocking=blocking)
    except Exception as exc:
        print(f"[WakeChime] Could not play chime: {exc}", file=sys.stderr)


def _get_stt_vocab_prompt() -> str:
    return os.getenv("STT_VOCAB_PROMPT", DEFAULT_STT_VOCAB_PROMPT).strip()


def is_hallucination(text: str) -> bool:
    """Return True if text matches a known Whisper silence/background-noise hallucination."""
    raw = (text or "").strip()
    if not raw:
        return True
    normalized = _HALLUCINATION_PUNCT_RE.sub("", raw.lower())
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    if not normalized:
        return True
    if normalized in _HALLUCINATION_EXACT:
        return True
    if normalized.startswith("subtitles by"):
        return True
    return False


def _domain_phrase(url: str) -> str:
    """Turn a raw URL into natural spoken phrasing like 'a link to github.com'."""
    cleaned_url = url.rstrip(".,;:!?")
    trailing = url[len(cleaned_url) :]
    try:
        parsed = urlparse(cleaned_url)
        host = (parsed.netloc or "").lower()
    except Exception:
        host = ""
    if host.startswith("www."):
        host = host[4:]
    if host:
        return f"a link to {host}{trailing}"
    return f"a link{trailing}"


def clean_for_speech(text: str) -> str:
    """Sanitize Markdown, code blocks, URLs, emojis, and dev abbreviations for natural TTS."""
    if not text:
        return ""

    code_mentioned = False

    def _replace_code_block(_match: re.Match[str]) -> str:
        nonlocal code_mentioned
        if not code_mentioned:
            code_mentioned = True
            return " I've put the code in the chat. "
        return " "

    cleaned = emoji.replace_emoji(text, replace="")
    cleaned = _FENCED_CODE_RE.sub(_replace_code_block, cleaned)
    cleaned = _MARKDOWN_LINK_RE.sub(
        lambda m: f"{m.group(1)} ({_domain_phrase(m.group(2))})", cleaned
    )
    cleaned = _MARKDOWN_OTHER_LINK_RE.sub(r"\1", cleaned)
    cleaned = _RAW_URL_RE.sub(lambda m: _domain_phrase(m.group(0)), cleaned)
    cleaned = _LIST_DASH_RE.sub(" ", cleaned)
    cleaned = _MARKDOWN_CHARS_RE.sub("", cleaned)
    for pattern, spoken in _DEV_ABBREV_PATTERNS:
        cleaned = pattern.sub(spoken, cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def resolve_kokoro_model_paths(model_dir: Path | None = None) -> tuple[Path, Path]:
    """Locate kokoro-onnx model and voices files under models/kokoro/."""
    base = model_dir or KOKORO_MODEL_DIR
    voices_path = base / KOKORO_VOICES_FILENAME
    model_path: Path | None = None
    for candidate in KOKORO_MODEL_CANDIDATES:
        p = base / candidate
        if p.is_file():
            model_path = p
            break

    if model_path is None or not voices_path.is_file():
        expected = base / KOKORO_MODEL_CANDIDATES[0]
        raise FileNotFoundError(
            "kokoro-onnx model files not found in "
            f"{base}. Download:\n"
            f"  1) {KOKORO_MODEL_URL} -> {expected}\n"
            f"  2) {KOKORO_VOICES_URL} -> {voices_path}"
        )
    return model_path, voices_path


def _kokoro_lang_for_voice(voice: str) -> str:
    return "en-gb" if voice.strip().lower().startswith("b") else "en-us"


def _float32_to_wav_bytes(audio: np.ndarray, sample_rate: int = STT_SAMPLE_RATE) -> bytes:
    """Encode a mono float32 PCM NumPy array into in-memory 16-bit PCM WAV bytes."""
    mono = np.asarray(audio, dtype=np.float32).reshape(-1)
    pcm_s16 = (np.clip(mono, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_s16.tobytes())
    return buf.getvalue()


def _resolve_stt_router(stt_router: Any = None) -> Any:
    """Reuse the shared HybridLLMRouter from backend.agent when loaded, else create one."""
    if stt_router is not None:
        return stt_router
    agent_mod = sys.modules.get("backend.agent")
    existing = getattr(agent_mod, "llm_router", None) if agent_mod is not None else None
    if existing is not None:
        return existing
    from backend.llm_router import HybridLLMRouter

    return HybridLLMRouter()


class VoiceEngine:
    """Runs Hybrid STT (Groq Whisper + faster-whisper) and Hybrid TTS (kokoro-onnx + Groq Orpheus)."""

    def __init__(self, stt_router: Any = None) -> None:
        load_dotenv(dotenv_path=_PROJECT_ROOT / ".env", override=False)
        self.stt_router = _resolve_stt_router(stt_router)
        self._stt_model: Any = None
        self._stt_model_lock = threading.Lock()
        self._kokoro: Any = None
        self._kokoro_lock = threading.Lock()
        self.kokoro_voice = (
            os.getenv("KOKORO_VOICE", DEFAULT_KOKORO_VOICE).strip() or DEFAULT_KOKORO_VOICE
        )
        self.kokoro_speed = max(0.5, min(2.0, _env_float("KOKORO_SPEED", DEFAULT_KOKORO_SPEED)))
        self.last_stt_provider: str | None = None
        self.last_stt_latency_ms: int | None = None
        self.last_tts_provider: str | None = None

        # Pre-warm kokoro-onnx when running local/hybrid if model files are already present.
        if self.tts_mode in {"local", "hybrid"}:
            try:
                _ = self.tts_pipeline
            except FileNotFoundError as exc:
                print(f"[TTS] Warning: {exc}")

    @property
    def tts_mode(self) -> str:
        """Return active TTS mode ('local', 'hybrid', or 'cloud')."""
        if self.stt_router is not None and hasattr(self.stt_router, "tts_mode"):
            return self.stt_router.tts_mode
        raw = os.getenv("TTS_MODE", DEFAULT_TTS_MODE).strip().lower()
        return raw if raw in {"local", "hybrid", "cloud"} else DEFAULT_TTS_MODE

    @property
    def tts_pipeline(self) -> Any:
        """Lazily load and cache the quantized kokoro-onnx synthesizer."""
        if self._kokoro is not None:
            return self._kokoro
        with self._kokoro_lock:
            if self._kokoro is None:
                from kokoro_onnx import Kokoro

                model_path, voices_path = resolve_kokoro_model_paths()
                t0 = time.perf_counter()
                self._kokoro = Kokoro(str(model_path), str(voices_path))
                elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
                print(
                    f"[TTS] Loaded kokoro-onnx ({model_path.name}, voice={self.kokoro_voice}, "
                    f"speed={self.kokoro_speed}) in {elapsed_ms} ms"
                )
        return self._kokoro

    @property
    def stt_mode(self) -> str:
        """Return the active STT mode ('hybrid', 'cloud', or 'local')."""
        if self.stt_router is not None and hasattr(self.stt_router, "stt_mode"):
            return self.stt_router.stt_mode
        raw = os.getenv("STT_MODE", "").strip().lower()
        if raw in {"hybrid", "cloud", "local"}:
            return raw
        if os.getenv("LLM_MODE", "").strip().lower() == "local":
            return "local"
        return DEFAULT_STT_MODE

    @property
    def stt_model(self) -> Any:
        """Lazily load and cache the local faster-whisper model on first local use."""
        if self._stt_model is not None:
            return self._stt_model
        with self._stt_model_lock:
            if self._stt_model is None:
                from faster_whisper import WhisperModel

                print(f"[STT] Loading local faster-whisper model ({STT_MODEL_SIZE})...")
                self._stt_model = WhisperModel(
                    STT_MODEL_SIZE,
                    device="cpu",
                    compute_type="int8",
                )
        return self._stt_model

    def _record_stt_meta(self, provider: str, latency_ms: int) -> None:
        self.last_stt_provider = provider
        self.last_stt_latency_ms = latency_ms
        if self.stt_router is not None and hasattr(self.stt_router, "_set_last_stt"):
            self.stt_router._set_last_stt(provider, latency_ms)

    def record_audio(
        self,
        sample_rate: int = 16000,
        wait_for_start: bool = True,
    ) -> np.ndarray:
        """Record mono float32 audio using push-to-talk Enter prompts."""
        if wait_for_start:
            input("Press Enter to start speaking...")

        chunks: list[np.ndarray] = []

        def _audio_callback(
            indata: np.ndarray,
            _frames: int,
            _time_info: Any,
            status: sd.CallbackFlags,
        ) -> None:
            if status:
                print(f"[Audio warning] {status}", file=sys.stderr)
            chunks.append(indata.copy())

        with sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            callback=_audio_callback,
        ):
            input("Listening... Press Enter to stop.")

        if not chunks:
            return np.array([], dtype=np.float32)

        return np.concatenate(chunks, axis=0).reshape(-1).astype(np.float32)

    @staticmethod
    def _collect_transcript(segments: Any) -> str:
        """Join non-empty Whisper segment strings into a single transcript."""
        parts = [segment.text.strip() for segment in segments if segment.text.strip()]
        return " ".join(parts)

    def _transcribe_local(
        self,
        audio: np.ndarray,
        initial_prompt: str | None = None,
    ) -> str:
        kwargs: dict[str, Any] = {"vad_filter": True}
        if initial_prompt:
            kwargs["initial_prompt"] = initial_prompt
        segments, _info = self.stt_model.transcribe(audio, **kwargs)
        return self._collect_transcript(segments)

    def transcribe_with_meta(
        self,
        audio: np.ndarray,
        sample_rate: int = STT_SAMPLE_RATE,
        language: str | None = "en",
    ) -> tuple[str, str, int]:
        """Gate noise/duration, transcribe with vocab prompt, filter hallucinations."""
        default_provider = "local" if self.stt_mode == "local" else "groq"
        if audio.size == 0:
            print("[STT] Skipped clip (empty audio buffer)")
            return "", default_provider, 0

        mono = np.asarray(audio, dtype=np.float32).reshape(-1)
        duration_sec = mono.size / float(sample_rate) if sample_rate > 0 else 0.0
        min_duration = _env_float("STT_MIN_DURATION_SEC", DEFAULT_STT_MIN_DURATION_SEC)
        min_rms = _env_float("STT_MIN_RMS", DEFAULT_STT_MIN_RMS)
        rms = float(np.sqrt(np.mean(mono * mono)))

        if duration_sec < min_duration:
            print(
                f"[STT] Skipped clip (too short: {duration_sec:.2f}s < {min_duration:.2f}s)"
            )
            return "", default_provider, 0

        if rms < min_rms:
            print(
                f"[STT] Skipped clip (below noise floor: rms={rms:.4f} < {min_rms:.4f})"
            )
            return "", default_provider, 0

        stt_mode = self.stt_mode
        cloud_model = getattr(
            self.stt_router, "cloud_stt_model", DEFAULT_CLOUD_STT_MODEL
        )
        vocab_prompt = _get_stt_vocab_prompt() or None
        t0 = time.perf_counter()

        if stt_mode in {"hybrid", "cloud"}:
            wav_bytes = _float32_to_wav_bytes(mono, sample_rate=sample_rate)
            try:
                text, provider = self.stt_router.transcribe(
                    wav_bytes,
                    filename="audio.wav",
                    language=language,
                    prompt=vocab_prompt,
                )
            except Exception:
                if stt_mode == "cloud":
                    raise
            else:
                latency_ms = int(round((time.perf_counter() - t0) * 1000))
                self._record_stt_meta(provider, latency_ms)
                if is_hallucination(text):
                    print(f"[STT] Filtered hallucination ({provider}): {text!r}")
                    return "", provider, latency_ms
                print(
                    f"[STT] {provider} ({cloud_model}) transcribed in {latency_ms} ms"
                )
                return text, provider, latency_ms

        text = self._transcribe_local(mono, initial_prompt=vocab_prompt)
        latency_ms = int(round((time.perf_counter() - t0) * 1000))
        self._record_stt_meta("local", latency_ms)
        if is_hallucination(text):
            print(f"[STT] Filtered hallucination (local): {text!r}")
            return "", "local", latency_ms
        print(
            f"[STT] local (faster-whisper/{STT_MODEL_SIZE}) transcribed in {latency_ms} ms"
        )
        return text, "local", latency_ms

    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe a mono float32 audio array using Hybrid STT."""
        text, _provider, _latency_ms = self.transcribe_with_meta(audio)
        return text

    def transcribe_bytes_with_meta(
        self,
        audio_bytes: bytes,
        language: str | None = "en",
    ) -> tuple[str, str, int]:
        """Decode audio bytes (WebM/Opus or WAV) to 16 kHz mono and return (text, provider, latency_ms)."""
        if not audio_bytes:
            return "", "local" if self.stt_mode == "local" else "groq", 0

        resampler = av.audio.resampler.AudioResampler(
            format="s16",
            layout="mono",
            rate=STT_SAMPLE_RATE,
        )
        pcm_chunks: list[np.ndarray] = []

        with av.open(io.BytesIO(audio_bytes), mode="r") as container:
            for frame in container.decode(audio=0):
                for resampled in resampler.resample(frame):
                    pcm_chunks.append(resampled.to_ndarray().reshape(-1))
            for resampled in resampler.resample(None):
                pcm_chunks.append(resampled.to_ndarray().reshape(-1))

        if not pcm_chunks:
            return "", "local" if self.stt_mode == "local" else "groq", 0

        pcm_s16 = np.concatenate(pcm_chunks)
        audio = pcm_s16.astype(np.float32) / 32768.0
        return self.transcribe_with_meta(
            audio,
            sample_rate=STT_SAMPLE_RATE,
            language=language,
        )

    def transcribe_bytes(self, audio_bytes: bytes) -> str:
        """Decode audio bytes (e.g., WebM/Opus or WAV) to 16 kHz mono and transcribe."""
        text, _provider, _latency_ms = self.transcribe_bytes_with_meta(audio_bytes)
        return text

    def _synthesize_local(self, text: str) -> tuple[np.ndarray, int]:
        """Synthesize a text chunk locally with kokoro-onnx."""
        kokoro = self.tts_pipeline
        samples, sample_rate = kokoro.create(
            text,
            voice=self.kokoro_voice,
            speed=self.kokoro_speed,
            lang=_kokoro_lang_for_voice(self.kokoro_voice),
            trim=True,
        )
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        self.last_tts_provider = "local"
        if self.stt_router is not None and hasattr(self.stt_router, "_set_last_tts"):
            self.stt_router._set_last_tts("local")
        return audio, int(sample_rate)

    def _synthesize_cloud(self, text: str) -> tuple[np.ndarray, int]:
        """Synthesize a text chunk via Groq Orpheus and decode WAV bytes to float32 PCM."""
        wav_bytes, provider = self.stt_router.synthesize_speech(text)
        if not wav_bytes:
            return np.array([], dtype=np.float32), TTS_SAMPLE_RATE
        audio, sample_rate = sf.read(io.BytesIO(wav_bytes), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        self.last_tts_provider = provider
        return np.asarray(audio, dtype=np.float32).reshape(-1), int(sample_rate)

    def _synthesize_with_meta(self, text: str) -> tuple[np.ndarray, int, str]:
        """Route TTS through Groq Orpheus / kokoro-onnx according to TTS_MODE."""
        mode = self.tts_mode
        if mode in {"hybrid", "cloud"}:
            try:
                audio, sr = self._synthesize_cloud(text)
                return audio, sr, "groq"
            except Exception as exc:
                if mode == "cloud":
                    raise
                print(
                    f"[TTS] Cloud synthesis failed ({type(exc).__name__}: {exc}); "
                    "using local kokoro-onnx."
                )

        audio, sr = self._synthesize_local(text)
        return audio, sr, "local"

    def _iter_audio_chunks(self, cleaned_text: str) -> Iterator[tuple[np.ndarray, int]]:
        """Yield (float32_pcm, sample_rate) chunks sentence by sentence."""
        parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned_text) if p.strip()]
        if not parts:
            return
        for part in parts:
            audio, sr, _provider = self._synthesize_with_meta(part)
            if audio.size > 0:
                yield audio, sr

    def _synthesize(self, text: str) -> np.ndarray:
        """Generate concatenated float32 waveform samples for the given text."""
        audio, _sr, _provider = self._synthesize_with_meta(text)
        return audio

    @staticmethod
    def _encode_wav(audio: np.ndarray, sample_rate: int = TTS_SAMPLE_RATE) -> bytes:
        """Encode float32 audio samples into a PCM_16 WAV buffer."""
        buf = io.BytesIO()
        sf.write(buf, audio, sample_rate, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    def iter_wav_chunks(self, text: str) -> Iterator[bytes]:
        """Sanitize text and yield WAV byte chunks sentence by sentence."""
        cleaned = clean_for_speech(text)
        if not cleaned:
            return

        for chunk, sr in self._iter_audio_chunks(cleaned):
            yield self._encode_wav(chunk, sample_rate=sr)

    def synthesize_sentence_wav(self, sentence: str) -> bytes:
        """Sanitize a single sentence and encode its synthesized audio as WAV bytes."""
        cleaned = clean_for_speech(sentence)
        if not cleaned:
            return b""

        audio, sr, _provider = self._synthesize_with_meta(cleaned)
        if audio.size == 0:
            return b""

        return self._encode_wav(audio, sample_rate=sr)

    def synthesize_wav_bytes(self, text: str) -> bytes:
        """Synthesize text and return a PCM_16 WAV byte buffer."""
        return self.synthesize_sentence_wav(text)

    @staticmethod
    def _drain_queue(q: queue.Queue[Any]) -> None:
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break

    def speak_stream(
        self,
        sentence_queue: queue.Queue[str | None],
        cancel_event: threading.Event,
        on_playback_start: Callable[[], None] | None = None,
        on_audio_level: Callable[[float], None] | None = None,
    ) -> None:
        """Gapless producer-consumer streaming TTS with instant barge-in cancellation."""
        audio_queue: queue.Queue[tuple[np.ndarray, int] | None] = queue.Queue()

        def _synth_worker() -> None:
            try:
                while not cancel_event.is_set():
                    try:
                        sentence = sentence_queue.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    if sentence is None or cancel_event.is_set():
                        break
                    cleaned = clean_for_speech(sentence)
                    if not cleaned:
                        continue
                    try:
                        audio, sr, _provider = self._synthesize_with_meta(cleaned)
                    except Exception as exc:
                        print(f"[TTS] Synthesis error: {exc}", file=sys.stderr)
                        continue
                    if cancel_event.is_set():
                        break
                    if audio.size > 0:
                        audio_queue.put((audio, sr))
            finally:
                audio_queue.put(None)

        synth_thread = threading.Thread(
            target=_synth_worker,
            name="jarvis-tts-synth-worker",
            daemon=True,
        )
        synth_thread.start()

        playback_started = False
        out_stream: sd.OutputStream | None = None
        stream_sr: int | None = None
        last_level_emit = 0.0

        def _close_output_stream(*, abort: bool = False) -> None:
            nonlocal out_stream, stream_sr
            if out_stream is not None:
                try:
                    if abort:
                        out_stream.abort()
                    else:
                        out_stream.stop()
                    out_stream.close()
                except Exception:
                    pass
                out_stream = None
                stream_sr = None

        try:
            while not cancel_event.is_set():
                try:
                    item = audio_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                try:
                    if item is None or cancel_event.is_set():
                        break

                    audio, sr = item
                    if out_stream is None or stream_sr != sr:
                        _close_output_stream(abort=False)
                        out_stream = sd.OutputStream(
                            samplerate=sr,
                            channels=1,
                            dtype="float32",
                        )
                        out_stream.start()
                        stream_sr = sr

                    if not playback_started:
                        playback_started = True
                        if on_playback_start is not None:
                            on_playback_start()

                    idx = 0
                    total = audio.size
                    while idx < total:
                        if cancel_event.is_set():
                            _close_output_stream(abort=True)
                            sd.stop()
                            break
                        block = audio[idx : idx + _PLAYBACK_BLOCK_SAMPLES]
                        idx += _PLAYBACK_BLOCK_SAMPLES
                        if on_audio_level is not None:
                            now = time.monotonic()
                            if (now - last_level_emit) >= 0.04:
                                last_level_emit = now
                                rms = float(np.sqrt(np.mean(block * block)))
                                on_audio_level(min(1.0, max(0.0, rms * 4.0)))
                        out_stream.write(block.reshape(-1, 1))
                finally:
                    audio_queue.task_done()
        finally:
            aborted = cancel_event.is_set()
            _close_output_stream(abort=aborted)
            if aborted:
                sd.stop()
                self._drain_queue(sentence_queue)
                self._drain_queue(audio_queue)
            else:
                # Ensure all queued audio finished before exiting & wait post-speech cooldown.
                while not audio_queue.empty():
                    try:
                        audio_queue.get_nowait()
                        audio_queue.task_done()
                    except queue.Empty:
                        break
            synth_thread.join(timeout=2.0)
            if not aborted and playback_started and POST_SPEECH_COOLDOWN_SECONDS > 0:
                time.sleep(POST_SPEECH_COOLDOWN_SECONDS)

    def speak(self, text: str) -> None:
        """Synthesize text and play it through the default speaker."""
        cleaned = clean_for_speech(text)
        if not cleaned:
            return

        audio, sr, _provider = self._synthesize_with_meta(cleaned)
        if audio.size == 0:
            return

        sd.play(audio, samplerate=sr)
        sd.wait()
