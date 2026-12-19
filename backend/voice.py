"""Local STT (faster-whisper) and TTS (kokoro) voice engine for Jarvis."""

import io
import queue
import re
import sys
import threading
import time
from typing import Any, Callable, Iterator

import av
import emoji
from faster_whisper import WhisperModel
from kokoro import KPipeline
import numpy as np
import sounddevice as sd
import soundfile as sf

STT_MODEL_SIZE = "base.en"
TTS_LANG_CODE = "b"
TTS_VOICE = "bm_george"
TTS_SAMPLE_RATE = 24000

_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_LIST_DASH_RE = re.compile(r"(?m)^\s*[-+]\s+")
_MARKDOWN_CHARS_RE = re.compile(r"[*_~`#>\uff0a\u2217\u204e\u2731\u2022\u2023\u25e6\u25aa\u25ab\u25b8\u25ba\u00b7]+")
_WHITESPACE_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_PATTERN = r"(?<=[.!?])\s+|\n+"


def clean_for_speech(text: str) -> str:
    """Strip emojis, code blocks, and Markdown symbols for clean TTS output."""
    cleaned = emoji.replace_emoji(text, replace="")
    cleaned = _FENCED_CODE_RE.sub(" code snippet omitted. ", cleaned)
    cleaned = _MARKDOWN_LINK_RE.sub(r"\1", cleaned)
    cleaned = _LIST_DASH_RE.sub(" ", cleaned)
    cleaned = _MARKDOWN_CHARS_RE.sub("", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


class VoiceEngine:
    """Keeps local Whisper STT and Kokoro TTS models warm in memory."""

    def __init__(self) -> None:
        self.stt_model = WhisperModel(
            STT_MODEL_SIZE,
            device="cpu",
            compute_type="int8",
        )
        self.tts_pipeline = KPipeline(lang_code=TTS_LANG_CODE)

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

    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe a mono float32 audio array with faster-whisper."""
        if audio.size == 0:
            return ""

        segments, _info = self.stt_model.transcribe(audio, vad_filter=True)
        return self._collect_transcript(segments)

    def transcribe_bytes(self, audio_bytes: bytes) -> str:
        """Decode audio bytes (e.g., WebM/Opus or WAV) to 16 kHz mono and transcribe."""
        if not audio_bytes:
            return ""

        resampler = av.audio.resampler.AudioResampler(
            format="s16",
            layout="mono",
            rate=16000,
        )
        pcm_chunks: list[np.ndarray] = []

        with av.open(io.BytesIO(audio_bytes), mode="r") as container:
            for frame in container.decode(audio=0):
                for resampled in resampler.resample(frame):
                    pcm_chunks.append(resampled.to_ndarray().reshape(-1))
            for resampled in resampler.resample(None):
                pcm_chunks.append(resampled.to_ndarray().reshape(-1))

        if not pcm_chunks:
            return ""

        pcm_s16 = np.concatenate(pcm_chunks)
        audio = pcm_s16.astype(np.float32) / 32768.0
        return self.transcribe(audio)

    def _iter_audio_chunks(self, cleaned_text: str) -> Iterator[np.ndarray]:
        """Yield normalized float32 audio chunks from Kokoro sentence by sentence."""
        for _graphemes, _phonemes, chunk in self.tts_pipeline(
            cleaned_text,
            voice=TTS_VOICE,
            split_pattern=_SENTENCE_SPLIT_PATTERN,
        ):
            if chunk is None:
                continue
            if hasattr(chunk, "detach"):
                chunk = chunk.detach().cpu().numpy()
            arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
            if arr.size > 0:
                yield arr

    def _synthesize(self, text: str) -> np.ndarray:
        """Generate concatenated float32 waveform samples for the given text."""
        audio_chunks = list(self._iter_audio_chunks(text))
        if not audio_chunks:
            return np.array([], dtype=np.float32)

        return np.concatenate(audio_chunks).astype(np.float32)

    @staticmethod
    def _encode_wav(audio: np.ndarray) -> bytes:
        """Encode float32 audio samples into a 24000 Hz PCM_16 WAV buffer."""
        buf = io.BytesIO()
        sf.write(buf, audio, TTS_SAMPLE_RATE, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    def iter_wav_chunks(self, text: str) -> Iterator[bytes]:
        """Sanitize text and yield 24000 Hz WAV byte chunks as Kokoro generates them."""
        cleaned = clean_for_speech(text)
        if not cleaned:
            return

        for chunk in self._iter_audio_chunks(cleaned):
            yield self._encode_wav(chunk)

    def synthesize_sentence_wav(self, sentence: str) -> bytes:
        """Sanitize a single sentence and encode its Kokoro audio as WAV bytes."""
        cleaned = clean_for_speech(sentence)
        if not cleaned:
            return b""

        audio = self._synthesize(cleaned)
        if audio.size == 0:
            return b""

        return self._encode_wav(audio)

    def synthesize_wav_bytes(self, text: str) -> bytes:
        """Synthesize text with Kokoro and return a 24000 Hz WAV byte buffer."""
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
    ) -> None:
        """Synthesize and play queued sentences sequentially, aborting cleanly on cancel."""
        audio_queue: queue.Queue[np.ndarray | None] = queue.Queue()

        def _synth_worker() -> None:
            try:
                while not cancel_event.is_set():
                    try:
                        sentence = sentence_queue.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if sentence is None or cancel_event.is_set():
                        break
                    cleaned = clean_for_speech(sentence)
                    if not cleaned:
                        continue
                    audio = self._synthesize(cleaned)
                    if cancel_event.is_set():
                        break
                    if audio.size > 0:
                        audio_queue.put(audio)
            finally:
                audio_queue.put(None)

        synth_thread = threading.Thread(
            target=_synth_worker,
            name="jarvis-tts-synth-worker",
            daemon=True,
        )
        synth_thread.start()

        playback_started = False
        try:
            while not cancel_event.is_set():
                try:
                    audio = audio_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                if audio is None or cancel_event.is_set():
                    break

                if not playback_started:
                    playback_started = True
                    if on_playback_start is not None:
                        on_playback_start()

                sd.play(audio, samplerate=TTS_SAMPLE_RATE)
                duration = len(audio) / TTS_SAMPLE_RATE
                deadline = time.monotonic() + duration
                while time.monotonic() < deadline:
                    if cancel_event.is_set():
                        sd.stop()
                        break
                    stream = sd.get_stream()
                    if stream is not None and not stream.active:
                        break
                    time.sleep(0.03)
                else:
                    if not cancel_event.is_set():
                        sd.wait()
        finally:
            if cancel_event.is_set():
                sd.stop()
                self._drain_queue(sentence_queue)
                self._drain_queue(audio_queue)
            synth_thread.join(timeout=2.0)

    def speak(self, text: str) -> None:
        """Synthesize text with Kokoro and play it through the default speaker."""
        cleaned = clean_for_speech(text)
        if not cleaned:
            return

        audio = self._synthesize(cleaned)
        if audio.size == 0:
            return

        sd.play(audio, samplerate=TTS_SAMPLE_RATE)
        sd.wait()
