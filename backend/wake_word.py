"""Wake-word listener ("Hey Jarvis") with patience, chime, one-breath capture, and follow-up window."""

from collections import deque
import os
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any, Callable

import numpy as np
import openwakeword
from openwakeword.model import Model
import sounddevice as sd

from backend.voice import play_wake_chime

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 1280  # 80 ms at 16 kHz
VAD_FRAME_SAMPLES = 512  # 32 ms at 16 kHz (Silero VAD ONNX frame size)
PREROLL_MS = 400
PREROLL_CHUNKS = max(1, round(PREROLL_MS / (CHUNK_SAMPLES / SAMPLE_RATE * 1000)))
ONE_BREATH_PREROLL_CHUNKS = 2  # ~160 ms trailing frames handed directly to STT

DEFAULT_THRESHOLD = 0.60
DEFAULT_PATIENCE = 2
DEFAULT_VAD_THRESHOLD = 0.5
DEFAULT_COOLDOWN_SEC = 1.5
DEFAULT_FOLLOW_UP_SEC = 5.0
SILENCE_DURATION_SECONDS = max(0.2, int(os.getenv("STT_SILENCE_MS", "600")) / 1000.0)
MAX_RECORD_SECONDS = 18.0
SILENCE_RMS_THRESHOLD = float(os.getenv("STT_MIN_RMS", "0.008"))
THRESHOLD = float(os.getenv("WAKE_WORD_THRESHOLD", str(DEFAULT_THRESHOLD)))
VAD_THRESHOLD = float(os.getenv("WAKE_WORD_VAD_THRESHOLD", str(DEFAULT_VAD_THRESHOLD)))
COOLDOWN_SECONDS = float(os.getenv("WAKE_WORD_COOLDOWN_SEC", str(DEFAULT_COOLDOWN_SEC)))


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _ensure_hey_jarvis_model() -> None:
    """Download the pretrained hey_jarvis ONNX model if not already cached."""
    model_info = openwakeword.MODELS.get("hey_jarvis", {})
    model_path = model_info.get("model_path")
    if model_path and Path(model_path).with_suffix(".onnx").is_file():
        return
    openwakeword.utils.download_models(["hey_jarvis"])


class WakeWordListener:
    """Persistent-stream wake-word listener with multi-frame patience and follow-up window."""

    def __init__(
        self,
        threshold: float | None = None,
        patience: int | None = None,
        vad_threshold: float | None = None,
        cooldown_seconds: float | None = None,
        follow_up_window_seconds: float | None = None,
        silence_duration: float | None = None,
        max_record_seconds: float = MAX_RECORD_SECONDS,
        silence_rms_threshold: float | None = None,
    ) -> None:
        _ensure_hey_jarvis_model()
        self.threshold = (
            float(threshold)
            if threshold is not None
            else _env_float("WAKE_WORD_THRESHOLD", DEFAULT_THRESHOLD)
        )
        self.patience = max(
            1,
            int(patience)
            if patience is not None
            else _env_int("WAKE_WORD_PATIENCE", DEFAULT_PATIENCE),
        )
        self.vad_threshold = (
            float(vad_threshold)
            if vad_threshold is not None
            else _env_float("WAKE_WORD_VAD_THRESHOLD", DEFAULT_VAD_THRESHOLD)
        )
        self.cooldown_seconds = (
            float(cooldown_seconds)
            if cooldown_seconds is not None
            else _env_float("WAKE_WORD_COOLDOWN_SEC", DEFAULT_COOLDOWN_SEC)
        )
        self.follow_up_window_seconds = max(
            0.0,
            float(follow_up_window_seconds)
            if follow_up_window_seconds is not None
            else _env_float("FOLLOW_UP_WINDOW_SEC", DEFAULT_FOLLOW_UP_SEC),
        )
        self.silence_duration = (
            float(silence_duration)
            if silence_duration is not None
            else max(0.2, _env_float("STT_SILENCE_MS", 600.0) / 1000.0)
        )
        self.max_record_seconds = max_record_seconds
        self.silence_rms_threshold = (
            float(silence_rms_threshold)
            if silence_rms_threshold is not None
            else _env_float("STT_MIN_RMS", 0.008)
        )

        self.model = Model(
            wakeword_models=["hey_jarvis"],
            inference_framework="onnx",
            vad_threshold=self.vad_threshold,
        )
        self.stop_event = threading.Event()
        self.paused_event = threading.Event()
        self._last_trigger_time = 0.0
        self._consecutive_hits = 0
        self._vad_model: Any = None
        self._vad_load_attempted = False

    def _get_vad_model(self) -> Any:
        if not self._vad_load_attempted:
            self._vad_load_attempted = True
            try:
                from silero_vad import load_silero_vad

                self._vad_model = load_silero_vad(onnx=True)
            except Exception as exc:
                print(f"[WakeWord] Silero VAD unavailable ({exc}); using RMS fallback.")
                self._vad_model = None
        return self._vad_model

    def _chunk_has_speech(
        self, chunk_f32: np.ndarray, vad_tail: np.ndarray
    ) -> tuple[bool, np.ndarray]:
        """Detect speech via Silero VAD 512-sample frames, falling back to RMS if unavailable."""
        vad_model = self._get_vad_model()
        if vad_model is None:
            rms = float(np.sqrt(np.mean(chunk_f32 * chunk_f32)))
            return rms >= self.silence_rms_threshold, np.array([], dtype=np.float32)

        import torch

        buf = np.concatenate([vad_tail, chunk_f32]) if vad_tail.size else chunk_f32
        idx = 0
        speech = False
        while idx + VAD_FRAME_SAMPLES <= buf.size:
            frame = buf[idx : idx + VAD_FRAME_SAMPLES]
            prob = float(vad_model(torch.from_numpy(frame), SAMPLE_RATE))
            if prob >= self.vad_threshold:
                speech = True
            idx += VAD_FRAME_SAMPLES
        return speech, buf[idx:]

    def _update_wake_score(self, score: float, now: float) -> bool:
        """Apply cooldown and multi-frame patience to prevent single-frame false triggers."""
        if (now - self._last_trigger_time) < self.cooldown_seconds:
            self._consecutive_hits = 0
            return False

        if score >= self.threshold:
            self._consecutive_hits += 1
        else:
            self._consecutive_hits = 0

        if self._consecutive_hits >= self.patience:
            self._consecutive_hits = 0
            self._last_trigger_time = now
            self.model.reset()
            return True
        return False

    def pause(self) -> None:
        """Pause wake-word detection (e.g. while Jarvis is thinking or speaking)."""
        self.paused_event.set()
        self._consecutive_hits = 0

    def resume(self) -> None:
        """Reset prediction state and resume wake-word detection."""
        self.model.reset()
        self._consecutive_hits = 0
        self._last_trigger_time = time.monotonic()
        self.paused_event.clear()

    def stop(self) -> None:
        """Signal the listener loop to stop cleanly."""
        self.stop_event.set()

    def reset_stop(self) -> None:
        """Clear stop/pause flags so the listener can be restarted."""
        self.model.reset()
        self._consecutive_hits = 0
        self.paused_event.clear()
        self.stop_event.clear()

    @staticmethod
    def _play_chime() -> None:
        """Play the crisp dual-tone rising wake chime (non-blocking)."""
        play_wake_chime(blocking=False)

    @staticmethod
    def _drain_queue(audio_queue: queue.Queue[np.ndarray]) -> None:
        while not audio_queue.empty():
            try:
                audio_queue.get_nowait()
            except queue.Empty:
                break

    def _record_until_silence(
        self,
        audio_queue: queue.Queue[np.ndarray],
        on_audio_level: Callable[[float], None] | None = None,
        initial_preroll: list[np.ndarray] | None = None,
        speech_wait_seconds: float | None = None,
        require_speech: bool = False,
    ) -> np.ndarray:
        """Record speech from an already-open stream with pre-roll and tuned Silero VAD cutoff."""
        preroll: deque[np.ndarray] = deque(maxlen=PREROLL_CHUNKS)
        if initial_preroll:
            for item in initial_preroll:
                preroll.append(item)

        recorded: list[np.ndarray] = []
        chunk_duration = CHUNK_SAMPLES / SAMPLE_RATE
        silence_seconds = 0.0
        total_seconds = 0.0
        wait_limit = (
            speech_wait_seconds
            if speech_wait_seconds is not None
            else max(3.5, self.silence_duration * 4)
        )
        speech_detected = False
        last_level_emit = 0.0
        vad_tail = np.array([], dtype=np.float32)
        vad_model = self._get_vad_model()
        if vad_model is not None:
            vad_model.reset_states()

        try:
            while not self.stop_event.is_set() and total_seconds < self.max_record_seconds:
                try:
                    chunk = audio_queue.get(timeout=0.2)
                except queue.Empty:
                    continue

                total_seconds += chunk_duration
                chunk_f32 = chunk.astype(np.float32) / 32768.0
                rms = float(np.sqrt(np.mean(chunk_f32 * chunk_f32)))

                if on_audio_level is not None:
                    now = time.monotonic()
                    if (now - last_level_emit) >= 0.04:
                        last_level_emit = now
                        normalized = min(1.0, max(0.0, rms * 8.0))
                        on_audio_level(normalized)

                has_speech, vad_tail = self._chunk_has_speech(chunk_f32, vad_tail)
                if not speech_detected:
                    preroll.append(chunk)
                    if has_speech or rms >= max(self.silence_rms_threshold * 1.8, 0.02):
                        speech_detected = True
                        silence_seconds = 0.0
                        recorded.extend(preroll)
                        preroll.clear()
                    elif total_seconds >= wait_limit:
                        break
                else:
                    recorded.append(chunk)
                    if has_speech or rms >= self.silence_rms_threshold:
                        silence_seconds = 0.0
                    else:
                        silence_seconds += chunk_duration

                    if silence_seconds >= self.silence_duration:
                        break
        finally:
            if vad_model is not None:
                vad_model.reset_states()

        if require_speech and not speech_detected:
            return np.array([], dtype=np.float32)
        if not recorded:
            return np.array([], dtype=np.float32)

        pcm_i16 = np.concatenate(recorded).reshape(-1)
        return (pcm_i16.astype(np.float32) / 32768.0).astype(np.float32)

    def capture_follow_up(
        self,
        audio_queue: queue.Queue[np.ndarray],
        timeout_seconds: float | None = None,
        on_audio_level: Callable[[float], None] | None = None,
    ) -> np.ndarray | None:
        """Stay listening on the same live stream for a follow-up utterance."""
        window = (
            self.follow_up_window_seconds
            if timeout_seconds is None
            else max(0.0, float(timeout_seconds))
        )
        if window <= 0 or self.stop_event.is_set():
            return None

        # Discard stale chunks captured while Jarvis was speaking.
        self._drain_queue(audio_queue)
        audio = self._record_until_silence(
            audio_queue,
            on_audio_level=on_audio_level,
            speech_wait_seconds=window,
            require_speech=True,
        )
        if audio.size == 0:
            return None
        return audio

    def _make_audio_stream(
        self, audio_queue: queue.Queue[np.ndarray]
    ) -> sd.InputStream:
        def _callback(
            indata: np.ndarray,
            _frames: int,
            _time_info: object,
            status: sd.CallbackFlags,
        ) -> None:
            if status:
                print(f"[WakeWord Audio warning] {status}", file=sys.stderr)
            chunk = indata[:, 0].copy()
            try:
                audio_queue.put_nowait(chunk)
            except queue.Full:
                pass

        return sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=CHUNK_SAMPLES,
            callback=_callback,
        )

    def _await_wake_and_capture(
        self,
        audio_queue: queue.Queue[np.ndarray],
        on_wake: Callable[[], None] | None = None,
        on_audio_level: Callable[[float], None] | None = None,
    ) -> np.ndarray | None:
        """Wait for 'Hey Jarvis' on an open stream and capture one-breath audio seamlessly."""
        trailing_preroll: deque[np.ndarray] = deque(maxlen=ONE_BREATH_PREROLL_CHUNKS)
        while not self.stop_event.is_set():
            try:
                chunk = audio_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if self.paused_event.is_set():
                trailing_preroll.clear()
                self._consecutive_hits = 0
                continue

            trailing_preroll.append(chunk)
            scores = self.model.predict(chunk)
            score = float(scores.get("hey_jarvis", 0.0))
            if self._update_wake_score(score, time.monotonic()):
                if on_wake is not None:
                    on_wake()
                # Non-blocking chime + hand the SAME live queue directly to STT VAD
                # so one-breath commands ("Hey Jarvis, what time is it?") never clip.
                self._play_chime()
                initial_frames = list(trailing_preroll)
                trailing_preroll.clear()
                audio = self._record_until_silence(
                    audio_queue,
                    on_audio_level=on_audio_level,
                    initial_preroll=initial_frames,
                    require_speech=True,
                )
                self.model.reset()
                self._consecutive_hits = 0
                self._last_trigger_time = time.monotonic()
                return audio

        return None

    def listen_once(
        self,
        on_wake: Callable[[], None] | None = None,
        on_audio_level: Callable[[float], None] | None = None,
    ) -> np.ndarray | None:
        """Open a stream, wait for 'Hey Jarvis', chime, and return the spoken command."""
        audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=120)
        with self._make_audio_stream(audio_queue):
            return self._await_wake_and_capture(
                audio_queue,
                on_wake=on_wake,
                on_audio_level=on_audio_level,
            )

    def run(
        self,
        on_command: Callable[[np.ndarray], Any],
        on_wake: Callable[[], None] | None = None,
        on_audio_level: Callable[[float], None] | None = None,
        on_follow_up_start: Callable[[], None] | None = None,
        on_follow_up_timeout: Callable[[], None] | None = None,
    ) -> None:
        """Keep a single InputStream open for wake word, one-breath STT, and follow-up turns."""
        audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=120)
        with self._make_audio_stream(audio_queue):
            while not self.stop_event.is_set():
                audio = self._await_wake_and_capture(
                    audio_queue,
                    on_wake=on_wake,
                    on_audio_level=on_audio_level,
                )
                if audio is None or self.stop_event.is_set():
                    break

                # Loop seamlessly across follow-up turns while speech continues within the window.
                while audio is not None and audio.size > 0 and not self.stop_event.is_set():
                    turn_result = on_command(audio)
                    # Clear any stale audio recorded while Jarvis was thinking/speaking.
                    self._drain_queue(audio_queue)
                    if (
                        turn_result is False
                        or self.follow_up_window_seconds <= 0
                        or self.stop_event.is_set()
                    ):
                        break

                    if on_follow_up_start is not None:
                        on_follow_up_start()
                    follow_audio = self.capture_follow_up(
                        audio_queue,
                        timeout_seconds=self.follow_up_window_seconds,
                        on_audio_level=on_audio_level,
                    )
                    if follow_audio is None:
                        if on_follow_up_timeout is not None:
                            on_follow_up_timeout()
                        break
                    audio = follow_audio
