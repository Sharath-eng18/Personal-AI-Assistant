"""Wake-word listener ("Hey Jarvis") with chime and silence-based recording."""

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

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 1280  # 80 ms at 16 kHz
VAD_FRAME_SAMPLES = 512  # 32 ms at 16 kHz (Silero VAD ONNX frame size)
PREROLL_MS = 400
PREROLL_CHUNKS = max(1, round(PREROLL_MS / (CHUNK_SAMPLES / SAMPLE_RATE * 1000)))
THRESHOLD = 0.5
VAD_THRESHOLD = float(os.getenv("JARVIS_VAD_THRESHOLD", "0.5"))
COOLDOWN_SECONDS = 2.0
SILENCE_DURATION_SECONDS = max(0.2, int(os.getenv("STT_SILENCE_MS", "600")) / 1000.0)
MAX_RECORD_SECONDS = 18.0
SILENCE_RMS_THRESHOLD = float(os.getenv("STT_MIN_RMS", "0.008"))


def _ensure_hey_jarvis_model() -> None:
    """Download the pretrained hey_jarvis ONNX model if not already cached."""
    model_info = openwakeword.MODELS.get("hey_jarvis", {})
    model_path = model_info.get("model_path")
    if model_path and Path(model_path).with_suffix(".onnx").is_file():
        return
    openwakeword.utils.download_models(["hey_jarvis"])


class WakeWordListener:
    """Streams mic audio to openWakeWord and records commands until silence."""

    def __init__(
        self,
        threshold: float = THRESHOLD,
        cooldown_seconds: float = COOLDOWN_SECONDS,
        silence_duration: float = SILENCE_DURATION_SECONDS,
        max_record_seconds: float = MAX_RECORD_SECONDS,
        silence_rms_threshold: float = SILENCE_RMS_THRESHOLD,
    ) -> None:
        _ensure_hey_jarvis_model()
        self.model = Model(
            wakeword_models=["hey_jarvis"],
            inference_framework="onnx",
            vad_threshold=0.5,
        )
        self.threshold = threshold
        self.cooldown_seconds = cooldown_seconds
        self.silence_duration = silence_duration
        self.max_record_seconds = max_record_seconds
        self.silence_rms_threshold = silence_rms_threshold
        self.stop_event = threading.Event()
        self.paused_event = threading.Event()
        self._last_trigger_time = 0.0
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

    def _chunk_has_speech(self, chunk_f32: np.ndarray, vad_tail: np.ndarray) -> tuple[bool, np.ndarray]:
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
            if prob >= VAD_THRESHOLD:
                speech = True
            idx += VAD_FRAME_SAMPLES
        return speech, buf[idx:]

    def pause(self) -> None:
        """Pause wake-word detection (e.g. while Jarvis is speaking)."""
        self.paused_event.set()

    def resume(self) -> None:
        """Reset prediction state and resume wake-word detection."""
        self.model.reset()
        self._last_trigger_time = time.monotonic()
        self.paused_event.clear()

    def stop(self) -> None:
        """Signal the listener loop to stop cleanly."""
        self.stop_event.set()

    def reset_stop(self) -> None:
        """Clear stop/pause flags so the listener can be restarted."""
        self.model.reset()
        self.paused_event.clear()
        self.stop_event.clear()

    @staticmethod
    def _play_chime() -> None:
        """Play a gentle generated two-tone sine chime via numpy + sounddevice."""
        sr = 24000
        tone_len = int(sr * 0.09)
        t = np.linspace(0.0, 0.09, tone_len, endpoint=False, dtype=np.float32)
        env = np.sin(np.pi * np.linspace(0.0, 1.0, tone_len, dtype=np.float32))
        tone1 = 0.14 * env * np.sin(2.0 * np.pi * 784.0 * t)
        tone2 = 0.14 * env * np.sin(2.0 * np.pi * 1046.5 * t)
        gap = np.zeros(int(sr * 0.025), dtype=np.float32)
        chime = np.concatenate([tone1, gap, tone2]).astype(np.float32)
        sd.play(chime, samplerate=sr)
        sd.wait()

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
    ) -> np.ndarray:
        """Record speech using a ~400 ms pre-speech ring buffer and tuned Silero VAD cutoff."""
        preroll: deque[np.ndarray] = deque(maxlen=PREROLL_CHUNKS)
        recorded: list[np.ndarray] = []
        chunk_duration = CHUNK_SAMPLES / SAMPLE_RATE
        silence_seconds = 0.0
        total_seconds = 0.0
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
                    elif total_seconds >= max(3.5, self.silence_duration * 4):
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

        if not recorded:
            return np.array([], dtype=np.float32)

        pcm_i16 = np.concatenate(recorded).reshape(-1)
        return (pcm_i16.astype(np.float32) / 32768.0).astype(np.float32)

    def listen_once(
        self,
        on_wake: Callable[[], None] | None = None,
        on_audio_level: Callable[[float], None] | None = None,
    ) -> np.ndarray | None:
        """Listen for 'Hey Jarvis', chime, and return the spoken command audio."""
        audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=100)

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

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=CHUNK_SAMPLES,
            callback=_callback,
        ):
            while not self.stop_event.is_set():
                try:
                    chunk = audio_queue.get(timeout=0.2)
                except queue.Empty:
                    continue

                if self.paused_event.is_set():
                    continue

                scores = self.model.predict(chunk)
                score = float(scores.get("hey_jarvis", 0.0))
                now = time.monotonic()
                if (
                    score > self.threshold
                    and (now - self._last_trigger_time) >= self.cooldown_seconds
                ):
                    self._last_trigger_time = now
                    if on_wake is not None:
                        on_wake()
                    self._play_chime()
                    self._drain_queue(audio_queue)
                    audio = self._record_until_silence(
                        audio_queue, on_audio_level=on_audio_level
                    )
                    self.model.reset()
                    self._last_trigger_time = time.monotonic()
                    return audio

        return None

    def run(
        self,
        on_command: Callable[[np.ndarray], None],
        on_wake: Callable[[], None] | None = None,
        on_audio_level: Callable[[float], None] | None = None,
    ) -> None:
        """Continuously listen for wake words and invoke `on_command` until stopped."""
        while not self.stop_event.is_set():
            audio = self.listen_once(
                on_wake=on_wake,
                on_audio_level=on_audio_level,
            )
            if audio is None or self.stop_event.is_set():
                break
            if audio.size > 0:
                on_command(audio)
