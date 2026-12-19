"""Wake-word listener ("Hey Jarvis") with chime and silence-based recording."""

from pathlib import Path
import queue
import sys
import threading
import time
from typing import Callable

import numpy as np
import openwakeword
from openwakeword.model import Model
import sounddevice as sd

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 1280  # 80 ms at 16 kHz
THRESHOLD = 0.5
COOLDOWN_SECONDS = 2.0
SILENCE_DURATION_SECONDS = 1.5
MAX_RECORD_SECONDS = 12.0
SILENCE_RMS_THRESHOLD = 0.015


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
    ) -> np.ndarray:
        """Record 16 kHz audio chunks until 1.5s of silence or 12s max duration."""
        recorded: list[np.ndarray] = []
        chunk_duration = CHUNK_SAMPLES / SAMPLE_RATE
        silence_seconds = 0.0
        total_seconds = 0.0
        speech_detected = False

        while not self.stop_event.is_set() and total_seconds < self.max_record_seconds:
            try:
                chunk = audio_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            recorded.append(chunk)
            total_seconds += chunk_duration

            chunk_f32 = chunk.astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(chunk_f32 * chunk_f32)))
            if rms >= self.silence_rms_threshold:
                speech_detected = True
                silence_seconds = 0.0
            else:
                silence_seconds += chunk_duration

            if speech_detected and silence_seconds >= self.silence_duration:
                break
            if not speech_detected and total_seconds >= max(3.0, self.silence_duration * 2):
                break

        if not recorded:
            return np.array([], dtype=np.float32)

        pcm_i16 = np.concatenate(recorded).reshape(-1)
        return (pcm_i16.astype(np.float32) / 32768.0).astype(np.float32)

    def listen_once(
        self,
        on_wake: Callable[[], None] | None = None,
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
                    audio = self._record_until_silence(audio_queue)
                    self.model.reset()
                    self._last_trigger_time = time.monotonic()
                    return audio

        return None

    def run(
        self,
        on_command: Callable[[np.ndarray], None],
        on_wake: Callable[[], None] | None = None,
    ) -> None:
        """Continuously listen for wake words and invoke `on_command` until stopped."""
        while not self.stop_event.is_set():
            audio = self.listen_once(on_wake=on_wake)
            if audio is None or self.stop_event.is_set():
                break
            if audio.size > 0:
                on_command(audio)
