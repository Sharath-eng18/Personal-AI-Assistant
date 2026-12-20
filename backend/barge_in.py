"""Real-time Silero VAD barge-in monitor for interrupting Jarvis mid-speech."""

from collections import deque
import math
import os
import queue
import sys
import threading
from typing import Callable

import numpy as np
from silero_vad import load_silero_vad
import sounddevice as sd
import torch

VAD_SAMPLE_RATE = 16000
VAD_FRAME_SAMPLES = 512  # 32 ms per frame at 16 kHz (Silero VAD ONNX frame size)
BARGE_IN_ENABLED_DEFAULT = False
BARGE_IN_VAD_THRESHOLD = float(os.getenv("JARVIS_BARGE_IN_THRESHOLD", "0.65"))
BARGE_IN_SPEECH_MS = int(os.getenv("JARVIS_BARGE_IN_SPEECH_MS", "300"))
PREROLL_MS = 400
PREROLL_FRAMES = math.ceil(PREROLL_MS / (VAD_FRAME_SAMPLES / VAD_SAMPLE_RATE * 1000))
POST_BARGE_SILENCE_SECONDS = max(0.2, int(os.getenv("STT_SILENCE_MS", "600")) / 1000.0)
POST_BARGE_MAX_SECONDS = 18.0
SILENCE_RMS_THRESHOLD = float(os.getenv("STT_MIN_RMS", "0.008"))

_TRUTHY = frozenset({"1", "true", "yes", "on"})


def is_barge_in_enabled() -> bool:
    """Return True only when BARGE_IN_ENABLED is explicitly enabled in env (default: false)."""
    raw = os.getenv("BARGE_IN_ENABLED", "false").strip().lower()
    return raw in _TRUTHY


class BargeInMonitor:
    """Monitors microphone input with Silero VAD ONNX while Jarvis is speaking."""

    def __init__(
        self,
        threshold: float = BARGE_IN_VAD_THRESHOLD,
        sustained_speech_ms: int = BARGE_IN_SPEECH_MS,
        silence_duration: float = POST_BARGE_SILENCE_SECONDS,
        max_record_seconds: float = POST_BARGE_MAX_SECONDS,
    ) -> None:
        self.vad_model = load_silero_vad(onnx=True)
        self.threshold = threshold
        self.sustained_speech_ms = sustained_speech_ms
        self.silence_duration = silence_duration
        self.max_record_seconds = max_record_seconds
        self.required_speech_frames = max(
            1, math.ceil(sustained_speech_ms / (VAD_FRAME_SAMPLES / VAD_SAMPLE_RATE * 1000))
        )

    def _capture_after_barge(
        self,
        audio_queue: queue.Queue[np.ndarray],
        preroll: deque[np.ndarray],
        stop_watching_event: threading.Event,
    ) -> np.ndarray:
        """Continue capturing the interrupting user command until silence."""
        recorded: list[np.ndarray] = list(preroll)
        frame_seconds = VAD_FRAME_SAMPLES / VAD_SAMPLE_RATE
        silence_seconds = 0.0
        total_seconds = len(recorded) * frame_seconds
        speech_seen = True

        while (
            not stop_watching_event.is_set()
            and total_seconds < self.max_record_seconds
        ):
            try:
                frame = audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            recorded.append(frame)
            total_seconds += frame_seconds

            prob = float(self.vad_model(torch.from_numpy(frame), VAD_SAMPLE_RATE))
            rms = float(np.sqrt(np.mean(frame * frame)))
            if prob >= self.threshold or rms >= SILENCE_RMS_THRESHOLD:
                speech_seen = True
                silence_seconds = 0.0
            else:
                silence_seconds += frame_seconds

            if speech_seen and silence_seconds >= self.silence_duration:
                break

        if not recorded:
            return np.array([], dtype=np.float32)

        return np.concatenate(recorded).reshape(-1).astype(np.float32)

    def watch_during_playback(
        self,
        cancel_event: threading.Event,
        stop_watching_event: threading.Event,
        on_barge_in: Callable[[], None] | None = None,
    ) -> np.ndarray | None:
        """Listen via Silero VAD while Jarvis speaks; disabled unless BARGE_IN_ENABLED=true."""
        if not is_barge_in_enabled():
            return None

        audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=200)
        preroll: deque[np.ndarray] = deque(
            maxlen=max(PREROLL_FRAMES, self.required_speech_frames + 4)
        )

        def _callback(
            indata: np.ndarray,
            _frames: int,
            _time_info: object,
            status: sd.CallbackFlags,
        ) -> None:
            if status:
                print(f"[BargeIn Audio warning] {status}", file=sys.stderr)
            frame = indata[:, 0].copy()
            try:
                audio_queue.put_nowait(frame)
            except queue.Full:
                pass

        self.vad_model.reset_states()
        speech_frames = 0
        miss_frames = 0

        try:
            with sd.InputStream(
                samplerate=VAD_SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=VAD_FRAME_SAMPLES,
                callback=_callback,
            ):
                while (
                    not stop_watching_event.is_set()
                    and not cancel_event.is_set()
                ):
                    try:
                        frame = audio_queue.get(timeout=0.08)
                    except queue.Empty:
                        continue

                    preroll.append(frame)
                    prob = float(self.vad_model(torch.from_numpy(frame), VAD_SAMPLE_RATE))

                    if prob >= self.threshold:
                        speech_frames += 1
                        miss_frames = 0
                    else:
                        miss_frames += 1
                        if miss_frames >= 2:
                            speech_frames = 0

                    if speech_frames >= self.required_speech_frames:
                        cancel_event.set()
                        sd.stop()
                        if on_barge_in is not None:
                            on_barge_in()
                        return self._capture_after_barge(
                            audio_queue, preroll, stop_watching_event
                        )
        finally:
            self.vad_model.reset_states()

        return None
