"""Standalone hands-free CLI for Jarvis with streaming TTS and Silero VAD barge-in."""

from pathlib import Path
import queue
import sys
import threading

import numpy as np

# Ensure `python backend/handsfree_cli.py` resolves `backend.*` imports from jarvis-local/
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.agent import MODEL, ask_jarvis_stream
from backend.barge_in import BargeInMonitor
from backend.voice import VoiceEngine
from backend.wake_word import WakeWordListener


def _handle_conversation_loop(
    initial_audio: np.ndarray,
    voice: VoiceEngine,
    listener: WakeWordListener,
    barge_in: BargeInMonitor,
) -> None:
    """Process the woken utterance and any follow-up barge-in interruptions."""
    pending_audio: np.ndarray | None = initial_audio

    while pending_audio is not None and pending_audio.size > 0 and not listener.stop_event.is_set():
        transcript = voice.transcribe(pending_audio)
        pending_audio = None
        if not transcript:
            print("(No speech detected. Resuming wake-word listener.)")
            break

        print(f"You: {transcript}")
        cancel_event = threading.Event()
        stop_vad_event = threading.Event()
        sentence_queue: queue.Queue[str | None] = queue.Queue()
        barge_result: list[np.ndarray | None] = [None]

        def _vad_worker() -> None:
            barge_result[0] = barge_in.watch_during_playback(
                cancel_event=cancel_event,
                stop_watching_event=stop_vad_event,
                on_barge_in=lambda: print("\n[Barge-In] Interrupted! Listening..."),
            )

        listener.pause()
        tts_thread = threading.Thread(
            target=voice.speak_stream,
            args=(sentence_queue, cancel_event),
            name="jarvis-cli-tts",
            daemon=True,
        )
        vad_thread = threading.Thread(
            target=_vad_worker,
            name="jarvis-cli-vad",
            daemon=True,
        )
        tts_thread.start()
        vad_thread.start()

        print("Jarvis: ", end="", flush=True)
        try:
            ask_jarvis_stream(
                transcript,
                on_token=lambda tok: print(tok, end="", flush=True),
                on_sentence=sentence_queue.put,
                cancel_event=cancel_event,
            )
        except Exception as exc:
            print(f"\n[Agent Error] {exc}")
            cancel_event.set()
        finally:
            sentence_queue.put(None)
            tts_thread.join()
            stop_vad_event.set()
            vad_thread.join()
            print()

        if cancel_event.is_set() and barge_result[0] is not None and barge_result[0].size > 0:
            pending_audio = barge_result[0]


def main() -> None:
    """Run the hands-free wake-word loop until interrupted."""
    print("Loading Jarvis voice, wake-word, and Silero VAD models...")
    voice = VoiceEngine()
    listener = WakeWordListener()
    barge_in = BargeInMonitor()
    print(
        f'Jarvis Hands-Free CLI ready (LLM: {MODEL}). '
        'Say "Hey Jarvis" to start, speak anytime during replies to interrupt, '
        'or press Ctrl+C to quit.'
    )

    try:
        while not listener.stop_event.is_set():
            audio = listener.listen_once(
                on_wake=lambda: print("\n[Wake Word] 'Hey Jarvis' detected. Listening...")
            )
            if audio is None:
                break

            try:
                _handle_conversation_loop(audio, voice, listener, barge_in)
            finally:
                if not listener.stop_event.is_set():
                    listener.resume()
    except KeyboardInterrupt:
        print("\nStopping hands-free mode...")
        listener.stop()
    print("Goodbye.")


if __name__ == "__main__":
    main()
