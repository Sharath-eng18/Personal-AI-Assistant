"""Standalone hands-free CLI for Jarvis with strict turn-based TTS (optional barge-in)."""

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
from backend.barge_in import BargeInMonitor, is_barge_in_enabled
from backend.voice import VoiceEngine
from backend.wake_word import WakeWordListener


def _handle_conversation_loop(
    initial_audio: np.ndarray,
    voice: VoiceEngine,
    listener: WakeWordListener,
    barge_in: BargeInMonitor | None,
) -> bool:
    """Strict Listen -> Think -> Speak Completely loop (barge-in only when enabled)."""
    pending_audio: np.ndarray | None = initial_audio
    completed_reply = False

    while pending_audio is not None and pending_audio.size > 0 and not listener.stop_event.is_set():
        # Lock wake-word/mic listening during Thinking (STT + LLM + tools) and Speaking.
        listener.pause()
        transcript, stt_provider, stt_latency_ms = voice.transcribe_with_meta(pending_audio)
        pending_audio = None
        if not transcript:
            print("(No speech detected. Resuming wake-word listener.)")
            return False

        print(f"You: {transcript}  [STT: {stt_provider}, {stt_latency_ms} ms]")
        cancel_event = threading.Event()
        stop_vad_event = threading.Event()
        sentence_queue: queue.Queue[str | None] = queue.Queue()
        barge_result: list[np.ndarray | None] = [None]

        vad_thread: threading.Thread | None = None
        if barge_in is not None and is_barge_in_enabled():
            def _vad_worker() -> None:
                barge_result[0] = barge_in.watch_during_playback(
                    cancel_event=cancel_event,
                    stop_watching_event=stop_vad_event,
                    on_barge_in=lambda: print("\n[Barge-In] Interrupted! Listening..."),
                )

            vad_thread = threading.Thread(
                target=_vad_worker,
                name="jarvis-cli-vad",
                daemon=True,
            )

        tts_thread = threading.Thread(
            target=voice.speak_stream,
            args=(sentence_queue, cancel_event),
            name="jarvis-cli-tts",
            daemon=True,
        )
        tts_thread.start()
        if vad_thread is not None:
            vad_thread.start()

        print("Jarvis: ", end="", flush=True)
        try:
            ask_jarvis_stream(
                transcript,
                on_token=lambda tok: print(tok, end="", flush=True),
                on_sentence=sentence_queue.put,
                cancel_event=cancel_event,
            )
            completed_reply = not cancel_event.is_set()
        except Exception as exc:
            print(f"\n[Agent Error] {exc}")
            cancel_event.set()
            completed_reply = False
        finally:
            sentence_queue.put(None)
            # Wait for every queued TTS sentence to finish playing (+ 300ms cooldown in speak_stream).
            tts_thread.join()
            stop_vad_event.set()
            if vad_thread is not None:
                vad_thread.join()
            print()

        if (
            is_barge_in_enabled()
            and cancel_event.is_set()
            and barge_result[0] is not None
            and barge_result[0].size > 0
        ):
            pending_audio = barge_result[0]

    return completed_reply


def main() -> None:
    """Run the persistent-stream hands-free wake-word loop until interrupted."""
    barge_enabled = is_barge_in_enabled()
    print("Loading Jarvis voice and wake-word models...")
    voice = VoiceEngine()
    listener = WakeWordListener()
    barge_in = BargeInMonitor() if barge_enabled else None
    mode_note = (
        "speak anytime during replies to interrupt"
        if barge_enabled
        else f"strict turn-based mode, {listener.follow_up_window_seconds:.0f}s follow-up window"
    )
    print(
        f'Jarvis Hands-Free CLI ready (LLM: {MODEL}). '
        f'Say "Hey Jarvis" to start ({mode_note}), or press Ctrl+C to quit.'
    )

    def _on_command(audio: np.ndarray) -> bool:
        try:
            return _handle_conversation_loop(audio, voice, listener, barge_in)
        finally:
            if not listener.stop_event.is_set():
                listener.resume()

    try:
        listener.run(
            on_command=_on_command,
            on_wake=lambda: print("\n[Wake Word] 'Hey Jarvis' detected. Listening..."),
            on_follow_up_start=lambda: print("[Follow-Up] Listening for follow-up..."),
            on_follow_up_timeout=lambda: print("[Follow-Up] Window expired; returning to standby."),
        )
    except KeyboardInterrupt:
        print("\nStopping hands-free mode...")
        listener.stop()
    print("Goodbye.")


if __name__ == "__main__":
    main()
