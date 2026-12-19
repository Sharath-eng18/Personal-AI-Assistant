"""Interactive voice CLI for Jarvis combining local STT, Ollama, and TTS."""

from pathlib import Path
import sys

# Ensure `python backend/voice_cli.py` resolves `backend.*` imports from jarvis-local/
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.agent import MODEL, ask_jarvis
from backend.voice import VoiceEngine


def main() -> None:
    """Run the push-to-talk Jarvis voice loop."""
    print("Loading Jarvis voice models (faster-whisper + kokoro)...")
    voice = VoiceEngine()
    print(f"Jarvis Voice CLI ready (LLM: {MODEL}).")

    while True:
        try:
            command = input(
                "\nPress Enter to start speaking (or type 'quit' to exit): "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if command.lower() in {"quit", "exit"}:
            print("Goodbye.")
            break

        try:
            audio = voice.record_audio(wait_for_start=False)
            transcript = voice.transcribe(audio)
        except Exception as exc:
            print(f"[Voice Input Error] {exc}")
            continue

        if not transcript:
            print("Didn't catch any speech. Please try again.")
            continue

        print(f"You: {transcript}")

        try:
            reply = ask_jarvis(transcript)
        except Exception as exc:
            print(f"[Agent Error] {exc}")
            continue

        print(f"Jarvis: {reply}")

        try:
            voice.speak(reply)
        except Exception as exc:
            print(f"[Voice Output Error] {exc}")


if __name__ == "__main__":
    main()
