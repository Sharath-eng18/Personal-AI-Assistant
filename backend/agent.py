"""Local CLI text brain and streaming tool-calling loop for Jarvis powered by Ollama."""

from pathlib import Path
import re
import sys
import threading
from typing import Any, Callable

import ollama

# Ensure `python backend/agent.py` resolves `backend.*` imports from jarvis-local/
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.memory import (
    get_all_facts,
    get_recent_messages,
    init_db,
    save_message,
)
from backend.tools import (
    AVAILABLE_TOOLS,
    TOOLS_REQUIRING_APPROVAL,
    control_browser_media,
    create_note,
    forget_fact,
    get_current_time,
    get_system_stats,
    list_files,
    list_remembered_facts,
    open_application,
    open_website,
    play_on_spotify,
    play_on_youtube,
    remember_fact,
    search_web,
)

ApprovalHandler = Callable[[str, dict[str, Any]], bool]

MODEL = "qwen3:1.7b"  # Use "qwen3:8b" or "llama3.1:8b" on higher-RAM machines
MAX_ITERATIONS = 5
HISTORY_LIMIT = 12

_ABBREVIATIONS = frozenset(
    {
        "mr.",
        "mrs.",
        "ms.",
        "dr.",
        "prof.",
        "sr.",
        "jr.",
        "st.",
        "vs.",
        "etc.",
        "e.g.",
        "i.e.",
        "u.s.",
        "u.k.",
    }
)
_LIST_NUMBER_RE = re.compile(r"^\d+\.$")
_MULTI_DOT_ABBR_RE = re.compile(r"^(?:[a-zA-Z]\.){2,}$")

BASE_SYSTEM_PROMPT = (
    "/no_think "
    "You are Jarvis, a concise, helpful, offline local AI assistant. "
    "Reply in plain spoken English. Do not use Markdown formatting, asterisks, bullet symbols, or emojis. "
    "Use the provided tools whenever you need the current time, system CPU/RAM "
    "stats, workspace file listings, to remember, forget, or list user facts, "
    "to open websites, launch installed apps, create notes, play music/videos "
    "on Spotify or YouTube, control browser media playback, or search the web. "
    "When asked to play a song, music, or video on Spotify or YouTube, always call "
    "play_on_spotify or play_on_youtube directly and never tell the user to search "
    "or play it manually. Answer clearly and accurately based on tool outputs."
)

_TOOL_ROUTES: tuple[tuple[tuple[str, ...], tuple[Callable[..., str], ...]], ...] = (
    (
        ("time", "date", "day", "clock", "today"),
        (get_current_time,),
    ),
    (
        ("cpu", "ram", "memory", "system", "stats", "usage", "performance"),
        (get_system_stats,),
    ),
    (
        ("file", "files", "folder", "directory", "list", "workspace"),
        (list_files,),
    ),
    (
        (
            "remember",
            "forget",
            "fact",
            "facts",
            "preference",
            "my name",
            "know about me",
        ),
        (remember_fact, forget_fact, list_remembered_facts),
    ),
    (
        (
            "open",
            "launch",
            "start",
            "app",
            "application",
            "program",
            "website",
            "browser",
            "note",
            "save note",
            "write note",
        ),
        (open_website, open_application, create_note),
    ),
    (
        (
            "play",
            "spotify",
            "song",
            "music",
            "youtube",
            "video",
            "search",
            "google",
            "pause",
            "resume",
            "next song",
        ),
        (play_on_spotify, play_on_youtube, search_web, control_browser_media),
    ),
)

init_db()


class SentenceSplitter:
    """Buffers streamed tokens and emits complete sentences for low-latency TTS."""

    def __init__(self) -> None:
        self._buffer = ""

    @staticmethod
    def _is_non_terminal_period(before_dot_plus_dot: str) -> bool:
        last_word = before_dot_plus_dot.split()[-1].lower() if before_dot_plus_dot.split() else ""
        if last_word in _ABBREVIATIONS:
            return True
        if _LIST_NUMBER_RE.match(last_word) or _MULTI_DOT_ABBR_RE.match(last_word):
            return True
        return False

    def feed(self, token: str) -> list[str]:
        """Append a token and return any complete sentences ready for synthesis."""
        if not token:
            return []

        self._buffer += token
        sentences: list[str] = []

        while True:
            split_idx = self._find_boundary(self._buffer)
            if split_idx is None:
                break
            chunk = self._buffer[:split_idx].strip()
            self._buffer = self._buffer[split_idx:].lstrip()
            if chunk:
                sentences.append(chunk)

        return sentences

    def _find_boundary(self, text: str) -> int | None:
        length = len(text)
        for idx, ch in enumerate(text):
            if ch == "\n":
                if text[:idx].strip():
                    return idx + 1
                continue

            if ch in ".?!":
                if idx + 1 >= length or not text[idx + 1].isspace():
                    continue
                if ch == "." and self._is_non_terminal_period(text[: idx + 1]):
                    continue
                return idx + 1
        return None

    def flush(self) -> str | None:
        """Flush any remaining buffered text at the end of the stream."""
        remaining = self._buffer.strip()
        self._buffer = ""
        return remaining or None


def build_system_prompt() -> str:
    """Build the Jarvis system prompt with any saved SQLite user facts appended."""
    facts = get_all_facts()
    if not facts:
        return BASE_SYSTEM_PROMPT

    facts_summary = ", ".join(f"{key}: {value}" for key, value in facts.items())
    return f"{BASE_SYSTEM_PROMPT} Known user facts: {facts_summary}"


def select_tools(user_input: str) -> list[Callable[..., str]]:
    """Select only the tool functions relevant to keywords in the user prompt."""
    lowered = user_input.lower()
    selected: list[Callable[..., str]] = []

    if "spotify" in lowered:
        if any(k in lowered for k in ("pause", "resume", "next song", "skip", "close tab")):
            selected.append(control_browser_media)
        if any(k in lowered for k in ("play", "song", "music", "track", "album", "artist")) or not selected:
            selected.insert(0, play_on_spotify)
        return selected

    if "youtube" in lowered:
        if any(k in lowered for k in ("pause", "resume", "next", "skip", "close tab")):
            selected.append(control_browser_media)
        if any(k in lowered for k in ("play", "video", "song", "music", "watch")) or not selected:
            selected.insert(0, play_on_youtube)
        return selected

    for keywords, tools in _TOOL_ROUTES:
        if any(keyword in lowered for keyword in keywords):
            for tool in tools:
                if tool not in selected:
                    selected.append(tool)

    return selected


def _cli_approval_handler(tool_name: str, tool_args: dict[str, Any]) -> bool:
    """Prompt the local CLI user for confirmation before running a guarded action."""
    print(f"[Approval Required] {tool_name}({tool_args})")
    try:
        answer = input("Approve [y/n]? ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer in {"y", "yes"}


def _close_stream(stream: Any) -> None:
    close_fn = getattr(stream, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def _save_interrupted_turn(user_input: str, partial_reply: str) -> str:
    cleaned_partial = partial_reply.strip()
    stored_reply = f"{cleaned_partial} [interrupted]" if cleaned_partial else "[interrupted]"
    save_message("user", user_input)
    save_message("assistant", stored_reply)
    return cleaned_partial


def ask_jarvis_stream(
    user_input: str,
    approval_handler: ApprovalHandler | None = None,
    on_token: Callable[[str], None] | None = None,
    on_sentence: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> str:
    """Stream Ollama replies sentence-by-sentence, safely handling tools and cancellation."""
    effective_handler = approval_handler or _cli_approval_handler
    history = get_recent_messages(limit=HISTORY_LIMIT)
    messages: list[Any] = [
        {"role": "system", "content": build_system_prompt()},
        *history,
        {"role": "user", "content": user_input},
    ]
    tools = select_tools(user_input)

    for _ in range(MAX_ITERATIONS):
        if cancel_event is not None and cancel_event.is_set():
            return _save_interrupted_turn(user_input, "")

        stream = ollama.chat(
            model=MODEL,
            messages=messages,
            tools=tools or None,
            options={"num_ctx": 4096},
            stream=True,
        )

        splitter = SentenceSplitter()
        collected_content = ""
        collected_tool_calls: list[Any] = []
        held_json_prefix = ""
        json_suppressed = False

        try:
            for chunk in stream:
                if cancel_event is not None and cancel_event.is_set():
                    _close_stream(stream)
                    return _save_interrupted_turn(user_input, collected_content)

                msg = chunk.message
                if msg.tool_calls:
                    collected_tool_calls.extend(msg.tool_calls)

                token = msg.content or ""
                if not token:
                    continue

                collected_content += token

                # Never stream raw JSON or pre-tool text to TTS/UI when tool calls appear
                if collected_tool_calls or json_suppressed:
                    continue

                # Guard against a model emitting raw JSON tool call text before tool_calls
                if tools and not collected_content.strip().startswith("{"):
                    if held_json_prefix:
                        token = held_json_prefix + token
                        held_json_prefix = ""
                elif tools and not held_json_prefix and collected_content.lstrip().startswith("{"):
                    held_json_prefix += token
                    if len(held_json_prefix) > 120 or '"name"' in held_json_prefix:
                        json_suppressed = True
                        held_json_prefix = ""
                    continue
                elif held_json_prefix:
                    held_json_prefix += token
                    if '"name"' in held_json_prefix or '"arguments"' in held_json_prefix:
                        json_suppressed = True
                        held_json_prefix = ""
                        continue
                    if len(held_json_prefix) > 40 and not held_json_prefix.lstrip().startswith("{"):
                        token = held_json_prefix
                        held_json_prefix = ""
                    else:
                        continue

                if on_token is not None:
                    on_token(token)
                if on_sentence is not None:
                    for sentence in splitter.feed(token):
                        on_sentence(sentence)
        finally:
            _close_stream(stream)

        if cancel_event is not None and cancel_event.is_set():
            return _save_interrupted_turn(user_input, collected_content)

        if collected_tool_calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": collected_content,
                    "tool_calls": collected_tool_calls,
                }
            )
            for tool_call in collected_tool_calls:
                if cancel_event is not None and cancel_event.is_set():
                    return _save_interrupted_turn(user_input, "")

                tool_name = tool_call.function.name
                tool_args = dict(tool_call.function.arguments or {})
                print(f"[Tool] Calling {tool_name}({tool_args})")

                tool_fn = AVAILABLE_TOOLS.get(tool_name)
                if tool_fn is None:
                    tool_result = f"Error: Unknown tool '{tool_name}'."
                elif tool_name in TOOLS_REQUIRING_APPROVAL and not effective_handler(
                    tool_name, tool_args
                ):
                    tool_result = "User cancelled this action."
                else:
                    try:
                        tool_result = str(tool_fn(**tool_args))
                    except Exception as exc:
                        tool_result = f"Error executing '{tool_name}': {exc}"

                messages.append(
                    {
                        "role": "tool",
                        "content": tool_result,
                        "tool_name": tool_name,
                    }
                )
            continue

        # Flush any held non-JSON prefix and trailing partial sentence
        if held_json_prefix and not json_suppressed:
            if on_token is not None:
                on_token(held_json_prefix)
            if on_sentence is not None:
                for sentence in splitter.feed(held_json_prefix):
                    on_sentence(sentence)

        trailing = splitter.flush()
        if trailing and on_sentence is not None:
            on_sentence(trailing)

        reply = collected_content.strip()
        save_message("user", user_input)
        save_message("assistant", reply)
        return reply

    fallback = (
        f"Reached the maximum of {MAX_ITERATIONS} tool-calling iterations "
        "without a final answer."
    )
    if on_token is not None:
        on_token(fallback)
    if on_sentence is not None:
        on_sentence(fallback)
    save_message("user", user_input)
    save_message("assistant", fallback)
    return fallback


def ask_jarvis(
    user_input: str,
    approval_handler: ApprovalHandler | None = None,
) -> str:
    """Send user input to Ollama, execute any requested tool calls, and return the final answer."""
    return ask_jarvis_stream(user_input, approval_handler=approval_handler)


if __name__ == "__main__":
    print(f"Jarvis Local CLI ({MODEL}). Type 'exit' or 'quit' to quit.")
    while True:
        try:
            user_text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_text:
            continue

        if user_text.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        try:
            print("\nJarvis: ", end="", flush=True)
            answer = ask_jarvis_stream(
                user_text,
                on_token=lambda tok: print(tok, end="", flush=True),
            )
            print()
            if not answer:
                print("(No response)")
        except Exception as exc:
            print(f"\n[Error] {exc}")
            continue
