"""Local CLI text brain and hybrid streaming tool-calling loop for Jarvis."""

import inspect
import json
from pathlib import Path
import re
import sys
import threading
from typing import Any, Callable, Union, get_args, get_origin

# Ensure `python backend/agent.py` resolves `backend.*` imports from jarvis-local/
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.llm_router import HybridLLMRouter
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
ProviderHandler = Callable[[str], None]

llm_router = HybridLLMRouter()
MODEL = llm_router.describe_active_model()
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
_DOC_ARG_RE = re.compile(r"^\s*(\w+)\s*:\s*(.+)$")

BASE_SYSTEM_PROMPT = (
    "You are Jarvis, a concise, helpful, local AI assistant. "
    "Reply in plain spoken English. Do not use Markdown formatting, asterisks, bullet symbols, or emojis. "
    "Use the provided tools whenever you need the current time, system CPU/RAM "
    "stats, workspace file listings, to remember, forget, or list user facts, "
    "to open websites, launch installed apps, create notes, play music/videos "
    "on Spotify or YouTube, control browser media playback, or search the web. "
    "When asked to play a song, music, or video on Spotify or YouTube, always call "
    "play_on_spotify or play_on_youtube directly and never tell the user to search "
    "or play it manually. Answer clearly and accurately based on tool outputs."
)

_POST_TOOL_SYSTEM_INSTRUCTION = (
    "The requested tool has already finished executing and its result is provided above. "
    "The tool is done; do not call any tools or output any tool call. "
    "Reply in plain text (plain spoken English) based on the tool result."
)

_NO_TOOLS_SYSTEM_INSTRUCTION = (
    "No tools are available for this turn. "
    "Do not call any tools or output any tool call. "
    "Reply directly in plain text (plain spoken English)."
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


def _python_type_to_json_type(annotation: Any) -> str:
    if annotation is inspect.Parameter.empty or annotation is str:
        return "string"
    if annotation is int:
        return "integer"
    if annotation is float:
        return "number"
    if annotation is bool:
        return "boolean"

    origin = get_origin(annotation)
    if origin in (list, tuple, set):
        return "array"
    if origin is dict:
        return "object"
    if origin is Union:
        non_none = [arg for arg in get_args(annotation) if arg is not type(None)]
        if len(non_none) == 1:
            return _python_type_to_json_type(non_none[0])

    return "string"


def _parse_docstring(doc: str) -> tuple[str, dict[str, str]]:
    """Extract summary description and Args parameter descriptions from a docstring."""
    if not doc:
        return "", {}

    lines = doc.strip().splitlines()
    summary_lines: list[str] = []
    arg_descs: dict[str, str] = {}
    in_args = False
    current_arg: str | None = None

    for line in lines:
        stripped = line.strip()
        if not in_args:
            if stripped == "Args:":
                in_args = True
                continue
            if stripped:
                summary_lines.append(stripped)
            elif summary_lines:
                break
        else:
            if not stripped:
                current_arg = None
                continue
            match = _DOC_ARG_RE.match(stripped)
            if match:
                current_arg = match.group(1)
                arg_descs[current_arg] = match.group(2).strip()
            elif current_arg:
                arg_descs[current_arg] += " " + stripped

    return " ".join(summary_lines), arg_descs


def callable_to_openai_tool(fn: Callable[..., Any]) -> dict[str, Any]:
    """Convert a typed Python tool function into an OpenAI-compatible tool schema."""
    sig = inspect.signature(fn)
    summary, arg_descs = _parse_docstring(inspect.getdoc(fn) or "")
    properties: dict[str, Any] = {}
    required: list[str] = []

    for param_name, param in sig.parameters.items():
        prop: dict[str, Any] = {
            "type": _python_type_to_json_type(param.annotation),
        }
        if param_name in arg_descs:
            prop["description"] = arg_descs[param_name]
        properties[param_name] = prop
        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    parameters: dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }
    if required:
        parameters["required"] = required

    return {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": summary or fn.__name__,
            "parameters": parameters,
        },
    }


_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    name: callable_to_openai_tool(fn) for name, fn in AVAILABLE_TOOLS.items()
}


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


def _parse_tool_arguments(raw_args: Any) -> tuple[dict[str, Any] | None, str | None]:
    if isinstance(raw_args, dict):
        return raw_args, None
    if raw_args is None or str(raw_args).strip() == "":
        return {}, None
    try:
        parsed = json.loads(raw_args)
    except (TypeError, json.JSONDecodeError) as exc:
        return None, f"Error parsing tool arguments: {exc}"
    if not isinstance(parsed, dict):
        return None, "Error: Tool arguments must be a JSON object."
    return parsed, None


def _strip_tool_history(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove role='tool' entries and strip tool_calls fields for non-tool turns."""
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") == "tool":
            continue
        if "tool_calls" in msg:
            content = msg.get("content")
            if not str(content or "").strip():
                continue
            cleaned.append({k: v for k, v in msg.items() if k != "tool_calls"})
            continue
        cleaned.append(msg)
    return cleaned


def _emit_text_with_splitter(
    text: str,
    splitter: SentenceSplitter,
    on_token: Callable[[str], None] | None,
    on_sentence: Callable[[str], None] | None,
) -> None:
    if not text:
        return
    if on_token is not None:
        on_token(text)
    if on_sentence is not None:
        for sentence in splitter.feed(text):
            on_sentence(sentence)
        trailing = splitter.flush()
        if trailing:
            on_sentence(trailing)


def ask_jarvis_stream(
    user_input: str,
    approval_handler: ApprovalHandler | None = None,
    on_token: Callable[[str], None] | None = None,
    on_sentence: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    on_provider: ProviderHandler | None = None,
) -> str:
    """Route turns through HybridLLMRouter with tool calling, streaming TTS, and cancellation."""
    effective_handler = approval_handler or _cli_approval_handler
    history = _strip_tool_history(
        [
            {k: v for k, v in msg.items() if k in {"role", "content", "tool_calls"}}
            for msg in get_recent_messages(limit=HISTORY_LIMIT)
        ]
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": build_system_prompt()},
        *history,
        {"role": "user", "content": user_input},
    ]
    selected_tools = select_tools(user_input)
    tool_schemas = [_TOOL_SCHEMAS[fn.__name__] for fn in selected_tools]
    tool_phase_done = False
    emitted_provider: str | None = None

    def _emit_provider(provider: str) -> None:
        nonlocal emitted_provider
        if provider and provider != emitted_provider:
            emitted_provider = provider
            if on_provider is not None:
                on_provider(provider)

    for _ in range(MAX_ITERATIONS):
        if cancel_event is not None and cancel_event.is_set():
            return _save_interrupted_turn(user_input, "")

        if tool_schemas and not tool_phase_done:
            response, provider = llm_router.chat(messages=messages, tools=tool_schemas)
            _emit_provider(provider)

            if cancel_event is not None and cancel_event.is_set():
                return _save_interrupted_turn(user_input, "")

            choice_msg = response.choices[0].message
            tool_calls = list(choice_msg.tool_calls or [])
            content = (choice_msg.content or "").strip()

            if tool_calls:
                # Groq rejects messages[].name; keep assistant and tool messages strictly compliant.
                messages.append(
                    {
                        "role": "assistant",
                        "content": choice_msg.content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments or "{}",
                                },
                            }
                            for tc in tool_calls
                        ],
                    }
                )

                for tc in tool_calls:
                    if cancel_event is not None and cancel_event.is_set():
                        return _save_interrupted_turn(user_input, "")

                    tool_name = tc.function.name
                    tool_args, parse_error = _parse_tool_arguments(tc.function.arguments)
                    if parse_error is not None:
                        tool_result = parse_error
                    else:
                        assert tool_args is not None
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
                            "tool_call_id": tc.id,
                            "content": str(tool_result),
                        }
                    )

                messages.append(
                    {"role": "system", "content": _POST_TOOL_SYSTEM_INSTRUCTION}
                )
                tool_phase_done = True
                continue

            splitter = SentenceSplitter()
            _emit_text_with_splitter(content, splitter, on_token, on_sentence)
            save_message("user", user_input)
            save_message("assistant", content)
            return content

        # Pure conversational turn or post-tool follow-up: stream tokens for low-latency TTS
        if tool_phase_done:
            stream_messages = messages
        else:
            stream_messages = [
                *_strip_tool_history(messages),
                {"role": "system", "content": _NO_TOOLS_SYSTEM_INSTRUCTION},
            ]
        splitter = SentenceSplitter()
        collected_content = ""
        stream = llm_router.chat_stream(messages=stream_messages)
        try:
            for token, provider in stream:
                _emit_provider(provider)
                if cancel_event is not None and cancel_event.is_set():
                    _close_stream(stream)
                    return _save_interrupted_turn(user_input, collected_content)

                if not token:
                    continue

                collected_content += token
                if on_token is not None:
                    on_token(token)
                if on_sentence is not None:
                    for sentence in splitter.feed(token):
                        on_sentence(sentence)
        finally:
            _close_stream(stream)

        if cancel_event is not None and cancel_event.is_set():
            return _save_interrupted_turn(user_input, collected_content)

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
    """Send user input through HybridLLMRouter, execute tools, and return the final answer."""
    return ask_jarvis_stream(user_input, approval_handler=approval_handler)


if __name__ == "__main__":
    print(f"Jarvis Local CLI ({llm_router.describe_active_model()}). Type 'exit' or 'quit' to quit.")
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

        active_provider: list[str] = []
        try:
            print("\nJarvis: ", end="", flush=True)
            answer = ask_jarvis_stream(
                user_text,
                on_token=lambda tok: print(tok, end="", flush=True),
                on_provider=lambda p: active_provider.append(p),
            )
            tag = f" [{active_provider[-1]}]" if active_provider else ""
            print(tag)
            if not answer:
                print("(No response)")
        except Exception as exc:
            print(f"\n[Error] {exc}")
            continue
