"""Local CLI text brain and hybrid streaming tool-calling loop for Jarvis."""

import inspect
import json
import os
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
from backend.mcp_manager import mcp_manager
from backend.memory import (
    get_all_facts,
    get_recent_messages,
    init_db,
    save_message,
)
from backend.vision import capture_screen_base64
import emoji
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
    web_search,
)

ApprovalHandler = Callable[[str, dict[str, Any]], bool]
ProviderHandler = Callable[[str], None]
StatusHandler = Callable[[str, str], None]
ToolActivityHandler = Callable[[str, str, str], None]


def _classify_tool_node(tool_name: str) -> str:
    """Map a tool name to its HUD telemetry node id."""
    if tool_name.startswith(("fs__", "filesystem__")) or tool_name == "list_files":
        return "filesystem"
    if tool_name.startswith("github__"):
        return "github"
    if tool_name.startswith("gmail__"):
        return "gmail"
    if tool_name in {"web_search", "search_web"}:
        return "web_search"
    return "local"

llm_router = HybridLLMRouter()
MODEL = llm_router.describe_active_model()
MAX_ITERATIONS = 5
HISTORY_LIMIT = 6
MAX_TOOL_OUTPUT_CHARS = 1500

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
    "When MCP tools are provided: use fs__* tools to read, search, list, create, "
    "edit, move, or delete files and folders in allowed user directories (such as "
    "Projects), whereas list_files only lists inside the jarvis-local workspace; "
    "use github__* tools for GitHub repositories, issues, pull requests, and commits; "
    "and use gmail__* tools for Gmail messages. "
    "Never print tool/function call code blocks or explain how to call a tool—always invoke the tool directly using tool calling. "
    "When asked to play a song, music, or video on Spotify or YouTube, always call "
    "play_on_spotify or play_on_youtube directly and never tell the user to search "
    "or play it manually. "
    "If you do not know the answer, are unsure of a fact, or the user asks about "
    "current events, live scores, weather, prices, news, or anything recent, ALWAYS "
    "call web_search immediately before answering. Never guess and never say you "
    "don't have internet access. "
    "Answer clearly and accurately based on tool outputs."
)

_POST_TOOL_SYSTEM_INSTRUCTION = (
    "You are Jarvis, a concise local AI assistant. "
    "The tool step is already finished. Do not call any tools, do not emit tool-call syntax or code blocks, "
    "do not include raw URLs, and reply concisely in plain spoken English with no Markdown, asterisks, bullets, or emojis."
)

_NO_TOOLS_SYSTEM_INSTRUCTION = (
    "You are Jarvis, a concise local AI assistant. "
    "No tools are available for this turn. Do not call any tools, do not emit tool-call syntax or code blocks, "
    "and reply directly in plain spoken English with no Markdown, asterisks, bullets, or emojis."
)

VISION_SYSTEM_PROMPT = (
    "You are Jarvis, a concise, helpful local AI assistant looking at the user's current screen. "
    "Reply in plain spoken English suitable for text-to-speech. "
    "Do not use Markdown formatting, asterisks, bullet symbols, code fences, or emojis. "
    "Summarize errors, code, or page contents clearly and briefly in a few natural sentences."
)

_VISION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:on|from)\s+(?:my\s+|the\s+)?(?:screen|monitor|display)\b"),
    re.compile(
        r"\b(?:look|glance|peek)\s+at\s+(?:my\s+|the\s+)?(?:screen|monitor|display|window|page|webpage|terminal)\b"
    ),
    re.compile(
        r"\b(?:see|check|inspect|read|describe|explain|analyze|analyse|summarize|summarise)\s+(?:my\s+|the\s+)?(?:screen|monitor|display)\b"
    ),
    re.compile(r"\bwhat\s+(?:am\s+i|i(?:'m|\s+am))\s+(?:looking|staring|viewing)\s+at\b"),
    re.compile(
        r"\b(?:read|explain|fix|debug|analyze|analyse|summarize|summarise)\s+(?:this|that|the)\s+(?:error|bug|warning|exception|traceback|stack\s*trace|dialog|popup|webpage|page)\b"
    ),
    re.compile(r"\b(?:take\s+a\s+)?screenshot\b"),
)

_SPEECH_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")
_SPEECH_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_SPEECH_MARKDOWN_OTHER_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_SPEECH_RAW_URL_RE = re.compile(r"https?://[^\s<>()]+")
_SPEECH_LIST_DASH_RE = re.compile(r"(?m)^\s*[-+]\s+")
_SPEECH_MARKDOWN_CHARS_RE = re.compile(
    r"[*_~`#>\uff0a\u2217\u204e\u2731\u2022\u2023\u25e6\u25aa\u25ab\u25b8\u25ba\u00b7]+"
)
_SPEECH_WHITESPACE_RE = re.compile(r"\s+")
_SPEECH_DEV_ABBREVS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bPRs\b", re.IGNORECASE), "pull requests"),
    (re.compile(r"\bPR\b", re.IGNORECASE), "pull request"),
    (re.compile(r"\bAPIs\b", re.IGNORECASE), "A P Is"),
    (re.compile(r"\bAPI\b", re.IGNORECASE), "A P I"),
    (re.compile(r"\bCPU\b", re.IGNORECASE), "C P U"),
    (re.compile(r"\bGPU\b", re.IGNORECASE), "G P U"),
    (re.compile(r"\bURLs\b", re.IGNORECASE), "U R Ls"),
    (re.compile(r"\bURL\b", re.IGNORECASE), "U R L"),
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
        (play_on_spotify, play_on_youtube, web_search, control_browser_media),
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
    """Buffers streamed tokens and emits sentences/clauses for low-latency TTS."""

    def __init__(self, first_clause_min_chars: int = 60) -> None:
        self._buffer = ""
        self._emitted_any = False
        self._first_clause_min_chars = first_clause_min_chars

    @staticmethod
    def _is_non_terminal_period(before_dot_plus_dot: str) -> bool:
        last_word = before_dot_plus_dot.split()[-1].lower() if before_dot_plus_dot.split() else ""
        if last_word in _ABBREVIATIONS:
            return True
        if _LIST_NUMBER_RE.match(last_word) or _MULTI_DOT_ABBR_RE.match(last_word):
            return True
        return False

    def feed(self, token: str) -> list[str]:
        """Append a token and return any complete sentences/clauses ready for synthesis."""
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
                self._emitted_any = True

        return sentences

    def _find_boundary(self, text: str) -> int | None:
        # Hold back splitting inside a triple-backtick code block so clean_for_speech
        # replaces the whole fenced block with one spoken placeholder.
        open_fence = text.find("```")
        close_fence_end = -1
        if open_fence != -1:
            close_fence = text.find("```", open_fence + 3)
            if close_fence == -1:
                if open_fence == 0:
                    return None
                text = text[:open_fence]
            else:
                close_fence_end = close_fence + 3

        length = len(text)
        for idx, ch in enumerate(text):
            if close_fence_end != -1 and open_fence <= idx < close_fence_end:
                continue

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

            # Flush early on first comma/semicolon clause once > 60 chars for minimal TTFA
            if (
                not self._emitted_any
                and ch in ",;"
                and idx >= self._first_clause_min_chars
                and idx + 1 < length
                and text[idx + 1].isspace()
            ):
                return idx + 1
        return None

    def flush(self) -> str | None:
        """Flush any remaining buffered text at the end of the stream."""
        remaining = self._buffer.strip()
        self._buffer = ""
        return remaining or None


def _get_github_username() -> str:
    """Return the configured GITHUB_USERNAME env var if set and non-placeholder."""
    value = os.getenv("GITHUB_USERNAME", "").strip()
    lowered = value.lower()
    if not value or lowered.startswith("your_") or lowered.endswith("_here"):
        return ""
    return value


def _get_mcp_allowed_dirs() -> list[str]:
    """Return configured MCP_ALLOWED_DIRS normalized with forward slashes."""
    raw = os.getenv("MCP_ALLOWED_DIRS", "").strip()
    if not raw:
        return []
    sep = ";" if ";" in raw else ("," if "," in raw else None)
    items = raw.split(sep) if sep else [raw]
    return [
        item.strip().strip('"').strip("'").replace("\\", "/")
        for item in items
        if item.strip().strip('"').strip("'")
    ]


def _is_filesystem_mcp_connected() -> bool:
    """Return True when the filesystem MCP server exposes fs__ tools."""
    return bool(mcp_manager.get_openai_tools(prefixes={"fs", "filesystem"}))


def build_system_prompt() -> str:
    """Build the Jarvis system prompt with MCP allowed paths, GitHub username, and saved user facts."""
    parts = [BASE_SYSTEM_PROMPT]

    allowed_dirs = _get_mcp_allowed_dirs()
    if allowed_dirs:
        dirs_text = ", ".join(allowed_dirs)
        parts.append(
            f"Allowed Filesystem MCP root path(s): {dirs_text}. "
            "When asked about local files or folders (like 'my Projects directory'), "
            "ALWAYS call fs__list_directory with the exact allowed path "
            "(or call fs__list_allowed_directories first if unsure). "
            "Never guess or invent folder names."
        )
    else:
        parts.append(
            "When asked about local files or folders (like 'my Projects directory'), "
            "ALWAYS call fs__list_directory with the exact allowed path "
            "(or call fs__list_allowed_directories first if unsure). "
            "Never guess or invent folder names."
        )

    github_username = _get_github_username()
    if github_username:
        parts.append(
            "When the user asks about their own GitHub repositories, immediately call "
            f'github__search_repositories using query="user:{github_username}".'
        )
    else:
        parts.append(
            "When the user asks about their own GitHub repositories, GITHUB_USERNAME is not set, "
            "so ask the user for their GitHub username before calling github__search_repositories."
        )

    facts = get_all_facts()
    if facts:
        facts_summary = ", ".join(f"{key}: {value}" for key, value in facts.items())
        parts.append(f"Known user facts: {facts_summary}")

    return " ".join(parts)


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


_MCP_INTENT_PATTERNS: tuple[tuple[tuple[str, ...], re.Pattern[str]], ...] = (
    (
        ("github",),
        re.compile(
            r"\b(?:github|repos?|repositor(?:y|ies)|issues?|pull\s+requests?|prs?|commits?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        ("gmail",),
        re.compile(
            r"\b(?:emails?|gmail|mail|inbox|unread|send)\b",
            re.IGNORECASE,
        ),
    ),
    (
        ("fs", "filesystem"),
        re.compile(
            r"\b(?:files?|folders?|director(?:y|ies)|read|write|code|projects?)\b|[a-zA-Z]:\\",
            re.IGNORECASE,
        ),
    ),
)


def _truncate_tool_output(text: str, limit: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    """Truncate a single tool output so it stays well within Groq's TPM budget."""
    raw = str(text)
    if len(raw) <= limit:
        return raw
    return raw[:limit].rstrip() + "\n... [truncated]"


def _build_post_tool_stream_messages(
    user_input: str,
    history: list[dict[str, Any]],
    executed_tool_results: list[tuple[str, str]],
) -> list[dict[str, Any]]:
    """Build plain-text messages (no tool_calls or role='tool') for final streaming."""
    clean_history = _strip_tool_history(history)[-HISTORY_LIMIT:]
    lines = [f'User asked: "{user_input}"']
    for tool_name, tool_result in executed_tool_results:
        lines.append(f"Tool result ({tool_name}): {_truncate_tool_output(tool_result)}")
    lines.append("Reply concisely in plain spoken text.")
    return [
        {"role": "system", "content": _POST_TOOL_SYSTEM_INSTRUCTION},
        *clean_history,
        {"role": "user", "content": "\n".join(lines)},
    ]


def select_mcp_tools(user_input: str) -> list[dict[str, Any]]:
    """Select only relevant connected MCP tools to keep token usage well below 8,000 TPM."""
    if not user_input.strip():
        return []

    lowered = user_input.lower()
    if "spotify" in lowered or "youtube" in lowered:
        return []

    matched_prefixes: set[str] = set()
    for prefixes, pattern in _MCP_INTENT_PATTERNS:
        if pattern.search(user_input):
            matched_prefixes.update(prefixes)

    # Match bare "list" for filesystem only when not already asking about GitHub or Gmail.
    if (
        "github" not in matched_prefixes
        and "gmail" not in matched_prefixes
        and re.search(r"\blist\b", user_input, re.IGNORECASE)
    ):
        matched_prefixes.update(("fs", "filesystem"))

    if not matched_prefixes:
        return []

    return mcp_manager.get_openai_tools(prefixes=matched_prefixes)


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


def is_vision_query(user_input: str) -> bool:
    """Return True when the user prompt asks Jarvis to inspect the current screen."""
    lowered = user_input.strip().lower()
    if not lowered:
        return False
    return any(pattern.search(lowered) for pattern in _VISION_PATTERNS)


def _clean_for_speech(text: str) -> str:
    """Delegate to backend.voice.clean_for_speech when loaded, avoiding heavy imports."""
    voice_mod = sys.modules.get("backend.voice")
    if voice_mod is not None and hasattr(voice_mod, "clean_for_speech"):
        return voice_mod.clean_for_speech(text)
    from urllib.parse import urlparse

    code_mentioned = False

    def _replace_code(_m: re.Match[str]) -> str:
        nonlocal code_mentioned
        if not code_mentioned:
            code_mentioned = True
            return " I've put the code in the chat. "
        return " "

    def _domain(url: str) -> str:
        bare = url.rstrip(".,;:!?")
        tail = url[len(bare) :]
        host = (urlparse(bare).netloc or "").lower()
        if host.startswith("www."):
            host = host[4:]
        return f"a link to {host}{tail}" if host else f"a link{tail}"

    cleaned = emoji.replace_emoji(text, replace="")
    cleaned = _SPEECH_FENCED_CODE_RE.sub(_replace_code, cleaned)
    cleaned = _SPEECH_MARKDOWN_LINK_RE.sub(
        lambda m: f"{m.group(1)} ({_domain(m.group(2))})", cleaned
    )
    cleaned = _SPEECH_MARKDOWN_OTHER_LINK_RE.sub(r"\1", cleaned)
    cleaned = _SPEECH_RAW_URL_RE.sub(lambda m: _domain(m.group(0)), cleaned)
    cleaned = _SPEECH_LIST_DASH_RE.sub(" ", cleaned)
    cleaned = _SPEECH_MARKDOWN_CHARS_RE.sub("", cleaned)
    for pat, spoken in _SPEECH_DEV_ABBREVS:
        cleaned = pat.sub(spoken, cleaned)
    return _SPEECH_WHITESPACE_RE.sub(" ", cleaned).strip()


def _handle_vision_turn(
    user_input: str,
    history: list[dict[str, Any]],
    on_token: Callable[[str], None] | None = None,
    on_sentence: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    on_provider: ProviderHandler | None = None,
    on_status: StatusHandler | None = None,
) -> str:
    """Capture the screen on demand and stream a multimodal spoken reply."""
    emitted_provider: str | None = None

    def _emit_provider(provider: str) -> None:
        nonlocal emitted_provider
        if provider and provider != emitted_provider:
            emitted_provider = provider
            if on_provider is not None:
                on_provider(provider)

    if cancel_event is not None and cancel_event.is_set():
        return _save_interrupted_turn(user_input, "")

    if on_status is not None:
        on_status("Capturing screen...", "thinking")

    try:
        image_b64 = capture_screen_base64()
    except RuntimeError as exc:
        error_msg = _clean_for_speech(str(exc)) or "I could not capture your screen."
        splitter = SentenceSplitter()
        _emit_text_with_splitter(error_msg, splitter, on_token, on_sentence)
        save_message("user", user_input)
        save_message("assistant", error_msg)
        return error_msg

    if cancel_event is not None and cancel_event.is_set():
        return _save_interrupted_turn(user_input, "")

    if on_status is not None:
        on_status("Analyzing screen...", "thinking")

    facts = get_all_facts()
    system_prompt = VISION_SYSTEM_PROMPT
    if facts:
        facts_summary = ", ".join(f"{key}: {value}" for key, value in facts.items())
        system_prompt = f"{VISION_SYSTEM_PROMPT} Known user facts: {facts_summary}"

    splitter = SentenceSplitter()
    collected_content = ""
    stream = llm_router.chat_vision_stream(
        prompt=user_input,
        image_b64=image_b64,
        history=history,
        system_prompt=system_prompt,
    )
    try:
        for token, provider in stream:
            _emit_provider(provider)
            if cancel_event is not None and cancel_event.is_set():
                _close_stream(stream)
                return _save_interrupted_turn(
                    user_input, _clean_for_speech(collected_content)
                )

            if not token:
                continue

            collected_content += token
            if on_token is not None:
                on_token(token)
            if on_sentence is not None:
                for sentence in splitter.feed(token):
                    cleaned_sentence = _clean_for_speech(sentence)
                    if cleaned_sentence:
                        on_sentence(cleaned_sentence)
    finally:
        _close_stream(stream)

    if cancel_event is not None and cancel_event.is_set():
        return _save_interrupted_turn(user_input, _clean_for_speech(collected_content))

    trailing = splitter.flush()
    if trailing and on_sentence is not None:
        cleaned_trailing = _clean_for_speech(trailing)
        if cleaned_trailing:
            on_sentence(cleaned_trailing)

    reply = _clean_for_speech(collected_content)
    # Persist only the text prompt and text reply — never the raw base64 screenshot.
    save_message("user", user_input)
    save_message("assistant", reply)
    return reply


def ask_jarvis_stream(
    user_input: str,
    approval_handler: ApprovalHandler | None = None,
    on_token: Callable[[str], None] | None = None,
    on_sentence: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    on_provider: ProviderHandler | None = None,
    on_status: StatusHandler | None = None,
    on_tool_activity: ToolActivityHandler | None = None,
    use_vision: bool = False,
) -> str:
    """Route turns through HybridLLMRouter with tool calling, screen vision, streaming TTS, and cancellation."""
    effective_handler = approval_handler or _cli_approval_handler
    history = _strip_tool_history(
        [
            {k: v for k, v in msg.items() if k in {"role", "content", "tool_calls"}}
            for msg in get_recent_messages(limit=HISTORY_LIMIT)
        ]
    )

    if use_vision or is_vision_query(user_input):
        return _handle_vision_turn(
            user_input=user_input,
            history=history,
            on_token=on_token,
            on_sentence=on_sentence,
            cancel_event=cancel_event,
            on_provider=on_provider,
            on_status=on_status,
        )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": build_system_prompt()},
        *history,
        {"role": "user", "content": user_input},
    ]
    selected_tools = select_tools(user_input)
    fs_mcp_connected = _is_filesystem_mcp_connected()
    tool_schemas = [
        _TOOL_SCHEMAS[fn.__name__]
        for fn in selected_tools
        if not (fs_mcp_connected and fn.__name__ == "list_files")
    ]
    seen_names = {schema["function"]["name"] for schema in tool_schemas}
    # Always attach read-only web_search so Jarvis can look up unknown or live info on any turn.
    if "web_search" not in seen_names:
        tool_schemas.append(_TOOL_SCHEMAS["web_search"])
        seen_names.add("web_search")
    for mcp_schema in select_mcp_tools(user_input):
        mcp_name = mcp_schema["function"]["name"]
        if mcp_name not in seen_names:
            tool_schemas.append(mcp_schema)
            seen_names.add(mcp_name)
    attached_names = [schema["function"]["name"] for schema in tool_schemas]
    print(f"[Tools] Attached {len(attached_names)} tool(s): {attached_names}")
    tool_phase_done = False
    executed_tool_results: list[tuple[str, str]] = []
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
                        tool_node = _classify_tool_node(tool_name)
                        if on_status is not None:
                            status_msg = (
                                "Searching the web..."
                                if tool_name == "web_search"
                                else f"Calling {tool_name}..."
                            )
                            on_status(status_msg, "thinking")
                        if on_tool_activity is not None:
                            on_tool_activity(tool_name, tool_node, "running")
                        if mcp_manager.has_tool(tool_name):
                            if mcp_manager.requires_approval(tool_name) and not effective_handler(
                                tool_name, tool_args
                            ):
                                tool_result = "User cancelled this action."
                            else:
                                try:
                                    tool_result = str(
                                        mcp_manager.call_tool_sync(tool_name, tool_args)
                                    )
                                except Exception as exc:
                                    tool_result = f"Error executing '{tool_name}': {exc}"
                        else:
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

                    tool_result = _truncate_tool_output(tool_result)
                    if parse_error is None and on_tool_activity is not None:
                        tool_status = (
                            "error"
                            if tool_result.startswith(("Error", "User cancelled", "Web search failed"))
                            else "done"
                        )
                        on_tool_activity(tool_name, tool_node, tool_status)
                    logged_args = tool_args if parse_error is None else tc.function.arguments
                    preview = tool_result.replace("\r", "").replace("\n", "\\n")[:200]
                    print(f"[Tool Result] {tool_name}({logged_args}) -> {preview}")
                    executed_tool_results.append((tool_name, tool_result))
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": tool_result,
                        }
                    )

                tool_phase_done = True
                continue

            splitter = SentenceSplitter()
            _emit_text_with_splitter(content, splitter, on_token, on_sentence)
            save_message("user", user_input)
            save_message("assistant", content)
            return content

        # Pure conversational turn or post-tool follow-up: stream plain text without tool metadata
        if tool_phase_done:
            stream_messages = _build_post_tool_stream_messages(
                user_input=user_input,
                history=history,
                executed_tool_results=executed_tool_results,
            )
        else:
            stream_messages = [
                {"role": "system", "content": _NO_TOOLS_SYSTEM_INSTRUCTION},
                *_strip_tool_history(history)[-HISTORY_LIMIT:],
                {"role": "user", "content": user_input},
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
    use_vision: bool = False,
) -> str:
    """Send user input through HybridLLMRouter, execute tools or vision, and return the final answer."""
    return ask_jarvis_stream(
        user_input,
        approval_handler=approval_handler,
        use_vision=use_vision,
    )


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
                on_status=lambda msg, _state: print(f"[{msg}] ", end="", flush=True),
            )
            tag = f" [{active_provider[-1]}]" if active_provider else ""
            print(tag)
            if not answer:
                print("(No response)")
        except Exception as exc:
            print(f"\n[Error] {exc}")
            continue
