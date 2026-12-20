"""Local tools (read-only, memory, and guarded PC actions) for Jarvis."""

from datetime import datetime
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Callable
from urllib.parse import urlparse
import webbrowser

import psutil

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
NOTES_DIR = WORKSPACE_ROOT / "data" / "notes"
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from backend.browser import browser_manager
from backend.memory import delete_fact, get_all_facts, init_db, save_fact


def get_current_time() -> str:
    """Return the current local date and time as a formatted string."""
    now = datetime.now().astimezone()
    return now.strftime("%Y-%m-%d %H:%M:%S %Z")


def get_system_stats() -> str:
    """Return current CPU and RAM usage percentages using psutil."""
    cpu_percent = psutil.cpu_percent(interval=0.2)
    memory = psutil.virtual_memory()
    used_gb = memory.used / (1024 ** 3)
    total_gb = memory.total / (1024 ** 3)
    return (
        f"CPU Usage: {cpu_percent:.1f}% | "
        f"RAM Usage: {memory.percent:.1f}% ({used_gb:.2f} GB / {total_gb:.2f} GB)"
    )


def list_files(directory: str = ".") -> str:
    """List files and subdirectories within the jarvis-local workspace root.

    Args:
        directory: Relative path inside the jarvis-local workspace. Defaults to ".".
    """
    requested = directory.strip() if directory else "."
    target = (WORKSPACE_ROOT / requested).resolve()

    if not target.is_relative_to(WORKSPACE_ROOT):
        return (
            "Access denied: directory must stay within the "
            "jarvis-local workspace root."
        )

    if not target.exists():
        return f"Directory not found: {requested}"

    if not target.is_dir():
        return f"Not a directory: {requested}"

    entries = sorted(
        target.iterdir(),
        key=lambda p: (not p.is_dir(), p.name.lower()),
    )
    if not entries:
        return "Directory is empty."

    lines = [
        f"{entry.name}/" if entry.is_dir() else entry.name
        for entry in entries
    ]
    return "\n".join(lines)


def remember_fact(key: str, value: str) -> str:
    """Save or update a permanent user fact or preference (e.g. key='name', value='Alex').

    Args:
        key: Short identifier for the fact or preference.
        value: Value to remember for that key.
    """
    init_db()
    clean_key = key.strip().lower()
    clean_value = value.strip()
    if not clean_key or not clean_value:
        return "Both key and value are required to remember a fact."

    save_fact(clean_key, clean_value)
    return f"Remembered {clean_key}: {clean_value}."


def forget_fact(key: str) -> str:
    """Delete a previously saved user fact or preference by key.

    Args:
        key: Identifier of the fact to remove.
    """
    init_db()
    clean_key = key.strip().lower()
    if not clean_key:
        return "Please provide a fact key to forget."

    if delete_fact(clean_key):
        return f"Forgot {clean_key}."
    return f"No saved fact found for {clean_key}."


def list_remembered_facts() -> str:
    """Return all saved user facts and preferences as plain text."""
    init_db()
    facts = get_all_facts()
    if not facts:
        return "No facts remembered yet."
    return ", ".join(f"{key}: {value}" for key, value in facts.items())


_WIN_SYSTEM_APPS: dict[str, str] = {
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "calc": "calc.exe",
    "terminal": "wt.exe",
    "windows terminal": "wt.exe",
    "wt": "wt.exe",
    "cmd": "cmd.exe",
    "command prompt": "cmd.exe",
    "powershell": "powershell.exe",
    "explorer": "explorer.exe",
    "file explorer": "explorer.exe",
    "paint": "mspaint.exe",
    "mspaint": "mspaint.exe",
    "task manager": "taskmgr.exe",
    "taskmgr": "taskmgr.exe",
    "snipping tool": "SnippingTool.exe",
}

_WIN_APP_ALIASES: dict[str, tuple[str, ...]] = {
    "vscode": ("visual studio code", "code.exe"),
    "vs code": ("visual studio code", "code.exe"),
    "visual studio code": ("visual studio code", "code.exe"),
    "code": ("visual studio code", "code.exe"),
    "chrome": ("google chrome", "chrome.exe"),
    "google chrome": ("google chrome", "chrome.exe"),
    "edge": ("microsoft edge", "msedge.exe"),
    "microsoft edge": ("microsoft edge", "msedge.exe"),
    "msedge": ("microsoft edge", "msedge.exe"),
    "word": ("word", "winword.exe"),
    "microsoft word": ("word", "winword.exe"),
    "excel": ("excel", "excel.exe"),
    "microsoft excel": ("excel", "excel.exe"),
    "powerpoint": ("powerpoint", "powerpnt.exe"),
    "microsoft powerpoint": ("powerpoint", "powerpnt.exe"),
    "outlook": ("outlook (classic)", "outlook.exe", "olk.exe"),
    "onenote": ("onenote", "onenote.exe"),
    "obs": ("obs studio", "obs64.exe"),
    "obs studio": ("obs studio", "obs64.exe"),
    "zoom": ("zoom workplace", "zoom.exe"),
    "zoom workplace": ("zoom workplace", "zoom.exe"),
    "spotify": ("spotify", "spotify_cli.exe"),
    "android studio": ("android studio", "studio64.exe"),
    "git bash": ("git bash",),
    "github desktop": ("github desktop",),
    "winrar": ("winrar", "winrar.exe"),
}

_UNSAFE_APP_CHARS_RE = re.compile(r'[/\\&|;><$`"\'\x00]|(\.\.)')


def _normalize_app_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def _lookup_win_app_path(exe_name: str) -> Path | None:
    """Look up an executable path in Windows App Paths registry keys."""
    import winreg

    target_exe = exe_name if exe_name.lower().endswith(".exe") else f"{exe_name}.exe"
    subkey = rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{target_exe}"
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(hive, subkey) as key:
                raw_val, _ = winreg.QueryValueEx(key, None)
                if not raw_val:
                    continue
                expanded = os.path.expandvars(str(raw_val).strip().strip('"'))
                candidate = Path(expanded)
                if candidate.is_file():
                    return candidate
        except OSError:
            continue
    return None


def _lookup_win_start_menu_shortcut(query: str) -> Path | None:
    """Find a matching Start Menu .lnk shortcut for an installed Windows app."""
    normalized_query = _normalize_app_name(query)
    if not normalized_query:
        return None

    roots = [
        Path(os.environ.get("ProgramData", ""))
        / "Microsoft"
        / "Windows"
        / "Start Menu"
        / "Programs",
        Path(os.environ.get("APPDATA", ""))
        / "Microsoft"
        / "Windows"
        / "Start Menu"
        / "Programs",
    ]
    candidates: list[tuple[int, str, Path]] = []
    for root in roots:
        if not root.is_dir():
            continue
        for shortcut in root.rglob("*.lnk"):
            stem_norm = _normalize_app_name(shortcut.stem)
            if not stem_norm or stem_norm.startswith("uninstall "):
                continue
            if stem_norm == normalized_query:
                return shortcut
            if (
                normalized_query in stem_norm.split()
                or stem_norm.startswith(normalized_query + " ")
            ):
                candidates.append((0, stem_norm, shortcut))
            elif len(normalized_query) >= 4 and normalized_query in stem_norm:
                candidates.append((1, stem_norm, shortcut))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], len(item[1]), item[1]))
    return candidates[0][2]


def _resolve_windows_launch_target(app_name: str) -> tuple[str, str | list[str]] | None:
    """Resolve an installed Windows application to a safe launch target."""
    raw = app_name.strip().lower()
    if not raw or _UNSAFE_APP_CHARS_RE.search(raw):
        return None

    if raw == "settings":
        return ("uri", "ms-settings:")

    if raw in _WIN_SYSTEM_APPS:
        exe = _WIN_SYSTEM_APPS[raw]
        resolved = shutil.which(exe)
        if resolved:
            return ("popen", [resolved])
        if raw in {"terminal", "windows terminal", "wt"}:
            cmd_fallback = shutil.which("cmd.exe")
            if cmd_fallback:
                return ("popen", [cmd_fallback])

    search_terms: list[str] = list(_WIN_APP_ALIASES.get(raw, ()))
    if raw not in search_terms:
        search_terms.append(raw)

    for term in search_terms:
        if term.endswith(".exe"):
            reg_exe = _lookup_win_app_path(term)
            if reg_exe is not None:
                return ("popen", [str(reg_exe)])
            which_exe = shutil.which(term)
            if which_exe:
                return ("popen", [which_exe])
        else:
            shortcut = _lookup_win_start_menu_shortcut(term)
            if shortcut is not None:
                return ("startfile", str(shortcut))
            reg_exe = _lookup_win_app_path(term)
            if reg_exe is not None:
                return ("popen", [str(reg_exe)])
            which_exe = shutil.which(f"{term}.exe")
            if which_exe:
                return ("popen", [which_exe])

    return None


def _resolve_non_windows_command(app_name: str) -> list[str] | None:
    """Resolve an allowlisted application command on macOS or Linux."""
    key = app_name.strip().lower()
    if sys.platform == "darwin":
        mac_allowlist = {
            "notepad": ["open", "-a", "TextEdit"],
            "calculator": ["open", "-a", "Calculator"],
            "vscode": ["open", "-a", "Visual Studio Code"],
            "chrome": ["open", "-a", "Google Chrome"],
            "terminal": ["open", "-a", "Terminal"],
        }
        return mac_allowlist.get(key)

    linux_allowlist = {
        "notepad": ["gedit"],
        "calculator": ["gnome-calculator"],
        "vscode": ["code"],
        "chrome": ["google-chrome"],
        "terminal": ["x-terminal-emulator"],
    }
    return linux_allowlist.get(key)


_HOST_PORT_RE = re.compile(r"^[a-zA-Z0-9.-]+:\d+(?:/.*)?$")


def open_website(url: str) -> str:
    """Open an http:// or https:// website URL in the user's default browser.

    Args:
        url: Website URL to open (https:// is prepended if no scheme is given).
    """
    raw = url.strip()
    if not raw:
        return "Please provide a website URL."

    lowered = raw.lower()
    if lowered.startswith(("http://", "https://")):
        normalized = raw
    elif "://" in raw or (":" in raw and not _HOST_PORT_RE.match(raw)):
        return f"Rejected unsafe or invalid URL: {raw}"
    else:
        normalized = f"https://{raw}"

    parsed = urlparse(normalized)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return f"Rejected unsafe or invalid URL: {raw}"

    webbrowser.open(normalized)
    return f"Opened {normalized} in the default browser."


def open_application(app_name: str) -> str:
    """Launch an installed local application (e.g., Notepad, Calculator, VS Code, Chrome, Terminal).

    Args:
        app_name: Name of the installed application to launch.
    """
    raw = app_name.strip()
    if not raw:
        return "Please provide an application name."

    if sys.platform == "win32":
        target = _resolve_windows_launch_target(raw)
        if target is None:
            return f"Rejected: '{raw}' was not found among installed applications."

        mode, payload = target
        try:
            if mode in {"startfile", "uri"}:
                os.startfile(str(payload))
            else:
                subprocess.Popen(list(payload))
        except OSError as exc:
            return f"Failed to launch '{raw}': {exc}"
        return f"Launched {raw}."

    cmd = _resolve_non_windows_command(raw)
    if not cmd:
        return f"Rejected: '{raw}' is not in the allowlist."

    try:
        subprocess.Popen(cmd)
    except OSError as exc:
        return f"Failed to launch '{raw}': {exc}"

    return f"Launched {raw}."


def create_note(title: str, content: str) -> str:
    """Save a .txt or .md note safely inside data/notes/.

    Args:
        title: Note filename (without directory paths); defaults to .txt extension.
        content: Text content to write into the note file.
    """
    raw_title = title.strip()
    if not raw_title:
        return "Note title cannot be empty."

    if any(token in raw_title for token in ("/", "\\", "..", ":")):
        return "Rejected: note title cannot contain path separators or traversal."

    filename = (
        raw_title
        if raw_title.lower().endswith((".txt", ".md"))
        else f"{raw_title}.txt"
    )
    notes_root = NOTES_DIR.resolve()
    target = (notes_root / filename).resolve()
    if not target.is_relative_to(notes_root) or target.parent != notes_root:
        return "Rejected: note path must stay inside data/notes/."

    notes_root.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Saved note to data/notes/{target.name}."


def play_on_spotify(song_or_artist: str) -> str:
    """Search Spotify Web Player and play the requested song or artist.

    Args:
        song_or_artist: Song title, artist name, or album to play on Spotify.
    """
    return browser_manager.play_spotify(song_or_artist)


def play_on_youtube(query: str) -> str:
    """Search YouTube and play the top matching video.

    Args:
        query: Video title, topic, or music query to play on YouTube.
    """
    return browser_manager.play_youtube(query)


_WEB_SEARCH_MAX_CHARS = 1500


def web_search(query: str, max_results: int = 5) -> str:
    """Search the live web using DuckDuckGo and return concise Title | Snippet | URL lines.

    Args:
        query: Search query for live or up-to-date information.
        max_results: Maximum number of search results to return (1-10).
    """
    clean_query = (query or "").strip()
    if not clean_query:
        return "Please provide a search query."

    safe_max = max(1, min(10, int(max_results or 5)))
    try:
        from ddgs import DDGS

        with DDGS() as ddgs:
            results = list(ddgs.text(clean_query, max_results=safe_max) or [])
    except Exception as exc:
        return f"Web search failed: {exc}"

    if not results:
        return f"No web results found for '{clean_query}'."

    lines: list[str] = []
    for item in results:
        title = str(item.get("title") or "").strip()
        snippet = str(item.get("body") or item.get("snippet") or "").strip()
        url = str(item.get("href") or item.get("url") or "").strip()
        if len(snippet) > 220:
            snippet = snippet[:220].rstrip() + "..."
        lines.append(f"{title} | {snippet} | {url}")

    output = "\n".join(lines)
    if len(output) > _WEB_SEARCH_MAX_CHARS:
        output = output[:_WEB_SEARCH_MAX_CHARS].rstrip() + "\n... [truncated]"
    return output


def search_web(query: str) -> str:
    """Search the web and return top page titles and snippets as plain text.

    Args:
        query: Search query to look up online.
    """
    return browser_manager.web_search(query)


def control_browser_media(action: str) -> str:
    """Control playback on the active YouTube or Spotify browser tab.

    Args:
        action: Playback action: 'pause', 'play', 'next', or 'close_tab'.
    """
    return browser_manager.browser_media_control(action)


def look_at_screen(question: str = "What is on my screen right now?") -> str:
    """Capture the user's primary screen and answer a visual question about it.

    Args:
        question: Question to answer about the current screen contents.
    """
    from backend.vision import capture_screen_base64

    try:
        image_b64 = capture_screen_base64()
    except RuntimeError as exc:
        return str(exc)

    agent_mod = sys.modules.get("backend.agent")
    router = getattr(agent_mod, "llm_router", None) if agent_mod is not None else None
    if router is None:
        from backend.llm_router import HybridLLMRouter

        router = HybridLLMRouter()

    prompt = (question or "").strip() or "What is on my screen right now?"
    system_prompt = (
        "You are Jarvis, a concise, helpful local AI assistant looking at the user's screen. "
        "Reply in plain spoken English suitable for text-to-speech. "
        "Do not use Markdown formatting, asterisks, bullet symbols, code fences, or emojis. "
        "Be clear, direct, and concise."
    )
    reply, _provider = router.chat_vision(
        prompt=prompt,
        image_b64=image_b64,
        system_prompt=system_prompt,
    )
    return reply


TOOLS_REQUIRING_APPROVAL: set[str] = {
    "create_note",
}

AVAILABLE_TOOLS: dict[str, Callable[..., str]] = {
    "get_current_time": get_current_time,
    "get_system_stats": get_system_stats,
    "list_files": list_files,
    "remember_fact": remember_fact,
    "forget_fact": forget_fact,
    "list_remembered_facts": list_remembered_facts,
    "open_website": open_website,
    "open_application": open_application,
    "create_note": create_note,
    "play_on_spotify": play_on_spotify,
    "play_on_youtube": play_on_youtube,
    "web_search": web_search,
    "search_web": search_web,
    "control_browser_media": control_browser_media,
    "look_at_screen": look_at_screen,
}
