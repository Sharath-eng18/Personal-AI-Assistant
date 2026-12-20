"""Model Context Protocol (MCP) client manager for Jarvis."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

from dotenv import load_dotenv
import httpx2
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "mcp_config.json"
DEFAULT_GITHUB_MCP_URL = "https://api.githubcopilot.com/mcp/readonly"
DEFAULT_GITHUB_TOOLSETS = "repos,issues"
DEFAULT_GITHUB_TOOLS = (
    "search_repositories,get_file_contents,list_commits,"
    "list_issues,issue_read,list_pull_requests,get_me"
)
CONNECT_TIMEOUT_SECONDS = 15.0
TOOL_CALL_TIMEOUT_SECONDS = 30.0
MAX_TOOL_OUTPUT_CHARS = 4000
MAX_DESCRIPTION_CHARS = 500

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})

_EXPLICIT_APPROVAL_TOOLS = frozenset(
    {
        "write_file",
        "edit_file",
        "move_file",
        "delete_file",
        "create_directory",
        "send_email",
        "delete_email",
        "modify_email",
        "create_issue",
        "create_pull_request",
        "merge_pull_request",
        "push_files",
    }
)
_APPROVAL_KEYWORDS: tuple[str, ...] = (
    "write",
    "delete",
    "send",
    "create",
    "update",
    "merge",
    "push",
    "edit",
    "move",
    "modify",
)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    lowered = raw.strip().lower()
    if lowered in _TRUTHY:
        return True
    if lowered in _FALSY:
        return False
    return default


def _is_placeholder(value: str) -> bool:
    lowered = value.strip().lower()
    if not lowered:
        return True
    if lowered.startswith("your_") or lowered.endswith("_here"):
        return True
    return lowered in {"changeme", "replace_me", "placeholder", "none", "null"}


def _resolve_command(command: str) -> str:
    """Resolve CLI executables cleanly on Windows (e.g., npx -> npx.cmd)."""
    if sys.platform == "win32":
        for candidate in (f"{command}.cmd", f"{command}.exe", command):
            resolved = shutil.which(candidate)
            if resolved:
                return resolved
    return shutil.which(command) or command


def _parse_allowed_dirs(raw: str) -> list[str]:
    """Parse one or more allowed directory paths from MCP_ALLOWED_DIRS."""
    cleaned = raw.strip()
    if not cleaned:
        return []
    sep = ";" if ";" in cleaned else ("," if "," in cleaned else None)
    items = cleaned.split(sep) if sep else [cleaned]
    dirs: list[str] = []
    for item in items:
        path_str = item.strip().strip('"').strip("'")
        if not path_str:
            continue
        p = Path(path_str)
        if p.exists():
            dirs.append(str(p.resolve()))
        else:
            print(f"[MCP] Warning: allowed directory does not exist, skipping: {path_str}")
    return dirs


def _sanitize_schema_node(node: Any) -> Any:
    """Keep JSON Schema valid and compact for Groq and Ollama tool-calling."""
    if isinstance(node, list):
        return [_sanitize_schema_node(item) for item in node]
    if not isinstance(node, dict):
        return node

    cleaned: dict[str, Any] = {}
    for key, value in node.items():
        if key in {"$schema", "examples"}:
            continue
        if key == "additionalProperties" and value is False:
            # Some OpenAI-compatible gateways reject extra JSON Schema strictness keys.
            continue
        if key == "description" and isinstance(value, str) and len(value) > MAX_DESCRIPTION_CHARS:
            cleaned[key] = value[:MAX_DESCRIPTION_CHARS].rstrip() + "..."
        else:
            cleaned[key] = _sanitize_schema_node(value)
    return cleaned


def _mcp_tool_to_openai_schema(namespaced_name: str, tool: Any) -> dict[str, Any]:
    """Convert an MCP Tool definition into an OpenAI-compatible function schema."""
    raw_description = str(getattr(tool, "description", None) or namespaced_name).strip()
    if len(raw_description) > MAX_DESCRIPTION_CHARS:
        raw_description = raw_description[:MAX_DESCRIPTION_CHARS].rstrip() + "..."

    raw_schema = getattr(tool, "input_schema", None)
    if raw_schema is None:
        raw_schema = getattr(tool, "inputSchema", None)

    if isinstance(raw_schema, dict):
        parameters = _sanitize_schema_node(raw_schema)
    else:
        parameters = {"type": "object", "properties": {}}

    if parameters.get("type") != "object":
        parameters["type"] = "object"
    if not isinstance(parameters.get("properties"), dict):
        parameters["properties"] = {}

    return {
        "type": "function",
        "function": {
            "name": namespaced_name,
            "description": raw_description,
            "parameters": parameters,
        },
    }


def _extract_tool_output(result: Any) -> str:
    """Extract clean text from an MCP CallToolResult and cap output length."""
    parts: list[str] = []
    content = getattr(result, "content", None) or []
    for block in content:
        text = getattr(block, "text", None)
        if text is not None:
            parts.append(str(text))
        elif isinstance(block, dict) and "text" in block:
            parts.append(str(block["text"]))
        else:
            block_type = getattr(block, "type", type(block).__name__)
            parts.append(f"[{block_type}]")

    if not parts:
        structured = getattr(result, "structured_content", None)
        if structured is not None:
            try:
                parts.append(json.dumps(structured, ensure_ascii=False))
            except TypeError:
                parts.append(str(structured))

    output = "\n".join(parts).strip() or "(empty result)"
    if getattr(result, "is_error", False):
        output = f"Error: {output}"

    if len(output) > MAX_TOOL_OUTPUT_CHARS:
        output = output[:MAX_TOOL_OUTPUT_CHARS].rstrip() + "\n... [truncated]"
    return output


@dataclass
class _RegisteredTool:
    namespaced_name: str
    server_name: str
    prefix: str
    original_name: str
    openai_schema: dict[str, Any]
    requires_approval: bool


@dataclass
class _ServerRuntime:
    name: str
    prefix: str
    transport: str
    session: ClientSession
    stop_event: asyncio.Event
    task: asyncio.Task[None]
    tool_names: list[str] = field(default_factory=list)


class MCPManager:
    """Manages persistent MCP client sessions and OpenAI-compatible tool dispatch."""

    def __init__(self, config_path: Path | None = None) -> None:
        self.config_path = config_path or DEFAULT_CONFIG_PATH
        self._servers: dict[str, _ServerRuntime] = {}
        self._tools: dict[str, _RegisteredTool] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._connect_lock = asyncio.Lock()

    def _load_config(self) -> dict[str, Any]:
        if not self.config_path.is_file():
            print(f"[MCP] Config file not found at {self.config_path}; no MCP servers configured.")
            return {"servers": {}}
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[MCP] Failed to parse {self.config_path}: {exc}")
            return {"servers": {}}
        if not isinstance(data, dict) or not isinstance(data.get("servers"), dict):
            print(f"[MCP] Invalid config structure in {self.config_path}; expected top-level 'servers' object.")
            return {"servers": {}}
        return data

    @staticmethod
    def is_mutating_tool(original_name: str) -> bool:
        """Return True if a tool name performs a mutating or sensitive action."""
        lowered = original_name.strip().lower()
        if lowered in _EXPLICIT_APPROVAL_TOOLS:
            return True
        return any(keyword in lowered for keyword in _APPROVAL_KEYWORDS)

    def requires_approval(self, namespaced_name: str) -> bool:
        """Check whether a registered MCP tool requires human-in-the-loop confirmation."""
        entry = self._tools.get(namespaced_name)
        if entry is None:
            return False
        return entry.requires_approval

    def has_tool(self, namespaced_name: str) -> bool:
        return namespaced_name in self._tools

    def get_openai_tools(self, prefixes: set[str] | None = None) -> list[dict[str, Any]]:
        """Return OpenAI-compatible schemas for all (or prefix-filtered) MCP tools."""
        return [
            tool.openai_schema
            for tool in self._tools.values()
            if prefixes is None or tool.prefix in prefixes
        ]

    def get_status(self) -> dict[str, Any]:
        """Return connected MCP server metadata and tool counts for API/UI status."""
        return {
            "enabled": _env_bool("MCP_ENABLED", True),
            "servers": [
                {
                    "name": srv.name,
                    "prefix": srv.prefix,
                    "transport": srv.transport,
                    "tool_count": len(srv.tool_names),
                }
                for srv in self._servers.values()
            ],
            "server_names": list(self._servers.keys()),
            "tool_count": len(self._tools),
        }

    def _build_stdio_params(self, name: str, cfg: dict[str, Any]) -> StdioServerParameters | None:
        raw_cmd = str(cfg.get("command", "")).strip()
        if not raw_cmd:
            print(f"[MCP] Skipping '{name}': missing 'command'.")
            return None

        resolved_cmd = _resolve_command(raw_cmd)
        args = [str(arg) for arg in (cfg.get("args") or [])]

        allowed_dirs_env = cfg.get("allowed_dirs_env")
        if allowed_dirs_env:
            raw_dirs = os.getenv(str(allowed_dirs_env), "")
            dirs = _parse_allowed_dirs(raw_dirs)
            if not dirs:
                print(
                    f"[MCP] Skipping '{name}': {allowed_dirs_env} has no existing directories."
                )
                return None
            args.extend(dirs)

        env: dict[str, str] | None = None
        if isinstance(cfg.get("env"), dict):
            env = {**os.environ, **{str(k): str(v) for k, v in cfg["env"].items()}}

        return StdioServerParameters(command=resolved_cmd, args=args, env=env)

    def _build_http_config(self, name: str, cfg: dict[str, Any]) -> tuple[str, dict[str, str]] | None:
        url = str(cfg.get("url", DEFAULT_GITHUB_MCP_URL)).strip()
        if not url:
            print(f"[MCP] Skipping '{name}': missing 'url'.")
            return None

        headers: dict[str, str] = {}
        static_headers = cfg.get("headers")
        if isinstance(static_headers, dict):
            for hk, hv in static_headers.items():
                if hv is not None and str(hv).strip():
                    headers[str(hk)] = str(hv).strip()

        pat_env = cfg.get("pat_env")
        if pat_env:
            pat = os.getenv(str(pat_env), "").strip()
            if _is_placeholder(pat):
                print(
                    f"[MCP] Skipping '{name}': {pat_env} is not set or is a placeholder."
                )
                return None
            headers["Authorization"] = f"Bearer {pat}"

        toolsets_env = cfg.get("toolsets_env")
        if toolsets_env:
            env_toolsets = os.getenv(str(toolsets_env), "").strip()
            if env_toolsets:
                headers["X-MCP-Toolsets"] = env_toolsets
            elif "X-MCP-Toolsets" not in headers:
                headers["X-MCP-Toolsets"] = DEFAULT_GITHUB_TOOLSETS

        readonly_env = cfg.get("readonly_env")
        if readonly_env:
            raw_ro = os.getenv(str(readonly_env))
            if raw_ro is not None and raw_ro.strip():
                if _env_bool(str(readonly_env), True):
                    headers["X-MCP-Readonly"] = "true"
                else:
                    headers.pop("X-MCP-Readonly", None)
            elif "X-MCP-Readonly" not in headers:
                headers["X-MCP-Readonly"] = "true"

        tools_env = cfg.get("tools_env")
        if tools_env:
            env_tools = os.getenv(str(tools_env), "").strip()
            if env_tools:
                headers["X-MCP-Tools"] = env_tools
            elif "X-MCP-Tools" not in headers:
                headers["X-MCP-Tools"] = DEFAULT_GITHUB_TOOLS

        return url, headers

    def _is_server_enabled(self, name: str, cfg: dict[str, Any]) -> bool:
        enabled_env = cfg.get("enabled_env")
        if enabled_env:
            return _env_bool(str(enabled_env), bool(cfg.get("enabled", False)))
        return bool(cfg.get("enabled", True))

    async def _start_server(self, name: str, cfg: dict[str, Any]) -> None:
        transport = str(cfg.get("transport", "stdio")).strip().lower()
        prefix = str(cfg.get("prefix", name)).strip()

        stdio_params: StdioServerParameters | None = None
        http_cfg: tuple[str, dict[str, str]] | None = None

        if transport == "stdio":
            stdio_params = self._build_stdio_params(name, cfg)
            if stdio_params is None:
                return
        elif transport in {"streamable_http", "http"}:
            http_cfg = self._build_http_config(name, cfg)
            if http_cfg is None:
                return
        else:
            print(f"[MCP] Skipping '{name}': unsupported transport '{transport}'.")
            return

        ready_event = asyncio.Event()
        stop_event = asyncio.Event()
        result_box: dict[str, Any] = {}

        async def _owner_task() -> None:
            # Keep AsyncExitStack enter/exit inside the same task to satisfy anyio cancel scopes.
            async with AsyncExitStack() as stack:
                try:
                    if transport == "stdio":
                        assert stdio_params is not None
                        read_stream, write_stream = await stack.enter_async_context(
                            stdio_client(stdio_params)
                        )
                    else:
                        assert http_cfg is not None
                        url, headers = http_cfg
                        logged_headers = {
                            k: ("Bearer ***" if k.lower() == "authorization" else v)
                            for k, v in headers.items()
                        }
                        print(f"[MCP] Connecting '{name}' -> {url} headers={logged_headers}")
                        http_client = await stack.enter_async_context(
                            create_mcp_http_client(
                                headers=headers,
                                timeout=httpx2.Timeout(15.0, read=30.0),
                            )
                        )
                        read_stream, write_stream = await stack.enter_async_context(
                            streamable_http_client(url, http_client=http_client)
                        )

                    session = await stack.enter_async_context(
                        ClientSession(read_stream, write_stream)
                    )
                    await session.initialize()
                    tools_result = await session.list_tools()
                    result_box["session"] = session
                    result_box["tools"] = list(getattr(tools_result, "tools", None) or [])
                except BaseException as exc:
                    result_box["error"] = exc
                    ready_event.set()
                    return

                ready_event.set()
                try:
                    await stop_event.wait()
                except asyncio.CancelledError:
                    pass

        task = asyncio.create_task(_owner_task(), name=f"mcp-{name}")
        try:
            await asyncio.wait_for(ready_event.wait(), timeout=CONNECT_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            print(
                f"[MCP] Warning: server '{name}' timed out after {CONNECT_TIMEOUT_SECONDS:.0f}s; continuing without it."
            )
            stop_event.set()
            task.cancel()
            try:
                await asyncio.wait_for(task, timeout=3.0)
            except BaseException:
                pass
            return

        if "error" in result_box:
            err = result_box["error"]
            print(f"[MCP] Warning: failed to connect to '{name}' ({type(err).__name__}: {err}).")
            stop_event.set()
            try:
                await asyncio.wait_for(task, timeout=3.0)
            except BaseException:
                pass
            return

        session: ClientSession = result_box["session"]
        discovered_tools: list[Any] = result_box["tools"]
        runtime = _ServerRuntime(
            name=name,
            prefix=prefix,
            transport=transport,
            session=session,
            stop_event=stop_event,
            task=task,
        )

        raw_allowed = cfg.get("allowed_tools")
        allowed_tools: set[str] | None = None
        if isinstance(raw_allowed, list):
            allowed_tools = {
                str(item).strip() for item in raw_allowed if str(item).strip()
            }

        for tool in discovered_tools:
            orig_name = str(getattr(tool, "name", "")).strip()
            if not orig_name:
                continue
            if allowed_tools is not None and orig_name not in allowed_tools:
                continue
            namespaced = f"{prefix}__{orig_name}"
            schema = _mcp_tool_to_openai_schema(namespaced, tool)
            self._tools[namespaced] = _RegisteredTool(
                namespaced_name=namespaced,
                server_name=name,
                prefix=prefix,
                original_name=orig_name,
                openai_schema=schema,
                requires_approval=self.is_mutating_tool(orig_name),
            )
            runtime.tool_names.append(namespaced)

        self._servers[name] = runtime
        if allowed_tools is not None and len(discovered_tools) != len(runtime.tool_names):
            print(
                f"[MCP] Connected '{name}' ({transport}, prefix='{prefix}') with "
                f"{len(runtime.tool_names)} tool(s) (filtered from {len(discovered_tools)} via allowed_tools)."
            )
        else:
            print(
                f"[MCP] Connected '{name}' ({transport}, prefix='{prefix}') with {len(runtime.tool_names)} tool(s)."
            )

    async def connect_all(self) -> None:
        """Load config and connect all enabled MCP servers without crashing on partial failure."""
        load_dotenv(dotenv_path=_PROJECT_ROOT / ".env", override=False)
        async with self._connect_lock:
            self._loop = asyncio.get_running_loop()
            if not _env_bool("MCP_ENABLED", True):
                print("[MCP] MCP_ENABLED is false; skipping MCP server connections.")
                return

            config = self._load_config()
            servers = config.get("servers", {})
            for name, cfg in servers.items():
                if not isinstance(cfg, dict):
                    continue
                if name in self._servers:
                    continue
                if not self._is_server_enabled(name, cfg):
                    print(f"[MCP] Server '{name}' is disabled; skipping.")
                    continue
                try:
                    await self._start_server(name, cfg)
                except Exception as exc:
                    print(
                        f"[MCP] Warning: unexpected error starting '{name}' ({type(exc).__name__}: {exc})."
                    )

            print(
                f"[MCP] Ready: {len(self._servers)} server(s) connected, {len(self._tools)} total MCP tool(s) registered."
            )

    async def close_all(self) -> None:
        """Gracefully shut down all active MCP server sessions and subprocesses."""
        async with self._connect_lock:
            runtimes = list(self._servers.values())
            self._servers.clear()
            self._tools.clear()

        for runtime in runtimes:
            runtime.stop_event.set()

        if runtimes:
            tasks = [runtime.task for runtime in runtimes]
            done, pending = await asyncio.wait(tasks, timeout=5.0)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            for task in done:
                if task.cancelled():
                    continue
                exc = task.exception()
                if exc is not None:
                    print(f"[MCP] Warning during shutdown of {task.get_name()}: {exc}")
        self._loop = None

    async def call_tool(self, namespaced_name: str, arguments: dict[str, Any]) -> str:
        """Execute a namespaced MCP tool on its owning session and return clean text."""
        entry = self._tools.get(namespaced_name)
        if entry is None:
            return f"Error: Unknown MCP tool '{namespaced_name}'."

        runtime = self._servers.get(entry.server_name)
        if runtime is None:
            return f"Error: MCP server '{entry.server_name}' is not connected."

        try:
            result = await asyncio.wait_for(
                runtime.session.call_tool(
                    entry.original_name,
                    arguments=arguments or {},
                    read_timeout_seconds=TOOL_CALL_TIMEOUT_SECONDS,
                ),
                timeout=TOOL_CALL_TIMEOUT_SECONDS + 2.0,
            )
        except asyncio.TimeoutError:
            return f"Error: MCP tool '{namespaced_name}' timed out."
        except Exception as exc:
            return f"Error executing MCP tool '{namespaced_name}': {exc}"

        return _extract_tool_output(result)

    def call_tool_sync(
        self,
        namespaced_name: str,
        arguments: dict[str, Any],
        timeout: float = TOOL_CALL_TIMEOUT_SECONDS + 5.0,
    ) -> str:
        """Thread-safe synchronous wrapper for calling an MCP tool from agent worker threads."""
        loop = self._loop
        if loop is None or loop.is_closed() or not loop.is_running():
            return f"Error: MCP event loop is not running for tool '{namespaced_name}'."
        future = asyncio.run_coroutine_threadsafe(
            self.call_tool(namespaced_name, arguments),
            loop,
        )
        try:
            return future.result(timeout=timeout)
        except Exception as exc:
            return f"Error executing MCP tool '{namespaced_name}': {exc}"


mcp_manager = MCPManager()
