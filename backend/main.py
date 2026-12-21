"""FastAPI WebSocket backend and local web UI host for Jarvis."""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
import json
from pathlib import Path
import sys
import threading
from typing import Any
import uuid

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
import numpy as np
import psutil

# Ensure `uvicorn backend.main:app` resolves `backend.*` imports from jarvis-local/
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.agent import ApprovalHandler, ask_jarvis_stream, llm_router
from backend.barge_in import BargeInMonitor, is_barge_in_enabled
from backend.browser import browser_manager
from backend.mcp_manager import mcp_manager
from backend.memory import clear_messages, get_recent_messages, init_db
from backend.voice import POST_SPEECH_COOLDOWN_SECONDS, TTS_SAMPLE_RATE, VoiceEngine
from backend.wake_word import WakeWordListener

WEB_INDEX_PATH = _PROJECT_ROOT / "web" / "index.html"
_agent_lock = asyncio.Lock()
_wake_init_lock = threading.Lock()
_barge_init_lock = threading.Lock()
_APPROVAL_TIMEOUT_SECONDS = 120


def _get_wake_listener(app: FastAPI) -> WakeWordListener:
    """Lazily initialize and cache WakeWordListener on app.state."""
    with _wake_init_lock:
        listener = getattr(app.state, "wake_listener", None)
        if listener is None:
            listener = WakeWordListener()
            app.state.wake_listener = listener
        return listener


def _get_barge_in_monitor(app: FastAPI) -> BargeInMonitor:
    """Lazily initialize and cache Silero VAD BargeInMonitor on app.state."""
    with _barge_init_lock:
        monitor = getattr(app.state, "barge_in_monitor", None)
        if monitor is None:
            monitor = BargeInMonitor()
            app.state.barge_in_monitor = monitor
        return monitor


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize SQLite memory, VoiceEngine, and MCP client sessions at startup."""
    init_db()
    app.state.voice = VoiceEngine()
    await mcp_manager.connect_all()
    try:
        yield
    finally:
        await mcp_manager.close_all()
        await asyncio.to_thread(browser_manager.shutdown)


app = FastAPI(title="Jarvis Local Assistant", lifespan=lifespan)


@app.get("/")
async def serve_index() -> FileResponse:
    """Serve the local Jarvis web UI."""
    return FileResponse(WEB_INDEX_PATH, media_type="text/html")


@app.get("/health")
async def health_check() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.get("/llm/status")
async def get_llm_status() -> dict[str, Any]:
    """Return active LLM router mode, provider, and model configuration."""
    return llm_router.get_status()


@app.get("/mcp/status")
async def get_mcp_status() -> dict[str, Any]:
    """Return connected MCP servers and registered tool counts."""
    return mcp_manager.get_status()


@app.get("/history")
async def get_history(limit: int = 50) -> dict[str, list[dict[str, str]]]:
    """Return recent persisted conversation messages in chronological order."""
    return {"messages": get_recent_messages(limit=limit)}


@app.delete("/history")
async def delete_history() -> dict[str, str]:
    """Clear conversation history without deleting saved facts."""
    clear_messages()
    return {"status": "cleared"}


def _llm_status_payload(provider: str | None = None) -> dict[str, Any]:
    status = llm_router.get_status()
    if provider is not None:
        status["provider"] = provider
    return {"type": "llm_status", **status}


def _mcp_status_payload() -> dict[str, Any]:
    status = mcp_manager.get_status()
    connected = set(status.get("server_names") or [])
    nodes = [
        {"id": "filesystem", "label": "Filesystem", "connected": "filesystem" in connected},
        {"id": "github", "label": "GitHub", "connected": "github" in connected},
        {"id": "gmail", "label": "Gmail", "connected": "gmail" in connected},
        {"id": "web_search", "label": "Web Search", "connected": True},
    ]
    return {"type": "mcp_status", **status, "nodes": nodes}


def _pipeline_metrics_payload(
    llm_provider: str | None = None,
    tts_provider: str | None = None,
) -> dict[str, Any]:
    status = llm_router.get_status()
    resolved_llm_provider = llm_provider or status.get("provider") or "ollama"
    llm_model = (
        status.get("cloud_model")
        if resolved_llm_provider == "groq"
        else status.get("local_model")
    )
    raw_tts = (
        tts_provider
        or status.get("last_tts_provider")
        or ("local" if status.get("tts_mode") == "local" else "groq")
    )
    tts_label = "Orpheus" if str(raw_tts).lower() == "groq" else "kokoro-onnx"
    return {
        "type": "pipeline_metrics",
        "stt_ms": status.get("last_stt_latency_ms"),
        "stt_provider": status.get("last_stt_provider") or status.get("stt_mode") or "hybrid",
        "llm_model": str(llm_model or "").split("/")[-1],
        "llm_provider": resolved_llm_provider,
        "tts_provider": tts_label,
    }


def _collect_system_stats() -> dict[str, Any]:
    cpu = round(float(psutil.cpu_percent(interval=None)), 1)
    ram = round(float(psutil.virtual_memory().percent), 1)
    battery_pct: float | None = None
    plugged: bool | None = None
    try:
        bat = psutil.sensors_battery()
        if bat is not None:
            battery_pct = round(float(bat.percent), 1)
            plugged = bool(bat.power_plugged)
    except Exception:
        pass
    return {
        "type": "system_stats",
        "cpu": cpu,
        "ram": ram,
        "battery": battery_pct,
        "plugged": plugged,
    }


async def _system_stats_loop(websocket: WebSocket) -> None:
    """Push lightweight psutil vitals every 3 seconds without blocking streams."""
    psutil.cpu_percent(interval=None)
    while True:
        try:
            payload = await asyncio.to_thread(_collect_system_stats)
            await websocket.send_json(payload)
        except asyncio.CancelledError:
            raise
        except Exception:
            break
        await asyncio.sleep(3.0)


async def _send_status(
    websocket: WebSocket,
    value: str,
    state: str | None = None,
    provider: str | None = None,
) -> None:
    payload: dict[str, Any] = {
        "type": "status",
        "value": value,
        "provider": provider or llm_router.active_provider,
        "llm_mode": llm_router.mode,
    }
    if state is not None:
        payload["state"] = state
    await websocket.send_json(payload)


def _drain_async_queue(q: asyncio.Queue[Any]) -> None:
    while not q.empty():
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            break


async def _handle_jarvis_reply(
    websocket: WebSocket,
    voice: VoiceEngine,
    user_text: str,
    approval_handler: ApprovalHandler,
    cancel_event: threading.Event,
    playback_done_event: asyncio.Event | None = None,
    wait_for_playback: bool = False,
    use_vision: bool = False,
) -> bool:
    """Stream LLM tokens to UI and synthesize/send sentence WAVs concurrently."""
    loop = asyncio.get_running_loop()
    sentence_queue: asyncio.Queue[str | None] = asyncio.Queue()
    total_pcm_bytes = 0
    speaking_sent = False
    used_provider: str | None = None

    if playback_done_event is not None:
        playback_done_event.clear()

    await websocket.send_json({"type": "transcript_start", "role": "jarvis"})

    def _on_provider(provider: str) -> None:
        nonlocal used_provider
        used_provider = provider
        asyncio.run_coroutine_threadsafe(
            websocket.send_json(_llm_status_payload(provider=provider)),
            loop,
        )

    def _on_status(value: str, state: str) -> None:
        if cancel_event.is_set():
            return
        asyncio.run_coroutine_threadsafe(
            _send_status(websocket, value, state=state, provider=used_provider),
            loop,
        )

    def _on_tool_activity(tool_name: str, node: str, status: str) -> None:
        timestamp = datetime.now().strftime("%H:%M:%S")
        asyncio.run_coroutine_threadsafe(
            websocket.send_json(
                {
                    "type": "tool_activity",
                    "tool": tool_name,
                    "node": node,
                    "status": status,
                    "timestamp": timestamp,
                }
            ),
            loop,
        )

    def _on_token(token: str) -> None:
        if cancel_event.is_set():
            return
        asyncio.run_coroutine_threadsafe(
            websocket.send_json(
                {"type": "transcript_delta", "role": "jarvis", "delta": token}
            ),
            loop,
        )

    def _on_sentence(sentence: str) -> None:
        if cancel_event.is_set():
            return
        loop.call_soon_threadsafe(sentence_queue.put_nowait, sentence)

    async def _tts_sender() -> None:
        nonlocal total_pcm_bytes, speaking_sent
        while True:
            sentence = await sentence_queue.get()
            if sentence is None or cancel_event.is_set():
                break
            wav_bytes = await asyncio.to_thread(
                voice.synthesize_sentence_wav, sentence
            )
            if cancel_event.is_set():
                break
            if wav_bytes:
                if not speaking_sent:
                    speaking_sent = True
                    await _send_status(websocket, "speaking", state="speaking")
                if playback_done_event is not None:
                    # Re-arm before sending each chunk so only the final chunk's completion releases the turn.
                    playback_done_event.clear()
                total_pcm_bytes += max(0, len(wav_bytes) - 44)
                await websocket.send_bytes(wav_bytes)

    tts_task = asyncio.create_task(_tts_sender())
    reply = ""
    try:
        async with _agent_lock:
            reply = await asyncio.to_thread(
                ask_jarvis_stream,
                user_text,
                approval_handler=approval_handler,
                on_token=_on_token,
                on_sentence=_on_sentence,
                cancel_event=cancel_event,
                on_provider=_on_provider,
                on_status=_on_status,
                on_tool_activity=_on_tool_activity,
                use_vision=use_vision,
            )
    finally:
        sentence_queue.put_nowait(None)
        if cancel_event.is_set():
            _drain_async_queue(sentence_queue)
            sentence_queue.put_nowait(None)
        await tts_task

    interrupted = cancel_event.is_set()
    final_provider = used_provider or llm_router.active_provider
    await websocket.send_json(
        _pipeline_metrics_payload(
            llm_provider=final_provider,
            tts_provider=getattr(voice, "last_tts_provider", None),
        )
    )
    await websocket.send_json(
        {
            "type": "transcript_end",
            "role": "jarvis",
            "text": reply,
            "interrupted": interrupted,
            "provider": final_provider,
        }
    )

    if interrupted:
        await websocket.send_json({"type": "interrupt"})
        await _send_status(websocket, "idle", state="interrupted", provider=final_provider)
        return True

    audio_seconds = total_pcm_bytes / (TTS_SAMPLE_RATE * 2)
    if wait_for_playback and playback_done_event is not None and audio_seconds > 0:
        try:
            await asyncio.wait_for(
                playback_done_event.wait(),
                timeout=audio_seconds + 2.0,
            )
        except asyncio.TimeoutError:
            pass
        if cancel_event.is_set():
            await websocket.send_json({"type": "interrupt"})
            await _send_status(websocket, "idle", state="interrupted", provider=final_provider)
            return True
        if POST_SPEECH_COOLDOWN_SECONDS > 0:
            await asyncio.sleep(POST_SPEECH_COOLDOWN_SECONDS)

    await _send_status(websocket, "idle", state="idle", provider=final_provider)
    return cancel_event.is_set()


async def _run_text_turn(
    websocket: WebSocket,
    voice: VoiceEngine,
    user_text: str,
    approval_handler: ApprovalHandler,
    cancel_event: threading.Event,
    playback_done_event: asyncio.Event | None = None,
    use_vision: bool = False,
) -> None:
    try:
        if use_vision:
            await _send_status(websocket, "Capturing screen...", state="thinking")
        else:
            await _send_status(websocket, "thinking", state="thinking")
        await _handle_jarvis_reply(
            websocket,
            voice,
            user_text,
            approval_handler,
            cancel_event=cancel_event,
            playback_done_event=playback_done_event,
            wait_for_playback=playback_done_event is not None,
            use_vision=use_vision,
        )
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await websocket.send_json(
                {"type": "error", "text": f"Processing error: {exc}"}
            )
            await _send_status(websocket, "idle", state="idle")
        except Exception:
            pass


async def _run_audio_turn(
    websocket: WebSocket,
    voice: VoiceEngine,
    audio_bytes: bytes,
    approval_handler: ApprovalHandler,
    cancel_event: threading.Event,
    playback_done_event: asyncio.Event | None = None,
) -> None:
    try:
        await _send_status(websocket, "thinking", state="thinking")
        transcript, stt_provider, stt_latency_ms = await asyncio.to_thread(
            voice.transcribe_bytes_with_meta, audio_bytes
        )
        if not transcript:
            await websocket.send_json(
                {
                    "type": "info",
                    "text": "No speech detected. Please try again.",
                }
            )
            await _send_status(websocket, "idle", state="idle")
            return

        await websocket.send_json(
            {
                "type": "transcript",
                "role": "user",
                "text": transcript,
                "stt_provider": stt_provider,
                "stt_latency_ms": stt_latency_ms,
            }
        )
        await _handle_jarvis_reply(
            websocket,
            voice,
            transcript,
            approval_handler,
            cancel_event=cancel_event,
            playback_done_event=playback_done_event,
            wait_for_playback=playback_done_event is not None,
        )
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await websocket.send_json(
                {"type": "error", "text": f"Processing error: {exc}"}
            )
            await _send_status(websocket, "idle", state="idle")
        except Exception:
            pass


async def _run_wake_turn(
    websocket: WebSocket,
    voice: VoiceEngine,
    barge_in: BargeInMonitor | None,
    initial_audio: np.ndarray,
    approval_handler: ApprovalHandler,
    playback_done_event: asyncio.Event,
    set_active_cancel: Any,
) -> bool:
    pending_audio: np.ndarray | None = initial_audio
    completed_reply = False
    try:
        while pending_audio is not None and pending_audio.size > 0:
            await _send_status(websocket, "thinking", state="thinking")
            transcript, stt_provider, stt_latency_ms = await asyncio.to_thread(
                voice.transcribe_with_meta, pending_audio
            )
            pending_audio = None
            if not transcript:
                await websocket.send_json(
                    {
                        "type": "info",
                        "text": "No speech detected.",
                    }
                )
                await _send_status(websocket, "idle", state="idle")
                return False

            await websocket.send_json(
                {
                    "type": "transcript",
                    "role": "user",
                    "text": transcript,
                    "stt_provider": stt_provider,
                    "stt_latency_ms": stt_latency_ms,
                }
            )

            cancel_event = threading.Event()
            stop_vad_event = threading.Event()
            set_active_cancel(cancel_event)
            loop = asyncio.get_running_loop()

            vad_task: asyncio.Task[np.ndarray | None] | None = None
            if barge_in is not None and is_barge_in_enabled():
                def _on_barge_in() -> None:
                    playback_done_event.set()
                    asyncio.run_coroutine_threadsafe(
                        websocket.send_json({"type": "interrupt"}),
                        loop,
                    )
                    asyncio.run_coroutine_threadsafe(
                        _send_status(websocket, "listening", state="interrupted"),
                        loop,
                    )

                vad_task = asyncio.create_task(
                    asyncio.to_thread(
                        barge_in.watch_during_playback,
                        cancel_event,
                        stop_vad_event,
                        _on_barge_in,
                    )
                )

            try:
                interrupted = await _handle_jarvis_reply(
                    websocket,
                    voice,
                    transcript,
                    approval_handler,
                    cancel_event=cancel_event,
                    playback_done_event=playback_done_event,
                    wait_for_playback=True,
                )
                completed_reply = not interrupted
            finally:
                stop_vad_event.set()
                barge_audio = await vad_task if vad_task is not None else None
                set_active_cancel(None)

            if (
                is_barge_in_enabled()
                and interrupted
                and barge_audio is not None
                and barge_audio.size > 0
            ):
                pending_audio = barge_audio
    except WebSocketDisconnect:
        return False
    except Exception as exc:
        try:
            await websocket.send_json(
                {"type": "error", "text": f"Hands-free error: {exc}"}
            )
            await _send_status(websocket, "idle", state="idle")
        except Exception:
            pass
        return False
    return completed_reply


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    """Handle streaming chat, audio, wake-word mode, barge-in, and approvals."""
    await websocket.accept()
    voice: VoiceEngine = websocket.app.state.voice
    loop = asyncio.get_running_loop()
    pending_approvals: dict[str, tuple[threading.Event, dict[str, bool]]] = {}
    active_turn_task: asyncio.Task[None] | None = None
    active_cancel_event: threading.Event | None = None
    wake_task: asyncio.Task[None] | None = None
    playback_done_event = asyncio.Event()
    playback_done_event.set()

    def set_active_cancel(ev: threading.Event | None) -> None:
        nonlocal active_cancel_event
        active_cancel_event = ev

    def approval_handler(tool_name: str, tool_args: dict[str, Any]) -> bool:
        request_id = uuid.uuid4().hex
        event = threading.Event()
        result_box: dict[str, bool] = {"approved": False}
        pending_approvals[request_id] = (event, result_box)

        try:
            future = asyncio.run_coroutine_threadsafe(
                websocket.send_json(
                    {
                        "type": "approval_request",
                        "request_id": request_id,
                        "tool": tool_name,
                        "args": tool_args,
                    }
                ),
                loop,
            )
            future.result(timeout=10)
            event.wait(timeout=_APPROVAL_TIMEOUT_SECONDS)
            return result_box["approved"]
        except Exception:
            return False
        finally:
            pending_approvals.pop(request_id, None)

    def _run_wake_worker(
        listener: WakeWordListener, barge_in: BargeInMonitor | None
    ) -> None:
        def _on_wake() -> None:
            # Emit instant orb state sync so the UI lights up the moment the wake word hits.
            asyncio.run_coroutine_threadsafe(
                websocket.send_json(
                    {"type": "state", "state": "listening", "status": "Listening..."}
                ),
                loop,
            )
            asyncio.run_coroutine_threadsafe(
                _send_status(websocket, "Listening...", state="listening"),
                loop,
            )

        def _on_follow_up_start() -> None:
            asyncio.run_coroutine_threadsafe(
                websocket.send_json(
                    {
                        "type": "state",
                        "state": "listening",
                        "status": "Listening for follow-up...",
                    }
                ),
                loop,
            )
            asyncio.run_coroutine_threadsafe(
                _send_status(websocket, "Listening for follow-up...", state="listening"),
                loop,
            )

        def _on_follow_up_timeout() -> None:
            asyncio.run_coroutine_threadsafe(
                websocket.send_json({"type": "state", "state": "idle", "status": "Idle"}),
                loop,
            )
            asyncio.run_coroutine_threadsafe(
                _send_status(websocket, "idle", state="idle"),
                loop,
            )

        def _on_audio_level(level: float) -> None:
            asyncio.run_coroutine_threadsafe(
                websocket.send_json(
                    {
                        "type": "audio_level",
                        "source": "mic",
                        "level": round(float(level), 3),
                    }
                ),
                loop,
            )

        def _on_command(audio: np.ndarray) -> bool:
            listener.pause()
            try:
                fut = asyncio.run_coroutine_threadsafe(
                    _run_wake_turn(
                        websocket,
                        voice,
                        barge_in,
                        audio,
                        approval_handler,
                        playback_done_event,
                        set_active_cancel,
                    ),
                    loop,
                )
                return bool(fut.result())
            finally:
                if not listener.stop_event.is_set():
                    listener.resume()

        listener.run(
            on_command=_on_command,
            on_wake=_on_wake,
            on_audio_level=_on_audio_level,
            on_follow_up_start=_on_follow_up_start,
            on_follow_up_timeout=_on_follow_up_timeout,
        )

    async def _stop_wake_mode() -> None:
        nonlocal wake_task
        listener = getattr(websocket.app.state, "wake_listener", None)
        if listener is not None:
            listener.stop()
        if active_cancel_event is not None:
            active_cancel_event.set()
        playback_done_event.set()
        if wake_task is not None:
            try:
                await wake_task
            except BaseException:
                pass
            wake_task = None

    await _send_status(websocket, "idle", state="idle")
    await websocket.send_json(_llm_status_payload())
    await websocket.send_json(_mcp_status_payload())
    await websocket.send_json(_pipeline_metrics_payload())
    stats_task = asyncio.create_task(_system_stats_loop(websocket))

    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            if message.get("text") is not None:
                try:
                    payload = json.loads(message["text"])
                except json.JSONDecodeError:
                    continue

                msg_type = payload.get("type")
                if msg_type == "approval_response":
                    req_id = str(payload.get("request_id", ""))
                    entry = pending_approvals.get(req_id)
                    if entry is not None:
                        event, result_box = entry
                        result_box["approved"] = bool(payload.get("approved"))
                        event.set()
                    continue

                if msg_type in {"cancel", "interrupt"}:
                    if active_cancel_event is not None:
                        active_cancel_event.set()
                    for event, result_box in list(pending_approvals.values()):
                        result_box["approved"] = False
                        event.set()
                    playback_done_event.set()
                    await websocket.send_json({"type": "interrupt"})
                    continue

                if msg_type == "playback_done":
                    playback_done_event.set()
                    continue

                if msg_type == "set_llm_mode":
                    requested_mode = str(payload.get("mode", "")).strip().lower()
                    if requested_mode == "cloud" and llm_router.cloud_client is None:
                        await websocket.send_json(
                            {
                                "type": "error",
                                "text": "Cannot switch to Cloud mode: GROQ_API_KEY is not configured in .env.",
                            }
                        )
                        await websocket.send_json(_llm_status_payload())
                        continue
                    try:
                        llm_router.set_mode(requested_mode)
                    except ValueError as exc:
                        await websocket.send_json({"type": "error", "text": str(exc)})
                    await websocket.send_json(_llm_status_payload())
                    continue

                if msg_type == "wake_word":
                    enabled = bool(payload.get("enabled"))
                    if enabled:
                        if wake_task is None or wake_task.done():
                            try:
                                listener = await asyncio.to_thread(
                                    _get_wake_listener,
                                    websocket.app,
                                )
                                barge_in = (
                                    await asyncio.to_thread(
                                        _get_barge_in_monitor,
                                        websocket.app,
                                    )
                                    if is_barge_in_enabled()
                                    else None
                                )
                                listener.reset_stop()
                                wake_task = asyncio.create_task(
                                    asyncio.to_thread(
                                        _run_wake_worker, listener, barge_in
                                    )
                                )
                            except Exception as exc:
                                await websocket.send_json(
                                    {
                                        "type": "error",
                                        "text": f"Failed to start Hands-Free mode: {exc}",
                                    }
                                )
                                await websocket.send_json(
                                    {"type": "wake_word_status", "enabled": False}
                                )
                                continue
                        await websocket.send_json(
                            {"type": "wake_word_status", "enabled": True}
                        )
                    else:
                        await _stop_wake_mode()
                        await websocket.send_json(
                            {"type": "wake_word_status", "enabled": False}
                        )
                    continue

                if msg_type not in {"text", "look_at_screen"}:
                    continue

                use_vision = msg_type == "look_at_screen"
                user_text = str(payload.get("content", "")).strip()
                if use_vision and not user_text:
                    user_text = "What is on my screen right now?"
                if not user_text:
                    continue

                if active_turn_task is not None and not active_turn_task.done():
                    if active_cancel_event is not None and active_cancel_event.is_set():
                        try:
                            await active_turn_task
                        except BaseException:
                            pass
                    else:
                        await websocket.send_json(
                            {
                                "type": "info",
                                "text": "Please wait or press Stop to interrupt the current response.",
                            }
                        )
                        continue

                cancel_event = threading.Event()
                active_cancel_event = cancel_event
                active_turn_task = asyncio.create_task(
                    _run_text_turn(
                        websocket,
                        voice,
                        user_text,
                        approval_handler,
                        cancel_event,
                        playback_done_event=playback_done_event,
                        use_vision=use_vision,
                    )
                )

            elif message.get("bytes") is not None:
                if active_turn_task is not None and not active_turn_task.done():
                    if active_cancel_event is not None and active_cancel_event.is_set():
                        try:
                            await active_turn_task
                        except BaseException:
                            pass
                    else:
                        await websocket.send_json(
                            {
                                "type": "info",
                                "text": "Please wait or press Stop to interrupt the current response.",
                            }
                        )
                        continue

                cancel_event = threading.Event()
                active_cancel_event = cancel_event
                audio_bytes = message["bytes"]
                active_turn_task = asyncio.create_task(
                    _run_audio_turn(
                        websocket,
                        voice,
                        audio_bytes,
                        approval_handler,
                        cancel_event,
                        playback_done_event=playback_done_event,
                    )
                )
    except WebSocketDisconnect:
        pass
    finally:
        if active_cancel_event is not None:
            active_cancel_event.set()
        for event, result_box in list(pending_approvals.values()):
            result_box["approved"] = False
            event.set()
        stats_task.cancel()
        try:
            await stats_task
        except BaseException:
            pass
        await _stop_wake_mode()
        if active_turn_task is not None and not active_turn_task.done():
            active_turn_task.cancel()
            try:
                await active_turn_task
            except BaseException:
                pass
