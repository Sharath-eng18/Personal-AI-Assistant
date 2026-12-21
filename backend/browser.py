"""Persistent thread-safe Playwright browser manager for Jarvis web automation."""

import argparse
import atexit
from pathlib import Path
import queue
import threading
from typing import Any, Callable, TypeVar
from urllib.parse import quote, quote_plus

from playwright.sync_api import BrowserContext, Page, Playwright, sync_playwright

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
PROFILE_DIR = WORKSPACE_ROOT / "data" / "browser_profile"

_T = TypeVar("_T")


class BrowserManager:
    """Owns a single dedicated Playwright worker thread and persistent browser context."""

    def __init__(self, profile_dir: Path = PROFILE_DIR) -> None:
        self.profile_dir = profile_dir
        self._task_queue: queue.Queue[
            tuple[Callable[..., Any], tuple[Any, ...], dict[str, Any], queue.Queue[tuple[bool, Any]]]
            | None
        ] = queue.Queue()
        self._worker_thread: threading.Thread | None = None
        self._worker_lock = threading.Lock()
        self._playwright: Playwright | None = None
        self._context: BrowserContext | None = None
        self._active_media_page: Page | None = None

    def _ensure_worker(self) -> None:
        with self._worker_lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._task_queue = queue.Queue()
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                name="jarvis-playwright-worker",
                daemon=True,
            )
            self._worker_thread.start()

    def _worker_loop(self) -> None:
        try:
            while True:
                item = self._task_queue.get()
                if item is None:
                    break
                fn, args, kwargs, reply_q = item
                try:
                    result = fn(*args, **kwargs)
                    reply_q.put((True, result))
                except BaseException as exc:
                    reply_q.put((False, exc))
        finally:
            self._close_browser_sync()

    def _run_in_worker(self, fn: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
        self._ensure_worker()
        reply_q: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)
        self._task_queue.put((fn, args, kwargs, reply_q))
        ok, payload = reply_q.get()
        if ok:
            return payload
        raise payload

    def _on_context_closed(self, _ctx: Any = None) -> None:
        self._active_media_page = None
        self._context = None

    def _is_context_alive(self) -> bool:
        if self._context is None:
            return False
        try:
            # `context.pages` is cached in Python; probe a live IPC call instead.
            self._context.cookies("https://example.com")
            return True
        except Exception:
            self._on_context_closed()
            return False

    def _launch_persistent(self, use_chrome: bool) -> BrowserContext:
        assert self._playwright is not None
        kwargs: dict[str, Any] = {
            "user_data_dir": str(self.profile_dir),
            "headless": False,
            "args": ["--disable-blink-features=AutomationControlled"],
        }
        if use_chrome:
            kwargs["channel"] = "chrome"
            kwargs["ignore_default_args"] = ["--disable-component-update"]

        ctx = self._playwright.chromium.launch_persistent_context(**kwargs)
        ctx.on("close", self._on_context_closed)
        return ctx

    def _ensure_context_sync(self) -> BrowserContext:
        if self._is_context_alive():
            assert self._context is not None
            return self._context

        if self._playwright is None:
            self._playwright = sync_playwright().start()

        self.profile_dir.mkdir(parents=True, exist_ok=True)
        try:
            self._context = self._launch_persistent(use_chrome=True)
        except Exception:
            self._context = self._launch_persistent(use_chrome=False)
        return self._context

    def _close_browser_sync(self) -> None:
        self._active_media_page = None
        if self._context is not None:
            try:
                self._context.close()
            except Exception:
                pass
            self._context = None
        if self._playwright is not None:
            try:
                self._playwright.stop()
            except Exception:
                pass
            self._playwright = None

    @staticmethod
    def _is_page_open(page: Page | None) -> bool:
        if page is None:
            return False
        try:
            return not page.is_closed()
        except Exception:
            return False

    def _get_page(self, domain_hint: str | None = None) -> Page:
        for attempt in range(2):
            ctx = self._ensure_context_sync()
            try:
                open_pages = [p for p in ctx.pages if self._is_page_open(p)]

                if domain_hint:
                    for page in open_pages:
                        if domain_hint in (page.url or ""):
                            page.bring_to_front()
                            return page

                for page in open_pages:
                    if (page.url or "").startswith("about:blank"):
                        page.bring_to_front()
                        return page

                page = ctx.new_page()
                page.bring_to_front()
                return page
            except Exception:
                self._on_context_closed()
                if attempt == 1:
                    raise
        raise RuntimeError("Could not acquire an open browser page.")

    def _play_youtube_sync(self, query: str) -> str:
        clean_query = query.strip()
        if not clean_query:
            return "Please provide a YouTube search query."

        page = self._get_page("youtube.com")
        url = f"https://www.youtube.com/results?search_query={quote_plus(clean_query)}"
        page.goto(url, wait_until="domcontentloaded", timeout=20000)

        first_video = page.locator("ytd-video-renderer a#video-title").first
        first_video.wait_for(state="visible", timeout=15000)
        title = (
            first_video.get_attribute("title")
            or first_video.inner_text()
            or clean_query
        ).strip()
        first_video.click()

        try:
            page.wait_for_url("**/watch**", timeout=10000)
        except Exception:
            pass

        self._active_media_page = page
        return f"Playing {title} on YouTube."

    def _play_spotify_sync(self, query: str) -> str:
        clean_query = query.strip()
        if not clean_query:
            return "Please provide a song or artist to play on Spotify."

        page = self._get_page("open.spotify.com")
        url = f"https://open.spotify.com/search/{quote(clean_query)}"
        page.goto(url, wait_until="domcontentloaded", timeout=25000)

        page.wait_for_timeout(2000)
        if "accounts.spotify.com" in (page.url or ""):
            return (
                "Spotify requires login first. Run "
                "'python backend/browser.py --login', sign in to Spotify, "
                "and try again."
            )

        login_btn = page.locator('[data-testid="login-button"]').first
        user_widget = page.locator('[data-testid="user-widget-link"]').first
        try:
            if login_btn.is_visible(timeout=2000) and not user_widget.is_visible(timeout=500):
                return (
                    "Spotify is not logged in yet. Run "
                    "'python backend/browser.py --login', sign in to Spotify, "
                    "and try again."
                )
        except Exception:
            pass

        def _confirm_playing() -> bool:
            ctrl = page.locator('[data-testid="control-button-playpause"]').first
            for _ in range(8):
                try:
                    aria = ctrl.get_attribute("aria-label") or ""
                    if "pause" in aria.lower():
                        return True
                except Exception:
                    pass
                page.wait_for_timeout(400)
            return False

        play_selectors = (
            'main [data-testid="media"] button[aria-label^="Play"]',
            'main button[data-testid="play-button"]',
            'main button[aria-label^="Play"]',
        )
        for selector in play_selectors:
            loc = page.locator(selector).first
            try:
                loc.wait_for(state="visible", timeout=10000)
                loc.scroll_into_view_if_needed()
                page.wait_for_timeout(500)
                try:
                    loc.hover(timeout=2000)
                    page.wait_for_timeout(150)
                    loc.click(timeout=4000)
                except Exception:
                    loc.click(force=True, timeout=4000)
                if _confirm_playing():
                    self._active_media_page = page
                    return f"Playing {clean_query} on Spotify."
            except Exception:
                continue

        # Fallback: double-click first search result row inside <main>
        first_row = page.locator('main [role="row"]').nth(1)
        try:
            first_row.wait_for(state="visible", timeout=5000)
            first_row.dblclick()
            if _confirm_playing():
                self._active_media_page = page
                return f"Playing {clean_query} on Spotify."
        except Exception:
            pass

        return (
            "Opened Spotify search results, but could not start playback. "
            "If you are not signed in, run 'python backend/browser.py --login' first."
        )

    def _web_search_sync(self, query: str) -> str:
        clean_query = query.strip()
        if not clean_query:
            return "Please provide a search query."

        page = self._get_page("duckduckgo.com")
        url = f"https://duckduckgo.com/?q={quote_plus(clean_query)}&ia=web"
        page.goto(url, wait_until="domcontentloaded", timeout=20000)

        results: list[str] = []
        try:
            page.locator('[data-testid="result"]').first.wait_for(
                state="visible", timeout=10000
            )
            cards = page.locator('[data-testid="result"]')
            count = min(cards.count(), 4)
            for idx in range(count):
                card = cards.nth(idx)
                title_loc = card.locator('[data-testid="result-title-a"]').first
                snippet_loc = card.locator('[data-testid="result-snippet"]').first
                title = title_loc.inner_text().strip() if title_loc.count() else ""
                snippet = (
                    snippet_loc.inner_text().strip() if snippet_loc.count() else ""
                )
                if title:
                    entry = f"{idx + 1}. {title}"
                    if snippet:
                        entry += f": {snippet}"
                    results.append(entry)
        except Exception:
            pass

        if not results:
            html_url = f"https://html.duckduckgo.com/html/?q={quote_plus(clean_query)}"
            page.goto(html_url, wait_until="domcontentloaded", timeout=20000)
            cards = page.locator(".result")
            count = min(cards.count(), 4)
            for idx in range(count):
                card = cards.nth(idx)
                title_loc = card.locator(".result__a").first
                snippet_loc = card.locator(".result__snippet").first
                title = title_loc.inner_text().strip() if title_loc.count() else ""
                snippet = (
                    snippet_loc.inner_text().strip() if snippet_loc.count() else ""
                )
                if title:
                    entry = f"{idx + 1}. {title}"
                    if snippet:
                        entry += f": {snippet}"
                    results.append(entry)

        if not results:
            return f"No web search results found for {clean_query}."

        return " ".join(results)

    def _find_media_page_sync(self) -> Page | None:
        if self._is_page_open(self._active_media_page):
            url = self._active_media_page.url or ""
            if "youtube.com" in url or "open.spotify.com" in url:
                return self._active_media_page

        if self._context is None:
            return None

        for page in reversed(self._context.pages):
            if not self._is_page_open(page):
                continue
            url = page.url or ""
            if "open.spotify.com" in url or "youtube.com" in url:
                self._active_media_page = page
                return page
        return None

    def _browser_media_control_sync(self, action: str) -> str:
        act = action.strip().lower()
        alias_map = {
            "resume": "play",
            "stop": "pause",
            "skip": "next",
            "next song": "next",
            "close": "close_tab",
        }
        normalized = alias_map.get(act, act)
        if normalized not in {"pause", "play", "next", "close_tab"}:
            return (
                f"Unsupported media action '{action}'. "
                "Use pause, play, next, or close_tab."
            )

        page = self._find_media_page_sync()
        if page is None:
            return "No active YouTube or Spotify tab is currently open."

        page.bring_to_front()
        url = page.url or ""

        if normalized == "close_tab":
            page.close()
            if self._active_media_page == page:
                self._active_media_page = None
            return "Closed the active media tab."

        if "open.spotify.com" in url:
            if normalized in {"play", "pause"}:
                btn = page.locator('[data-testid="control-button-playpause"]').first
                if btn.count() > 0:
                    btn.click()
                else:
                    page.keyboard.press("Space")
                state_word = "playing" if normalized == "play" else "paused"
                return f"Spotify playback {state_word}."
            if normalized == "next":
                btn = page.locator('[data-testid="control-button-skip-forward"]').first
                if btn.count() > 0:
                    btn.click()
                    return "Skipped to the next Spotify track."
                return "Could not find the Spotify next track button."

        if "youtube.com" in url:
            if normalized in {"play", "pause"}:
                toggled = page.evaluate(
                    """(mode) => {
                        const v = document.querySelector('video');
                        if (!v) return false;
                        if (mode === 'pause' && !v.paused) { v.pause(); return true; }
                        if (mode === 'play' && v.paused) { v.play(); return true; }
                        return true;
                    }""",
                    normalized,
                )
                if toggled:
                    state_word = "playing" if normalized == "play" else "paused"
                    return f"YouTube video {state_word}."
                page.keyboard.press("k")
                return f"Toggled YouTube playback ({normalized})."
            if normalized == "next":
                next_btn = page.locator("a.ytp-next-button").first
                if next_btn.count() > 0 and next_btn.is_visible():
                    next_btn.click()
                    return "Skipped to the next YouTube video."
                page.keyboard.press("Shift+N")
                return "Skipped to the next YouTube video."

        return "Active tab is neither YouTube nor Spotify."

    def _open_login_tabs_sync(self) -> None:
        spotify_page = self._get_page("open.spotify.com")
        spotify_page.goto("https://open.spotify.com", wait_until="domcontentloaded")
        ctx = self._ensure_context_sync()
        yt_page = None
        for p in ctx.pages:
            if self._is_page_open(p) and "youtube.com" in (p.url or ""):
                yt_page = p
                break
        if yt_page is None:
            yt_page = ctx.new_page()
        yt_page.goto("https://www.youtube.com", wait_until="domcontentloaded")
        spotify_page.bring_to_front()

    def play_youtube(self, query: str) -> str:
        """Search YouTube and play the top video result."""
        return self._run_in_worker(self._play_youtube_sync, query)

    def play_spotify(self, query: str) -> str:
        """Search Spotify Web Player and start playback."""
        return self._run_in_worker(self._play_spotify_sync, query)

    def web_search(self, query: str) -> str:
        """Search the web via DuckDuckGo and return top results as plain text."""
        return self._run_in_worker(self._web_search_sync, query)

    def browser_media_control(self, action: str) -> str:
        """Control playback on the active YouTube or Spotify tab."""
        return self._run_in_worker(self._browser_media_control_sync, action)

    def open_login_session(self) -> None:
        """Open Spotify and YouTube in the persistent browser profile for login."""
        self._run_in_worker(self._open_login_tabs_sync)

    def shutdown(self) -> None:
        """Shut down the browser context and Playwright worker thread cleanly."""
        with self._worker_lock:
            thread = self._worker_thread
            if thread is None or not thread.is_alive():
                return
            self._task_queue.put(None)
        thread.join(timeout=10)
        with self._worker_lock:
            self._worker_thread = None


browser_manager = BrowserManager()
atexit.register(browser_manager.shutdown)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Jarvis persistent browser manager helper."
    )
    parser.add_argument(
        "--login",
        action="store_true",
        help="Open Spotify and YouTube in data/browser_profile/ to save logins.",
    )
    args = parser.parse_args()

    if args.login:
        print(f"Opening persistent browser profile at {PROFILE_DIR} ...")
        browser_manager.open_login_session()
        try:
            input(
                "Sign in to Spotify and YouTube in the browser window, "
                "then press Enter here to save and close..."
            )
        except (EOFError, KeyboardInterrupt):
            pass
        finally:
            browser_manager.shutdown()
        print("Browser session saved.")
    else:
        parser.print_help()
