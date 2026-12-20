"""On-demand screen capture utility for Jarvis Screen Vision."""

import base64
import io

import mss
from PIL import Image


def capture_screen_base64(max_width: int = 1280, quality: int = 80) -> str:
    """Capture the primary monitor and return a raw base64-encoded JPEG string.

    The returned string does NOT include the ``data:image/jpeg;base64,`` prefix.

    Args:
        max_width: Maximum image width in pixels; taller/wider captures are resized
            proportionally to keep payload size and latency low.
        quality: JPEG compression quality (1-95).

    Raises:
        RuntimeError: If screen capture or JPEG encoding fails.
    """
    if max_width <= 0:
        raise ValueError("max_width must be a positive integer.")
    if not 1 <= quality <= 95:
        raise ValueError("quality must be between 1 and 95.")

    try:
        with mss.mss() as sct:
            if len(sct.monitors) < 2:
                raise RuntimeError(
                    "No primary monitor detected for screen capture."
                )
            monitor = sct.monitors[1]
            screenshot = sct.grab(monitor)
            image = Image.frombytes(
                "RGB",
                screenshot.size,
                screenshot.bgra,
                "raw",
                "BGRX",
            )
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Failed to capture the screen: {exc}") from exc

    try:
        if image.width > max_width:
            ratio = max_width / float(image.width)
            target_height = max(1, int(round(image.height * ratio)))
            image = image.resize((max_width, target_height), Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=quality, optimize=True)
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception as exc:
        raise RuntimeError(f"Failed to encode screenshot as JPEG: {exc}") from exc
