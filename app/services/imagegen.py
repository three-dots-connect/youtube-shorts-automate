"""Background illustrations for prompt-to-clip jobs.

The primary source is Pollinations' free text-to-image endpoint, which needs no
API key. It is rate limited per IP, so requests are serialised and retried, and
a locally drawn gradient is used when the service is unavailable. A prompt job
must never fail just because the illustration service is down.
"""

from __future__ import annotations

import math
import random
import threading
import time
from pathlib import Path
from urllib.parse import quote

import httpx

from app.config import Settings, get_settings
from app.core.logging import get_logger

log = get_logger(__name__)

WIDTH = 1080
HEIGHT = 1920

_rate_lock = threading.Lock()
_last_request_at = 0.0


class ImageGenerationError(RuntimeError):
    """Raised when no background could be produced at all."""


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    if len(value) != 6:
        return (31, 111, 235)
    try:
        return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]
    except ValueError:
        return (31, 111, 235)


def _shade(rgb: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    return tuple(max(0, min(255, int(c * factor))) for c in rgb)  # type: ignore[return-value]


def _normalise(path: Path) -> None:
    """Upscale/crop whatever the service returned to the target frame."""
    try:
        from PIL import Image

        with Image.open(path) as image:
            image = image.convert("RGB")
            if image.size == (WIDTH, HEIGHT):
                return
            scale = max(WIDTH / image.width, HEIGHT / image.height)
            resized = image.resize(
                (max(WIDTH, int(image.width * scale)), max(HEIGHT, int(image.height * scale))),
                Image.LANCZOS,
            )
            left = (resized.width - WIDTH) // 2
            top = (resized.height - HEIGHT) // 2
            resized.crop((left, top, left + WIDTH, top + HEIGHT)).save(
                path, format="JPEG", quality=92
            )
    except Exception as exc:  # pragma: no cover - cosmetic only
        log.warning("could not normalise background image: %s", exc)


def draw_fallback_background(out_path: Path, accent_color: str = "#1F6FEB") -> Path:
    """Draw a deterministic abstract gradient so a job can always render."""
    from PIL import Image, ImageDraw, ImageFilter

    base = _hex_to_rgb(accent_color)
    dark = _shade(base, 0.18)
    mid = _shade(base, 0.55)

    image = Image.new("RGB", (WIDTH, HEIGHT), dark)
    draw = ImageDraw.Draw(image)

    # Vertical gradient from the accent colour into near-black.
    for y in range(HEIGHT):
        t = y / HEIGHT
        colour = tuple(int(dark[i] + (mid[i] - dark[i]) * (1 - t) ** 1.6) for i in range(3))
        draw.line([(0, y), (WIDTH, y)], fill=colour)

    # A few soft light blobs give the frame depth without looking like noise.
    rng = random.Random(hash(accent_color) & 0xFFFF)  # noqa: S311 - visual only
    blobs = Image.new("RGB", (WIDTH, HEIGHT), (0, 0, 0))
    blob_draw = ImageDraw.Draw(blobs)
    for _ in range(5):
        cx = rng.randint(-200, WIDTH + 200)
        cy = rng.randint(-200, HEIGHT + 200)
        r = rng.randint(260, 620)
        tint = _shade(base, rng.uniform(0.9, 1.5))
        blob_draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=tint)
    blobs = blobs.filter(ImageFilter.GaussianBlur(radius=180))
    image = Image.blend(image, blobs, alpha=0.45)

    # Subtle vignette keeps the centre readable behind subtitles.
    vignette = Image.new("L", (WIDTH, HEIGHT), 0)
    vdraw = ImageDraw.Draw(vignette)
    vdraw.ellipse([-WIDTH * 0.25, -HEIGHT * 0.1, WIDTH * 1.25, HEIGHT * 1.1], fill=255)
    vignette = vignette.filter(ImageFilter.GaussianBlur(radius=220))
    black = Image.new("RGB", (WIDTH, HEIGHT), (0, 0, 0))
    image = Image.composite(image, black, vignette)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path, format="PNG")
    log.info("drew fallback background %s", out_path.name)
    return out_path


def _respect_rate_limit(min_interval: float) -> None:
    global _last_request_at
    with _rate_lock:
        wait = min_interval - (time.monotonic() - _last_request_at)
        if wait > 0:
            log.info("waiting %.1fs for the image service rate limit", wait)
            time.sleep(wait)
        _last_request_at = time.monotonic()


def _build_url(base_url: str, prompt: str, seed: int) -> str:
    encoded = quote(prompt, safe="")
    return (
        f"{base_url.rstrip('/')}/{encoded}"
        f"?width={WIDTH}&height={HEIGHT}&nologo=true&seed={seed}"
    )


def generate_background(
    prompt: str,
    out_path: Path,
    *,
    settings: Settings | None = None,
    accent_color: str = "#1F6FEB",
    seed: int | None = None,
    job_id: str | None = None,
) -> Path:
    """Create a vertical background image for ``prompt``.

    Falls back to a locally drawn gradient when the remote service fails, so the
    returned path always exists.
    """
    settings = settings or get_settings()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seed = seed if seed is not None else abs(hash(prompt)) % 1_000_000

    if not settings.image_gen_enabled:
        return draw_fallback_background(out_path, accent_color)

    url = _build_url(settings.image_gen_url, prompt, seed)
    attempts = max(1, settings.image_gen_attempts)
    for attempt in range(1, attempts + 1):
        _respect_rate_limit(settings.image_gen_min_interval_seconds)
        try:
            with httpx.Client(timeout=settings.image_gen_timeout_seconds) as client:
                response = client.get(url)
            if response.status_code == 200 and response.content:
                out_path.write_bytes(response.content)
                _normalise(out_path)
                log.info(
                    "background generated (%d bytes, attempt %d)",
                    len(response.content),
                    attempt,
                )
                return out_path
            log.warning(
                "image service returned HTTP %s (attempt %d/%d)",
                response.status_code,
                attempt,
                attempts,
            )
            if response.status_code in (402, 403, 429):
                time.sleep(min(60.0, 5.0 * attempt))
        except httpx.HTTPError as exc:
            log.warning("image request failed (attempt %d/%d): %s", attempt, attempts, exc)
            time.sleep(min(30.0, 3.0 * attempt))

    log.warning("image service unavailable, using a drawn background")
    return draw_fallback_background(out_path, accent_color)


def estimate_zoom_frames(duration: float, fps: int) -> int:
    """Frames needed for a Ken Burns move over ``duration`` seconds."""
    return max(1, int(math.ceil(duration * fps)))
