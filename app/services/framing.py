"""Speaker-aware framing.

Short-form vertical video needs a crop window that keeps the person on screen.
We sample a handful of frames inside the clip, run a Haar-cascade face detector,
and use the *median* face centre as the crop anchor.  Median (rather than mean)
keeps a single false positive or a person walking through the frame from
dragging the crop away.

Everything degrades gracefully: if OpenCV is unavailable, the file cannot be
decoded, or no face is found, we fall back to a centred crop.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.core.logging import get_logger

log = get_logger(__name__)

MAX_SAMPLES = 24
MIN_SAMPLES = 4


@dataclass(frozen=True)
class CropPlan:
    """Pixel crop window inside the source frame."""

    x: int
    y: int
    width: int
    height: int
    mode: str = "center"  # "face" | "center" | "none"

    @property
    def is_full_frame(self) -> bool:
        return self.mode == "none"


def _load_cascade():
    try:
        import cv2  # noqa: PLC0415 - optional heavy dependency
    except Exception:  # pragma: no cover - opencv always installed in prod
        return None, None
    path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not path.exists():  # pragma: no cover
        return cv2, None
    cascade = cv2.CascadeClassifier(str(path))
    if cascade.empty():  # pragma: no cover
        return cv2, None
    return cv2, cascade


def detect_face_centre(
    video_path: Path,
    start: float,
    end: float,
    *,
    max_samples: int = MAX_SAMPLES,
) -> tuple[float, float] | None:
    """Return the median normalised face centre ``(cx, cy)`` in ``[0, 1]``."""
    cv2, cascade = _load_cascade()
    if cv2 is None or cascade is None:
        return None

    duration = max(0.1, end - start)
    samples = max(MIN_SAMPLES, min(max_samples, int(duration)))
    step = duration / samples

    centres_x: list[float] = []
    centres_y: list[float] = []
    cap = None
    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return None
        for i in range(samples):
            t = start + step * (i + 0.5)
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            height, width = frame.shape[:2]
            if width == 0 or height == 0:
                continue
            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # Downscale for speed; faces stay detectable at ~480px wide.
            scale = 480.0 / width if width > 480 else 1.0
            small = cv2.resize(grey, None, fx=scale, fy=scale) if scale != 1.0 else grey
            faces = cascade.detectMultiScale(
                small, scaleFactor=1.15, minNeighbors=5, minSize=(28, 28)
            )
            if len(faces) == 0:
                continue
            # Largest face wins: usually the speaker, not a background person.
            fx, fy, fw, fh = max(faces, key=lambda f: int(f[2]) * int(f[3]))
            centres_x.append((fx + fw / 2.0) / small.shape[1])
            centres_y.append((fy + fh / 2.0) / small.shape[0])
    except Exception as exc:  # pragma: no cover - defensive
        log.warning("face detection failed", extra={"error": str(exc)})
        return None
    finally:
        if cap is not None:
            cap.release()

    if not centres_x:
        return None
    centres_x.sort()
    centres_y.sort()
    mid = len(centres_x) // 2
    return centres_x[mid], centres_y[mid]


def plan_crop(
    src_width: int,
    src_height: int,
    target_width: int,
    target_height: int,
    *,
    face_centre: tuple[float, float] | None = None,
) -> CropPlan:
    """Compute the crop window that converts ``src`` aspect to ``target`` aspect."""
    if src_width <= 0 or src_height <= 0 or target_width <= 0 or target_height <= 0:
        raise ValueError("frame dimensions must be positive")

    src_ratio = src_width / src_height
    target_ratio = target_width / target_height

    if abs(src_ratio - target_ratio) < 0.01:
        return CropPlan(0, 0, src_width, src_height, mode="none")

    if src_ratio > target_ratio:
        # Source is wider than target -> crop left/right.
        crop_w = int(round(src_height * target_ratio))
        crop_w = max(2, min(crop_w, src_width))
        crop_h = src_height
        anchor = face_centre[0] if face_centre else 0.5
        x = int(round(anchor * src_width - crop_w / 2))
        x = max(0, min(x, src_width - crop_w))
        return CropPlan(x, 0, crop_w, crop_h, mode="face" if face_centre else "center")

    # Source is taller than target -> crop top/bottom.
    crop_h = int(round(src_width / target_ratio))
    crop_h = max(2, min(crop_h, src_height))
    crop_w = src_width
    anchor = face_centre[1] if face_centre else 0.5
    y = int(round(anchor * src_height - crop_h / 2))
    y = max(0, min(y, src_height - crop_h))
    return CropPlan(0, y, crop_w, crop_h, mode="face" if face_centre else "center")


def build_crop_plan(
    video_path: Path,
    start: float,
    end: float,
    src_width: int,
    src_height: int,
    target_width: int,
    target_height: int,
    *,
    face_tracking: bool = True,
) -> CropPlan:
    """Detect the speaker and return the crop window for this clip."""
    face_centre = None
    if face_tracking:
        face_centre = detect_face_centre(video_path, start, end)
        if face_centre is None:
            log.debug("no face detected, using centre crop", extra={"video": str(video_path)})
    return plan_crop(
        src_width,
        src_height,
        target_width,
        target_height,
        face_centre=face_centre,
    )
