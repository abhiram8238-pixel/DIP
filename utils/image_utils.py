"""Image loading, format validation, SHA-256 fingerprinting, and geometry helpers."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG"}
MAX_FILE_BYTES = 20 * 1024 * 1024  # 20 MB
MIN_IMAGE_DIM = 64


class ImageValidationError(ValueError):
    """Raised when an uploaded or local image fails validation checks."""


def _validate_extension(filename: str | None) -> str:
    if not filename:
        return ""
    ext = Path(filename).suffix.lower()
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            f"Unsupported file extension '{ext}'. Only JPG, JPEG, and PNG images are accepted."
        )
    return ext


def _normalize_pil_to_rgb(pil_img: Image.Image) -> np.ndarray:
    """Apply EXIF orientation and convert PIL image to contiguous uint8 RGB."""
    transposed = ImageOps.exif_transpose(pil_img)
    if transposed.mode in ("RGBA", "LA") or (
        transposed.mode == "P" and "transparency" in transposed.info
    ):
        rgba = transposed.convert("RGBA")
        background = Image.new("RGB", rgba.size, (15, 23, 42))
        background.paste(rgba, mask=rgba.split()[3])
        rgb_pil = background
    elif transposed.mode != "RGB":
        rgb_pil = transposed.convert("RGB")
    else:
        rgb_pil = transposed

    rgb = np.asarray(rgb_pil, dtype=np.uint8)
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def load_image_from_bytes(
    raw_bytes: bytes,
    filename: str = "uploaded_image.png",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Validate and decode raw image bytes into an 8-bit contiguous RGB array."""
    if not raw_bytes:
        raise ImageValidationError("Image payload is empty.")
    if len(raw_bytes) > MAX_FILE_BYTES:
        mb = len(raw_bytes) / (1024 * 1024)
        raise ImageValidationError(
            f"Image size ({mb:.2f} MB) exceeds the 20 MB limit."
        )

    _validate_extension(filename)

    # First verify integrity with Pillow
    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            detected_format = (probe.format or "").upper()
            probe.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError(
            f"Corrupted or unrecognized image file ({filename}): {exc}"
        ) from exc

    if detected_format not in ALLOWED_PIL_FORMATS:
        raise ImageValidationError(
            f"Unsupported image encoding '{detected_format or 'UNKNOWN'}'. "
            "Only JPEG and PNG are permitted."
        )

    # Re-open for full pixel decode and EXIF orientation normalization
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            rgb = _normalize_pil_to_rgb(img)
    except (OSError, ValueError) as exc:
        raise ImageValidationError(
            f"Failed to decode image pixels ({filename}): {exc}"
        ) from exc

    # Cross-check array geometry
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ImageValidationError(
            f"Expected 3-channel RGB image, received shape {rgb.shape}."
        )
    height, width = rgb.shape[:2]
    if width < MIN_IMAGE_DIM or height < MIN_IMAGE_DIM:
        raise ImageValidationError(
            f"Image resolution ({width}x{height}) is too small; minimum is {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM}."
        )

    metadata = {
        "filename": Path(filename).name,
        "format": detected_format,
        "width": int(width),
        "height": int(height),
        "channels": 3,
        "dtype": str(rgb.dtype),
        "bit_depth": 8,
        "file_size_bytes": len(raw_bytes),
        "file_size_kb": round(len(raw_bytes) / 1024.0, 2),
        "aspect_ratio": round(width / max(height, 1), 3),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
    }
    return rgb, metadata


def load_image_from_path(image_path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load and validate an image from disk as contiguous uint8 RGB."""
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        raise ImageValidationError(f"Image file not found: {image_path}")
    raw_bytes = path.read_bytes()
    rgb, metadata = load_image_from_bytes(raw_bytes, filename=path.name)
    metadata["source_path"] = str(path.resolve())
    return rgb, metadata


def calculate_iou(
    box1: tuple[int, int, int, int, Any],
    box2: tuple[int, int, int, int, Any],
) -> float:
    """Compute Intersection-over-Union for (x, y, w, h, score_or_area) boxes."""
    x1, y1, w1, h1 = box1[:4]
    x2, y2, w2, h2 = box2[:4]

    left = max(x1, x2)
    top = max(y1, y2)
    right = min(x1 + w1, x2 + w2)
    bottom = min(y1 + h1, y2 + h2)

    intersection = max(0, right - left) * max(0, bottom - top)
    union = (w1 * h1) + (w2 * h2) - intersection
    if union <= 0:
        return 0.0
    return float(intersection / union)


def remove_duplicate_detections(
    candidates: list[tuple[int, int, int, int, float]],
    threshold: float = 0.40,
) -> list[tuple[int, int, int, int, float]]:
    """Suppress overlapping face boxes using Non-Maximum Suppression by score/area."""
    ordered = sorted(candidates, key=lambda box: box[4], reverse=True)
    selected: list[tuple[int, int, int, int, float]] = []
    while ordered:
        current = ordered.pop(0)
        selected.append(current)
        ordered = [
            box for box in ordered if calculate_iou(current, box) < threshold
        ]
    return selected


def encode_rgb_to_png_bytes(rgb: np.ndarray) -> bytes:
    """Encode an RGB uint8 NumPy array into PNG bytes for display or export."""
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise ValueError("Failed to encode image as PNG.")
    return bytes(buf)


def capture_webcam_frame(camera_index: int = 0) -> np.ndarray | None:
    """Capture a single RGB frame via OpenCV VideoCapture (SPACE=capture, ESC=cancel)."""
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        raise RuntimeError(
            "Unable to access webcam. Check camera device and permissions."
        )

    captured_image: np.ndarray | None = None
    try:
        while True:
            ret, frame = camera.read()
            if not ret:
                raise RuntimeError("Unable to read frame from webcam.")

            cv2.imshow("DIP Forensic Capture (SPACE=Capture, ESC=Cancel)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 32:  # SPACE
                captured_image = np.ascontiguousarray(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                    dtype=np.uint8,
                )
                break
            if key == 27:  # ESC
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    return captured_image
