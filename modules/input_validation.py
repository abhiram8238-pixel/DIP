"""Module 1: Input & Validation (OpenCV + NumPy only, strict 8-bit RGB)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_FILE_BYTES = 20 * 1024 * 1024  # 20 MB
MIN_IMAGE_DIM = 64
MAX_IMAGE_DIM = 8192

_JPEG_MAGIC = b"\xff\xd8\xff"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class ImageValidationError(ValueError):
    """Raised when an input image fails format, size, bit-depth, or channel checks."""


def _detect_magic_format(raw_bytes: bytes) -> str:
    if raw_bytes.startswith(_JPEG_MAGIC):
        return "JPEG"
    if raw_bytes.startswith(_PNG_MAGIC):
        return "PNG"
    return ""


def validate_and_load_bytes(
    raw_bytes: bytes,
    filename: str = "input.png",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Validate format, file size, dimensions, and 8-bit RGB depth via OpenCV + NumPy."""
    if not raw_bytes:
        raise ImageValidationError("Image payload is empty.")
    if len(raw_bytes) > MAX_FILE_BYTES:
        mb = len(raw_bytes) / (1024.0 * 1024.0)
        raise ImageValidationError(f"File size ({mb:.2f} MB) exceeds 20 MB limit.")

    ext = Path(filename).suffix.lower() if filename else ""
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            f"Unsupported extension '{ext}'. Only .jpg, .jpeg, and .png are accepted."
        )

    detected_format = _detect_magic_format(raw_bytes)
    if not detected_format:
        raise ImageValidationError(
            f"Invalid file signature in '{filename}'. Only JPEG and PNG streams are accepted."
        )

    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise ImageValidationError(f"Corrupted or unreadable image file: {filename}")

    # Enforce strict 8-bit precision
    if decoded.dtype != np.uint8:
        raise ImageValidationError(
            f"Unsupported bit depth ({decoded.dtype}). Only 8-bit images are accepted."
        )

    # Enforce 3-channel colour image (reject single-channel images; handle BGRA cleanly)
    if decoded.ndim == 2:
        raise ImageValidationError(
            "Single-channel image rejected: an 8-bit 3-channel RGB colour image is required."
        )
    if decoded.ndim != 3 or decoded.shape[2] not in (3, 4):
        raise ImageValidationError(
            f"Unexpected channel layout {decoded.shape}; 3-channel BGR/RGB or 4-channel BGRA required."
        )

    if decoded.shape[2] == 4:
        # Composite alpha onto neutral dark canvas while keeping strictly 8-bit RGB
        bgra = decoded.astype(np.float32)
        alpha = bgra[:, :, 3:4] / 255.0
        bgr_f = bgra[:, :, :3] * alpha + 20.0 * (1.0 - alpha)
        bgr = np.clip(bgr_f, 0.0, 255.0).astype(np.uint8)
    else:
        bgr = decoded

    height, width = bgr.shape[:2]
    if width < MIN_IMAGE_DIM or height < MIN_IMAGE_DIM:
        raise ImageValidationError(
            f"Resolution ({width}x{height}) is below minimum {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM}."
        )
    if width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM:
        raise ImageValidationError(
            f"Resolution ({width}x{height}) exceeds maximum {MAX_IMAGE_DIM}x{MAX_IMAGE_DIM}."
        )

    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)

    metadata: dict[str, Any] = {
        "filename": Path(filename).name,
        "format": detected_format,
        "width": int(width),
        "height": int(height),
        "channels": 3,
        "dtype": str(rgb.dtype),
        "bit_depth": 8,
        "file_size_bytes": len(raw_bytes),
        "file_size_kb": round(len(raw_bytes) / 1024.0, 2),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
    }
    return rgb, metadata


def validate_and_load_path(image_path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Read an image file from disk and validate it into 8-bit RGB."""
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        raise ImageValidationError(f"Image file not found: {image_path}")
    raw_bytes = path.read_bytes()
    rgb, metadata = validate_and_load_bytes(raw_bytes, filename=path.name)
    metadata["source_path"] = str(path.resolve())
    return rgb, metadata
