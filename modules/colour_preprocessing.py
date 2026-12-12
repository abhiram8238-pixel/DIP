"""Module 2: Colour Preprocessing — Face Crop, Resize, RGB Filtering & Block Grid (Strictly 8-bit RGB)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class FaceBox:
    """Detected or manually chosen face region in image pixel coordinates."""

    index: int
    x: int
    y: int
    w: int
    h: int
    source: str  # "haar_default_rgb", "haar_alt2_rgb", "manual", or "center_crop"


def calculate_iou(
    box1: tuple[int, int, int, int, Any],
    box2: tuple[int, int, int, int, Any],
) -> float:
    """Intersection-over-Union for (x, y, w, h, score) boxes."""
    x1, y1, w1, h1 = box1[:4]
    x2, y2, w2, h2 = box2[:4]
    left = max(x1, x2)
    top = max(y1, y2)
    right = min(x1 + w1, x2 + w2)
    bottom = min(y1 + h1, y2 + h2)
    inter = max(0, right - left) * max(0, bottom - top)
    union = (w1 * h1) + (w2 * h2) - inter
    return float(inter / union) if union > 0 else 0.0


def remove_duplicate_detections(
    candidates: list[tuple[int, int, int, int, float]],
    threshold: float = 0.40,
) -> list[tuple[int, int, int, int, float]]:
    """Non-Maximum Suppression preserving highest-scored non-overlapping boxes."""
    ordered = sorted(candidates, key=lambda b: b[4], reverse=True)
    kept: list[tuple[int, int, int, int, float]] = []
    while ordered:
        cur = ordered.pop(0)
        kept.append(cur)
        ordered = [b for b in ordered if calculate_iou(cur, b) < threshold]
    return kept


def _assert_rgb_uint8(rgb: np.ndarray) -> None:
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(
            f"Expected 8-bit 3-channel RGB array, got shape={rgb.shape}, dtype={rgb.dtype}."
        )


def detect_faces_rgb(
    rgb: np.ndarray,
    scale_factor: float = 1.10,
    min_neighbors: int = 4,
    min_size: tuple[int, int] = (48, 48),
) -> list[FaceBox]:
    """Locate faces directly on 8-bit RGB array via OpenCV cascades (no grayscale conversion in Python)."""
    _assert_rgb_uint8(rgb)
    cascade_dir = Path(cv2.data.haarcascades)
    specs = [
        ("haar_default_rgb", cascade_dir / "haarcascade_frontalface_default.xml", min_neighbors),
        ("haar_alt2_rgb", cascade_dir / "haarcascade_frontalface_alt2.xml", max(3, min_neighbors - 1)),
    ]

    raw_boxes: list[tuple[int, int, int, int, float]] = []
    sources: dict[tuple[int, int, int, int], str] = {}

    for src_name, xml_path, mn in specs:
        if not xml_path.exists():
            continue
        cascade = cv2.CascadeClassifier(str(xml_path))
        if cascade.empty():
            continue
        detected = cascade.detectMultiScale(
            rgb,
            scaleFactor=float(scale_factor),
            minNeighbors=int(mn),
            minSize=min_size,
        )
        for (x, y, w, h) in detected:
            key = (int(x), int(y), int(w), int(h))
            area = float(w * h)
            raw_boxes.append((*key, area))
            sources.setdefault(key, src_name)

    deduped = remove_duplicate_detections(raw_boxes, threshold=0.40)
    deduped.sort(key=lambda b: b[2] * b[3], reverse=True)
    return [
        FaceBox(
            index=i,
            x=x,
            y=y,
            w=w,
            h=h,
            source=sources.get((x, y, w, h), "haar_default_rgb"),
        )
        for i, (x, y, w, h, _) in enumerate(deduped)
    ]


def create_manual_face_box(
    rgb: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    source: str = "manual",
) -> FaceBox:
    """Clamp and construct a manual RGB face bounding box."""
    _assert_rgb_uint8(rgb)
    img_h, img_w = rgb.shape[:2]
    xc = max(0, min(int(x), img_w - 16))
    yc = max(0, min(int(y), img_h - 16))
    wc = max(16, min(int(w), img_w - xc))
    hc = max(16, min(int(h), img_h - yc))
    return FaceBox(index=0, x=xc, y=yc, w=wc, h=hc, source=source)


def draw_face_boxes_rgb(
    rgb: np.ndarray,
    boxes: list[FaceBox],
    selected_index: int = 0,
) -> np.ndarray:
    """Draw face bounding boxes on a copy of the 8-bit RGB image."""
    _assert_rgb_uint8(rgb)
    canvas = rgb.copy()
    h, w = canvas.shape[:2]
    thick = max(2, min(h, w) // 260)
    for box in boxes:
        color = (0, 200, 255) if box.index == selected_index else (50, 220, 140)
        cv2.rectangle(canvas, (box.x, box.y), (box.x + box.w, box.y + box.h), color, thick)
        lbl = f"Face #{box.index + 1} ({box.w}x{box.h})"
        cv2.putText(
            canvas,
            lbl,
            (box.x, max(18, box.y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.45, min(h, w) / 1000.0),
            color,
            max(1, thick - 1),
            cv2.LINE_AA,
        )
    return np.ascontiguousarray(canvas, dtype=np.uint8)


def crop_and_resize_rgb(
    rgb: np.ndarray,
    face_box: FaceBox,
    padding_ratio: float = 0.20,
    target_size: tuple[int, int] = (256, 256),
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Extract padded square ROI from raw 8-bit RGB pixels and resize cleanly."""
    _assert_rgb_uint8(rgb)
    img_h, img_w = rgb.shape[:2]
    pad = int(round(padding_ratio * max(face_box.w, face_box.h)))
    cx = face_box.x + face_box.w // 2
    cy = face_box.y + face_box.h // 2
    side = min(max(face_box.w, face_box.h) + 2 * pad, img_w, img_h)

    x1 = max(0, cx - side // 2)
    y1 = max(0, cy - side // 2)
    x2 = min(img_w, x1 + side)
    y2 = min(img_h, y1 + side)
    if (x2 - x1) < side and x1 > 0:
        x1 = max(0, x2 - side)
    if (y2 - y1) < side and y1 > 0:
        y1 = max(0, y2 - side)

    crop = np.ascontiguousarray(rgb[y1:y2, x1:x2].copy(), dtype=np.uint8)
    tw, th = int(target_size[0]), int(target_size[1])
    interp = cv2.INTER_AREA if (tw < crop.shape[1] or th < crop.shape[0]) else cv2.INTER_CUBIC
    resized = np.ascontiguousarray(cv2.resize(crop, (tw, th), interpolation=interp), dtype=np.uint8)
    return resized, (int(x1), int(y1), int(x2 - x1), int(y2 - y1))


def equalize_rgb_per_channel(rgb: np.ndarray, clip_limit: float = 2.0) -> dict[str, np.ndarray]:
    """Apply histogram equalization and CLAHE per R/G/B channel independently (no grayscale)."""
    _assert_rgb_uint8(rgb)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(8, 8))
    global_chans = [cv2.equalizeHist(rgb[:, :, c]) for c in range(3)]
    clahe_chans = [clahe.apply(rgb[:, :, c]) for c in range(3)]
    return {
        "global_eq_rgb": np.ascontiguousarray(np.stack(global_chans, axis=-1), dtype=np.uint8),
        "clahe_rgb": np.ascontiguousarray(np.stack(clahe_chans, axis=-1), dtype=np.uint8),
    }


def split_into_blocks(
    face_rgb: np.ndarray,
    grid_rows: int = 4,
    grid_cols: int = 4,
) -> list[dict[str, Any]]:
    """Partition normalized 8-bit RGB face into non-overlapping rectangular blocks."""
    _assert_rgb_uint8(face_rgb)
    h, w = face_rgb.shape[:2]
    bh = max(1, h // grid_rows)
    bw = max(1, w // grid_cols)
    blocks: list[dict[str, Any]] = []

    idx = 0
    for r in range(grid_rows):
        for c in range(grid_cols):
            y1 = r * bh
            y2 = (r + 1) * bh if r < grid_rows - 1 else h
            x1 = c * bw
            x2 = (c + 1) * bw if c < grid_cols - 1 else w
            blocks.append(
                {
                    "block_id": idx,
                    "row": r,
                    "col": c,
                    "label": f"B({r},{c})",
                    "box": (x1, y1, x2, y2),
                    "rgb": np.ascontiguousarray(face_rgb[y1:y2, x1:x2], dtype=np.uint8),
                }
            )
            idx += 1
    return blocks


def preprocess_face_rgb(
    rgb: np.ndarray,
    face_box: FaceBox | None = None,
    padding_ratio: float = 0.20,
    target_size: tuple[int, int] = (256, 256),
    grid_rows: int = 4,
    grid_cols: int = 4,
) -> dict[str, Any]:
    """Run Module 2 colour preprocessing strictly in 8-bit RGB."""
    _assert_rgb_uint8(rgb)
    img_h, img_w = rgb.shape[:2]

    if face_box is None:
        detected = detect_faces_rgb(rgb)
        if detected:
            face_box = detected[0]
            all_boxes = detected
        else:
            # Deterministic centered fallback when automated cascade finds no face
            side = int(min(img_h, img_w) * 0.65)
            face_box = create_manual_face_box(
                rgb,
                (img_w - side) // 2,
                (img_h - side) // 2,
                side,
                side,
                source="center_crop",
            )
            all_boxes = [face_box]
    else:
        all_boxes = [face_box]

    detection_vis = draw_face_boxes_rgb(rgb, all_boxes, selected_index=face_box.index)
    raw_face_rgb, crop_box = crop_and_resize_rgb(
        rgb, face_box, padding_ratio=padding_ratio, target_size=target_size
    )

    # Colour-preserving spatial filters & before/after comparisons
    eq = equalize_rgb_per_channel(raw_face_rgb, clip_limit=2.0)
    gaussian_rgb = np.ascontiguousarray(
        cv2.GaussianBlur(raw_face_rgb, (5, 5), sigmaX=1.2, sigmaY=1.2), dtype=np.uint8
    )
    median_rgb = np.ascontiguousarray(cv2.medianBlur(raw_face_rgb, 5), dtype=np.uint8)
    bilateral_rgb = np.ascontiguousarray(
        cv2.bilateralFilter(raw_face_rgb, d=7, sigmaColor=40.0, sigmaSpace=40.0), dtype=np.uint8
    )
    residual_raw = np.abs(raw_face_rgb.astype(np.float32) - bilateral_rgb.astype(np.float32))
    noise_residual_rgb = np.clip(residual_raw * 4.0, 0, 255).astype(np.uint8)

    # Per-channel MSE & PSNR between raw RGB crop and filtered variants
    def _rgb_mse_psnr(proc: np.ndarray) -> dict[str, float]:
        diff = raw_face_rgb.astype(np.float64) - proc.astype(np.float64)
        mse = float(np.mean(diff ** 2))
        psnr = float(10.0 * np.log10((255.0 ** 2) / mse)) if mse > 1e-10 else 100.0
        return {"mse": round(mse, 3), "psnr_db": round(psnr, 2)}

    blocks = split_into_blocks(raw_face_rgb, grid_rows=grid_rows, grid_cols=grid_cols)

    return {
        "original_rgb": rgb,
        "all_boxes": all_boxes,
        "selected_box": face_box,
        "crop_box": crop_box,
        "detection_vis": detection_vis,
        "face_rgb": raw_face_rgb,
        "clahe_rgb": eq["clahe_rgb"],
        "global_eq_rgb": eq["global_eq_rgb"],
        "gaussian_rgb": gaussian_rgb,
        "median_rgb": median_rgb,
        "bilateral_rgb": bilateral_rgb,
        "noise_residual_rgb": noise_residual_rgb,
        "comparisons": {
            "clahe_vs_raw": _rgb_mse_psnr(eq["clahe_rgb"]),
            "gaussian_vs_raw": _rgb_mse_psnr(gaussian_rgb),
            "median_vs_raw": _rgb_mse_psnr(median_rgb),
            "bilateral_vs_raw": _rgb_mse_psnr(bilateral_rgb),
        },
        "grid_shape": (grid_rows, grid_cols),
        "blocks": blocks,
    }
