"""Module 3: Haar Cascade Face Localization, Manual ROI Fallback, and Normalization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from utils.image_utils import remove_duplicate_detections


@dataclass
class FaceCandidate:
    """Detected or manually specified face bounding box with optional eye anchors."""

    index: int
    x: int
    y: int
    w: int
    h: int
    area: int
    confidence_weight: float
    source: str  # "haar_default", "haar_alt2", or "manual"
    eyes: list[tuple[int, int, int, int]]


def _load_cascade(filename: str) -> cv2.CascadeClassifier:
    cascade_path = Path(cv2.data.haarcascades) / filename
    if not cascade_path.exists():
        raise FileNotFoundError(
            f"Haar cascade XML not found at {cascade_path}. "
            "Ensure opencv-python>=4.10.0,<5.0 is installed."
        )
    cascade = cv2.CascadeClassifier(str(cascade_path))
    if cascade.empty():
        raise RuntimeError(f"Failed to load Haar cascade: {cascade_path}")
    return cascade


def _detect_eyes_in_roi(
    gray_roi: np.ndarray,
    eye_cascade: cv2.CascadeClassifier,
) -> list[tuple[int, int, int, int]]:
    """Detect eye candidates inside upper 60% of a face ROI using Haar features."""
    h, w = gray_roi.shape[:2]
    upper_half = gray_roi[: max(1, int(h * 0.60)), :]
    raw_eyes = eye_cascade.detectMultiScale(
        upper_half,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(max(12, w // 10), max(12, h // 12)),
    )
    if len(raw_eyes) == 0:
        return []
    eyes = [(int(ex), int(ey), int(ew), int(eh)) for (ex, ey, ew, eh) in raw_eyes]
    eyes.sort(key=lambda e: e[2] * e[3], reverse=True)
    return eyes[:2]


def detect_faces_haar(
    rgb: np.ndarray,
    scale_factor: float = 1.1,
    min_neighbors: int = 5,
    min_face_size: tuple[int, int] = (48, 48),
    use_clahe_assist: bool = True,
) -> list[FaceCandidate]:
    """Locate faces automatically using OpenCV Haar Cascade Classifiers."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if use_clahe_assist:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        detect_gray = clahe.apply(gray)
    else:
        detect_gray = gray

    default_cascade = _load_cascade("haarcascade_frontalface_default.xml")
    alt2_cascade = _load_cascade("haarcascade_frontalface_alt2.xml")
    eye_cascade = _load_cascade("haarcascade_eye.xml")

    raw_candidates: list[tuple[int, int, int, int, float]] = []
    source_map: dict[tuple[int, int, int, int], str] = {}

    boxes1, reject_levels1, level_weights1 = default_cascade.detectMultiScale3(
        detect_gray,
        scaleFactor=float(scale_factor),
        minNeighbors=int(min_neighbors),
        minSize=min_face_size,
        outputRejectLevels=True,
    )
    for idx, (x, y, w, h) in enumerate(boxes1):
        weight = (
            float(level_weights1[idx])
            if len(level_weights1) > idx
            else float(w * h)
        )
        key = (int(x), int(y), int(w), int(h))
        # Prioritize both detection stage score and bounding area
        score = max(weight, 0.1) * float(w * h)
        raw_candidates.append((*key, score))
        source_map[key] = "haar_default"

    # Secondary Haar cascade pass for challenging lighting / slightly rotated portraits
    boxes2, reject_levels2, level_weights2 = alt2_cascade.detectMultiScale3(
        detect_gray,
        scaleFactor=float(scale_factor),
        minNeighbors=max(3, int(min_neighbors) - 1),
        minSize=min_face_size,
        outputRejectLevels=True,
    )
    for idx, (x, y, w, h) in enumerate(boxes2):
        weight = (
            float(level_weights2[idx])
            if len(level_weights2) > idx
            else float(w * h)
        )
        key = (int(x), int(y), int(w), int(h))
        score = max(weight, 0.1) * float(w * h) * 0.95
        raw_candidates.append((*key, score))
        source_map.setdefault(key, "haar_alt2")

    deduped = remove_duplicate_detections(raw_candidates, threshold=0.40)
    # Sort largest primary face first
    deduped.sort(key=lambda b: b[2] * b[3], reverse=True)

    results: list[FaceCandidate] = []
    for idx, (x, y, w, h, score) in enumerate(deduped):
        roi_gray = detect_gray[max(0, y) : y + h, max(0, x) : x + w]
        eyes = _detect_eyes_in_roi(roi_gray, eye_cascade) if roi_gray.size > 0 else []
        src = source_map.get((x, y, w, h), "haar_default")
        results.append(
            FaceCandidate(
                index=idx,
                x=x,
                y=y,
                w=w,
                h=h,
                area=int(w * h),
                confidence_weight=round(float(score / max(w * h, 1)), 3),
                source=src,
                eyes=eyes,
            )
        )

    return results


def create_manual_candidate(
    rgb: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    index: int = 0,
) -> FaceCandidate:
    """Validate and construct a manually selected face bounding box."""
    img_h, img_w = rgb.shape[:2]
    x_clamped = max(0, min(int(x), img_w - 16))
    y_clamped = max(0, min(int(y), img_h - 16))
    w_clamped = max(16, min(int(w), img_w - x_clamped))
    h_clamped = max(16, min(int(h), img_h - y_clamped))

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    eye_cascade = _load_cascade("haarcascade_eye.xml")
    roi_gray = gray[y_clamped : y_clamped + h_clamped, x_clamped : x_clamped + w_clamped]
    eyes = _detect_eyes_in_roi(roi_gray, eye_cascade) if roi_gray.size > 0 else []

    return FaceCandidate(
        index=index,
        x=x_clamped,
        y=y_clamped,
        w=w_clamped,
        h=h_clamped,
        area=int(w_clamped * h_clamped),
        confidence_weight=1.0,
        source="manual",
        eyes=eyes,
    )


def select_faces_opencv_gui(rgb: np.ndarray) -> list[FaceCandidate]:
    """Fallback OpenCV GUI ROI selector for interactive CLI execution."""
    display_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    selections = cv2.selectROIs(
        "Select Face Region(s) - ENTER/SPACE to confirm",
        display_bgr,
        showCrosshair=True,
        fromCenter=False,
    )
    cv2.destroyAllWindows()

    candidates: list[FaceCandidate] = []
    for idx, (x, y, w, h) in enumerate(selections):
        if w <= 0 or h <= 0:
            continue
        candidates.append(create_manual_candidate(rgb, int(x), int(y), int(w), int(h), index=idx))
    return candidates


def crop_and_normalize_face(
    rgb: np.ndarray,
    candidate: FaceCandidate,
    padding_ratio: float = 0.20,
    target_size: tuple[int, int] = (256, 256),
) -> dict[str, Any]:
    """Crop padded square face ROI from original RGB pixels and normalize dimensions."""
    img_h, img_w = rgb.shape[:2]
    pad = int(round(padding_ratio * max(candidate.w, candidate.h)))

    center_x = candidate.x + candidate.w // 2
    center_y = candidate.y + candidate.h // 2
    side = max(candidate.w, candidate.h) + 2 * pad
    side = min(side, img_w, img_h) if (side > img_w or side > img_h) else side

    x1 = max(0, center_x - side // 2)
    y1 = max(0, center_y - side // 2)
    x2 = min(img_w, x1 + side)
    y2 = min(img_h, y1 + side)
    # Re-adjust origin if clipped against right/bottom edge
    if (x2 - x1) < side and x1 > 0:
        x1 = max(0, x2 - side)
    if (y2 - y1) < side and y1 > 0:
        y1 = max(0, y2 - side)

    crop_rgb = np.ascontiguousarray(rgb[y1:y2, x1:x2].copy(), dtype=np.uint8)
    tw, th = int(target_size[0]), int(target_size[1])
    interp = (
        cv2.INTER_AREA
        if (tw < crop_rgb.shape[1] or th < crop_rgb.shape[0])
        else cv2.INTER_CUBIC
    )
    normalized_rgb = np.ascontiguousarray(
        cv2.resize(crop_rgb, (tw, th), interpolation=interp),
        dtype=np.uint8,
    )
    normalized_gray = np.ascontiguousarray(
        cv2.cvtColor(normalized_rgb, cv2.COLOR_RGB2GRAY),
        dtype=np.uint8,
    )

    # Remap detected eye boxes into normalized (256x256) coordinates
    crop_w = max(1, x2 - x1)
    crop_h = max(1, y2 - y1)
    mapped_eyes: list[tuple[int, int, int, int]] = []
    for ex, ey, ew, eh in candidate.eyes:
        abs_ex = candidate.x + ex - x1
        abs_ey = candidate.y + ey - y1
        mapped_eyes.append(
            (
                int(round(abs_ex * tw / crop_w)),
                int(round(abs_ey * th / crop_h)),
                int(round(ew * tw / crop_w)),
                int(round(eh * th / crop_h)),
            )
        )

    # Zero-mean unit-variance normalized float grayscale representation
    gray_f = normalized_gray.astype(np.float64)
    g_std = float(np.std(gray_f))
    z_normalized_gray = (
        (gray_f - float(np.mean(gray_f))) / g_std if g_std > 1e-6 else np.zeros_like(gray_f)
    )

    return {
        "crop_box": (int(x1), int(y1), int(x2 - x1), int(y2 - y1)),
        "raw_crop_rgb": crop_rgb,
        "face_rgb": normalized_rgb,
        "face_gray": normalized_gray,
        "face_z_norm": z_normalized_gray,
        "mapped_eyes": mapped_eyes,
    }


def draw_face_detections(
    rgb: np.ndarray,
    candidates: list[FaceCandidate],
    selected_index: int = 0,
) -> np.ndarray:
    """Render forensic bounding boxes, corner brackets, and eye markers onto RGB copy."""
    canvas = rgb.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, min(h, w) // 260)

    for cand in candidates:
        is_selected = cand.index == selected_index
        color = (0, 212, 255) if is_selected else (16, 185, 129)
        x, y, bw, bh = cand.x, cand.y, cand.w, cand.h

        # Primary box
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), color, thickness)

        # Corner reticle accents
        corner = max(10, min(bw, bh) // 5)
        accent = (255, 255, 255) if is_selected else color
        t_accent = thickness + 1
        cv2.line(canvas, (x, y), (x + corner, y), accent, t_accent)
        cv2.line(canvas, (x, y), (x, y + corner), accent, t_accent)
        cv2.line(canvas, (x + bw, y), (x + bw - corner, y), accent, t_accent)
        cv2.line(canvas, (x + bw, y), (x + bw, y + corner), accent, t_accent)
        cv2.line(canvas, (x, y + bh), (x + corner, y + bh), accent, t_accent)
        cv2.line(canvas, (x, y + bh), (x, y + bh - corner), accent, t_accent)
        cv2.line(canvas, (x + bw, y + bh), (x + bw - corner, y + bh), accent, t_accent)
        cv2.line(canvas, (x + bw, y + bh), (x + bw, y + bh - corner), accent, t_accent)

        # Label pill
        label = f"Face #{cand.index + 1} [{cand.source}] {bw}x{bh}"
        font_scale = max(0.45, min(h, w) / 1100.0)
        (tw_txt, th_txt), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
        )
        ly = max(th_txt + 8, y - 6)
        cv2.rectangle(
            canvas,
            (x, ly - th_txt - 8),
            (min(w - 1, x + tw_txt + 10), ly + 2),
            color,
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (x + 5, ly - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (7, 11, 20),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

        # Optional Haar eye overlays
        for ex, ey, ew, eh in cand.eyes:
            cx = x + ex + ew // 2
            cy = y + ey + eh // 2
            cv2.circle(canvas, (cx, cy), max(3, min(ew, eh) // 6), (251, 191, 36), 2)

    return np.ascontiguousarray(canvas, dtype=np.uint8)
