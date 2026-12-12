"""Module 7: 8-Region Anatomical Face Partitioning and Per-Region DIP Analysis."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from modules.rgb_analysis import CHANNEL_NAMES, compare_region_histograms
from modules.texture_analysis import compute_lbp_statistics

# Standardized normalized proportions (x1, y1, x2, y2) within the 256x256 padded face crop
# (Padding around Haar face is ~20%, so the core face spans roughly [0.14..0.86] in x and y)
DEFAULT_REGION_BOXES: dict[str, tuple[float, float, float, float]] = {
    "forehead": (0.28, 0.16, 0.72, 0.32),
    "left_eye": (0.22, 0.33, 0.46, 0.46),
    "right_eye": (0.54, 0.33, 0.78, 0.46),
    "nose": (0.41, 0.45, 0.59, 0.65),
    "left_cheek": (0.20, 0.49, 0.39, 0.69),
    "right_cheek": (0.61, 0.49, 0.80, 0.69),
    "mouth": (0.34, 0.67, 0.66, 0.80),
    "chin": (0.36, 0.81, 0.64, 0.93),
}

REGION_LABELS: dict[str, str] = {
    "forehead": "Forehead",
    "left_eye": "Left Eye (Viewer)",
    "right_eye": "Right Eye (Viewer)",
    "nose": "Nose Bridge & Tip",
    "left_cheek": "Left Cheek",
    "right_cheek": "Right Cheek",
    "mouth": "Mouth & Lips",
    "chin": "Chin & Lower Jaw",
}


def compute_region_boxes(
    face_shape: tuple[int, int],
    mapped_eyes: list[tuple[int, int, int, int]] | None = None,
) -> dict[str, tuple[int, int, int, int]]:
    """Derive 8 pixel bounding boxes (x1, y1, x2, y2), optionally anchored by Haar eyes."""
    h, w = face_shape[:2]
    boxes: dict[str, tuple[int, int, int, int]] = {}
    for key, (fx1, fy1, fx2, fy2) in DEFAULT_REGION_BOXES.items():
        boxes[key] = (
            max(0, int(round(fx1 * w))),
            max(0, int(round(fy1 * h))),
            min(w, int(round(fx2 * w))),
            min(h, int(round(fy2 * h))),
        )

    # Gentle geometric alignment when two distinct eye detections lie in plausible upper face positions
    if mapped_eyes and len(mapped_eyes) == 2:
        sorted_eyes = sorted(mapped_eyes, key=lambda e: e[0])
        ex1, ey1, ew1, eh1 = sorted_eyes[0]
        ex2, ey2, ew2, eh2 = sorted_eyes[1]
        c1x, c1y = ex1 + ew1 / 2.0, ey1 + eh1 / 2.0
        c2x, c2y = ex2 + ew2 / 2.0, ey2 + eh2 / 2.0
        eye_sep = abs(c2x - c1x)
        if (0.20 * w) <= eye_sep <= (0.55 * w) and (0.25 * h) <= min(c1y, c2y) <= (0.52 * h):
            # Refine left/right eye boxes around Haar eye centers with safe bounds
            half_ew = max(int(0.11 * w), min(int(0.15 * w), int(max(ew1, ew2) * 0.75)))
            half_eh = max(int(0.06 * h), min(int(0.09 * h), int(max(eh1, eh2) * 0.65)))
            boxes["left_eye"] = (
                max(0, int(c1x - half_ew)),
                max(0, int(c1y - half_eh)),
                min(w, int(c1x + half_ew)),
                min(h, int(c1y + half_eh)),
            )
            boxes["right_eye"] = (
                max(0, int(c2x - half_ew)),
                max(0, int(c2y - half_eh)),
                min(w, int(c2x + half_ew)),
                min(h, int(c2y + half_eh)),
            )

    return boxes


def _analyze_single_region(
    region_key: str,
    box: tuple[int, int, int, int],
    face_rgb: np.ndarray,
    face_gray: np.ndarray,
    lbp_map: np.ndarray,
    smoothness_res: dict[str, Any],
    edge_res: dict[str, Any],
    core_intensity_var: float,
) -> dict[str, Any]:
    x1, y1, x2, y2 = box
    roi_rgb = face_rgb[y1:y2, x1:x2]
    roi_gray = face_gray[y1:y2, x1:x2]
    roi_lbp = lbp_map[y1:y2, x1:x2]
    roi_local_var = smoothness_res["local_variance_map"][y1:y2, x1:x2]
    roi_lap = smoothness_res["laplacian_map"][y1:y2, x1:x2]
    roi_sobel = edge_res["sobel_mag"][y1:y2, x1:x2]
    roi_canny = edge_res["canny_fixed"][y1:y2, x1:x2]

    # RGB statistics
    rgb_means = {
        name: round(float(np.mean(roi_rgb[:, :, i])), 3)
        for i, name in enumerate(CHANNEL_NAMES)
    }
    rgb_stds = {
        name: round(float(np.std(roi_rgb[:, :, i])), 3)
        for i, name in enumerate(CHANNEL_NAMES)
    }
    mean_rgb_std = float(np.mean(list(rgb_stds.values())))

    # Texture (LBP)
    lbp_stats = compute_lbp_statistics(roi_lbp)

    # Smoothness (both absolute and contrast-normalized relative to face core variance)
    lap_var = float(np.var(roi_lap))
    local_var_mean = float(np.mean(roi_local_var))
    norm_local_var = local_var_mean / max(core_intensity_var, 1.0)
    flat_threshold = max(4.0, 0.025 * core_intensity_var)
    flat_ratio = float(np.mean(roi_local_var < flat_threshold))

    # Edges
    sobel_mean = float(np.mean(roi_sobel))
    canny_density = float(np.mean(roi_canny > 0))

    return {
        "region": region_key,
        "label": REGION_LABELS[region_key],
        "box": box,
        "pixel_count": int(roi_gray.size),
        "rgb_means": rgb_means,
        "rgb_stds": rgb_stds,
        "mean_rgb_std": round(mean_rgb_std, 3),
        "gray_mean": round(float(np.mean(roi_gray)), 3),
        "gray_std": round(float(np.std(roi_gray)), 3),
        "lbp_entropy_59": lbp_stats["entropy_59"],
        "lbp_uniform_ratio": lbp_stats["uniform_ratio"],
        "lbp_flat_extrema_ratio": lbp_stats["flat_extrema_ratio"],
        "laplacian_variance": round(lap_var, 3),
        "local_variance_mean": round(local_var_mean, 3),
        "normalized_local_var": round(norm_local_var, 4),
        "flat_pixel_ratio": round(flat_ratio, 4),
        "sobel_mean": round(sobel_mean, 3),
        "canny_density": round(canny_density, 5),
        "status": "normal",
        "deviation_score": 0.0,
    }


def _render_region_overlay(
    face_rgb: np.ndarray,
    regions: dict[str, dict[str, Any]],
) -> np.ndarray:
    """Create color-coded forensic overlay highlighting consistent vs flagged facial zones."""
    base = face_rgb.copy()
    tint_layer = face_rgb.copy()

    status_colors = {
        "normal": (16, 185, 129),    # Emerald
        "watch": (245, 158, 11),     # Amber
        "flagged": (239, 68, 68),    # Crimson
    }

    for key, info in regions.items():
        x1, y1, x2, y2 = info["box"]
        color = status_colors.get(info["status"], (0, 212, 255))
        cv2.rectangle(tint_layer, (x1, y1), (x2, y2), color, -1)

    blended = cv2.addWeighted(tint_layer, 0.24, base, 0.76, 0.0)

    for key, info in regions.items():
        x1, y1, x2, y2 = info["box"]
        color = status_colors.get(info["status"], (0, 212, 255))
        cv2.rectangle(blended, (x1, y1), (x2, y2), color, 1)
        tag = key.replace("_", " ").upper()
        cv2.putText(
            blended,
            tag,
            (x1 + 3, max(11, y1 + 11)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.30,
            (248, 250, 252),
            1,
            cv2.LINE_AA,
        )

    return np.ascontiguousarray(blended, dtype=np.uint8)


def analyze_regions(
    face_rgb: np.ndarray,
    face_gray: np.ndarray,
    texture_res: dict[str, Any],
    smoothness_res: dict[str, Any],
    edge_res: dict[str, Any],
    mapped_eyes: list[tuple[int, int, int, int]] | None = None,
) -> dict[str, Any]:
    """Compute independent DIP descriptors for 8 facial zones and cross-region consistency."""
    boxes = compute_region_boxes(face_gray.shape[:2], mapped_eyes=mapped_eyes)
    lbp_map = texture_res["lbp_map"]
    core_intensity_var = float(smoothness_res["metrics"].get("core_intensity_variance", 100.0))

    regions: dict[str, dict[str, Any]] = {}
    for key, box in boxes.items():
        regions[key] = _analyze_single_region(
            region_key=key,
            box=box,
            face_rgb=face_rgb,
            face_gray=face_gray,
            lbp_map=lbp_map,
            smoothness_res=smoothness_res,
            edge_res=edge_res,
            core_intensity_var=core_intensity_var,
        )

    # Compare bilateral symmetry (left vs right cheek, left vs right eye)
    lc_box = boxes["left_cheek"]
    rc_box = boxes["right_cheek"]
    cheek_rgb_diff = compare_region_histograms(
        face_rgb[lc_box[1] : lc_box[3], lc_box[0] : lc_box[2]],
        face_rgb[rc_box[1] : rc_box[3], rc_box[0] : rc_box[2]],
    )

    le_box = boxes["left_eye"]
    re_box = boxes["right_eye"]
    eye_rgb_diff = compare_region_histograms(
        face_rgb[le_box[1] : le_box[3], le_box[0] : le_box[2]],
        face_rgb[re_box[1] : re_box[3], re_box[0] : re_box[2]],
    )

    # Smoothness & texture contrast between smooth skin zones (forehead/cheeks) and structural zones (eyes/mouth)
    skin_keys = ("forehead", "left_cheek", "right_cheek")
    struct_keys = ("left_eye", "right_eye", "mouth")
    skin_lap_mean = float(np.mean([regions[k]["laplacian_variance"] for k in skin_keys]))
    struct_lap_mean = float(np.mean([regions[k]["laplacian_variance"] for k in struct_keys]))
    skin_to_struct_lap_ratio = skin_lap_mean / max(struct_lap_mean, 1e-6)

    skin_local_var = float(np.mean([regions[k]["local_variance_mean"] for k in skin_keys]))
    skin_entropy = float(np.mean([regions[k]["lbp_entropy_59"] for k in skin_keys]))

    # Flag individual regions using scale-invariant intra-face relative anomalies & micro-texture loss
    all_norm_vars = np.array([r["normalized_local_var"] for r in regions.values()], dtype=np.float64)
    all_entropies = np.array([r["lbp_entropy_59"] for r in regions.values()], dtype=np.float64)
    med_norm_var = max(float(np.median(all_norm_vars)), 1e-6)
    med_ent = max(float(np.median(all_entropies)), 1e-6)

    flagged_regions: list[str] = []
    watch_regions: list[str] = []

    for key, info in regions.items():
        # Indicators: relative local smoothness drop, LBP entropy drop, high monotonic flat-code ratio,
        # and excess flat-pixel percentage relative to the face's own dynamic contrast.
        smooth_drop = max(0.0, 1.0 - (info["normalized_local_var"] / med_norm_var))
        entropy_drop = max(0.0, (med_ent - info["lbp_entropy_59"]) / med_ent)
        flat_score = min(1.0, max(0.0, info["flat_pixel_ratio"] - 0.15) / 0.55)
        extrema_score = min(1.0, max(0.0, info["lbp_flat_extrema_ratio"] - 0.14) / 0.22)

        dev = 0.35 * smooth_drop + 0.25 * entropy_drop + 0.25 * flat_score + 0.15 * extrema_score
        info["deviation_score"] = round(float(dev), 4)

        if (
            info["lbp_entropy_59"] < 3.85
            or info["lbp_flat_extrema_ratio"] > 0.34
            or (info["flat_pixel_ratio"] > 0.65 and dev >= 0.40)
            or dev >= 0.50
        ):
            info["status"] = "flagged"
            flagged_regions.append(key)
        elif dev >= 0.32 or info["flat_pixel_ratio"] > 0.55 or info["lbp_entropy_59"] < 4.25:
            info["status"] = "watch"
            watch_regions.append(key)
        else:
            info["status"] = "normal"

    overlay_rgb = _render_region_overlay(face_rgb, regions)

    return {
        "regions": regions,
        "overlay_rgb": overlay_rgb,
        "comparisons": {
            "cheek_bilateral_chi2": cheek_rgb_diff["mean_chi_square"],
            "cheek_bilateral_l1": cheek_rgb_diff["mean_l1"],
            "eye_bilateral_chi2": eye_rgb_diff["mean_chi_square"],
            "skin_laplacian_mean": round(skin_lap_mean, 3),
            "structural_laplacian_mean": round(struct_lap_mean, 3),
            "skin_to_structural_lap_ratio": round(skin_to_struct_lap_ratio, 4),
            "skin_local_variance_mean": round(skin_local_var, 3),
            "skin_lbp_entropy_mean": round(skin_entropy, 4),
        },
        "flagged_regions": flagged_regions,
        "watch_regions": watch_regions,
    }
