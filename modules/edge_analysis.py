"""Module 8: Classical Edge Detection, Boundary Continuity, and Seam Analysis."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _compute_canny_adaptive(gray: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Compute Canny edges using image-median heuristic thresholds (traditional DIP)."""
    med = float(np.median(gray))
    sigma = 0.33
    low = int(max(15, min(110, (1.0 - sigma) * med)))
    high = int(max(low + 35, min(230, (1.0 + sigma) * med * 1.45)))
    edges = cv2.Canny(gray, threshold1=low, threshold2=high, L2gradient=True)
    return edges, low, high


def _compute_zero_crossings(laplacian: np.ndarray, min_delta: float = 12.0) -> np.ndarray:
    """Detect Laplacian zero-crossings with minimum local contrast step."""
    sign = laplacian >= 0
    padded = np.pad(sign, 1, mode="edge")
    padded_val = np.pad(laplacian, 1, mode="edge")
    h, w = laplacian.shape

    zc = np.zeros((h, w), dtype=bool)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        neighbor_sign = padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        neighbor_val = padded_val[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        diff = np.abs(laplacian - neighbor_val)
        zc |= (sign != neighbor_sign) & (diff >= min_delta)

    return (zc.astype(np.uint8) * 255)


def _connected_edge_continuity(edge_binary: np.ndarray) -> dict[str, float]:
    """Measure edge continuity via 8-connected component lengths on binary edge map."""
    binary = (edge_binary > 0).astype(np.uint8)
    total_edge_pixels = int(np.sum(binary))
    if total_edge_pixels == 0:
        return {
            "component_count": 0,
            "mean_component_length": 0.0,
            "max_component_length": 0,
            "short_fragment_ratio": 1.0,
        }

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return {
            "component_count": 0,
            "mean_component_length": 0.0,
            "max_component_length": 0,
            "short_fragment_ratio": 1.0,
        }

    areas = stats[1:, cv2.CC_STAT_AREA]
    short_fragments = int(np.sum(areas <= 6))
    return {
        "component_count": int(len(areas)),
        "mean_component_length": round(float(np.mean(areas)), 3),
        "max_component_length": int(np.max(areas)),
        "short_fragment_ratio": round(float(short_fragments / max(len(areas), 1)), 4),
    }


def analyze_edges(face_gray: np.ndarray) -> dict[str, Any]:
    """Run Sobel, Canny, and Laplacian edge analysis with boundary transition metrics."""
    if face_gray.ndim == 3:
        face_gray = cv2.cvtColor(face_gray, cv2.COLOR_RGB2GRAY)

    gray_f = face_gray.astype(np.float64)
    h, w = face_gray.shape[:2]

    # 1. Sobel Operator
    sobel_x = cv2.Sobel(gray_f, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_f, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
    sobel_angle = np.arctan2(sobel_y, sobel_x)
    sobel_max = max(float(np.percentile(sobel_mag, 99)), 1.0)
    sobel_vis_u8 = np.clip((sobel_mag / sobel_max) * 255.0, 0, 255).astype(np.uint8)

    # 2. Canny Edge Detection (fixed + adaptive)
    canny_fixed = cv2.Canny(face_gray, 50, 150, L2gradient=True)
    canny_adaptive, low_t, high_t = _compute_canny_adaptive(face_gray)

    # 3. Laplacian Operator
    laplacian = cv2.Laplacian(gray_f, cv2.CV_64F, ksize=3)
    laplacian_abs = np.abs(laplacian)
    lap_max = max(float(np.percentile(laplacian_abs, 99)), 1.0)
    laplacian_vis_u8 = np.clip((laplacian_abs / lap_max) * 255.0, 0, 255).astype(np.uint8)
    zero_crossings = _compute_zero_crossings(laplacian, min_delta=12.0)

    # Boundary vs Interior transition analysis
    # Morphing composites frequently produce unusually sharp or ghosted transitions along
    # the facial boundary ring (12%-24% from frame border) or overly faint interior edges.
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    norm_r = np.sqrt(((yy - cy) / (h * 0.45)) ** 2 + ((xx - cx) / (w * 0.40)) ** 2)

    interior_mask = norm_r <= 0.72
    boundary_ring_mask = (norm_r > 0.72) & (norm_r <= 1.08)

    interior_edge_density = float(np.mean(canny_fixed[interior_mask] > 0))
    boundary_edge_density = float(np.mean(canny_fixed[boundary_ring_mask] > 0))

    interior_sobel_mean = float(np.mean(sobel_mag[interior_mask]))
    boundary_sobel_mean = float(np.mean(sobel_mag[boundary_ring_mask]))
    boundary_transition_ratio = boundary_sobel_mean / max(interior_sobel_mean, 1e-6)
    interior_zc_density = float(np.mean(zero_crossings[interior_mask] > 0))
    boundary_zc_density = float(np.mean(zero_crossings[boundary_ring_mask] > 0))

    # Continuity metrics on adaptive Canny map
    continuity_full = _connected_edge_continuity(canny_adaptive)
    continuity_boundary = _connected_edge_continuity(
        np.where(boundary_ring_mask, canny_adaptive, 0)
    )

    # Explicit broken / unnatural edge continuity flags (Step 8)
    continuity_flags: list[str] = []
    if continuity_full["short_fragment_ratio"] > 0.30 or continuity_full["mean_component_length"] < 14.0:
        continuity_flags.append(
            f"Broken/fragmented edge contours (short fragment ratio {continuity_full['short_fragment_ratio']:.2f}, "
            f"mean edge length {continuity_full['mean_component_length']:.1f} px)."
        )
    if interior_zc_density < 0.12:
        continuity_flags.append(
            f"Faded interior second-order edges (core zero-crossing density {interior_zc_density:.3f} < 0.120)."
        )
    if boundary_transition_ratio > 2.20:
        continuity_flags.append(
            f"Strong boundary-to-interior transition jump ({boundary_transition_ratio:.2f}x Sobel energy around perimeter)."
        )
    if not continuity_flags:
        continuity_flags.append(
            f"Edge contours appear continuous (mean component {continuity_full['mean_component_length']:.1f} px, "
            f"boundary ratio {boundary_transition_ratio:.2f}x)."
        )

    # Colorized RGB visual panels for UI & PDF reporting
    sobel_color = np.ascontiguousarray(
        cv2.cvtColor(cv2.applyColorMap(sobel_vis_u8, cv2.COLORMAP_CIVIDIS), cv2.COLOR_BGR2RGB),
        dtype=np.uint8,
    )
    lap_color = np.ascontiguousarray(
        cv2.cvtColor(cv2.applyColorMap(laplacian_vis_u8, cv2.COLORMAP_TWILIGHT_SHIFTED), cv2.COLOR_BGR2RGB),
        dtype=np.uint8,
    )
    # Composite edge diagnostic overlay: Canny in cyan, boundary ring contour in amber
    canny_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    canny_rgb[canny_fixed > 0] = (0, 212, 255)
    ring_edges = (canny_adaptive > 0) & boundary_ring_mask
    canny_rgb[ring_edges] = (251, 191, 36)

    return {
        "sobel_mag": sobel_mag,
        "sobel_angle": sobel_angle,
        "sobel_vis": sobel_color,
        "canny_fixed": canny_fixed,
        "canny_adaptive": canny_adaptive,
        "canny_overlay_rgb": canny_rgb,
        "laplacian_abs": laplacian_abs,
        "laplacian_vis": lap_color,
        "zero_crossings": zero_crossings,
        "continuity_flags": continuity_flags,
        "metrics": {
            "sobel_mean_magnitude": round(float(np.mean(sobel_mag)), 4),
            "sobel_std_magnitude": round(float(np.std(sobel_mag)), 4),
            "canny_fixed_density": round(float(np.mean(canny_fixed > 0)), 5),
            "canny_adaptive_density": round(float(np.mean(canny_adaptive > 0)), 5),
            "canny_thresholds": (low_t, high_t),
            "laplacian_mean_abs": round(float(np.mean(laplacian_abs)), 4),
            "zero_crossing_density": round(float(np.mean(zero_crossings > 0)), 5),
            "interior_zero_crossing_density": round(interior_zc_density, 5),
            "boundary_zero_crossing_density": round(boundary_zc_density, 5),
            "interior_edge_density": round(interior_edge_density, 5),
            "boundary_edge_density": round(boundary_edge_density, 5),
            "interior_sobel_mean": round(interior_sobel_mean, 4),
            "boundary_sobel_mean": round(boundary_sobel_mean, 4),
            "boundary_transition_ratio": round(boundary_transition_ratio, 4),
            "edge_continuity_mean_len": continuity_full["mean_component_length"],
            "edge_short_fragment_ratio": continuity_full["short_fragment_ratio"],
            "boundary_continuity_mean_len": continuity_boundary["mean_component_length"],
        },
    }
