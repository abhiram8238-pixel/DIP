"""Module 5: Local Binary Patterns (LBP) Texture Analysis Using Pure NumPy/OpenCV."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

# Precompute 256-entry lookup table mapping 8-bit LBP code -> Uniform pattern bin (0..58)
# Bins 0..57 correspond to uniform codes (circular bitwise transitions <= 2); bin 58 is non-uniform.
def _build_uniform_lut() -> tuple[np.ndarray, np.ndarray]:
    codes = np.arange(256, dtype=np.uint8)
    is_uniform = np.zeros(256, dtype=bool)
    uniform_codes = []

    for c in codes:
        bits = [(int(c) >> k) & 1 for k in range(8)]
        transitions = sum(bits[k] != bits[(k + 1) % 8] for k in range(8))
        if transitions <= 2:
            is_uniform[c] = True
            uniform_codes.append(int(c))

    lut = np.full(256, 58, dtype=np.uint8)
    # 58 uniform patterns exist for P=8
    for bin_idx, code in enumerate(uniform_codes):
        lut[code] = bin_idx
    return lut, is_uniform


_UNIFORM_LUT, _IS_UNIFORM_CODE = _build_uniform_lut()

# 8-neighborhood clockwise offsets (dy, dx) with binary weights 2^0 .. 2^7
_NEIGHBOR_OFFSETS = (
    (-1, -1, 1),
    (-1, 0, 2),
    (-1, 1, 4),
    (0, 1, 8),
    (1, 1, 16),
    (1, 0, 32),
    (1, -1, 64),
    (0, -1, 128),
)


def compute_lbp_map(gray: np.ndarray) -> np.ndarray:
    """Compute classical 8-neighbor (P=8, R=1) Local Binary Pattern map via NumPy."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)

    padded = np.pad(gray, pad_width=1, mode="edge")
    center = padded[1:-1, 1:-1]
    h, w = center.shape
    lbp = np.zeros((h, w), dtype=np.uint8)

    for dy, dx, weight in _NEIGHBOR_OFFSETS:
        neighbor = padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        lbp |= ((neighbor >= center).astype(np.uint8) * weight)

    return lbp


def compute_lbp_statistics(lbp_map: np.ndarray) -> dict[str, Any]:
    """Compute 256-bin and 59-bin uniform LBP histograms and mathematical texture metrics."""
    total_pixels = float(lbp_map.size)
    hist_256 = np.bincount(lbp_map.ravel(), minlength=256).astype(np.float64)
    pdf_256 = hist_256 / max(total_pixels, 1.0)

    uniform_map = _UNIFORM_LUT[lbp_map]
    hist_59 = np.bincount(uniform_map.ravel(), minlength=59).astype(np.float64)
    pdf_59 = hist_59 / max(total_pixels, 1.0)

    # Uniform pattern ratio (natural micro-texture vs random/fragmented patterns)
    uniform_ratio = float(np.mean(_IS_UNIFORM_CODE[lbp_map]))

    # Flat/constant region dominance (codes 0 and 255 represent strictly monotonic extrema/flat areas)
    flat_extrema_ratio = float(pdf_256[0] + pdf_256[255])

    # Texture Energy (Angular Second Moment / Uniformity) and Shannon Entropy
    energy_256 = float(np.sum(pdf_256 ** 2))
    energy_59 = float(np.sum(pdf_59 ** 2))

    nz_256 = pdf_256[pdf_256 > 0]
    entropy_256 = float(-np.sum(nz_256 * np.log2(nz_256)))

    nz_59 = pdf_59[pdf_59 > 0]
    entropy_59 = float(-np.sum(nz_59 * np.log2(nz_59)))

    return {
        "hist_256": pdf_256,
        "hist_59": pdf_59,
        "lbp_mean": round(float(np.mean(lbp_map)), 4),
        "lbp_std": round(float(np.std(lbp_map)), 4),
        "uniform_ratio": round(uniform_ratio, 5),
        "flat_extrema_ratio": round(flat_extrema_ratio, 5),
        "energy_256": round(energy_256, 6),
        "energy_59": round(energy_59, 6),
        "entropy_256": round(entropy_256, 4),
        "entropy_59": round(entropy_59, 4),
    }


def _chi_square_distance(p: np.ndarray, q: np.ndarray) -> float:
    eps = 1e-10
    return round(0.5 * float(np.sum(((p - q) ** 2) / (p + q + eps))), 5)


def compute_local_texture_uniformity_map(
    lbp_map: np.ndarray,
    window_size: int = 15,
) -> np.ndarray:
    """Compute sliding-window fraction of flat/repetitive LBP transitions (visual texture map)."""
    # High-frequency active texture mask: codes that are uniform and NOT purely 0 or 255
    active_mask = (_IS_UNIFORM_CODE[lbp_map] & (lbp_map != 0) & (lbp_map != 255)).astype(
        np.float32
    )
    density = cv2.boxFilter(
        active_mask,
        ddepth=-1,
        ksize=(int(window_size), int(window_size)),
        normalize=True,
    )
    return np.clip(density, 0.0, 1.0)


def analyze_texture(face_gray: np.ndarray) -> dict[str, Any]:
    """Run full LBP texture analysis including regional comparisons and visual maps."""
    if face_gray.ndim == 3:
        face_gray = cv2.cvtColor(face_gray, cv2.COLOR_RGB2GRAY)

    lbp_map = compute_lbp_map(face_gray)
    stats = compute_lbp_statistics(lbp_map)
    active_density_map = compute_local_texture_uniformity_map(lbp_map, window_size=15)

    # Colorized visual LBP texture map (uint8 RGB)
    lbp_bgr = cv2.applyColorMap(lbp_map, cv2.COLORMAP_TURBO)
    lbp_color_vis = np.ascontiguousarray(cv2.cvtColor(lbp_bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)

    # Active micro-texture heatmap (uint8 RGB)
    density_u8 = np.clip(active_density_map * 255.0, 0, 255).astype(np.uint8)
    density_bgr = cv2.applyColorMap(density_u8, cv2.COLORMAP_INFERNO)
    density_color_vis = np.ascontiguousarray(
        cv2.cvtColor(density_bgr, cv2.COLOR_BGR2RGB),
        dtype=np.uint8,
    )

    # Regional LBP distribution comparisons
    h, w = lbp_map.shape[:2]
    left_stats = compute_lbp_statistics(lbp_map[:, : w // 2])
    right_stats = compute_lbp_statistics(lbp_map[:, w // 2 :])
    upper_stats = compute_lbp_statistics(lbp_map[: h // 2, :])
    lower_stats = compute_lbp_statistics(lbp_map[h // 2 :, :])

    core_lbp = lbp_map[h // 5 : (4 * h) // 5, w // 5 : (4 * w) // 5]
    border_lbp = np.concatenate(
        [
            lbp_map[: h // 6, :].ravel(),
            lbp_map[(5 * h) // 6 :, :].ravel(),
            lbp_map[:, : w // 6].ravel(),
            lbp_map[:, (5 * w) // 6 :].ravel(),
        ]
    )
    core_stats = compute_lbp_statistics(core_lbp)
    border_stats = compute_lbp_statistics(border_lbp)

    region_chi2 = {
        "left_vs_right_59": _chi_square_distance(left_stats["hist_59"], right_stats["hist_59"]),
        "upper_vs_lower_59": _chi_square_distance(upper_stats["hist_59"], lower_stats["hist_59"]),
        "core_vs_border_59": _chi_square_distance(core_stats["hist_59"], border_stats["hist_59"]),
        "core_vs_border_256": _chi_square_distance(
            core_stats["hist_256"], border_stats["hist_256"]
        ),
    }

    return {
        "lbp_map": lbp_map,
        "lbp_color_vis": lbp_color_vis,
        "active_density_map": active_density_map,
        "density_color_vis": density_color_vis,
        "stats": stats,
        "region_chi2": region_chi2,
        "core_stats": {
            "entropy_59": core_stats["entropy_59"],
            "uniform_ratio": core_stats["uniform_ratio"],
            "flat_extrema_ratio": core_stats["flat_extrema_ratio"],
            "active_density_mean": round(float(np.mean(active_density_map[h // 5 : (4 * h) // 5, w // 5 : (4 * w) // 5])), 5),
        },
        "border_stats": {
            "entropy_59": border_stats["entropy_59"],
            "uniform_ratio": border_stats["uniform_ratio"],
            "flat_extrema_ratio": border_stats["flat_extrema_ratio"],
        },
    }
