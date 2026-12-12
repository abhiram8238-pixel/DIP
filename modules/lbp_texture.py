"""Module 4: Manual 3x3-Neighbourhood LBP Per Colour Channel (R, G, B — No Grayscale)."""

from __future__ import annotations

from typing import Any

import numpy as np

CHANNELS = ("Red", "Green", "Blue")

# Clockwise 3x3 neighbor offsets (dy, dx) and binary weights 2^0..2^7
_NEIGHBORS = (
    (-1, -1, 1),
    (-1, 0, 2),
    (-1, 1, 4),
    (0, 1, 8),
    (1, 1, 16),
    (1, 0, 32),
    (1, -1, 64),
    (0, -1, 128),
)


def _build_uniform_lut() -> tuple[np.ndarray, np.ndarray]:
    """Map 256 8-bit LBP codes to 59 uniform bins (58 uniform + 1 non-uniform)."""
    is_uniform = np.zeros(256, dtype=bool)
    uniform_codes: list[int] = []
    for code in range(256):
        bits = [(code >> k) & 1 for k in range(8)]
        transitions = sum(bits[k] != bits[(k + 1) % 8] for k in range(8))
        if transitions <= 2:
            is_uniform[code] = True
            uniform_codes.append(code)

    lut = np.full(256, 58, dtype=np.uint8)
    for idx, code in enumerate(uniform_codes):
        lut[code] = idx
    return lut, is_uniform


_UNIFORM_LUT, _IS_UNIFORM = _build_uniform_lut()


def compute_channel_lbp(channel_2d: np.ndarray) -> np.ndarray:
    """Manual 3x3-neighbourhood LBP computation on a single 8-bit colour channel."""
    if channel_2d.ndim != 2 or channel_2d.dtype != np.uint8:
        raise ValueError(f"Expected 2D uint8 channel, got {channel_2d.shape}, {channel_2d.dtype}")

    padded = np.pad(channel_2d, pad_width=1, mode="edge")
    center = padded[1:-1, 1:-1]
    h, w = center.shape
    lbp = np.zeros((h, w), dtype=np.uint8)

    for dy, dx, weight in _NEIGHBORS:
        neighbor = padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        lbp |= ((neighbor >= center).astype(np.uint8) * weight)

    return lbp


def compute_lbp_channel_stats(lbp_2d: np.ndarray) -> dict[str, Any]:
    """Compute 256-bin and 59-bin uniform LBP histograms, entropy, uniformity, and flat ratio."""
    total = float(lbp_2d.size)
    hist_256 = np.bincount(lbp_2d.ravel(), minlength=256).astype(np.float64) / max(total, 1.0)
    uniform_codes = _UNIFORM_LUT[lbp_2d]
    hist_59 = np.bincount(uniform_codes.ravel(), minlength=59).astype(np.float64) / max(total, 1.0)

    nz_256 = hist_256[hist_256 > 0]
    entropy_256 = float(-np.sum(nz_256 * np.log2(nz_256)))

    nz_59 = hist_59[hist_59 > 0]
    entropy_59 = float(-np.sum(nz_59 * np.log2(nz_59)))

    uniform_ratio = float(np.mean(_IS_UNIFORM[lbp_2d]))
    energy_59 = float(np.sum(hist_59 ** 2))
    flat_extrema_ratio = float(hist_256[0] + hist_256[255])

    return {
        "hist_256": hist_256,
        "hist_59": hist_59,
        "entropy_256": round(entropy_256, 5),
        "entropy_59": round(entropy_59, 5),
        "uniform_ratio": round(uniform_ratio, 5),
        "energy_59": round(energy_59, 6),
        "flat_extrema_ratio": round(flat_extrema_ratio, 5),
    }


def analyze_rgb_lbp_texture(
    face_rgb: np.ndarray,
    blocks: list[dict[str, Any]],
    grid_shape: tuple[int, int] = (4, 4),
) -> dict[str, Any]:
    """Run manual 3x3 LBP independently per R/G/B channel across whole face and blocks."""
    if face_rgb.ndim != 3 or face_rgb.shape[2] != 3 or face_rgb.dtype != np.uint8:
        raise ValueError(f"Expected 8-bit RGB array, got {face_rgb.shape}, {face_rgb.dtype}.")

    lbp_channels = [compute_channel_lbp(face_rgb[:, :, c]) for c in range(3)]
    # Composite 8-bit RGB LBP texture map preserving channel structure
    lbp_rgb_map = np.ascontiguousarray(np.stack(lbp_channels, axis=-1), dtype=np.uint8)

    whole_face: dict[str, dict[str, Any]] = {}
    for c_idx, cname in enumerate(CHANNELS):
        whole_face[cname] = compute_lbp_channel_stats(lbp_channels[c_idx])

    grid_rows, grid_cols = grid_shape
    entropy_grid = np.zeros((grid_rows, grid_cols), dtype=np.float64)
    extrema_grid = np.zeros((grid_rows, grid_cols), dtype=np.float64)

    block_results: list[dict[str, Any]] = []
    for blk in blocks:
        x1, y1, x2, y2 = blk["box"]
        per_chan: dict[str, dict[str, Any]] = {}
        for c_idx, cname in enumerate(CHANNELS):
            per_chan[cname] = compute_lbp_channel_stats(lbp_channels[c_idx][y1:y2, x1:x2])

        mean_ent59 = float(np.mean([per_chan[c]["entropy_59"] for c in CHANNELS]))
        mean_uniform = float(np.mean([per_chan[c]["uniform_ratio"] for c in CHANNELS]))
        mean_extrema = float(np.mean([per_chan[c]["flat_extrema_ratio"] for c in CHANNELS]))
        mean_energy = float(np.mean([per_chan[c]["energy_59"] for c in CHANNELS]))

        entropy_grid[blk["row"], blk["col"]] = mean_ent59
        extrema_grid[blk["row"], blk["col"]] = mean_extrema

        block_results.append(
            {
                "block_id": blk["block_id"],
                "label": blk["label"],
                "row": blk["row"],
                "col": blk["col"],
                "box": blk["box"],
                "channels": per_chan,
                "mean_entropy_59": round(mean_ent59, 5),
                "mean_uniform_ratio": round(mean_uniform, 5),
                "mean_flat_extrema_ratio": round(mean_extrema, 5),
                "mean_energy_59": round(mean_energy, 6),
            }
        )

    return {
        "lbp_channels": {
            "Red": lbp_channels[0],
            "Green": lbp_channels[1],
            "Blue": lbp_channels[2],
        },
        "lbp_rgb_map": lbp_rgb_map,
        "whole_face": whole_face,
        "blocks": block_results,
        "entropy_grid": entropy_grid,
        "extrema_grid": extrema_grid,
        "summary": {
            "whole_mean_entropy_59": round(
                float(np.mean([whole_face[c]["entropy_59"] for c in CHANNELS])), 5
            ),
            "whole_mean_flat_extrema_ratio": round(
                float(np.mean([whole_face[c]["flat_extrema_ratio"] for c in CHANNELS])), 5
            ),
            "whole_mean_uniform_ratio": round(
                float(np.mean([whole_face[c]["uniform_ratio"] for c in CHANNELS])), 5
            ),
            "block_mean_entropy_59": round(float(np.mean(entropy_grid)), 5),
            "block_min_entropy_59": round(float(np.min(entropy_grid)), 5),
            "block_max_flat_extrema": round(float(np.max(extrema_grid)), 5),
        },
    }
