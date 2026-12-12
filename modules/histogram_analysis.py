"""Module 3: Whole-Face & Block-Level RGB Histogram, Occupied-Bin & Entropy Analysis."""

from __future__ import annotations

from typing import Any

import numpy as np

CHANNELS = ("Red", "Green", "Blue")


def _compute_channel_hist_stats(channel_pixels: np.ndarray) -> dict[str, Any]:
    """Compute 256-bin histogram, occupied-bin fraction, Shannon entropy, mean, std, variance."""
    flat = channel_pixels.ravel()
    total = float(flat.size)
    counts = np.bincount(flat, minlength=256).astype(np.float64)
    pdf = counts / max(total, 1.0)

    occupied_bins = int(np.sum(counts > 0))
    occupied_bin_fraction = float(occupied_bins / 256.0)

    nz = pdf[pdf > 0]
    entropy_bits = float(-np.sum(nz * np.log2(nz)))

    vals_f = flat.astype(np.float64)
    mean = float(np.mean(vals_f))
    var = float(np.var(vals_f))
    std = float(np.sqrt(var))

    return {
        "counts": counts,
        "pdf": pdf,
        "occupied_bins": occupied_bins,
        "occupied_bin_fraction": round(occupied_bin_fraction, 5),
        "entropy_bits": round(entropy_bits, 5),
        "mean": round(mean, 4),
        "std": round(std, 4),
        "variance": round(var, 4),
    }


def _histogram_chi_square(p: np.ndarray, q: np.ndarray) -> float:
    eps = 1e-10
    return round(0.5 * float(np.sum(((p - q) ** 2) / (p + q + eps))), 5)


def analyze_rgb_histograms(
    face_rgb: np.ndarray,
    blocks: list[dict[str, Any]],
    grid_shape: tuple[int, int] = (4, 4),
) -> dict[str, Any]:
    """Compute whole-face and block-level RGB histograms, occupied-bin fraction, and entropy."""
    if face_rgb.ndim != 3 or face_rgb.shape[2] != 3 or face_rgb.dtype != np.uint8:
        raise ValueError(f"Expected 8-bit RGB array, got {face_rgb.shape}, {face_rgb.dtype}.")

    whole_face: dict[str, dict[str, Any]] = {}
    for c_idx, cname in enumerate(CHANNELS):
        whole_face[cname] = _compute_channel_hist_stats(face_rgb[:, :, c_idx])

    grid_rows, grid_cols = grid_shape
    occupied_grid = np.zeros((grid_rows, grid_cols), dtype=np.float64)
    entropy_grid = np.zeros((grid_rows, grid_cols), dtype=np.float64)

    block_results: list[dict[str, Any]] = []
    for blk in blocks:
        blk_rgb = blk["rgb"]
        per_chan: dict[str, dict[str, Any]] = {}
        for c_idx, cname in enumerate(CHANNELS):
            per_chan[cname] = _compute_channel_hist_stats(blk_rgb[:, :, c_idx])

        mean_occ = float(np.mean([per_chan[c]["occupied_bin_fraction"] for c in CHANNELS]))
        mean_ent = float(np.mean([per_chan[c]["entropy_bits"] for c in CHANNELS]))
        mean_std = float(np.mean([per_chan[c]["std"] for c in CHANNELS]))
        mean_var = float(np.mean([per_chan[c]["variance"] for c in CHANNELS]))

        # Chi-square distance of this block vs whole-face distribution (averaged across R, G, B)
        chi2_vs_face = float(
            np.mean(
                [
                    _histogram_chi_square(per_chan[c]["pdf"], whole_face[c]["pdf"])
                    for c in CHANNELS
                ]
            )
        )

        occupied_grid[blk["row"], blk["col"]] = mean_occ
        entropy_grid[blk["row"], blk["col"]] = mean_ent

        block_results.append(
            {
                "block_id": blk["block_id"],
                "label": blk["label"],
                "row": blk["row"],
                "col": blk["col"],
                "box": blk["box"],
                "channels": per_chan,
                "mean_occupied_bin_fraction": round(mean_occ, 5),
                "mean_entropy_bits": round(mean_ent, 5),
                "mean_std": round(mean_std, 4),
                "mean_variance": round(mean_var, 4),
                "chi2_vs_whole_face": round(chi2_vs_face, 5),
            }
        )

    return {
        "whole_face": whole_face,
        "blocks": block_results,
        "occupied_grid": occupied_grid,
        "entropy_grid": entropy_grid,
        "summary": {
            "whole_mean_occupied_fraction": round(
                float(np.mean([whole_face[c]["occupied_bin_fraction"] for c in CHANNELS])), 5
            ),
            "whole_mean_entropy_bits": round(
                float(np.mean([whole_face[c]["entropy_bits"] for c in CHANNELS])), 5
            ),
            "block_mean_occupied_fraction": round(float(np.mean(occupied_grid)), 5),
            "block_min_occupied_fraction": round(float(np.min(occupied_grid)), 5),
            "block_mean_entropy_bits": round(float(np.mean(entropy_grid)), 5),
            "block_min_entropy_bits": round(float(np.min(entropy_grid)), 5),
        },
    }
