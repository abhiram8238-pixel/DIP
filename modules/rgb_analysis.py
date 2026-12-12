"""Module 4: RGB Statistical & Cross-Region Histogram Distribution Analysis."""

from __future__ import annotations

from typing import Any

import numpy as np

CHANNEL_NAMES = ("Red", "Green", "Blue")


def _channel_moments(values: np.ndarray) -> dict[str, float]:
    """Compute mean, std, variance, skewness, excess kurtosis, and Shannon entropy."""
    flat = values.astype(np.float64).ravel()
    mean = float(np.mean(flat))
    var = float(np.var(flat))
    std = float(np.sqrt(var))

    if std > 1e-9:
        z = (flat - mean) / std
        skewness = float(np.mean(z ** 3))
        kurtosis = float(np.mean(z ** 4) - 3.0)
    else:
        skewness = 0.0
        kurtosis = 0.0

    hist = np.bincount(values.ravel(), minlength=256).astype(np.float64)
    probs = hist / max(float(hist.sum()), 1.0)
    nz = probs[probs > 0]
    entropy = float(-np.sum(nz * np.log2(nz)))

    return {
        "mean": round(mean, 4),
        "std": round(std, 4),
        "variance": round(var, 4),
        "min": int(np.min(values)),
        "max": int(np.max(values)),
        "median": round(float(np.median(flat)), 4),
        "skewness": round(skewness, 4),
        "excess_kurtosis": round(kurtosis, 4),
        "entropy_bits": round(entropy, 4),
    }


def compute_rgb_histograms(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Compute raw counts and normalized probability density histograms per channel."""
    counts = {}
    normalized = {}
    total_pixels = float(rgb.shape[0] * rgb.shape[1])
    for idx, name in enumerate(CHANNEL_NAMES):
        hist = np.bincount(rgb[:, :, idx].ravel(), minlength=256).astype(np.float64)
        counts[name] = hist
        normalized[name] = hist / max(total_pixels, 1.0)
    return {"counts": counts, "normalized": normalized}


def compute_histogram_distance(hist_a: np.ndarray, hist_b: np.ndarray) -> dict[str, float]:
    """Compute classical Chi-Square, Bhattacharyya, and L1 distances between two PDFs."""
    eps = 1e-10
    p = hist_a.astype(np.float64)
    q = hist_b.astype(np.float64)
    p = p / max(float(p.sum()), eps)
    q = q / max(float(q.sum()), eps)

    chi_square = 0.5 * float(np.sum(((p - q) ** 2) / (p + q + eps)))
    bc = float(np.clip(np.sum(np.sqrt(p * q)), 0.0, 1.0))
    bhattacharyya = float(-np.log(max(bc, eps)))
    l1_distance = float(np.sum(np.abs(p - q)))
    intersection = float(np.sum(np.minimum(p, q)))

    return {
        "chi_square": round(chi_square, 5),
        "bhattacharyya": round(bhattacharyya, 5),
        "l1_distance": round(l1_distance, 5),
        "intersection": round(intersection, 5),
    }


def _split_facial_quadrants(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Partition cropped face into symmetric anatomical quadrants for RGB comparison."""
    h, w = rgb.shape[:2]
    mid_y, mid_x = h // 2, w // 2
    return {
        "Left Half": rgb[:, :mid_x, :],
        "Right Half": rgb[:, mid_x:, :],
        "Upper Face": rgb[:mid_y, :, :],
        "Lower Face": rgb[mid_y:, :, :],
        "Inner Core": rgb[h // 5 : (4 * h) // 5, w // 5 : (4 * w) // 5, :],
        "Outer Boundary": np.concatenate(
            [
                rgb[: h // 6, :, :].reshape(-1, 3),
                rgb[(5 * h) // 6 :, :, :].reshape(-1, 3),
                rgb[:, : w // 6, :].reshape(-1, 3),
                rgb[:, (5 * w) // 6 :, :].reshape(-1, 3),
            ],
            axis=0,
        ),
    }


def compare_region_histograms(region_a: np.ndarray, region_b: np.ndarray) -> dict[str, Any]:
    """Compare RGB channel distributions between two arbitrary pixel regions."""
    per_channel: dict[str, dict[str, float]] = {}
    chi_values = []
    bhatt_values = []
    l1_values = []

    for idx, name in enumerate(CHANNEL_NAMES):
        chan_a = region_a[..., idx].ravel()
        chan_b = region_b[..., idx].ravel()
        h_a = np.bincount(chan_a, minlength=256).astype(np.float64)
        h_b = np.bincount(chan_b, minlength=256).astype(np.float64)
        dist = compute_histogram_distance(h_a, h_b)
        per_channel[name] = dist
        chi_values.append(dist["chi_square"])
        bhatt_values.append(dist["bhattacharyya"])
        l1_values.append(dist["l1_distance"])

    return {
        "per_channel": per_channel,
        "mean_chi_square": round(float(np.mean(chi_values)), 5),
        "mean_bhattacharyya": round(float(np.mean(bhatt_values)), 5),
        "mean_l1": round(float(np.mean(l1_values)), 5),
    }


def analyze_rgb(rgb: np.ndarray) -> dict[str, Any]:
    """Run comprehensive RGB channel distribution and cross-region histogram analysis."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got {rgb.shape}")

    histograms = compute_rgb_histograms(rgb)
    channel_stats = {
        name: _channel_moments(rgb[:, :, idx])
        for idx, name in enumerate(CHANNEL_NAMES)
    }

    r_flat = rgb[:, :, 0].astype(np.float64).ravel()
    g_flat = rgb[:, :, 1].astype(np.float64).ravel()
    b_flat = rgb[:, :, 2].astype(np.float64).ravel()

    def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
        sx, sy = np.std(x), np.std(y)
        if sx < 1e-9 or sy < 1e-9:
            return 0.0
        return round(float(np.corrcoef(x, y)[0, 1]), 5)

    correlations = {
        "R-G": _safe_corr(r_flat, g_flat),
        "G-B": _safe_corr(g_flat, b_flat),
        "R-B": _safe_corr(r_flat, b_flat),
    }

    quads = _split_facial_quadrants(rgb)
    region_comparisons = {
        "left_vs_right": compare_region_histograms(quads["Left Half"], quads["Right Half"]),
        "upper_vs_lower": compare_region_histograms(quads["Upper Face"], quads["Lower Face"]),
        "core_vs_boundary": compare_region_histograms(
            quads["Inner Core"], quads["Outer Boundary"]
        ),
    }

    mean_std = float(np.mean([channel_stats[c]["std"] for c in CHANNEL_NAMES]))
    mean_var = float(np.mean([channel_stats[c]["variance"] for c in CHANNEL_NAMES]))
    mean_entropy = float(np.mean([channel_stats[c]["entropy_bits"] for c in CHANNEL_NAMES]))

    # Chromatic balance & dynamic range utilization
    dynamic_range = float(
        np.mean([channel_stats[c]["max"] - channel_stats[c]["min"] for c in CHANNEL_NAMES])
    )

    return {
        "channel_stats": channel_stats,
        "histograms": histograms,
        "correlations": correlations,
        "region_comparisons": region_comparisons,
        "summary": {
            "mean_channel_std": round(mean_std, 4),
            "mean_channel_variance": round(mean_var, 4),
            "mean_entropy_bits": round(mean_entropy, 4),
            "mean_dynamic_range": round(dynamic_range, 2),
            "core_boundary_chi2": region_comparisons["core_vs_boundary"]["mean_chi_square"],
            "left_right_chi2": region_comparisons["left_vs_right"]["mean_chi_square"],
        },
    }
