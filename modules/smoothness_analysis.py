"""Module 6: Spatial Smoothness, Laplacian Variance, and Gaussian Blur-Loss Analysis."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def compute_local_variance_map(gray: np.ndarray, ksize: int = 9) -> np.ndarray:
    """Compute exact sliding-window intensity variance Var(X) = E[X^2] - E[X]^2."""
    gray_f = gray.astype(np.float64)
    k = max(3, int(ksize) | 1)
    mean_x = cv2.boxFilter(gray_f, ddepth=cv2.CV_64F, ksize=(k, k), normalize=True)
    mean_x2 = cv2.boxFilter(gray_f ** 2, ddepth=cv2.CV_64F, ksize=(k, k), normalize=True)
    local_var = np.maximum(mean_x2 - (mean_x ** 2), 0.0)
    return local_var


def compute_block_laplacian_variance(
    laplacian_map: np.ndarray,
    grid_rows: int = 8,
    grid_cols: int = 8,
) -> np.ndarray:
    """Compute block-level Laplacian variance grid across the normalized face."""
    h, w = laplacian_map.shape[:2]
    bh = max(1, h // grid_rows)
    bw = max(1, w // grid_cols)
    grid = np.zeros((grid_rows, grid_cols), dtype=np.float64)
    for r in range(grid_rows):
        for c in range(grid_cols):
            y1, y2 = r * bh, (r + 1) * bh if r < grid_rows - 1 else h
            x1, x2 = c * bw, (c + 1) * bw if c < grid_cols - 1 else w
            grid[r, c] = float(np.var(laplacian_map[y1:y2, x1:x2]))
    return grid


def analyze_smoothness(face_gray: np.ndarray) -> dict[str, Any]:
    """Quantify surface smoothness, high-frequency decay, and local smoothing anomalies."""
    if face_gray.ndim == 3:
        face_gray = cv2.cvtColor(face_gray, cv2.COLOR_RGB2GRAY)

    gray_f = face_gray.astype(np.float64)
    h, w = face_gray.shape[:2]
    core_slice = (slice(int(0.18 * h), int(0.88 * h)), slice(int(0.20 * w), int(0.80 * w)))

    # 1. Laplacian variance & absolute response (full crop + facial core)
    lap_raw = cv2.Laplacian(gray_f, cv2.CV_64F, ksize=3)
    lap_var = float(np.var(lap_raw))
    lap_abs_mean = float(np.mean(np.abs(lap_raw)))

    core_gray = gray_f[core_slice]
    core_intensity_var = max(float(np.var(core_gray)), 1.0)
    core_lap = lap_raw[core_slice]
    core_lap_var = float(np.var(core_lap))
    core_lap_var_norm = core_lap_var / core_intensity_var

    block_lap_var = compute_block_laplacian_variance(core_lap, 6, 6)

    # 2. Local intensity variance (9x9 window)
    local_var_map = compute_local_variance_map(face_gray, ksize=9)
    core_local_var_map = local_var_map[core_slice]
    local_var_mean = float(np.mean(local_var_map))
    local_var_median = float(np.median(local_var_map))
    local_var_std = float(np.std(local_var_map))

    # Scale-invariant flatness: pixels whose local variance < 2.5% of core intensity variance
    flat_threshold = max(4.0, 0.025 * core_intensity_var)
    flat_pixel_ratio = float(np.mean(core_local_var_map < flat_threshold))

    # 3. Gaussian smoothing attenuation analysis on the facial core
    blurred_f = cv2.GaussianBlur(gray_f, (5, 5), sigmaX=1.5, sigmaY=1.5)
    lap_blurred = cv2.Laplacian(blurred_f, cv2.CV_64F, ksize=3)
    lap_var_blurred = float(np.var(lap_blurred))
    core_lap_var_blurred = float(np.var(lap_blurred[core_slice]))

    blur_attenuation_ratio = (
        max(0.0, (core_lap_var - core_lap_var_blurred) / core_lap_var)
        if core_lap_var > 1e-6
        else 0.0
    )
    gaussian_residual = np.abs(gray_f - blurred_f)
    gaussian_residual_energy = float(np.mean(gaussian_residual[core_slice]))

    # 4. Gradient magnitude analysis (Sobel)
    gx = cv2.Sobel(gray_f, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)
    core_grad = grad_mag[core_slice]
    grad_mean = float(np.mean(core_grad))
    grad_std = float(np.std(core_grad))
    grad_p95 = float(np.percentile(grad_mag, 95))

    # 5. Spatial smoothness anomaly map (highlights abnormally over-smoothed facial zones)
    log_var = np.log1p(local_var_map)
    ref_p90 = float(np.percentile(log_var[core_slice], 90))
    norm_log_var = log_var / max(ref_p90, 1e-6)
    smoothness_anomaly_map = np.clip(1.0 - norm_log_var, 0.0, 1.0)

    # Interior vs perimeter variance ratio
    perimeter = np.concatenate(
        [
            local_var_map[: h // 6, :].ravel(),
            local_var_map[(5 * h) // 6 :, :].ravel(),
            local_var_map[:, : w // 6].ravel(),
            local_var_map[:, (5 * w) // 6 :].ravel(),
        ]
    )
    interior_var_mean = float(np.mean(core_local_var_map))
    perimeter_var_mean = float(np.mean(perimeter))
    interior_to_perimeter_ratio = interior_var_mean / max(perimeter_var_mean, 1e-6)

    # Visualization maps (uint8 RGB)
    anomaly_u8 = np.clip(smoothness_anomaly_map * 255.0, 0, 255).astype(np.uint8)
    smoothness_vis = np.ascontiguousarray(
        cv2.cvtColor(cv2.applyColorMap(anomaly_u8, cv2.COLORMAP_MAGMA), cv2.COLOR_BGR2RGB),
        dtype=np.uint8,
    )
    lap_vis_u8 = np.clip(np.abs(lap_raw) * 3.5, 0, 255).astype(np.uint8)
    laplacian_vis = np.ascontiguousarray(
        cv2.cvtColor(cv2.applyColorMap(lap_vis_u8, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB),
        dtype=np.uint8,
    )
    grad_vis_u8 = np.clip(grad_mag / max(grad_p95, 1.0) * 255.0, 0, 255).astype(np.uint8)
    gradient_vis = np.ascontiguousarray(
        cv2.cvtColor(cv2.applyColorMap(grad_vis_u8, cv2.COLORMAP_OCEAN), cv2.COLOR_BGR2RGB),
        dtype=np.uint8,
    )

    return {
        "laplacian_map": lap_raw,
        "local_variance_map": local_var_map,
        "gradient_magnitude_map": grad_mag,
        "gaussian_residual_map": gaussian_residual,
        "smoothness_anomaly_map": smoothness_anomaly_map,
        "block_laplacian_variance": block_lap_var,
        "smoothness_vis": smoothness_vis,
        "laplacian_vis": laplacian_vis,
        "gradient_vis": gradient_vis,
        "metrics": {
            "laplacian_variance": round(lap_var, 4),
            "core_laplacian_variance": round(core_lap_var, 4),
            "core_lap_var_normalized": round(core_lap_var_norm, 5),
            "core_intensity_variance": round(core_intensity_var, 4),
            "laplacian_abs_mean": round(lap_abs_mean, 4),
            "laplacian_var_after_blur": round(lap_var_blurred, 4),
            "core_lap_var_after_blur": round(core_lap_var_blurred, 4),
            "blur_attenuation_ratio": round(blur_attenuation_ratio, 5),
            "gaussian_residual_energy": round(gaussian_residual_energy, 4),
            "local_variance_mean": round(local_var_mean, 4),
            "local_variance_median": round(local_var_median, 4),
            "local_variance_std": round(local_var_std, 4),
            "flat_pixel_ratio": round(flat_pixel_ratio, 5),
            "gradient_mean": round(grad_mean, 4),
            "gradient_std": round(grad_std, 4),
            "gradient_p95": round(grad_p95, 4),
            "interior_local_var": round(interior_var_mean, 4),
            "perimeter_local_var": round(perimeter_var_mean, 4),
            "interior_perimeter_var_ratio": round(interior_to_perimeter_ratio, 4),
            "block_lap_var_cv": round(
                float(np.std(block_lap_var) / max(np.mean(block_lap_var), 1e-6)), 4
            ),
        },
    }
