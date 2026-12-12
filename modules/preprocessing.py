"""Module 2: Classical Digital Image Processing Preprocessing Pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class PreprocessingConfig:
    """Configurable spatial-domain preprocessing parameters."""

    target_size: tuple[int, int] = (256, 256)
    gaussian_ksize: int = 5
    gaussian_sigma: float = 1.2
    median_ksize: int = 5
    clahe_clip_limit: float = 2.0
    clahe_grid_size: tuple[int, int] = (8, 8)
    bilateral_d: int = 7
    bilateral_sigma_color: float = 45.0
    bilateral_sigma_space: float = 45.0


def _ensure_odd_ksize(ksize: int, minimum: int = 3) -> int:
    k = max(int(ksize), minimum)
    return k if k % 2 == 1 else k + 1


def resize_rgb(
    rgb: np.ndarray,
    target_size: tuple[int, int] = (256, 256),
) -> np.ndarray:
    """Resize RGB image using area interpolation for downsampling or cubic for upsampling."""
    h, w = rgb.shape[:2]
    tw, th = int(target_size[0]), int(target_size[1])
    if (w, h) == (tw, th):
        return np.ascontiguousarray(rgb, dtype=np.uint8)
    interp = cv2.INTER_AREA if (tw < w or th < h) else cv2.INTER_CUBIC
    resized = cv2.resize(rgb, (tw, th), interpolation=interp)
    return np.ascontiguousarray(resized, dtype=np.uint8)


def convert_to_rgb(image: np.ndarray) -> np.ndarray:
    """Ensure image array is contiguous 3-channel uint8 RGB."""
    if image.ndim == 2:
        return np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_GRAY2RGB), dtype=np.uint8)
    if image.ndim == 3 and image.shape[2] == 4:
        return np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_RGBA2RGB), dtype=np.uint8)
    if image.ndim == 3 and image.shape[2] == 3:
        return np.ascontiguousarray(image, dtype=np.uint8)
    raise ValueError(f"Unsupported image shape for RGB conversion: {image.shape}")


def convert_to_grayscale(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB image to ITU-R BT.601 luminance grayscale (uint8)."""
    rgb_clean = convert_to_rgb(rgb)
    return np.ascontiguousarray(cv2.cvtColor(rgb_clean, cv2.COLOR_RGB2GRAY), dtype=np.uint8)


def apply_histogram_equalization(
    rgb: np.ndarray,
    clahe_clip_limit: float = 2.0,
    clahe_grid_size: tuple[int, int] = (8, 8),
) -> dict[str, np.ndarray]:
    """Apply global histogram equalization (luminance & gray) and CLAHE."""
    gray = convert_to_grayscale(rgb)
    global_eq_gray = cv2.equalizeHist(gray)

    # Luminance-preserving color equalization via YCrCb Y-channel
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    y_chan, cr_chan, cb_chan = cv2.split(ycrcb)
    y_global = cv2.equalizeHist(y_chan)
    global_eq_rgb = cv2.cvtColor(cv2.merge([y_global, cr_chan, cb_chan]), cv2.COLOR_YCrCb2RGB)

    clahe = cv2.createCLAHE(
        clipLimit=float(clahe_clip_limit),
        tileGridSize=(int(clahe_grid_size[0]), int(clahe_grid_size[1])),
    )
    y_clahe = clahe.apply(y_chan)
    clahe_rgb = cv2.cvtColor(cv2.merge([y_clahe, cr_chan, cb_chan]), cv2.COLOR_YCrCb2RGB)
    clahe_gray = clahe.apply(gray)

    return {
        "global_eq_gray": np.ascontiguousarray(global_eq_gray, dtype=np.uint8),
        "global_eq_rgb": np.ascontiguousarray(global_eq_rgb, dtype=np.uint8),
        "clahe_gray": np.ascontiguousarray(clahe_gray, dtype=np.uint8),
        "clahe_rgb": np.ascontiguousarray(clahe_rgb, dtype=np.uint8),
    }


def apply_gaussian_filter(
    rgb: np.ndarray,
    ksize: int = 5,
    sigma: float = 1.2,
) -> np.ndarray:
    """Apply isotropic 2D Gaussian low-pass convolution filter."""
    k = _ensure_odd_ksize(ksize)
    filtered = cv2.GaussianBlur(rgb, (k, k), sigmaX=float(sigma), sigmaY=float(sigma))
    return np.ascontiguousarray(filtered, dtype=np.uint8)


def apply_median_filter(rgb: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Apply non-linear spatial median filter for impulse noise suppression."""
    k = _ensure_odd_ksize(ksize)
    filtered = cv2.medianBlur(rgb, k)
    return np.ascontiguousarray(filtered, dtype=np.uint8)


def apply_noise_reduction(
    rgb: np.ndarray,
    d: int = 7,
    sigma_color: float = 45.0,
    sigma_space: float = 45.0,
) -> dict[str, np.ndarray]:
    """Edge-preserving bilateral noise reduction and spatial noise residual map."""
    bilateral = cv2.bilateralFilter(
        rgb,
        d=max(int(d), 3),
        sigmaColor=float(sigma_color),
        sigmaSpace=float(sigma_space),
    )
    # Non-local means denoising for comparative spatial denoising
    nlm_denoised = cv2.fastNlMeansDenoisingColored(
        rgb,
        None,
        h=6,
        hColor=6,
        templateWindowSize=7,
        searchWindowSize=15,
    )
    residual = np.abs(rgb.astype(np.float32) - bilateral.astype(np.float32))
    residual_vis = np.clip(residual * 4.0, 0, 255).astype(np.uint8)
    return {
        "bilateral_rgb": np.ascontiguousarray(bilateral, dtype=np.uint8),
        "nlm_rgb": np.ascontiguousarray(nlm_denoised, dtype=np.uint8),
        "noise_residual_vis": np.ascontiguousarray(residual_vis, dtype=np.uint8),
        "noise_residual_raw": residual,
    }


def compute_comparison_metrics(
    reference_rgb: np.ndarray,
    processed_rgb: np.ndarray,
) -> dict[str, float]:
    """Compute classical DIP comparison metrics between original and processed images."""
    ref_f = reference_rgb.astype(np.float64)
    proc_f = processed_rgb.astype(np.float64)
    diff = ref_f - proc_f
    mse = float(np.mean(diff ** 2))
    mae = float(np.mean(np.abs(diff)))
    psnr = float(10.0 * np.log10((255.0 ** 2) / mse)) if mse > 1e-10 else 100.0

    ref_gray = convert_to_grayscale(reference_rgb).astype(np.float64)
    proc_gray = convert_to_grayscale(processed_rgb).astype(np.float64)
    contrast_before = float(np.std(ref_gray))
    contrast_after = float(np.std(proc_gray))

    return {
        "mse": round(mse, 4),
        "mae": round(mae, 4),
        "psnr_db": round(psnr, 2),
        "contrast_std_before": round(contrast_before, 3),
        "contrast_std_after": round(contrast_after, 3),
        "contrast_ratio": round(contrast_after / max(contrast_before, 1e-6), 4),
    }


def run_preprocessing(
    rgb: np.ndarray,
    config: PreprocessingConfig | None = None,
) -> dict[str, Any]:
    """Execute the full classical preprocessing stage and return before/after comparisons."""
    cfg = config or PreprocessingConfig()
    rgb_clean = convert_to_rgb(rgb)
    resized_rgb = resize_rgb(rgb_clean, cfg.target_size)
    grayscale = convert_to_grayscale(resized_rgb)
    eq_outputs = apply_histogram_equalization(
        resized_rgb,
        clahe_clip_limit=cfg.clahe_clip_limit,
        clahe_grid_size=cfg.clahe_grid_size,
    )
    gaussian_rgb = apply_gaussian_filter(
        resized_rgb,
        ksize=cfg.gaussian_ksize,
        sigma=cfg.gaussian_sigma,
    )
    median_rgb = apply_median_filter(resized_rgb, ksize=cfg.median_ksize)
    denoise_outputs = apply_noise_reduction(
        resized_rgb,
        d=cfg.bilateral_d,
        sigma_color=cfg.bilateral_sigma_color,
        sigma_space=cfg.bilateral_sigma_space,
    )

    # Combined primary preprocessed view: gentle edge-preserving denoise + CLAHE luminance
    enhanced_ycrcb = cv2.cvtColor(denoise_outputs["bilateral_rgb"], cv2.COLOR_RGB2YCrCb)
    y_c, cr_c, cb_c = cv2.split(enhanced_ycrcb)
    clahe = cv2.createCLAHE(
        clipLimit=float(cfg.clahe_clip_limit),
        tileGridSize=(int(cfg.clahe_grid_size[0]), int(cfg.clahe_grid_size[1])),
    )
    enhanced_rgb = cv2.cvtColor(
        cv2.merge([clahe.apply(y_c), cr_c, cb_c]),
        cv2.COLOR_YCrCb2RGB,
    )

    comparisons = {
        "enhanced_vs_raw": compute_comparison_metrics(resized_rgb, enhanced_rgb),
        "gaussian_vs_raw": compute_comparison_metrics(resized_rgb, gaussian_rgb),
        "median_vs_raw": compute_comparison_metrics(resized_rgb, median_rgb),
        "bilateral_vs_raw": compute_comparison_metrics(
            resized_rgb, denoise_outputs["bilateral_rgb"]
        ),
        "clahe_vs_raw": compute_comparison_metrics(resized_rgb, eq_outputs["clahe_rgb"]),
    }

    return {
        "original_rgb": rgb_clean,
        "resized_rgb": resized_rgb,
        "grayscale": grayscale,
        "global_eq_gray": eq_outputs["global_eq_gray"],
        "global_eq_rgb": eq_outputs["global_eq_rgb"],
        "clahe_gray": eq_outputs["clahe_gray"],
        "clahe_rgb": eq_outputs["clahe_rgb"],
        "gaussian_rgb": gaussian_rgb,
        "median_rgb": median_rgb,
        "bilateral_rgb": denoise_outputs["bilateral_rgb"],
        "nlm_rgb": denoise_outputs["nlm_rgb"],
        "noise_residual_vis": denoise_outputs["noise_residual_vis"],
        "noise_residual_mean": round(float(np.mean(denoise_outputs["noise_residual_raw"])), 4),
        "enhanced_rgb": np.ascontiguousarray(enhanced_rgb, dtype=np.uint8),
        "comparisons": comparisons,
        "config": {
            "target_size": cfg.target_size,
            "gaussian_ksize": _ensure_odd_ksize(cfg.gaussian_ksize),
            "gaussian_sigma": cfg.gaussian_sigma,
            "median_ksize": _ensure_odd_ksize(cfg.median_ksize),
            "clahe_clip_limit": cfg.clahe_clip_limit,
        },
    }
