"""Module 5: Rule-Based RGB Smoothness Comparison, Block Ranking, Visual Reporting & Dev/Eval Split."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np

from modules.colour_preprocessing import FaceBox, preprocess_face_rgb
from modules.histogram_analysis import CHANNELS, analyze_rgb_histograms
from modules.input_validation import validate_and_load_path
from modules.lbp_texture import analyze_rgb_lbp_texture

DEFAULT_SCREENING_THRESHOLD = 46.0

NON_VERDICT_NOTICE = (
    "SCREENING NOTICE: Outputs indicate pixel-level colour, histogram, LBP texture, and "
    "smoothness measurements for human inspection. This heuristic screen is NOT a final verdict "
    "or proof of manipulation."
)

SENSITIVITY_NOTES = {
    "lighting": (
        "Low or uneven illumination reduces raw RGB pixel spread and can artificially lower "
        "block histogram occupied-bin fractions; normalized Laplacian variance mitigates global "
        "gain changes but extreme shadows still elevate flatness."
    ),
    "compression": (
        "Lossy JPEG recompression quantizes high-frequency DCT blocks, eliminating micro-texture "
        "and creating quantized bin gaps that resemble morph smoothing."
    ),
    "resizing": (
        "Upsampling low-resolution faces (bilinear/bicubic interpolation) increases spatial "
        "correlation and lowers local variance and LBP entropy, while aggressive downsampling "
        "destroys natural pore-level texture."
    ),
    "pose": (
        "Non-frontal pose and head tilt shift facial anatomy across the fixed 4x4 block grid "
        "and may cause automated bounding-box drift unless manually adjusted."
    ),
    "clean_blends": (
        "A naive alpha-blend morph without an extra blur pass mainly leaves faint doubled/"
        "ghosted contours and slight multi-scale edge softening rather than heavy global blur; "
        "contrast-normalized ghost ratio targets this, though margins remain narrower than for "
        "smoothed morphs so labelled threshold calibration (--evaluate) is recommended."
    ),
}


def _clamp01(v: float) -> float:
    return float(max(0.0, min(1.0, v)))


def _ramp_low(v: float, safe_high: float, alert_low: float) -> float:
    if v >= safe_high:
        return 0.0
    if v <= alert_low:
        return 1.0
    return _clamp01((safe_high - v) / max(safe_high - alert_low, 1e-9))


def _ramp_high(v: float, safe_low: float, alert_high: float) -> float:
    if v <= safe_low:
        return 0.0
    if v >= alert_high:
        return 1.0
    return _clamp01((v - safe_low) / max(alert_high - safe_low, 1e-9))


def _edge_zero_crossing_ratio(
    lap_2d: np.ndarray,
    grad_2d: np.ndarray,
    ref_std: float = 1.0,
) -> float:
    """Contrast-normalized edge zero-crossing density relative to mean gradient strength.

    Naive alpha-blended morphs composite two slightly misaligned contours (eyes, brows,
    jaw) without an explicit blur pass, creating faint doubled/ghosted edges. Multiplying
    zero-crossing density by ``ref_std / mean(|Grad|)`` keeps this edge-doubling metric
    dimensionless and invariant across global exposure/contrast changes.
    """
    sx = np.sign(lap_2d)
    zc_h = float(np.mean(sx[:, 1:] != sx[:, :-1])) if sx.shape[1] > 1 else 0.0
    zc_v = float(np.mean(sx[1:, :] != sx[:-1, :])) if sx.shape[0] > 1 else 0.0
    zc = 0.5 * (zc_h + zc_v)
    gm = float(np.mean(np.abs(grad_2d)))
    return (zc * float(ref_std)) / (gm + 1e-6)


def _compute_rgb_smoothness_maps(face_rgb: np.ndarray) -> dict[str, Any]:
    """Compute Laplacian, median micro-residual, local variance, gradient sharpness, blur decay,
    and contrast-normalized ghost ratio strictly per RGB channel."""
    h, w = face_rgb.shape[:2]
    rgb_f = face_rgb.astype(np.float64)

    lap_per_chan = np.zeros_like(rgb_f)
    local_var_per_chan = np.zeros_like(rgb_f)
    grad_per_chan = np.zeros_like(rgb_f)
    grad_blur_per_chan = np.zeros_like(rgb_f)
    med3_res_per_chan = np.zeros_like(rgb_f)
    blur_decay_vals: list[float] = []
    ghost_vals: list[float] = []
    ms_sharp_vals: list[float] = []

    core_y = slice(int(0.18 * h), int(0.88 * h))
    core_x = slice(int(0.20 * w), int(0.80 * w))
    core_rgb_std = max(float(np.mean([np.std(rgb_f[core_y, core_x, c]) for c in range(3)])), 1.0)
    core_rgb_var = max(core_rgb_std ** 2, 1.0)

    for c in range(3):
        ch_u8 = face_rgb[:, :, c]
        ch = rgb_f[:, :, c]
        lap = cv2.Laplacian(ch, cv2.CV_64F, ksize=3)
        lap_per_chan[:, :, c] = lap

        med3 = cv2.medianBlur(ch_u8, 3).astype(np.float64)
        med3_res_per_chan[:, :, c] = np.abs(ch - med3) / core_rgb_std

        mean_x = cv2.boxFilter(ch, ddepth=cv2.CV_64F, ksize=(9, 9), normalize=True)
        mean_x2 = cv2.boxFilter(ch ** 2, ddepth=cv2.CV_64F, ksize=(9, 9), normalize=True)
        local_var_per_chan[:, :, c] = np.maximum(mean_x2 - (mean_x ** 2), 0.0)

        gx = cv2.Sobel(ch, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(ch, cv2.CV_64F, 0, 1, ksize=3)
        grad = np.sqrt(gx ** 2 + gy ** 2)
        grad_per_chan[:, :, c] = grad

        b2 = cv2.GaussianBlur(ch, (7, 7), sigmaX=1.5, sigmaY=1.5)
        gxb = cv2.Sobel(b2, cv2.CV_64F, 1, 0, ksize=3)
        gyb = cv2.Sobel(b2, cv2.CV_64F, 0, 1, ksize=3)
        grad_b = np.sqrt(gxb ** 2 + gyb ** 2)
        grad_blur_per_chan[:, :, c] = grad_b
        ms_sharp_vals.append(float(np.mean(grad[core_y, core_x])) / (float(np.mean(grad_b[core_y, core_x])) + 1e-6))

        blurred = cv2.GaussianBlur(ch, (5, 5), sigmaX=1.5, sigmaY=1.5)
        lap_b = cv2.Laplacian(blurred, cv2.CV_64F, ksize=3)
        v_raw = float(np.var(lap[core_y, core_x]))
        v_blur = float(np.var(lap_b[core_y, core_x]))
        blur_decay_vals.append(max(0.0, (v_raw - v_blur) / v_raw) if v_raw > 1e-6 else 0.0)

        ghost_vals.append(
            _edge_zero_crossing_ratio(lap[core_y, core_x], grad[core_y, core_x], ref_std=core_rgb_std)
        )

    mean_local_var_map = np.mean(local_var_per_chan, axis=2)
    mean_grad_map = np.mean(grad_per_chan, axis=2)
    mean_grad_blur_map = np.mean(grad_blur_per_chan, axis=2)
    mean_med3_res_map = np.mean(med3_res_per_chan, axis=2)

    core_lap_var = float(np.mean([np.var(lap_per_chan[core_y, core_x, c]) for c in range(3)]))
    core_lap_norm = core_lap_var / core_rgb_var
    core_med3_res = float(np.mean(mean_med3_res_map[core_y, core_x]))

    return {
        "lap_per_chan": lap_per_chan,
        "mean_local_var_map": mean_local_var_map,
        "mean_grad_map": mean_grad_map,
        "mean_grad_blur_map": mean_grad_blur_map,
        "mean_med3_res_map": mean_med3_res_map,
        "core_rgb_std": core_rgb_std,
        "core_rgb_var": core_rgb_var,
        "core_lap_var_norm": round(core_lap_norm, 5),
        "core_med3_res": round(core_med3_res, 5),
        "core_blur_decay": round(float(np.mean(blur_decay_vals)), 5),
        "core_ms_edge_sharpness": round(float(np.mean(ms_sharp_vals)), 5),
        "core_ghost_ratio": round(float(np.mean(ghost_vals)), 5),
    }


def evaluate_rules_and_rank_blocks(
    preproc_res: dict[str, Any],
    hist_res: dict[str, Any],
    lbp_res: dict[str, Any],
    threshold: float = DEFAULT_SCREENING_THRESHOLD,
) -> dict[str, Any]:
    """Compute per-block RGB smoothness & edge-doubling rules, rank blocks, and score image."""
    face_rgb = preproc_res["face_rgb"]
    blocks = preproc_res["blocks"]
    grid_rows, grid_cols = preproc_res["grid_shape"]

    smo = _compute_rgb_smoothness_maps(face_rgb)
    core_rgb_std = smo["core_rgb_std"]
    core_rgb_var = smo["core_rgb_var"]
    flat_thresh = max(4.0, 0.025 * core_rgb_var)

    suspicion_grid = np.zeros((grid_rows, grid_cols), dtype=np.float64)
    block_rankings: list[dict[str, Any]] = []

    for idx, blk in enumerate(blocks):
        x1, y1, x2, y2 = blk["box"]
        h_blk = hist_res["blocks"][idx]
        t_blk = lbp_res["blocks"][idx]

        # Per-channel RGB Laplacian variance, 3x3 median residual, multi-scale edge sharpness & ghost ratio
        blk_lap_var = float(np.mean([np.var(smo["lap_per_chan"][y1:y2, x1:x2, c]) for c in range(3)]))
        blk_lap_norm = blk_lap_var / core_rgb_var
        blk_med3_res = float(np.mean(smo["mean_med3_res_map"][y1:y2, x1:x2]))
        blk_local_var = float(np.mean(smo["mean_local_var_map"][y1:y2, x1:x2]))
        blk_flat_ratio = float(np.mean(smo["mean_local_var_map"][y1:y2, x1:x2] < flat_thresh))
        blk_grad_mean = float(np.mean(smo["mean_grad_map"][y1:y2, x1:x2]))
        blk_ms_edge = blk_grad_mean / (float(np.mean(smo["mean_grad_blur_map"][y1:y2, x1:x2])) + 1e-6)
        blk_lap_mean = np.mean(smo["lap_per_chan"][y1:y2, x1:x2, :], axis=2)
        blk_ghost_ratio = _edge_zero_crossing_ratio(
            blk_lap_mean, smo["mean_grad_map"][y1:y2, x1:x2], ref_std=core_rgb_std
        )

        # Documented mathematical rule terms in [0, 1] calibrated for alpha-blend and smoothed morphs
        s_smooth = (
            0.42 * _ramp_low(blk_lap_norm, safe_high=0.48, alert_low=0.05)
            + 0.28 * _ramp_low(blk_med3_res, safe_high=0.020, alert_low=0.005)
            + 0.30 * _ramp_low(blk_ms_edge, safe_high=1.28, alert_low=1.11)
        )
        s_flat = _ramp_high(blk_flat_ratio, safe_low=0.36, alert_high=0.85)
        s_lbp = 0.50 * _ramp_low(t_blk["mean_entropy_59"], safe_high=4.85, alert_low=3.40) + 0.50 * _ramp_high(
            t_blk["mean_flat_extrema_ratio"], safe_low=0.20, alert_high=0.38
        )
        s_hist = 0.55 * _ramp_low(
            h_blk["mean_occupied_bin_fraction"], safe_high=0.40, alert_low=0.12
        ) + 0.45 * _ramp_low(h_blk["mean_entropy_bits"], safe_high=5.45, alert_low=3.50)
        s_ghost = _ramp_high(blk_ghost_ratio, safe_low=0.75, alert_high=1.28)

        block_score = round(
            (0.32 * s_smooth + 0.20 * s_flat + 0.18 * s_lbp + 0.12 * s_hist + 0.18 * s_ghost) * 100.0,
            2,
        )
        suspicion_grid[blk["row"], blk["col"]] = block_score

        reasons: list[str] = []
        if s_smooth >= 0.45:
            reasons.append(f"low RGB Laplacian detail (norm={blk_lap_norm:.3f}, ms={blk_ms_edge:.2f})")
        if s_flat >= 0.45:
            reasons.append(f"elevated flat pixels ({blk_flat_ratio*100:.1f}%)")
        if s_lbp >= 0.45:
            reasons.append(
                f"reduced RGB LBP texture (H59={t_blk['mean_entropy_59']:.2f}, extrema={t_blk['mean_flat_extrema_ratio']*100:.1f}%)"
            )
        if s_hist >= 0.45:
            reasons.append(
                f"compressed RGB histogram (occ={h_blk['mean_occupied_bin_fraction']*100:.1f}%, H={h_blk['mean_entropy_bits']:.2f})"
            )
        if s_ghost >= 0.45:
            reasons.append(f"doubled/ghosted edges from blend misalignment (ghost={blk_ghost_ratio:.3f})")
        if not reasons:
            reasons.append("measurements within normal RGB baseline")

        block_rankings.append(
            {
                "block_id": blk["block_id"],
                "label": blk["label"],
                "row": blk["row"],
                "col": blk["col"],
                "box": blk["box"],
                "suspicion_score": block_score,
                "flagged": block_score >= threshold,
                "norm_lap_var": round(blk_lap_norm, 4),
                "local_var_mean": round(blk_local_var, 2),
                "flat_pixel_ratio": round(blk_flat_ratio, 4),
                "gradient_mean": round(blk_grad_mean, 2),
                "ms_edge_sharpness": round(blk_ms_edge, 4),
                "lbp_entropy_59": t_blk["mean_entropy_59"],
                "lbp_flat_extrema": t_blk["mean_flat_extrema_ratio"],
                "hist_occupied_frac": h_blk["mean_occupied_bin_fraction"],
                "hist_entropy_bits": h_blk["mean_entropy_bits"],
                "ghost_ratio": round(blk_ghost_ratio, 5),
                "sub_scores": {
                    "smoothness_decay": round(s_smooth, 3),
                    "flatness": round(s_flat, 3),
                    "lbp_texture_loss": round(s_lbp, 3),
                    "histogram_compression": round(s_hist, 3),
                    "edge_doubling": round(s_ghost, 3),
                },
                "supporting_reason": "; ".join(reasons),
            }
        )

    block_rankings.sort(key=lambda b: b["suspicion_score"], reverse=True)
    for rank_idx, item in enumerate(block_rankings, start=1):
        item["rank"] = rank_idx

    # Image-level screening score: exclude 4 outer background corners (0,0),(0,3),(3,0),(3,3)
    # so clean studio backdrops do not distort facial skin scores; weight inner 4 core blocks higher.
    weighted_sum = 0.0
    weight_total = 0.0
    inner_scores: list[float] = []
    for b in block_rankings:
        r, c = b["row"], b["col"]
        if (r, c) in ((0, 0), (0, 3), (3, 0), (3, 3)):
            continue
        if r in (1, 2) and c in (1, 2):
            w_blk = 1.6
            inner_scores.append(b["suspicion_score"])
        else:
            w_blk = 0.75
        weighted_sum += w_blk * b["suspicion_score"]
        weight_total += w_blk

    facial_block_mean = weighted_sum / max(weight_total, 1.0)
    inner_peak = float(np.mean(sorted(inner_scores, reverse=True)[:2])) if inner_scores else facial_block_mean

    core_s_lap = _ramp_low(smo["core_lap_var_norm"], safe_high=0.63, alert_low=0.08)
    core_s_med3 = _ramp_low(smo["core_med3_res"], safe_high=0.0235, alert_low=0.0055)
    core_s_mse = _ramp_low(smo["core_ms_edge_sharpness"], safe_high=1.275, alert_low=1.11)
    core_s_decay = _ramp_low(smo["core_blur_decay"], safe_high=0.855, alert_low=0.50)
    whole_s_lbp = _ramp_low(lbp_res["summary"]["whole_mean_entropy_59"], safe_high=4.75, alert_low=3.55)
    whole_s_ext = _ramp_high(lbp_res["summary"]["whole_mean_flat_extrema_ratio"], safe_low=0.22, alert_high=0.35)
    core_s_ghost = _ramp_high(smo["core_ghost_ratio"], safe_low=0.57, alert_high=0.75)

    global_component = (
        0.20 * core_s_lap
        + 0.20 * core_s_med3
        + 0.22 * core_s_mse
        + 0.10 * core_s_decay
        + 0.06 * whole_s_lbp
        + 0.07 * whole_s_ext
        + 0.15 * core_s_ghost
    ) * 100.0
    overall_score = round(0.42 * facial_block_mean + 0.25 * inner_peak + 0.33 * global_component, 2)
    flagged_image = overall_score >= float(threshold)
    flagged_blocks = [b for b in block_rankings if b["flagged"]]

    return {
        "overall_score": overall_score,
        "threshold_used": float(threshold),
        "flagged": flagged_image,
        "flag_label": (
            "Flagged: Elevated Colour/Texture Smoothing Clues"
            if flagged_image
            else "Within Baseline Colour/Texture Range"
        ),
        "flagged_block_count": len(flagged_blocks),
        "block_rankings": block_rankings,
        "suspicion_grid": suspicion_grid,
        "core_metrics": {
            "core_lap_var_norm": smo["core_lap_var_norm"],
            "core_med3_res": smo["core_med3_res"],
            "core_blur_decay": smo["core_blur_decay"],
            "core_ms_edge_sharpness": smo["core_ms_edge_sharpness"],
            "core_ghost_ratio": smo["core_ghost_ratio"],
            "facial_block_mean_score": round(facial_block_mean, 2),
            "top6_block_mean_score": round(facial_block_mean, 2),
            "global_component_score": round(global_component, 2),
        },
        "smoothness_maps": {
            "mean_local_var_map": smo["mean_local_var_map"],
            "mean_grad_map": smo["mean_grad_map"],
        },
        "notice": NON_VERDICT_NOTICE,
    }


def run_complete_pipeline(
    rgb: np.ndarray,
    metadata: dict[str, Any],
    face_box: FaceBox | None = None,
    threshold: float = DEFAULT_SCREENING_THRESHOLD,
) -> dict[str, Any]:
    """Execute Modules 2-5 in sequence on an already-validated 8-bit RGB array."""
    preproc = preprocess_face_rgb(rgb, face_box=face_box)
    hist_res = analyze_rgb_histograms(
        preproc["face_rgb"], preproc["blocks"], grid_shape=preproc["grid_shape"]
    )
    lbp_res = analyze_rgb_lbp_texture(
        preproc["face_rgb"], preproc["blocks"], grid_shape=preproc["grid_shape"]
    )
    rule_res = evaluate_rules_and_rank_blocks(
        preproc, hist_res, lbp_res, threshold=threshold
    )
    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "metadata": metadata,
        "preprocessing": preproc,
        "histogram": hist_res,
        "lbp": lbp_res,
        "rules": rule_res,
    }


# ============================================================
# VISUALIZATION BUILDERS (MATPLOTLIB)
# ============================================================

def build_before_after_figure(preproc: dict[str, Any]) -> plt.Figure:
    """Plot original RGB crop alongside RGB CLAHE, Gaussian, Median, Bilateral & Noise Residual."""
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.8), dpi=130)
    fig.patch.set_facecolor("#F8FAFC")
    cmp = preproc["comparisons"]
    panels = [
        (preproc["detection_vis"], f"1. Input & Localization ({preproc['selected_box'].source})"),
        (preproc["face_rgb"], "2. Cropped 256x256 RGB (Raw)"),
        (preproc["clahe_rgb"], f"3. Per-Channel CLAHE RGB (PSNR {cmp['clahe_vs_raw']['psnr_db']} dB)"),
        (preproc["gaussian_rgb"], f"4. Gaussian RGB Blur (PSNR {cmp['gaussian_vs_raw']['psnr_db']} dB)"),
        (preproc["median_rgb"], f"5. Median RGB Filter (PSNR {cmp['median_vs_raw']['psnr_db']} dB)"),
        (preproc["noise_residual_rgb"], f"6. RGB Noise Residual x4 (PSNR {cmp['bilateral_vs_raw']['psnr_db']} dB)"),
    ]
    for ax, (img, title) in zip(axes.ravel(), panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=9, fontweight="bold", color="#1E3A8A")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#93C5FD")
            spine.set_linewidth(1.1)
    fig.suptitle(
        "Module 2: Face Detection & Colour Preprocessing (8-bit RGB)",
        fontsize=11,
        fontweight="bold",
        color="#1D4ED8",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def build_histogram_figure(hist_res: dict[str, Any]) -> plt.Figure:
    """Plot whole-face R/G/B histograms alongside block occupied-bin & entropy grids."""
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), dpi=130, gridspec_kw={"width_ratios": [1.5, 1.0, 1.0]})
    fig.patch.set_facecolor("#F8FAFC")
    ax_h, ax_occ, ax_ent = axes
    ax_h.set_facecolor("#FFFFFF")

    bins = np.arange(256)
    colors = {"Red": "#DC2626", "Green": "#059669", "Blue": "#2563EB"}
    for cname in CHANNELS:
        st_c = hist_res["whole_face"][cname]
        ax_h.plot(
            bins,
            st_c["pdf"],
            color=colors[cname],
            linewidth=1.6,
            label=f"{cname}: occ={st_c['occupied_bin_fraction']:.2f}, H={st_c['entropy_bits']:.2f}",
        )
        ax_h.fill_between(bins, st_c["pdf"], color=colors[cname], alpha=0.10)
    ax_h.set_xlim(0, 255)
    ax_h.set_xlabel("Intensity (0-255)", color="#1E293B")
    ax_h.set_ylabel("Probability", color="#1E293B")
    ax_h.set_title("Whole-Face R/G/B Histograms", color="#3730A3", fontweight="bold")
    ax_h.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")
    for spine in ax_h.spines.values():
        spine.set_color("#C7D2FE")
    ax_h.legend(fontsize=8)

    im1 = ax_occ.imshow(hist_res["occupied_grid"], cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax_occ.set_title("Block Occupied-Bin Fraction", color="#0F766E", fontweight="bold")
    for r in range(hist_res["occupied_grid"].shape[0]):
        for c in range(hist_res["occupied_grid"].shape[1]):
            val = hist_res["occupied_grid"][r, c]
            ax_occ.text(c, r, f"{val:.2f}", ha="center", va="center", fontsize=8, color="#FFFFFF" if val >= 0.50 else "#0F172A")
    fig.colorbar(im1, ax=ax_occ, fraction=0.046, pad=0.04)

    im2 = ax_ent.imshow(hist_res["entropy_grid"], cmap="PuBu")
    ax_ent.set_title("Block RGB Entropy (bits)", color="#3730A3", fontweight="bold")
    ent_mid = 0.5 * (float(np.min(hist_res["entropy_grid"])) + float(np.max(hist_res["entropy_grid"])))
    for r in range(hist_res["entropy_grid"].shape[0]):
        for c in range(hist_res["entropy_grid"].shape[1]):
            val = hist_res["entropy_grid"][r, c]
            ax_ent.text(c, r, f"{val:.2f}", ha="center", va="center", fontsize=8, color="#FFFFFF" if val >= ent_mid else "#0F172A")
    fig.colorbar(im2, ax=ax_ent, fraction=0.046, pad=0.04)

    fig.tight_layout()
    return fig


def build_lbp_figure(face_rgb: np.ndarray, lbp_res: dict[str, Any]) -> plt.Figure:
    """Plot 8-bit RGB input, per-channel RGB LBP map, and R/G/B 59-bin LBP histograms."""
    fig = plt.figure(figsize=(12.2, 5.6), dpi=130)
    fig.patch.set_facecolor("#F0FDFA")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1.0])

    ax_rgb = fig.add_subplot(gs[0, 0])
    ax_lbp_map = fig.add_subplot(gs[0, 1])
    ax_ent_grid = fig.add_subplot(gs[0, 2])
    ax_hist = fig.add_subplot(gs[1, :])
    ax_hist.set_facecolor("#FFFFFF")

    ax_rgb.imshow(face_rgb)
    ax_rgb.set_title("Normalized 8-bit RGB Face", color="#0F766E", fontweight="bold")
    ax_rgb.set_xticks([])
    ax_rgb.set_yticks([])

    ax_lbp_map.imshow(lbp_res["lbp_rgb_map"])
    ax_lbp_map.set_title("RGB Channel-Wise LBP Map (3x3)", color="#0F766E", fontweight="bold")
    ax_lbp_map.set_xticks([])
    ax_lbp_map.set_yticks([])

    im = ax_ent_grid.imshow(lbp_res["entropy_grid"], cmap="YlGn")
    ax_ent_grid.set_title("Block Mean LBP Entropy (59-bin)", color="#0F766E", fontweight="bold")
    ent_mid = 0.5 * (float(np.min(lbp_res["entropy_grid"])) + float(np.max(lbp_res["entropy_grid"])))
    for r in range(lbp_res["entropy_grid"].shape[0]):
        for c in range(lbp_res["entropy_grid"].shape[1]):
            v = lbp_res["entropy_grid"][r, c]
            ax_ent_grid.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8, color="#FFFFFF" if v >= ent_mid else "#0F172A")
    fig.colorbar(im, ax=ax_ent_grid, fraction=0.046, pad=0.04)

    bins_59 = np.arange(59)
    colors = {"Red": "#DC2626", "Green": "#0D9488", "Blue": "#2563EB"}
    for cname in CHANNELS:
        wf = lbp_res["whole_face"][cname]
        ax_hist.plot(
            bins_59,
            wf["hist_59"],
            color=colors[cname],
            linewidth=1.7,
            label=f"{cname} LBP (H59={wf['entropy_59']:.2f}, extrema={wf['flat_extrema_ratio']*100:.1f}%)",
        )
        ax_hist.fill_between(bins_59, wf["hist_59"], color=colors[cname], alpha=0.08)
    ax_hist.set_xlim(0, 58)
    ax_hist.set_xlabel("Uniform LBP Bin (0-57 Uniform Patterns | 58 Non-Uniform)", color="#134E4A")
    ax_hist.set_ylabel("Probability", color="#134E4A")
    ax_hist.set_title("Per-Channel 59-Bin Uniform LBP Histograms (Teal Texture Identity)", color="#0F766E", fontweight="bold")
    ax_hist.grid(True, linestyle="--", alpha=0.35, color="#99F6E4")
    for spine in ax_hist.spines.values():
        spine.set_color("#5EEAD4")
    ax_hist.legend(fontsize=8.5)

    fig.tight_layout()
    return fig


def build_block_ranking_figure(face_rgb: np.ndarray, rule_res: dict[str, Any]) -> plt.Figure:
    """Plot annotated 4x4 suspicion block overlay alongside top-ranked block scores."""
    fig, (ax_ov, ax_bar) = plt.subplots(
        1, 2, figsize=(12.2, 4.8), dpi=130, gridspec_kw={"width_ratios": [1.0, 1.35]}
    )
    fig.patch.set_facecolor("#FAF5FF")
    ax_bar.set_facecolor("#FFFFFF")

    overlay = face_rgb.copy()
    thresh = rule_res["threshold_used"]
    for b in rule_res["block_rankings"]:
        x1, y1, x2, y2 = b["box"]
        sc = b["suspicion_score"]
        if sc >= 58.0:
            color = (220, 38, 38)     # Red = high
        elif sc >= 45.0:
            color = (217, 119, 6)     # Amber = medium
        else:
            color = (5, 150, 105)     # Emerald = low
        cv2.rectangle(overlay, (x1, y1), (x2 - 1, y2 - 1), color, 2)
        cv2.putText(
            overlay,
            f"#{b['rank']} {sc:.0f}",
            (x1 + 4, y1 + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            color,
            1,
            cv2.LINE_AA,
        )

    ax_ov.imshow(overlay)
    ax_ov.set_title(f"4x4 Region Block Overlay (Flag >= {thresh:.1f})", color="#6D28D9", fontweight="bold")
    ax_ov.set_xticks([])
    ax_ov.set_yticks([])

    ranked = rule_res["block_rankings"]
    labels = [f"Rank {b['rank']:>2} · {b['label']}" for b in ranked]
    scores = [b["suspicion_score"] for b in ranked]
    bar_colors = [
        "#DC2626" if s >= 58.0 else ("#D97706" if s >= 45.0 else "#059669")
        for s in scores
    ]
    y = np.arange(len(ranked))

    ax_bar.barh(y, scores, color=bar_colors, height=0.72, alpha=0.90)
    ax_bar.axvline(thresh, color="#7C3AED", linestyle="--", linewidth=1.6, label=f"Threshold ({thresh:.1f})")
    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels(labels, fontsize=8, color="#1E293B")
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, 105)
    ax_bar.set_xlabel("Block Suspicion Score (0-100)", color="#1E293B")
    ax_bar.set_title(
        f"Smoothness & Region Ranking — Suspicion: {rule_res['overall_score']:.1f}/100",
        color="#6D28D9",
        fontweight="bold",
    )
    ax_bar.grid(True, axis="x", linestyle="--", alpha=0.35, color="#DDD6FE")
    for spine in ax_bar.spines.values():
        spine.set_color("#C4B5FD")
    ax_bar.legend(fontsize=8)

    fig.tight_layout()
    return fig


def generate_visual_pdf_report(
    pipeline_res: dict[str, Any],
    output_path: str | Path | None = None,
) -> Path:
    """Export a 4-page visual & mathematical DIP screening report as PDF."""
    meta = pipeline_res["metadata"]
    preproc = pipeline_res["preprocessing"]
    hist_res = pipeline_res["histogram"]
    lbp_res = pipeline_res["lbp"]
    rule_res = pipeline_res["rules"]

    reports_dir = Path(__file__).resolve().parent.parent / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        stem = Path(meta["filename"]).stem.replace(" ", "_")[:28]
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        pdf_path = reports_dir / f"screening_report_{stem}_{stamp}.pdf"
    else:
        pdf_path = Path(output_path)
        pdf_path.parent.mkdir(parents=True, exist_ok=True)

    def _render_arr(fig_obj: plt.Figure) -> np.ndarray:
        fig_obj.canvas.draw()
        arr = np.asarray(fig_obj.canvas.buffer_rgba())[:, :, :3].copy()
        plt.close(fig_obj)
        return arr

    arr_prep = _render_arr(build_before_after_figure(preproc))
    arr_hist = _render_arr(build_histogram_figure(hist_res))
    arr_lbp = _render_arr(build_lbp_figure(preproc["face_rgb"], lbp_res))
    arr_rank = _render_arr(build_block_ranking_figure(preproc["face_rgb"], rule_res))

    with PdfPages(pdf_path) as pdf:
        # Page 1: Summary & Block Ranking
        p1 = plt.figure(figsize=(8.27, 11.69), dpi=140)
        p1.text(0.06, 0.955, "CLASSICAL RGB FACE MORPHING SCREENING REPORT", fontsize=12.5, fontweight="bold")
        p1.text(
            0.06,
            0.935,
            f"File: {meta['filename']} | {meta['width']}x{meta['height']} {meta['format']} 8-bit RGB | SHA-256: {meta['sha256'][:20]}...",
            fontsize=8.2,
            family="monospace",
        )
        p1.text(
            0.06,
            0.88,
            f"Screening Score: {rule_res['overall_score']:.2f}/100 (Threshold={rule_res['threshold_used']:.1f}) — {rule_res['flag_label']}\n"
            f"Flagged Blocks: {rule_res['flagged_block_count']} / {len(rule_res['block_rankings'])}  |  "
            f"Core LapVarN: {rule_res['core_metrics']['core_lap_var_norm']:.4f}  |  "
            f"Ghost: {rule_res['core_metrics']['core_ghost_ratio']:.4f}  |  "
            f"Blur Decay: {rule_res['core_metrics']['core_blur_decay']*100:.1f}%",
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#F1F5F9", edgecolor="#64748B"),
        )
        ax1 = p1.add_axes([0.05, 0.49, 0.90, 0.36])
        ax1.imshow(arr_rank)
        ax1.axis("off")

        top_lines = ["Top Ranked Blocks & Supporting Measurements:"]
        for b in rule_res["block_rankings"][:8]:
            top_lines.append(
                f"#{b['rank']:>2} {b['label']} ({b['suspicion_score']:5.1f}) [{'FLAG' if b['flagged'] else 'OK  '}] "
                f"LapN={b['norm_lap_var']:.3f} Flat={b['flat_pixel_ratio']*100:4.1f}% "
                f"LBP_H={b['lbp_entropy_59']:.2f} Occ={b['hist_occupied_frac']:.2f} | {b['supporting_reason'][:45]}"
            )
        p1.text(0.06, 0.17, "\n".join(top_lines), fontsize=7.2, family="monospace")
        p1.text(
            0.06,
            0.06,
            rule_res["notice"],
            fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#FEF3C7", edgecolor="#D97706"),
        )
        pdf.savefig(p1)
        plt.close(p1)

        # Page 2: Before/After Preprocessing
        p2 = plt.figure(figsize=(8.27, 11.69), dpi=140)
        p2.text(0.06, 0.94, "Page 2: Input Validation & RGB Colour Preprocessing", fontsize=12, fontweight="bold")
        ax2 = p2.add_axes([0.04, 0.28, 0.92, 0.62])
        ax2.imshow(arr_prep)
        ax2.axis("off")
        p2.text(
            0.06,
            0.14,
            "All operations maintain 8-bit 3-channel RGB without grayscale conversion.\n"
            "Measurements run on unmodified raw cropped RGB pixels so filtering never hides artifacts.",
            fontsize=8.5,
        )
        pdf.savefig(p2)
        plt.close(p2)

        # Page 3: RGB Histograms & LBP Texture
        p3 = plt.figure(figsize=(8.27, 11.69), dpi=140)
        p3.text(0.06, 0.94, "Page 3: Whole-Face & Block RGB Histograms + Per-Channel LBP Texture", fontsize=12, fontweight="bold")
        ax3a = p3.add_axes([0.04, 0.56, 0.92, 0.34])
        ax3a.imshow(arr_hist)
        ax3a.axis("off")
        ax3b = p3.add_axes([0.04, 0.10, 0.92, 0.42])
        ax3b.imshow(arr_lbp)
        ax3b.axis("off")
        pdf.savefig(p3)
        plt.close(p3)

        # Page 4: Formulas & Sensitivity Notes
        import textwrap

        p4 = plt.figure(figsize=(8.27, 11.69), dpi=140)
        p4.text(0.06, 0.94, "Page 4: Documented Formulas & Environmental Sensitivity", fontsize=12, fontweight="bold")
        wrapped_notes = "\n".join(
            textwrap.fill(f"- {k.upper()}: {v}", width=88, subsequent_indent="  ")
            for k, v in SENSITIVITY_NOTES.items()
        )
        math_text = (
            "DOCUMENTED MATHEMATICAL FORMULAS:\n\n"
            "1. Occupied-Bin Fraction (per channel c in {R,G,B} and block b):\n"
            "   OccFrac(b,c) = |{k in [0..255] : H(b,c,k) > 0}| / 256\n\n"
            "2. Shannon Entropy (per block and channel):\n"
            "   Entropy(b,c) = -Sum_{p(k)>0} p(k) * log2(p(k))\n\n"
            "3. Manual 3x3 LBP (computed independently on R, G, B channels — NO grayscale):\n"
            "   LBP_c(x,y) = Sum_{p=0..7} s(I_c(x_p,y_p) - I_c(x,y)) * 2^p, s(u)=1 if u>=0 else 0\n\n"
            "4. RGB Smoothness & Edge-Doubling Indicators (per block across R,G,B):\n"
            "   - Normalized RGB Laplacian Variance = mean_{R,G,B} Var(Laplacian(I_b,c)) / Var_core\n"
            "   - 3x3 Median Micro-Residual = mean_{R,G,B} |I_b,c - Median3(I_b,c)| / Std_core\n"
            "   - Multi-Scale Edge Sharpness = mean(|Grad_3x3|) / mean(|Grad_blur7|)\n"
            "   - Ghost Ratio (Edge Doubling) = ZC_density(Laplacian) * Std_core / mean(|Grad|)\n"
            "   - Local Intensity Variance (9x9 box filter): Var_local = E[I^2] - E[I]^2\n\n"
            "5. Block & Facial-Interior Suspicion Score (0-100):\n"
            "   S_b = 100*(0.32*SmoothDecay + 0.20*Flatness + 0.18*LBP + 0.12*Hist + 0.18*EdgeDoubling)\n"
            "   Image Score = 0.42*FacialBlockMean + 0.25*InnerPeak + 0.33*CoreGlobalIndicator\n\n"
            "SENSITIVITY LIMITATIONS:\n"
            + wrapped_notes
        )
        p4.text(0.06, 0.08, math_text, fontsize=7.6, family="monospace")
        pdf.savefig(p4)
        plt.close(p4)

    return pdf_path


# ============================================================
# EVALUATION DISCIPLINE: LABELLED DATASET DEV / EVAL SPLIT
# ============================================================

def _collect_labelled_images(dataset_dir: Path) -> tuple[list[Path], list[Path]]:
    exts = {".jpg", ".jpeg", ".png"}
    gen_dir = dataset_dir / "genuine"
    mor_dir = dataset_dir / "morphed"
    if not gen_dir.exists() or not mor_dir.exists():
        raise FileNotFoundError(
            f"Dataset folder '{dataset_dir}' must contain 'genuine/' and 'morphed/' subdirectories."
        )
    gen_files = sorted([p for p in gen_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])
    mor_files = sorted([p for p in mor_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])
    return gen_files, mor_files


def _compute_metrics_at_threshold(
    records: list[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for r in records:
        pred_morph = r["score"] >= threshold
        is_morph = r["label"] == "morphed"
        if is_morph and pred_morph:
            tp += 1
        elif is_morph and not pred_morph:
            fn += 1
        elif not is_morph and pred_morph:
            fp += 1
        else:
            tn += 1

    total_genuine = tn + fp
    total_morphed = tp + fn
    far = float(fp / total_genuine) if total_genuine > 0 else 0.0
    miss_rate = float(fn / total_morphed) if total_morphed > 0 else 0.0
    return {
        "threshold": round(float(threshold), 3),
        "far": round(far, 4),
        "miss_rate": round(miss_rate, 4),
        "balanced_error": round(0.5 * (far + miss_rate), 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "total_genuine": total_genuine,
        "total_morphed": total_morphed,
    }


def evaluate_labelled_dataset(
    dataset_dir: str | Path,
    dev_ratio: float = 0.5,
    seed: int = 42,
) -> dict[str, Any]:
    """Load genuine/morphed dataset, split dev/eval, tune threshold ONLY on dev, evaluate unchanged on eval."""
    root = Path(dataset_dir)
    gen_files, mor_files = _collect_labelled_images(root)
    if len(gen_files) < 2 or len(mor_files) < 2:
        raise ValueError(
            f"Need at least 2 images in both genuine/ (found {len(gen_files)}) and "
            f"morphed/ (found {len(mor_files)}) to perform a dev/eval split."
        )

    rng = np.random.default_rng(seed)

    def _split_paths(paths: list[Path]) -> tuple[list[Path], list[Path]]:
        idx = rng.permutation(len(paths))
        n_dev = max(1, min(len(paths) - 1, int(round(len(paths) * dev_ratio))))
        return [paths[i] for i in idx[:n_dev]], [paths[i] for i in idx[n_dev:]]

    gen_dev, gen_eval = _split_paths(gen_files)
    mor_dev, mor_eval = _split_paths(mor_files)

    def _score_subset(paths: list[Path], label: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in paths:
            rgb, meta = validate_and_load_path(p)
            res = run_complete_pipeline(rgb, meta, threshold=DEFAULT_SCREENING_THRESHOLD)
            cm = res["rules"]["core_metrics"]
            out.append(
                {
                    "filename": p.name,
                    "label": label,
                    "score": res["rules"]["overall_score"],
                    "face_source": res["preprocessing"]["selected_box"].source,
                    "indicators": {
                        "core_lap_var_norm": cm["core_lap_var_norm"],
                        "core_med3_res": cm["core_med3_res"],
                        "core_ms_edge_sharpness": cm["core_ms_edge_sharpness"],
                        "core_ghost_ratio": cm["core_ghost_ratio"],
                        "lbp_entropy_59": res["lbp"]["summary"]["whole_mean_entropy_59"],
                        "hist_occupied_frac": res["histogram"]["summary"]["block_mean_occupied_fraction"],
                    },
                }
            )
        return out

    dev_records = _score_subset(gen_dev, "genuine") + _score_subset(mor_dev, "morphed")
    eval_records = _score_subset(gen_eval, "genuine") + _score_subset(mor_eval, "morphed")

    def _summarize_group(records: list[dict[str, Any]], label: str) -> dict[str, Any]:
        grp = [r for r in records if r["label"] == label]
        scores = np.array([r["score"] for r in grp], dtype=np.float64)
        ind_keys = list(grp[0]["indicators"].keys()) if grp else []
        ind_stats = {}
        for k in ind_keys:
            vals = np.array([r["indicators"][k] for r in grp], dtype=np.float64)
            ind_stats[k] = {
                "mean": round(float(np.mean(vals)), 5),
                "std": round(float(np.std(vals)), 5),
            }
        return {
            "count": len(grp),
            "mean_score": round(float(np.mean(scores)), 3) if len(scores) else 0.0,
            "std_score": round(float(np.std(scores)), 3) if len(scores) else 0.0,
            "min_score": round(float(np.min(scores)), 3) if len(scores) else 0.0,
            "max_score": round(float(np.max(scores)), 3) if len(scores) else 0.0,
            "indicators": ind_stats,
        }

    # Tune threshold strictly on Development subset ONLY (1D minimum balanced-error sweep; ZERO ML)
    dev_scores = sorted(set(r["score"] for r in dev_records))
    candidates = [dev_scores[0] - 0.5]
    for i in range(len(dev_scores) - 1):
        candidates.append(0.5 * (dev_scores[i] + dev_scores[i + 1]))
    candidates.append(dev_scores[-1] + 0.5)

    best_tau = candidates[0]
    best_obj = float("inf")
    best_dev_metrics: dict[str, Any] = {}
    for tau in candidates:
        m = _compute_metrics_at_threshold(dev_records, tau)
        # Minimize balanced error (FAR + Miss Rate)/2; tie-break toward smaller gap |FAR - Miss|
        obj = m["balanced_error"] + 0.001 * abs(m["far"] - m["miss_rate"])
        if obj < best_obj:
            best_obj = obj
            best_tau = tau
            best_dev_metrics = m

    # Evaluate frozen threshold UNCHANGED on Evaluation subset, alongside uncalibrated default baseline
    eval_metrics = _compute_metrics_at_threshold(eval_records, best_tau)
    default_eval_metrics = _compute_metrics_at_threshold(eval_records, DEFAULT_SCREENING_THRESHOLD)

    return {
        "dataset_dir": str(root.resolve()),
        "dev_ratio": dev_ratio,
        "seed": seed,
        "calibration_method": (
            "Non-ML 1D balanced-error threshold sweep + closed-form sample mean/std "
            "genuine baseline strictly on Dev split"
        ),
        "tuned_threshold": round(float(best_tau), 3),
        "counts": {
            "total": len(gen_files) + len(mor_files),
            "genuine": len(gen_files),
            "morphed": len(mor_files),
            "dev": len(dev_records),
            "eval": len(eval_records),
        },
        "genuine_baseline": _summarize_group(dev_records, "genuine"),
        "morphed_dev_stats": _summarize_group(dev_records, "morphed"),
        "dev": best_dev_metrics,
        "eval": eval_metrics,
        "default_threshold_eval": default_eval_metrics,
        "dev_records": dev_records,
        "eval_records": eval_records,
        "sensitivity_notes": SENSITIVITY_NOTES,
    }


def save_calibration_profile(
    eval_result: dict[str, Any],
    output_path: str | Path | None = None,
) -> Path:
    """Persist a non-ML threshold calibration profile derived solely from Dev statistics."""
    reports_dir = Path(__file__).resolve().parent.parent / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(output_path) if output_path is not None else reports_dir / "calibration_profile.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "calibrated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_dir": eval_result["dataset_dir"],
        "method": eval_result["calibration_method"],
        "tuned_threshold": float(eval_result["tuned_threshold"]),
        "counts": eval_result["counts"],
        "genuine_baseline": eval_result["genuine_baseline"],
        "dev_metrics": eval_result["dev"],
        "eval_metrics": eval_result["eval"],
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def load_calibration_profile(profile_path: str | Path) -> dict[str, Any]:
    """Load and validate a saved non-ML threshold calibration JSON profile."""
    path = Path(profile_path)
    if not path.is_file():
        raise FileNotFoundError(f"Calibration profile not found: '{path}'")
    data = json.loads(path.read_text(encoding="utf-8"))
    if "tuned_threshold" not in data:
        raise ValueError(f"Invalid calibration profile '{path}': missing 'tuned_threshold'.")
    return data
