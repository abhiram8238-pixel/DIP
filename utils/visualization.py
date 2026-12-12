"""Publication-grade Matplotlib visualizations for UI and PDF forensic reporting."""

from __future__ import annotations

from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _palette(theme: str = "dark") -> dict[str, str]:
    if theme == "light":
        return {
            "fig_bg": "#FFFFFF",
            "ax_bg": "#F8FAFC",
            "text": "#0F172A",
            "muted": "#475569",
            "grid": "#CBD5E1",
            "accent": "#0284C7",
            "accent2": "#2563EB",
            "warn": "#D97706",
            "danger": "#DC2626",
            "ok": "#059669",
        }
    return {
        "fig_bg": "#0B1222",
        "ax_bg": "#111A2E",
        "text": "#E2E8F0",
        "muted": "#94A3B8",
        "grid": "#1E293B",
        "accent": "#00D4FF",
        "accent2": "#3B82F6",
        "warn": "#F59E0B",
        "danger": "#EF4444",
        "ok": "#10B981",
    }


def _style_axis(ax: plt.Axes, pal: dict[str, str], show_grid: bool = True) -> None:
    ax.set_facecolor(pal["ax_bg"])
    ax.tick_params(colors=pal["muted"], labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(pal["grid"])
    if show_grid:
        ax.grid(True, color=pal["grid"], linestyle="--", linewidth=0.6, alpha=0.7)


def plot_preprocessing_grid(preproc: dict[str, Any], theme: str = "dark") -> plt.Figure:
    """Create 2x3 before-and-after preprocessing comparison grid."""
    pal = _palette(theme)
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.2), dpi=140)
    fig.patch.set_facecolor(pal["fig_bg"])

    cmp_data = preproc["comparisons"]
    panels = [
        (preproc["resized_rgb"], "1. Resized Original (RGB)", False, None),
        (preproc["grayscale"], "2. Luminance Grayscale", True, None),
        (
            preproc["clahe_rgb"],
            f"3. CLAHE Contrast Eq (PSNR {cmp_data['clahe_vs_raw']['psnr_db']} dB)",
            False,
            None,
        ),
        (
            preproc["gaussian_rgb"],
            f"4. Gaussian Low-Pass (PSNR {cmp_data['gaussian_vs_raw']['psnr_db']} dB)",
            False,
            None,
        ),
        (
            preproc["median_rgb"],
            f"5. Median Filter (PSNR {cmp_data['median_vs_raw']['psnr_db']} dB)",
            False,
            None,
        ),
        (
            preproc["noise_residual_vis"],
            f"6. Noise Residual x4 (MAE {preproc['noise_residual_mean']:.2f})",
            False,
            None,
        ),
    ]

    for ax, (img, title, is_gray, _) in zip(axes.ravel(), panels):
        ax.imshow(img, cmap="gray" if is_gray else None)
        ax.set_title(title, color=pal["text"], fontsize=9.5, fontweight="bold", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(pal["grid"])

    fig.suptitle(
        "Spatial Preprocessing Stage — Before & After Filtering Comparisons",
        color=pal["text"],
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def plot_rgb_analysis(rgb_res: dict[str, Any], theme: str = "dark") -> plt.Figure:
    """Plot RGB probability density histograms and cross-region Chi-Square distances."""
    pal = _palette(theme)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.5, 4.3), dpi=140, gridspec_kw={"width_ratios": [1.55, 1.0]}
    )
    fig.patch.set_facecolor(pal["fig_bg"])

    bins = np.arange(256)
    norm_hists = rgb_res["histograms"]["normalized"]
    colors = {"Red": "#EF4444", "Green": "#10B981", "Blue": "#3B82F6"}

    _style_axis(ax1, pal)
    for cname in ("Red", "Green", "Blue"):
        stats = rgb_res["channel_stats"][cname]
        lbl = f"{cname} (mu={stats['mean']:.1f}, sigma={stats['std']:.1f})"
        ax1.plot(bins, norm_hists[cname], color=colors[cname], linewidth=1.6, label=lbl)
        ax1.fill_between(bins, norm_hists[cname], color=colors[cname], alpha=0.14)

    ax1.set_xlim(0, 255)
    ax1.set_xlabel("Pixel Intensity (0-255)", color=pal["text"], fontsize=9)
    ax1.set_ylabel("Normalized Probability Density", color=pal["text"], fontsize=9)
    ax1.set_title("RGB Channel Intensity Distributions", color=pal["text"], fontsize=10, fontweight="bold")
    leg = ax1.legend(loc="upper right", fontsize=8, facecolor=pal["fig_bg"], edgecolor=pal["grid"])
    for txt in leg.get_texts():
        txt.set_color(pal["text"])

    _style_axis(ax2, pal)
    reg_cmp = rgb_res["region_comparisons"]
    pair_labels = ["Left vs Right", "Upper vs Lower", "Core vs Boundary"]
    pair_keys = ["left_vs_right", "upper_vs_lower", "core_vs_boundary"]
    chi_vals = [reg_cmp[k]["mean_chi_square"] for k in pair_keys]
    bhatt_vals = [reg_cmp[k]["mean_bhattacharyya"] for k in pair_keys]

    x = np.arange(len(pair_labels))
    w = 0.36
    ax2.bar(x - w / 2, chi_vals, width=w, color=pal["accent"], label="Chi-Square")
    ax2.bar(x + w / 2, bhatt_vals, width=w, color=pal["warn"], label="Bhattacharyya")
    ax2.set_xticks(x)
    ax2.set_xticklabels(pair_labels, color=pal["text"], fontsize=8.5)
    ax2.set_ylabel("Histogram Divergence", color=pal["text"], fontsize=9)
    ax2.set_title("Cross-Region RGB Histogram Differences", color=pal["text"], fontsize=10, fontweight="bold")
    leg2 = ax2.legend(loc="upper left", fontsize=8, facecolor=pal["fig_bg"], edgecolor=pal["grid"])
    for txt in leg2.get_texts():
        txt.set_color(pal["text"])

    fig.tight_layout()
    return fig




def plot_texture_analysis(
    face_gray: np.ndarray,
    texture_res: dict[str, Any],
    theme: str = "dark",
) -> plt.Figure:
    """Plot grayscale input, 8-neighbor LBP map, active texture map, and 59-bin histogram."""
    pal = _palette(theme)
    fig = plt.figure(figsize=(11.5, 6.2), dpi=140)
    fig.patch.set_facecolor(pal["fig_bg"])
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0])

    ax_gray = fig.add_subplot(gs[0, 0])
    ax_lbp = fig.add_subplot(gs[0, 1])
    ax_den = fig.add_subplot(gs[0, 2])
    ax_hist = fig.add_subplot(gs[1, :])

    for ax, img, title, cmap in [
        (ax_gray, face_gray, "Normalized Face Grayscale", "gray"),
        (ax_lbp, texture_res["lbp_color_vis"], "LBP (P=8, R=1) Pattern Map", None),
        (ax_den, texture_res["density_color_vis"], "Active Micro-Texture Density", None),
    ]:
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, color=pal["text"], fontsize=9.5, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(pal["grid"])

    _style_axis(ax_hist, pal)
    hist_59 = texture_res["stats"]["hist_59"]
    bins_59 = np.arange(59)
    bar_colors = [pal["accent"] if i < 58 else pal["danger"] for i in bins_59]
    ax_hist.bar(bins_59, hist_59, color=bar_colors, width=0.82, alpha=0.9)
    ax_hist.set_xlim(-0.8, 58.8)
    ax_hist.set_xlabel(
        "Uniform LBP Pattern Bin (0-57: Uniform Patterns | 58: Non-Uniform)",
        color=pal["text"],
        fontsize=8.5,
    )
    ax_hist.set_ylabel("Probability", color=pal["text"], fontsize=8.5)
    st = texture_res["stats"]
    ax_hist.set_title(
        f"59-Bin Uniform LBP Histogram  |  Entropy: {st['entropy_59']:.3f} bits  |  "
        f"Uniform Ratio: {st['uniform_ratio']*100:.1f}%  |  Extrema (0/255): {st['flat_extrema_ratio']*100:.1f}%",
        color=pal["text"],
        fontsize=9.5,
        fontweight="bold",
    )

    fig.tight_layout()
    return fig




def plot_smoothness_analysis(
    face_gray: np.ndarray,
    smoothness_res: dict[str, Any],
    theme: str = "dark",
) -> plt.Figure:
    """Plot smoothness anomaly map, Laplacian energy, local variance, and block matrix."""
    pal = _palette(theme)
    fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.6), dpi=140)
    fig.patch.set_facecolor(pal["fig_bg"])

    log_var = np.log1p(smoothness_res["local_variance_map"])
    panels = [
        (smoothness_res["smoothness_vis"], "Over-Smoothness Anomaly Map", None),
        (smoothness_res["laplacian_vis"], "Laplacian Energy |L(I)|", None),
        (log_var, "Local Variance log(1 + Var)", "viridis"),
        (smoothness_res["block_laplacian_variance"], "6x6 Core Laplacian Var Grid", "plasma"),
    ]

    for idx, (ax, (data, title, cmap)) in enumerate(zip(axes, panels)):
        im = ax.imshow(data, cmap=cmap)
        ax.set_title(title, color=pal["text"], fontsize=9, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(pal["grid"])
        if idx == 3:
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(colors=pal["muted"], labelsize=7)

    fig.tight_layout()
    return fig




def plot_edge_analysis(edge_res: dict[str, Any], theme: str = "dark") -> plt.Figure:
    """Plot Sobel gradient, Canny seam overlay, and Laplacian zero-crossings."""
    pal = _palette(theme)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), dpi=140)
    fig.patch.set_facecolor(pal["fig_bg"])

    m = edge_res["metrics"]
    panels = [
        (edge_res["sobel_vis"], f"Sobel Gradient (mean={m['sobel_mean_magnitude']:.2f})", None),
        (
            edge_res["canny_overlay_rgb"],
            f"Canny Edges (Cyan=Full, Amber=Boundary Ring)",
            None,
        ),
        (
            edge_res["zero_crossings"],
            f"Laplacian Zero-Crossings (Core={m['interior_zero_crossing_density']:.3f})",
            "gray",
        ),
    ]

    for ax, (img, title, cmap) in zip(axes, panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, color=pal["text"], fontsize=9, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(pal["grid"])

    fig.tight_layout()
    return fig




def plot_regional_analysis(region_res: dict[str, Any], theme: str = "dark") -> plt.Figure:
    """Plot color-coded 8-region overlay alongside regional LBP/smoothness comparison bars."""
    pal = _palette(theme)
    fig, (ax_img, ax_bar) = plt.subplots(
        1, 2, figsize=(11.8, 4.6), dpi=140, gridspec_kw={"width_ratios": [1.0, 1.45]}
    )
    fig.patch.set_facecolor(pal["fig_bg"])

    ax_img.imshow(region_res["overlay_rgb"])
    ax_img.set_title(
        "8-Region Forensic Status Overlay\n(Green=OK, Amber=Watch, Red=Flagged)",
        color=pal["text"],
        fontsize=8.8,
        fontweight="bold",
    )
    ax_img.set_xticks([])
    ax_img.set_yticks([])
    for spine in ax_img.spines.values():
        spine.set_color(pal["grid"])

    _style_axis(ax_bar, pal)
    regs = region_res["regions"]
    keys = list(regs.keys())
    labels = [k.replace("_", " ").title() for k in keys]
    entropies = [regs[k]["lbp_entropy_59"] for k in keys]
    flat_pcts = [regs[k]["flat_pixel_ratio"] * 5.0 for k in keys]  # Scaled to 0-5 axis
    dev_scores = [regs[k]["deviation_score"] * 5.0 for k in keys]

    y = np.arange(len(keys))
    h = 0.26
    ax_bar.barh(y - h, entropies, height=h, color=pal["accent"], label="LBP Entropy (bits)")
    ax_bar.barh(y, flat_pcts, height=h, color=pal["warn"], label="Flat Ratio (x5)")
    ax_bar.barh(y + h, dev_scores, height=h, color=pal["danger"], label="Deviation Index (x5)")

    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels(labels, color=pal["text"], fontsize=8.5)
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("Metric Magnitude", color=pal["text"], fontsize=9)
    ax_bar.set_title("Per-Region Texture & Smoothness Indicators", color=pal["text"], fontsize=9.5, fontweight="bold")
    leg = ax_bar.legend(loc="lower right", fontsize=8, facecolor=pal["fig_bg"], edgecolor=pal["grid"])
    for txt in leg.get_texts():
        txt.set_color(pal["text"])

    fig.tight_layout()
    return fig




def plot_morphing_indicators(morph_res: dict[str, Any], theme: str = "dark") -> plt.Figure:
    """Plot weighted contribution vs maximum weight budget for each heuristic indicator."""
    pal = _palette(theme)
    fig, ax = plt.subplots(figsize=(10.5, 4.0), dpi=140)
    fig.patch.set_facecolor(pal["fig_bg"])
    _style_axis(ax, pal)

    inds = morph_res["indicators"]
    names = [item["name"] for item in inds]
    contribs = [item["weighted_contribution"] for item in inds]
    max_budgets = [item["weight"] * 100.0 for item in inds]

    y = np.arange(len(inds))
    ax.barh(y, max_budgets, height=0.56, color=pal["grid"], alpha=0.55, label="Weight Budget (%)")

    bar_colors = []
    for item in inds:
        ns = item["normalized_score"]
        if ns >= 0.60:
            bar_colors.append(pal["danger"])
        elif ns >= 0.35:
            bar_colors.append(pal["warn"])
        else:
            bar_colors.append(pal["ok"])

    ax.barh(y, contribs, height=0.56, color=bar_colors, alpha=0.92, label="Measured Contribution")
    for idx, (c, m) in enumerate(zip(contribs, max_budgets)):
        ax.text(
            max(c, m) + 0.5,
            idx,
            f"{c:.1f} / {m:.0f} pts",
            va="center",
            color=pal["text"],
            fontsize=8.5,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(names, color=pal["text"], fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(0, max(max_budgets) + 7.5)
    ax.set_xlabel("Heuristic Score Contribution (Points out of 100)", color=pal["text"], fontsize=9)
    ax.set_title(
        f"Explainable Heuristic Breakdown — Total Score: {morph_res['suspicion_score']:.1f}/100 "
        f"({morph_res['risk_tier']})",
        color=pal["text"],
        fontsize=10,
        fontweight="bold",
    )
    leg = ax.legend(loc="lower right", fontsize=8, facecolor=pal["fig_bg"], edgecolor=pal["grid"])
    for txt in leg.get_texts():
        txt.set_color(pal["text"])

    fig.tight_layout()
    return fig


def plot_regional_rgb_spread(region_res: dict[str, Any], theme: str = "dark") -> plt.Figure:
    """Plot per-region R/G/B mean intensities and channel standard deviations."""
    pal = _palette(theme)
    fig, (ax_mean, ax_std) = plt.subplots(1, 2, figsize=(11.5, 3.8), dpi=140)
    fig.patch.set_facecolor(pal["fig_bg"])

    regs = region_res["regions"]
    keys = list(regs.keys())
    labels = [k.replace("_", " ").title() for k in keys]
    x = np.arange(len(keys))
    w = 0.25
    colors = {"Red": "#EF4444", "Green": "#10B981", "Blue": "#3B82F6"}

    _style_axis(ax_mean, pal)
    _style_axis(ax_std, pal)
    max_mean, max_std = 1.0, 1.0
    for offset, cname in ((-w, "Red"), (0.0, "Green"), (w, "Blue")):
        means = [regs[k]["rgb_means"][cname] for k in keys]
        stds = [regs[k]["rgb_stds"][cname] for k in keys]
        max_mean = max(max_mean, max(means))
        max_std = max(max_std, max(stds))
        ax_mean.bar(x + offset, means, width=w, color=colors[cname], alpha=0.88, label=cname)
        ax_std.bar(x + offset, stds, width=w, color=colors[cname], alpha=0.88, label=cname)

    ax_mean.set_ylim(0, max_mean * 1.24)
    ax_std.set_ylim(0, max_std * 1.24)

    for ax, ylabel, title in (
        (ax_mean, "Mean Intensity (0-255)", "Per-Region RGB Mean Intensity"),
        (ax_std, "Channel Std Dev (sigma)", "Per-Region RGB Dispersion (Std Dev)"),
    ):
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right", color=pal["text"], fontsize=8)
        ax.set_ylabel(ylabel, color=pal["text"], fontsize=8.5)
        ax.set_title(title, color=pal["text"], fontsize=9.5, fontweight="bold")
        leg = ax.legend(loc="upper right", fontsize=7.5, facecolor=pal["fig_bg"], edgecolor=pal["grid"])
        for txt in leg.get_texts():
            txt.set_color(pal["text"])

    fig.tight_layout()
    return fig


