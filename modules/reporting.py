"""Module 10: High-Resolution Multi-Page Forensic PDF Report Generator & History Store."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt

from utils.visualization import (
    plot_edge_analysis,
    plot_morphing_indicators,
    plot_preprocessing_grid,
    plot_regional_analysis,
    plot_rgb_analysis,
    plot_smoothness_analysis,
    plot_texture_analysis,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
HISTORY_FILE = REPORTS_DIR / "history.json"


def _ensure_reports_dir() -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    return REPORTS_DIR


def load_analysis_history() -> list[dict[str, Any]]:
    """Load saved forensic analysis summaries from reports/history.json."""
    _ensure_reports_dir()
    if not HISTORY_FILE.exists():
        return []
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def append_analysis_history(entry: dict[str, Any]) -> None:
    """Append a structured summary record to reports/history.json."""
    history = load_analysis_history()
    history.insert(0, entry)
    history = history[:50]  # Retain most recent 50 runs
    _ensure_reports_dir()
    HISTORY_FILE.write_text(json.dumps(history, indent=2), encoding="utf-8")


def _wrap_text(text: str, width: int = 96) -> str:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        if len(cur) + len(w) + 1 <= width:
            cur = f"{cur} {w}".strip()
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return "\n".join(lines)


def _new_pdf_page(title: str, subtitle: str, page_num: int) -> plt.Figure:
    fig = plt.figure(figsize=(8.27, 11.69), dpi=150)  # A4 Portrait
    fig.patch.set_facecolor("#FFFFFF")
    fig.text(
        0.06,
        0.962,
        "DIP FACE MORPHING FORENSICS REPORT",
        fontsize=8.5,
        fontweight="bold",
        color="#0284C7",
    )
    fig.text(0.06, 0.942, title, fontsize=15, fontweight="bold", color="#0F172A")
    fig.text(0.06, 0.925, subtitle, fontsize=9, color="#475569")
    fig.text(
        0.06,
        0.022,
        f"Classical Pixel-Level Digital Image Processing Pipeline (No AI/ML/DL)  |  Page {page_num} of 5",
        fontsize=7.5,
        color="#64748B",
    )
    return fig


def generate_pdf_report(
    analysis_result: dict[str, Any],
    output_path: str | Path | None = None,
) -> Path:
    """Generate a 5-page visual & mathematical forensic PDF report via Matplotlib PdfPages."""
    _ensure_reports_dir()
    meta = analysis_result["metadata"]
    morph = analysis_result["morphing"]
    preproc = analysis_result["preprocessing"]
    rgb_res = analysis_result["rgb"]
    tex_res = analysis_result["texture"]
    smo_res = analysis_result["smoothness"]
    edg_res = analysis_result["edge"]
    reg_res = analysis_result["region"]

    timestamp_str = analysis_result.get("timestamp") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    safe_stem = Path(meta["filename"]).stem.replace(" ", "_")[:32]
    report_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if output_path is None:
        pdf_path = REPORTS_DIR / f"forensic_report_{safe_stem}_{report_stamp}.pdf"
    else:
        pdf_path = Path(output_path)
        pdf_path.parent.mkdir(parents=True, exist_ok=True)

    # Pre-render light-theme figure snapshots to embed cleanly onto A4 PDF pages
    def _fig_to_rgb_array(fig_obj: plt.Figure) -> Any:
        fig_obj.canvas.draw()
        buf = fig_obj.canvas.buffer_rgba()
        import numpy as np
        arr = np.asarray(buf)[:, :, :3].copy()
        plt.close(fig_obj)
        return arr

    img_preproc = _fig_to_rgb_array(plot_preprocessing_grid(preproc, theme="light"))
    img_rgb = _fig_to_rgb_array(plot_rgb_analysis(rgb_res, theme="light"))
    img_tex = _fig_to_rgb_array(
        plot_texture_analysis(analysis_result["face_gray"], tex_res, theme="light")
    )
    img_smo = _fig_to_rgb_array(
        plot_smoothness_analysis(analysis_result["face_gray"], smo_res, theme="light")
    )
    img_edg = _fig_to_rgb_array(plot_edge_analysis(edg_res, theme="light"))
    img_reg = _fig_to_rgb_array(plot_regional_analysis(reg_res, theme="light"))
    img_ind = _fig_to_rgb_array(plot_morphing_indicators(morph, theme="light"))

    with PdfPages(pdf_path) as pdf:
        # ---------------- PAGE 1: EXECUTIVE ASSESSMENT ----------------
        p1 = _new_pdf_page(
            "1. Executive Heuristic Assessment & Evidence Summary",
            f"Sample: {meta['filename']}  |  Generated: {timestamp_str}",
            1,
        )

        # Metadata box
        meta_lines = (
            f"Filename: {meta['filename']}   |   Format: {meta['format']} ({meta['bit_depth']}-bit RGB)\n"
            f"Dimensions: {meta['width']} x {meta['height']} px   |   Size: {meta['file_size_kb']} KB\n"
            f"SHA-256: {meta['sha256']}\n"
            f"Face Localization: {analysis_result['selected_face_source']}   |   "
            f"Faces Detected: {len(analysis_result['candidates'])}"
        )
        p1.text(
            0.06,
            0.845,
            meta_lines,
            fontsize=8.3,
            family="monospace",
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.55", facecolor="#F1F5F9", edgecolor="#CBD5E1"),
        )

        # Suspicion score banner
        score_color = (
            "#059669"
            if morph["tier_code"] == "low"
            else ("#D97706" if morph["tier_code"] == "moderate" else "#DC2626")
        )
        score_block = (
            f"HEURISTIC SUSPICION SCORE: {morph['suspicion_score']:.2f} / 100.0  "
            f"[{morph['risk_tier'].upper()}]\n\n"
            f"{_wrap_text(morph['summary_statement'], 88)}"
        )
        p1.text(
            0.06,
            0.73,
            score_block,
            fontsize=9.2,
            fontweight="bold",
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#F8FAFC", edgecolor=score_color, linewidth=1.8),
        )

        # Indicator breakdown plot
        ax_ind = p1.add_axes([0.05, 0.36, 0.90, 0.33])
        ax_ind.imshow(img_ind)
        ax_ind.axis("off")

        # Indicator details & disclaimer
        ind_text_lines = ["Individual Rule-Based Indicator Measurements:"]
        for item in morph["indicators"]:
            ind_text_lines.append(
                f"• {item['name']} (w={item['weight']:.2f}): "
                f"{item['weighted_contribution']:.2f} pts — {_wrap_text(item['explanation'], 86)}"
            )
        p1.text(0.06, 0.145, "\n".join(ind_text_lines), fontsize=7.2, color="#1E293B", va="bottom")

        p1.text(
            0.06,
            0.058,
            _wrap_text(morph["disclaimer"], 104),
            fontsize=7.6,
            color="#92400E",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#FEF3C7", edgecolor="#F59E0B"),
        )
        pdf.savefig(p1)
        plt.close(p1)

        # ---------------- PAGE 2: DETECTION & PREPROCESSING ----------------
        p2 = _new_pdf_page(
            "2. Face Localization & Spatial Preprocessing Pipeline",
            "Haar Cascade Detection, Normalization (256x256), Filtering & Noise Residual Analysis",
            2,
        )
        ax_orig = p2.add_axes([0.06, 0.61, 0.42, 0.27])
        ax_orig.imshow(analysis_result["detection_vis"])
        ax_orig.set_title("Input Image + Haar Cascade Localization", fontsize=9.5, fontweight="bold")
        ax_orig.axis("off")

        ax_crop = p2.add_axes([0.53, 0.61, 0.40, 0.27])
        ax_crop.imshow(analysis_result["face_rgb"])
        ax_crop.set_title("Normalized 256x256 Facial Crop (Raw RGB)", fontsize=9.5, fontweight="bold")
        ax_crop.axis("off")

        ax_prep = p2.add_axes([0.05, 0.08, 0.90, 0.49])
        ax_prep.imshow(img_preproc)
        ax_prep.axis("off")
        pdf.savefig(p2)
        plt.close(p2)

        # ---------------- PAGE 3: RGB & LBP TEXTURE ----------------
        p3 = _new_pdf_page(
            "3. RGB Statistical Analysis & LBP Texture Forensics",
            "Channel Moments, Cross-Region Histogram Distances & 8-Neighbor Local Binary Patterns",
            3,
        )
        ax_rgb = p3.add_axes([0.05, 0.56, 0.90, 0.33])
        ax_rgb.imshow(img_rgb)
        ax_rgb.axis("off")

        # RGB summary strip
        cs = rgb_res["channel_stats"]
        rgb_line = (
            f"Red:   mu={cs['Red']['mean']:6.2f}, std={cs['Red']['std']:5.2f}, var={cs['Red']['variance']:7.1f}, H={cs['Red']['entropy_bits']:.2f} bits\n"
            f"Green: mu={cs['Green']['mean']:6.2f}, std={cs['Green']['std']:5.2f}, var={cs['Green']['variance']:7.1f}, H={cs['Green']['entropy_bits']:.2f} bits\n"
            f"Blue:  mu={cs['Blue']['mean']:6.2f}, std={cs['Blue']['std']:5.2f}, var={cs['Blue']['variance']:7.1f}, H={cs['Blue']['entropy_bits']:.2f} bits\n"
            f"Inter-Channel Corr: R-G={rgb_res['correlations']['R-G']:.3f}, "
            f"G-B={rgb_res['correlations']['G-B']:.3f}, R-B={rgb_res['correlations']['R-B']:.3f}"
        )
        p3.text(0.06, 0.495, rgb_line, fontsize=7.6, family="monospace", color="#0F172A")

        ax_tex = p3.add_axes([0.05, 0.05, 0.90, 0.42])
        ax_tex.imshow(img_tex)
        ax_tex.axis("off")
        pdf.savefig(p3)
        plt.close(p3)

        # ---------------- PAGE 4: SMOOTHNESS & EDGE ANALYSIS ----------------
        p4 = _new_pdf_page(
            "4. Surface Smoothness & Classical Edge Continuity Analysis",
            "Laplacian Variance, Local Variance, Gaussian Blur Decay, Sobel, Canny & Zero-Crossings",
            4,
        )
        ax_smo = p4.add_axes([0.05, 0.58, 0.90, 0.30])
        ax_smo.imshow(img_smo)
        ax_smo.axis("off")

        sm = smo_res["metrics"]
        smo_line = (
            f"Core LapVar: {sm['core_laplacian_variance']:.2f} (norm={sm['core_lap_var_normalized']:.4f})  |  "
            f"Blur Drop: {sm['blur_attenuation_ratio']*100:.1f}%  |  "
            f"Flat Ratio: {sm['flat_pixel_ratio']*100:.1f}%\n"
            f"LocalVar Mean: {sm['local_variance_mean']:.2f}  |  "
            f"Gradient Mean: {sm['gradient_mean']:.2f}  |  "
            f"Block LapVar CV: {sm['block_lap_var_cv']:.2f}"
        )
        p4.text(0.06, 0.525, smo_line, fontsize=7.6, family="monospace", color="#0F172A")

        ax_edg = p4.add_axes([0.05, 0.17, 0.90, 0.33])
        ax_edg.imshow(img_edg)
        ax_edg.axis("off")

        em = edg_res["metrics"]
        c_flags = " | ".join(edg_res.get("continuity_flags", []))
        edg_line = (
            f"Sobel Mean: {em['sobel_mean_magnitude']:.2f}  |  "
            f"Canny Density: {em['canny_fixed_density']*100:.2f}%  |  "
            f"Core Zero-Crossing Density: {em['interior_zero_crossing_density']:.4f}\n"
            f"Boundary/Interior Gradient Ratio: {em['boundary_transition_ratio']:.2f}x  |  "
            f"Mean Edge Component Length: {em['edge_continuity_mean_len']:.1f} px\n"
            f"Edge Continuity: {c_flags[:105]}"
        )
        p4.text(0.06, 0.102, edg_line, fontsize=7.4, family="monospace", color="#0F172A")
        pdf.savefig(p4)
        plt.close(p4)

        # ---------------- PAGE 5: REGIONAL & TECHNICAL EXPLANATION ----------------
        p5 = _new_pdf_page(
            "5. 8-Region Anatomical Comparison & Mathematical Rationale",
            "Independent Regional Statistics, Flagged Zones, and Classical DIP Formulas",
            5,
        )
        ax_reg = p5.add_axes([0.05, 0.55, 0.90, 0.35])
        ax_reg.imshow(img_reg)
        ax_reg.axis("off")

        # Region metrics table text
        header = (
            f"{'Region':<14} {'Status':<8} {'RGB Std':>8} {'LBP H59':>8} "
            f"{'LocVar':>9} {'LapVar':>9} {'Sobel':>8} {'DevIdx':>7}"
        )
        rows = [header, "-" * len(header)]
        for rinfo in reg_res["regions"].values():
            rows.append(
                f"{rinfo['region']:<14} {rinfo['status'].upper():<8} "
                f"{rinfo['mean_rgb_std']:>8.2f} {rinfo['lbp_entropy_59']:>8.3f} "
                f"{rinfo['local_variance_mean']:>9.2f} {rinfo['laplacian_variance']:>9.2f} "
                f"{rinfo['sobel_mean']:>8.2f} {rinfo['deviation_score']:>7.3f}"
            )
        p5.text(
            0.06,
            0.34,
            "\n".join(rows),
            fontsize=7.6,
            family="monospace",
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
        )

        rationale = (
            "MATHEMATICAL FOUNDATIONS:\n"
            "• Haar Cascades: Viola-Jones integral-image rectangular feature cascade (no neural face embeddings).\n"
            "• LBP(8,1): Sum_{p=0..7} s(g_p - g_c) * 2^p captures micro-skin transitions invariant to monotonic illumination.\n"
            "• Local Variance: Var(I) = E[I^2] - E[I]^2 via 9x9 box filter measures surface micro-contrast.\n"
            "• Laplacian Decay: Del^2 I = d^2I/dx^2 + d^2I/dy^2; normalized variance & Gaussian blur drop reveal low-pass blending.\n"
            "• Edge & Boundary Continuity: Sobel |grad I|, Canny hysteresis, and Laplacian zero-crossings detect interior smoothing vs perimeter seams."
        )
        p5.text(0.06, 0.08, rationale, fontsize=7.6, color="#334155")
        pdf.savefig(p5)
        plt.close(p5)

    return pdf_path
