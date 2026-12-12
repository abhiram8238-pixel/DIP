"""Forensic Pixel-Level Face Morphing Detection Workstation (Pure Classical DIP)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from modules.face_detection import (
    FaceCandidate,
    create_manual_candidate,
    detect_faces_haar,
    draw_face_detections,
)
from modules.morphing_analysis import FORENSIC_DISCLAIMER
from modules.pipeline import run_full_analysis_pipeline
from modules.preprocessing import PreprocessingConfig
from modules.reporting import (
    REPORTS_DIR,
    append_analysis_history,
    generate_pdf_report,
    load_analysis_history,
)
from utils.image_utils import ImageValidationError, load_image_from_bytes
from utils.visualization import (
    plot_edge_analysis,
    plot_morphing_indicators,
    plot_preprocessing_grid,
    plot_regional_analysis,
    plot_rgb_analysis,
    plot_smoothness_analysis,
    plot_texture_analysis,
)

PROJECT_ROOT = Path(__file__).resolve().parent
CSS_PATH = PROJECT_ROOT / "assets" / "styles" / "forensic.css"
SAMPLES_DIR = PROJECT_ROOT / "samples"

NAV_OPTIONS = [
    "Dashboard",
    "Analysis Workspace",
    "Results Dashboard",
    "Reports",
]

MODULE_CATALOG = [
    ("01 · Image Input & Validation", "Format verification (JPG/JPEG/PNG), EXIF normalization, SHA-256 fingerprint, webcam capture."),
    ("02 · Spatial Preprocessing", "Resizing, RGB/Grayscale conversion, CLAHE & histogram equalization, Gaussian, Median, Bilateral denoising."),
    ("03 · Haar Cascade Localization", "Viola-Jones frontalface_default & alt2 cascades, IoU NMS deduplication, manual ROI fallback."),
    ("04 · RGB Statistical Analysis", "Channel PDFs, mean, std, variance, skewness, kurtosis, Shannon entropy, cross-region Chi-Square."),
    ("05 · LBP Texture Forensics", "Vectorized 8-neighbor Local Binary Patterns (256-bin & 59-bin uniform), energy, entropy, texture maps."),
    ("06 · Smoothness Forensics", "Laplacian variance, 9x9 box local intensity variance, Gaussian blur-loss decay, gradient magnitude."),
    ("07 · 8-Region Anatomy", "Independent Forehead, Eyes, Nose, Cheeks, Mouth, Chin statistics + color-coded status overlays."),
    ("08 · Classical Edge & Seam Analysis", "Sobel gradient, adaptive Canny hysteresis, Laplacian zero-crossings, boundary transition ratios."),
    ("09 · Explainable Rule-Based Scoring", "Weighted deterministic heuristic indicators (100% transparent math, zero ML classifiers)."),
    ("10 · Multi-Page PDF Reporting", "5-page forensic A4 PDF report with figures, measurements, explanations, and analysis archive."),
]


def _inject_theme_css() -> None:
    if CSS_PATH.exists():
        st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "active_nav": "Dashboard",
        "loaded_bytes": None,
        "loaded_filename": None,
        "last_result": None,
        "recorded_signatures": set(),
        "last_pdf_path": None,
        "last_pdf_bytes": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _load_sample_into_state(sample_path: Path) -> None:
    if not sample_path.exists():
        st.error(f"Sample fixture not found: {sample_path}")
        return
    st.session_state["loaded_bytes"] = sample_path.read_bytes()
    st.session_state["loaded_filename"] = sample_path.name
    st.session_state["last_result"] = None
    st.session_state["last_pdf_path"] = None
    st.session_state["last_pdf_bytes"] = None
    st.session_state["active_nav"] = "Analysis Workspace"


def _record_history_once(result: dict[str, Any], pdf_path: str | None = None) -> None:
    meta = result["metadata"]
    morph = result["morphing"]
    sig = f"{meta['sha256']}:{result['selected_bbox']}:{result['selected_face_source']}"
    if sig in st.session_state["recorded_signatures"] and pdf_path is None:
        return
    st.session_state["recorded_signatures"].add(sig)
    append_analysis_history(
        {
            "timestamp": result["timestamp"],
            "filename": meta["filename"],
            "dimensions": f"{meta['width']}x{meta['height']}",
            "sha256": meta["sha256"],
            "face_source": result["selected_face_source"],
            "faces_detected": len(result["candidates"]),
            "suspicion_score": morph["suspicion_score"],
            "risk_tier": morph["risk_tier"],
            "tier_code": morph["tier_code"],
            "flagged_regions": morph["flagged_regions"],
            "pdf_path": pdf_path,
        }
    )


def _render_hero(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="forensic-hero">
          <div class="forensic-hero-eyebrow">{eyebrow}</div>
          <div class="forensic-hero-title">{title}</div>
          <p class="forensic-hero-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_section_header(title: str, tag: str) -> None:
    st.markdown(
        f"""
        <div class="section-header">
          <h3>{title}</h3>
          <span class="section-tag">{tag}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _tier_badge_html(tier_code: str, label: str) -> str:
    cls = {
        "low": "badge-low",
        "moderate": "badge-moderate",
        "elevated": "badge-elevated",
    }.get(tier_code, "badge-moderate")
    return f'<span class="badge-pill {cls}">{label}</span>'


def _render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.4rem 0 0.8rem 0;">
              <div style="font-family: ui-monospace, monospace; font-size: 0.72rem; letter-spacing: 0.14em; color: #00D4FF;">
                CLASSICAL DIP FORENSICS
              </div>
              <div style="font-size: 1.18rem; font-weight: 700; color: #F8FAFC; margin-top: 0.2rem;">
                PixelMorph Inspector
              </div>
              <div style="font-size: 0.78rem; color: #94A3B8; margin-top: 0.25rem;">
                Pure OpenCV · NumPy · Matplotlib · Pillow
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        current_idx = NAV_OPTIONS.index(st.session_state["active_nav"])
        nav = st.radio(
            "Workstation Navigation",
            NAV_OPTIONS,
            index=current_idx,
            label_visibility="collapsed",
        )
        if nav != st.session_state["active_nav"]:
            st.session_state["active_nav"] = nav
            st.rerun()

        st.markdown("---")
        st.markdown("**Quick Sample Fixtures**")
        c1, c2 = st.columns(2)
        if c1.button("Genuine", width="stretch", help="Load sample_genuine.png"):
            _load_sample_into_state(SAMPLES_DIR / "sample_genuine.png")
            st.rerun()
        if c2.button("Morphed Sim", width="stretch", help="Load sample_morphed_sim.png"):
            _load_sample_into_state(SAMPLES_DIR / "sample_morphed_sim.png")
            st.rerun()

        st.markdown("---")
        res = st.session_state.get("last_result")
        if res is not None:
            morph = res["morphing"]
            st.markdown("**Active Analysis**")
            st.markdown(
                f"""
                <div class="kpi-card" style="padding: 0.85rem 1rem;">
                  <div class="kpi-label">{res['metadata']['filename']}</div>
                  <div class="kpi-value">{morph['suspicion_score']:.1f} <span style="font-size:0.9rem;color:#94A3B8;">/ 100</span></div>
                  <div style="margin-top:0.45rem;">{_tier_badge_html(morph['tier_code'], morph['risk_tier'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("No image analyzed yet. Load a sample or upload a portrait in Analysis Workspace.")

        st.markdown("---")
        st.caption(
            "Zero AI / ML / DL Constraint Active: "
            "No neural networks, CNNs, or pretrained predictive classifiers are used."
        )
    return st.session_state["active_nav"]


def _render_dashboard() -> None:
    _render_hero(
        "DIGITAL IMAGE PROCESSING · FORENSIC WORKSTATION",
        "Face Morphing Detection Using Pixel-Level Digital Image Processing",
        "Explainable spatial-domain screening using Haar Cascade localization, RGB distribution moments, "
        "8-neighbor Local Binary Patterns (LBP), Laplacian & local-variance smoothness analysis, Sobel/Canny/Laplacian "
        "edge continuity, and 8-region anatomical consistency — strictly without AI/ML/DL.",
    )

    history = load_analysis_history()
    pdf_files = sorted(REPORTS_DIR.glob("*.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)
    res = st.session_state.get("last_result")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">Total Images Analyzed</div>
              <div class="kpi-value">{len(history)}</div>
              <div class="kpi-meta">Persisted in forensic ledger</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">Archived PDF Reports</div>
              <div class="kpi-value">{len(pdf_files)}</div>
              <div class="kpi-meta">5-page A4 forensic dossiers</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="kpi-card">
              <div class="kpi-label">Active DIP Modules</div>
              <div class="kpi-value">10 / 10</div>
              <div class="kpi-meta">100% Classical Math Pipeline</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        score_txt = f"{res['morphing']['suspicion_score']:.1f}" if res else (
            f"{history[0]['suspicion_score']:.1f}" if history else "--"
        )
        tier_txt = res["morphing"]["risk_tier"] if res else (
            history[0]["risk_tier"] if history else "Awaiting sample"
        )
        st.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">Latest Suspicion Index</div>
              <div class="kpi-value">{score_txt}</div>
              <div class="kpi-meta">{tier_txt}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    _render_section_header("Quick Launch & Image Upload", "MODULE 01")
    ql1, ql2 = st.columns([1.4, 1.0])
    with ql1:
        quick_file = st.file_uploader(
            "Upload JPG, JPEG, or PNG portrait to launch analysis immediately",
            type=["jpg", "jpeg", "png"],
            key="dashboard_quick_upload",
        )
        if quick_file is not None:
            st.session_state["loaded_bytes"] = quick_file.getvalue()
            st.session_state["loaded_filename"] = quick_file.name
            st.session_state["last_result"] = None
            st.session_state["last_pdf_path"] = None
            st.session_state["last_pdf_bytes"] = None
            st.session_state["active_nav"] = "Analysis Workspace"
            st.rerun()

    with ql2:
        st.markdown(
            """
            <div class="module-card" style="margin-bottom:0.65rem;">
              <div class="module-card-title">Instant Guided Actions</div>
              <div class="module-card-desc">Open the interactive workspace, compare genuine vs. morphed-simulated test phantoms, or inspect archived PDF dossiers.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        b1, b2 = st.columns(2)
        if b1.button("Open Workspace →", type="primary", width="stretch"):
            st.session_state["active_nav"] = "Analysis Workspace"
            st.rerun()
        if b2.button("View Reports →", width="stretch"):
            st.session_state["active_nav"] = "Reports"
            st.rerun()

    _render_section_header("Recent Analysis History", "FORENSIC LEDGER")
    if history:
        df_hist = pd.DataFrame(history[:10])[
            ["timestamp", "filename", "dimensions", "face_source", "suspicion_score", "risk_tier"]
        ]
        df_hist.columns = ["Timestamp", "Filename", "Dimensions", "Localization", "Score (/100)", "Heuristic Tier"]
        st.dataframe(df_hist, width="stretch", hide_index=True)
    else:
        st.info("No analyses recorded yet. Upload an image or load a sample fixture to begin.")

    _render_section_header("Traditional DIP Architecture Modules", "10 STAGES")
    left_col, right_col = st.columns(2)
    for idx, (m_title, m_desc) in enumerate(MODULE_CATALOG):
        target_col = left_col if idx % 2 == 0 else right_col
        target_col.markdown(
            f"""
            <div class="module-card">
              <div class="module-card-title">{m_title}</div>
              <div class="module-card-desc">{m_desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_analysis_workspace() -> None:
    _render_hero(
        "MODULE 01 – 03 · INPUT, PREPROCESSING & HAAR LOCALIZATION",
        "Analysis Workspace",
        "Upload an image, capture from webcam, or load a test fixture. Inspect Haar Cascade face detection, "
        "override with manual ROI selection if needed, and verify spatial preprocessing transformations before forensic scoring.",
    )

    # Input selector
    source_mode = st.radio(
        "Image Input Source",
        ["Upload File (JPG/JPEG/PNG)", "Webcam Capture", "Built-in Sample Fixtures"],
        horizontal=True,
    )

    if source_mode == "Upload File (JPG/JPEG/PNG)":
        uploaded = st.file_uploader(
            "Select image file (max 20 MB)",
            type=["jpg", "jpeg", "png"],
            key="workspace_uploader",
        )
        if uploaded is not None:
            raw = uploaded.getvalue()
            if raw != st.session_state.get("loaded_bytes"):
                st.session_state["loaded_bytes"] = raw
                st.session_state["loaded_filename"] = uploaded.name
                st.session_state["last_result"] = None
                st.session_state["last_pdf_path"] = None
                st.session_state["last_pdf_bytes"] = None

    elif source_mode == "Webcam Capture":
        cam_shot = st.camera_input("Capture portrait frame via browser webcam")
        if cam_shot is not None:
            raw = cam_shot.getvalue()
            if raw != st.session_state.get("loaded_bytes"):
                st.session_state["loaded_bytes"] = raw
                st.session_state["loaded_filename"] = "webcam_capture.jpg"
                st.session_state["last_result"] = None
                st.session_state["last_pdf_path"] = None
                st.session_state["last_pdf_bytes"] = None

    else:
        sc1, sc2, _ = st.columns([1, 1, 2])
        if sc1.button("Load sample_genuine.png", width="stretch"):
            _load_sample_into_state(SAMPLES_DIR / "sample_genuine.png")
            st.rerun()
        if sc2.button("Load sample_morphed_sim.png", width="stretch"):
            _load_sample_into_state(SAMPLES_DIR / "sample_morphed_sim.png")
            st.rerun()

    raw_bytes = st.session_state.get("loaded_bytes")
    filename = st.session_state.get("loaded_filename") or "image.png"

    if not raw_bytes:
        st.info("Select an image above (upload, webcam, or sample fixture) to initialize the DIP pipeline.")
        return

    # Module 1: Validate and decode
    try:
        rgb_image, metadata = load_image_from_bytes(raw_bytes, filename=filename)
    except ImageValidationError as exc:
        st.error(f"Input Validation Error: {exc}")
        return

    img_h, img_w = rgb_image.shape[:2]

    # Pipeline controls
    with st.expander("Pipeline & Filter Controls (Haar Cascade + Preprocessing)", expanded=True):
        ctrl1, ctrl2, ctrl3 = st.columns(3)
        with ctrl1:
            loc_mode = st.radio(
                "Face Localization Mode",
                ["Automatic (Haar Cascade)", "Manual ROI Selection"],
                horizontal=False,
            )
            haar_scale = st.slider("Haar scaleFactor", 1.05, 1.30, 1.10, 0.01)
            haar_neighbors = st.slider("Haar minNeighbors", 2, 10, 5, 1)
        with ctrl2:
            padding_ratio = st.slider("Face Crop Padding Ratio", 0.05, 0.35, 0.20, 0.05)
            gauss_ksize = st.select_slider("Gaussian Kernel Size", options=[3, 5, 7, 9], value=5)
            gauss_sigma = st.slider("Gaussian Sigma", 0.5, 3.0, 1.2, 0.1)
        with ctrl3:
            median_ksize = st.select_slider("Median Kernel Size", options=[3, 5, 7], value=5)
            clahe_clip = st.slider("CLAHE Clip Limit", 1.0, 5.0, 2.0, 0.25)
            bilateral_sc = st.slider("Bilateral sigmaColor", 15.0, 90.0, 45.0, 5.0)

    # Module 3: Localization preview & face selection
    auto_candidates: list[FaceCandidate] = []
    if loc_mode == "Automatic (Haar Cascade)":
        auto_candidates = detect_faces_haar(
            rgb_image,
            scale_factor=haar_scale,
            min_neighbors=haar_neighbors,
        )

    manual_bbox: tuple[int, int, int, int] | None = None
    selected_face_index = 0

    if loc_mode == "Automatic (Haar Cascade)" and auto_candidates:
        if len(auto_candidates) > 1:
            face_labels = [
                f"Face #{c.index + 1} ({c.w}x{c.h} px at [{c.x},{c.y}] via {c.source})"
                for c in auto_candidates
            ]
            chosen_lbl = st.selectbox("Multiple faces detected — select target face:", face_labels)
            selected_face_index = face_labels.index(chosen_lbl)
        preview_vis = draw_face_detections(
            rgb_image, auto_candidates, selected_index=selected_face_index
        )
        active_loc_ok = True
    else:
        if loc_mode == "Automatic (Haar Cascade)" and not auto_candidates:
            st.warning(
                "Haar Cascade Classifiers did not detect a frontal face automatically. "
                "Adjust scaleFactor/minNeighbors or use the Manual ROI sliders below."
            )
        active_loc_ok = True
        mc1, mc2, mc3, mc4 = st.columns(4)
        def_w = max(48, img_w // 2)
        def_h = max(48, img_h // 2)
        max_x = max(1, img_w - 32)
        max_y = max(1, img_h - 32)
        mx = mc1.slider("ROI X", 0, max_x, min(max_x, max(0, (img_w - def_w) // 2)))
        my = mc2.slider("ROI Y", 0, max_y, min(max_y, max(0, (img_h - def_h) // 2)))
        max_w = max(33, img_w - mx)
        max_h = max(33, img_h - my)
        mw = mc3.slider("ROI Width", 32, max_w, min(max_w, max(32, def_w)))
        mh = mc4.slider("ROI Height", 32, max_h, min(max_h, max(32, def_h)))
        manual_bbox = (mx, my, mw, mh)
        manual_cand = create_manual_candidate(rgb_image, mx, my, mw, mh, index=0)
        preview_vis = draw_face_detections(rgb_image, [manual_cand], selected_index=0)

    # Execute pipeline automatically so workspace stays live and reactive
    cfg = PreprocessingConfig(
        target_size=(256, 256),
        gaussian_ksize=int(gauss_ksize),
        gaussian_sigma=float(gauss_sigma),
        median_ksize=int(median_ksize),
        clahe_clip_limit=float(clahe_clip),
        bilateral_sigma_color=float(bilateral_sc),
        bilateral_sigma_space=float(bilateral_sc),
    )

    if active_loc_ok:
        result = run_full_analysis_pipeline(
            rgb_image=rgb_image,
            metadata=metadata,
            selected_face_index=selected_face_index,
            manual_bbox=manual_bbox,
            preproc_config=cfg,
            haar_scale_factor=haar_scale,
            haar_min_neighbors=haar_neighbors,
            padding_ratio=padding_ratio,
        )
        st.session_state["last_result"] = result
        _record_history_once(result)

        # Pipeline status stepper
        st.markdown("<div style='margin:0.65rem 0;'></div>", unsafe_allow_html=True)
        step_cols = st.columns(5)
        steps_labels = [
            f"1. Validated ({metadata['format']})",
            f"2. Face Localized ({result['selected_face_source']})",
            "3. Preprocessed (256x256)",
            "4. RGB / LBP / Edge / Region",
            f"5. Score: {result['morphing']['suspicion_score']:.1f}/100",
        ]
        for col, lbl in zip(step_cols, steps_labels):
            col.markdown(f'<div class="pipeline-step done">✓ {lbl}</div>', unsafe_allow_html=True)

        # Visual side-by-side panels
        _render_section_header("Input, Face Localization & Crop Normalization", "MODULES 01 & 03")
        v1, v2, v3, v4 = st.columns([1.25, 1.25, 0.9, 0.9])
        v1.image(rgb_image, caption=f"Original ({img_w}x{img_h} {metadata['format']})", width="stretch")
        v2.image(preview_vis, caption="Haar / ROI Localization Overlay", width="stretch")
        v3.image(result["face_rgb"], caption="Normalized Raw Face (256x256)", width="stretch")
        v4.image(result["preprocessing"]["enhanced_rgb"], caption="Denoised + CLAHE Enhanced", width="stretch")

        # Metadata strip
        st.caption(
            f"SHA-256: `{metadata['sha256']}` · Size: `{metadata['file_size_kb']} KB` · "
            f"Crop ROI: `{result['crop_box']}` · Haar Eyes Detected: `{len(result['mapped_eyes'])}`"
        )

        # Preprocessing grid + metrics table
        _render_section_header("Spatial Preprocessing Comparisons", "MODULE 02")
        fig_prep = plot_preprocessing_grid(result["preprocessing"], theme="dark")
        st.pyplot(fig_prep, width="stretch")
        plt.close(fig_prep)

        cmp_rows = []
        for name, metrics in result["preprocessing"]["comparisons"].items():
            cmp_rows.append({"Comparison": name.replace("_", " ").title(), **metrics})
        st.dataframe(pd.DataFrame(cmp_rows), width="stretch", hide_index=True)

        # Quick navigation CTA
        cta1, cta2, _ = st.columns([1.1, 1.1, 2.0])
        if cta1.button("Open Results Dashboard →", type="primary", width="stretch"):
            st.session_state["active_nav"] = "Results Dashboard"
            st.rerun()
        if cta2.button("Go to PDF Reporting →", width="stretch"):
            st.session_state["active_nav"] = "Reports"
            st.rerun()


def _render_results_dashboard() -> None:
    _render_hero(
        "MODULES 04 – 09 · MULTI-DOMAIN FORENSIC MEASUREMENTS & EXPLAINABLE ASSESSMENT",
        "Results Dashboard",
        "Inspect channel intensity statistics, Local Binary Pattern micro-texture maps, Laplacian & local-variance "
        "smoothness heatmaps, classical edge continuity, 8-region anatomical profiles, and weighted heuristic indicators.",
    )

    result = st.session_state.get("last_result")
    if result is None:
        st.warning("No completed analysis is currently loaded.")
        c1, c2, _ = st.columns([1, 1, 2])
        if c1.button("Open Analysis Workspace", type="primary", width="stretch"):
            st.session_state["active_nav"] = "Analysis Workspace"
            st.rerun()
        if c2.button("Analyze Genuine Sample", width="stretch"):
            _load_sample_into_state(SAMPLES_DIR / "sample_genuine.png")
            st.rerun()
        return

    morph = result["morphing"]
    rgb_res = result["rgb"]
    tex_res = result["texture"]
    smo_res = result["smoothness"]
    edg_res = result["edge"]
    reg_res = result["region"]

    # Executive Suspicion Score Panel
    sc_left, sc_right = st.columns([1.05, 1.55])
    with sc_left:
        st.markdown(
            f"""
            <div class="score-panel">
              <div class="kpi-label">Normalized Heuristic Suspicion Score</div>
              <div style="display:flex;align-items:baseline;gap:0.7rem;margin:0.35rem 0 0.6rem 0;">
                <span style="font-family:ui-monospace,monospace;font-size:2.6rem;font-weight:800;color:#F8FAFC;">
                  {morph['suspicion_score']:.2f}
                </span>
                <span style="font-size:1.05rem;color:#94A3B8;">/ 100.0</span>
              </div>
              <div style="margin-bottom:0.8rem;">
                {_tier_badge_html(morph['tier_code'], morph['risk_tier'])}
              </div>
              <p style="font-size:0.9rem;color:#CBD5E1;line-height:1.5;margin:0;">
                {morph['summary_statement']}
              </p>
              <div class="disclaimer-banner">
                <strong>Forensic Disclaimer:</strong> {morph['disclaimer']}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with sc_right:
        fig_ind = plot_morphing_indicators(morph, theme="dark")
        st.pyplot(fig_ind, width="stretch")
        plt.close(fig_ind)

    # Detailed Tabs
    tab_overview, tab_rgb, tab_lbp, tab_smooth, tab_edge, tab_region, tab_ledger = st.tabs(
        [
            "Explainable Findings",
            "RGB Statistics",
            "LBP Texture",
            "Smoothness Analysis",
            "Edge & Seam Analysis",
            "8-Region Anatomy",
            "Mathematical Ledger",
        ]
    )

    with tab_overview:
        _render_section_header("Weighted Indicator Breakdown", "MODULE 09")
        for ind in morph["indicators"]:
            with st.expander(
                f"{ind['name']} — {ind['weighted_contribution']:.2f} / {ind['weight']*100:.0f} pts "
                f"(Normalized: {ind['normalized_score']:.3f})",
                expanded=ind["normalized_score"] >= 0.35,
            ):
                st.write(ind["explanation"])
                st.json(ind["measurements"])

        _render_section_header("Flagged & Watched Regional Observations", "EXPLAINABILITY")
        if morph["region_findings"]:
            for rf in morph["region_findings"]:
                css_cls = "flagged" if rf["status"] == "flagged" else "watch"
                st.markdown(
                    f"""
                    <div class="finding-card {css_cls}">
                      <strong>{rf['label']}</strong> · Status: <code>{rf['status'].upper()}</code> · Deviation Index: <code>{rf['deviation_score']:.3f}</code><br/>
                      <span style="color:#CBD5E1;font-size:0.88rem;">{rf['reason']}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                """
                <div class="finding-card clear">
                  <strong>All 8 Anatomical Regions Within Baseline</strong><br/>
                  <span style="color:#CBD5E1;font-size:0.88rem;">
                    No individual facial zone crossed the relative over-smoothing or LBP entropy collapse thresholds.
                  </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_rgb:
        _render_section_header("RGB Channel Distributions & Cross-Region Histograms", "MODULE 04")
        fig_rgb = plot_rgb_analysis(rgb_res, theme="dark")
        st.pyplot(fig_rgb, width="stretch")
        plt.close(fig_rgb)

        c_rows = []
        for cname, stats in rgb_res["channel_stats"].items():
            c_rows.append({"Channel": cname, **stats})
        st.dataframe(pd.DataFrame(c_rows), width="stretch", hide_index=True)

        rc1, rc2, rc3 = st.columns(3)
        rc1.metric("R-G Correlation", f"{rgb_res['correlations']['R-G']:.4f}")
        rc2.metric("G-B Correlation", f"{rgb_res['correlations']['G-B']:.4f}")
        rc3.metric("Core vs Boundary Chi-Square", f"{rgb_res['summary']['core_boundary_chi2']:.4f}")

    with tab_lbp:
        _render_section_header("Local Binary Patterns (P=8, R=1) Micro-Texture", "MODULE 05")
        fig_tex = plot_texture_analysis(result["face_gray"], tex_res, theme="dark")
        st.pyplot(fig_tex, width="stretch")
        plt.close(fig_tex)

        ts = tex_res["stats"]
        tc1, tc2, tc3, tc4 = st.columns(4)
        tc1.metric("59-Bin Uniform Entropy", f"{ts['entropy_59']:.3f} bits")
        tc2.metric("Uniform Pattern Ratio", f"{ts['uniform_ratio']*100:.2f}%")
        tc3.metric("Monotonic Extrema (0/255)", f"{ts['flat_extrema_ratio']*100:.2f}%")
        tc4.metric("Core vs Border Chi2", f"{tex_res['region_chi2']['core_vs_border_59']:.4f}")

    with tab_smooth:
        _render_section_header("Laplacian Variance, Local Variance & Blur-Loss Decay", "MODULE 06")
        fig_smo = plot_smoothness_analysis(result["face_gray"], smo_res, theme="dark")
        st.pyplot(fig_smo, width="stretch")
        plt.close(fig_smo)

        sm = smo_res["metrics"]
        sc_a, sc_b, sc_c, sc_d = st.columns(4)
        sc_a.metric("Core Norm Laplacian Var", f"{sm['core_lap_var_normalized']:.4f}")
        sc_b.metric("Gaussian Blur Decay", f"{sm['blur_attenuation_ratio']*100:.1f}%")
        sc_c.metric("Flat Pixel Ratio", f"{sm['flat_pixel_ratio']*100:.1f}%")
        sc_d.metric("Sobel Gradient Mean", f"{sm['gradient_mean']:.2f}")

    with tab_edge:
        _render_section_header("Sobel, Canny & Laplacian Boundary Continuity", "MODULE 08")
        fig_edg = plot_edge_analysis(edg_res, theme="dark")
        st.pyplot(fig_edg, width="stretch")
        plt.close(fig_edg)

        em = edg_res["metrics"]
        ec1, ec2, ec3, ec4 = st.columns(4)
        ec1.metric("Sobel Mean Magnitude", f"{em['sobel_mean_magnitude']:.2f}")
        ec2.metric("Canny Density (50/150)", f"{em['canny_fixed_density']*100:.2f}%")
        ec3.metric("Core Zero-Crossing Density", f"{em['interior_zero_crossing_density']:.4f}")
        ec4.metric("Boundary / Interior Ratio", f"{em['boundary_transition_ratio']:.2f}x")

    with tab_region:
        _render_section_header("8-Region Anatomical Comparison & Color-Coded Overlay", "MODULE 07")
        fig_reg = plot_regional_analysis(reg_res, theme="dark")
        st.pyplot(fig_reg, width="stretch")
        plt.close(fig_reg)

        reg_rows = []
        for rinfo in reg_res["regions"].values():
            reg_rows.append(
                {
                    "Region": rinfo["label"],
                    "Status": rinfo["status"].upper(),
                    "Mean RGB Std": rinfo["mean_rgb_std"],
                    "LBP Entropy (59)": rinfo["lbp_entropy_59"],
                    "Uniform Ratio": rinfo["lbp_uniform_ratio"],
                    "Local Var Mean": rinfo["local_variance_mean"],
                    "Laplacian Var": rinfo["laplacian_variance"],
                    "Sobel Mean": rinfo["sobel_mean"],
                    "Canny Density": rinfo["canny_density"],
                    "Deviation Index": rinfo["deviation_score"],
                }
            )
        st.dataframe(pd.DataFrame(reg_rows), width="stretch", hide_index=True)

    with tab_ledger:
        _render_section_header("Complete Classical DIP Telemetry", "RAW MEASUREMENTS")
        st.json(
            {
                "metadata": result["metadata"],
                "selected_face_source": result["selected_face_source"],
                "selected_bbox": result["selected_bbox"],
                "rgb_summary": rgb_res["summary"],
                "rgb_correlations": rgb_res["correlations"],
                "texture_core": tex_res["core_stats"],
                "texture_region_chi2": tex_res["region_chi2"],
                "smoothness": smo_res["metrics"],
                "edge": edg_res["metrics"],
                "region_comparisons": reg_res["comparisons"],
            }
        )


def _render_reports() -> None:
    _render_hero(
        "MODULE 10 · FORENSIC PDF DOSSIERS & ANALYSIS ARCHIVE",
        "Reports & Archive",
        "Generate structured 5-page A4 PDF forensic reports containing original/processed visuals, "
        "Haar localization, RGB histograms, LBP maps, smoothness & edge maps, 8-region metrics, and heuristic explanations.",
    )

    result = st.session_state.get("last_result")
    _render_section_header("Generate Current Analysis PDF Report", "EXPORT")

    if result is not None:
        meta = result["metadata"]
        morph = result["morphing"]
        st.markdown(
            f"""
            <div class="module-card">
              <div class="module-card-title">Ready for Export: {meta['filename']}</div>
              <div class="module-card-desc">
                Suspicion Score: <strong>{morph['suspicion_score']:.2f}/100</strong> ({morph['risk_tier']}) ·
                Dimensions: {meta['width']}x{meta['height']} px · SHA-256: <code>{meta['sha256'][:16]}...</code>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        gc1, gc2 = st.columns([1, 1])
        if gc1.button("Generate & Save 5-Page PDF Report", type="primary", width="stretch"):
            with st.spinner("Rendering high-resolution forensic PDF report..."):
                pdf_path = generate_pdf_report(result)
                pdf_bytes = pdf_path.read_bytes()
                st.session_state["last_pdf_path"] = str(pdf_path)
                st.session_state["last_pdf_bytes"] = pdf_bytes
                _record_history_once(result, pdf_path=str(pdf_path))
            st.success(f"Report generated and archived at `{pdf_path.name}`.")

        if st.session_state.get("last_pdf_bytes"):
            pdf_name = Path(st.session_state["last_pdf_path"]).name
            gc2.download_button(
                label=f"Download {pdf_name}",
                data=st.session_state["last_pdf_bytes"],
                file_name=pdf_name,
                mime="application/pdf",
                width="stretch",
            )
    else:
        st.info("Analyze an image in Analysis Workspace first to generate a new PDF report.")

    _render_section_header("Archived PDF Reports & History", "REPORTS DIRECTORY")
    pdf_files = sorted(REPORTS_DIR.glob("*.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)
    if pdf_files:
        for p in pdf_files:
            rc1, rc2, rc3 = st.columns([2.2, 1.0, 1.0])
            size_kb = round(p.stat().st_size / 1024.0, 1)
            rc1.markdown(f"**{p.name}**")
            rc2.caption(f"{size_kb} KB")
            rc3.download_button(
                "Download PDF",
                data=p.read_bytes(),
                file_name=p.name,
                mime="application/pdf",
                key=f"dl_{p.name}",
                width="stretch",
            )
    else:
        st.caption("No PDF reports archived in `reports/` yet.")

    history = load_analysis_history()
    if history:
        _render_section_header("Recorded Analysis Summaries", "HISTORY LOG")
        st.dataframe(pd.DataFrame(history), width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="PixelMorph Inspector — Classical DIP Face Forensics",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _init_session_state()
    _inject_theme_css()
    nav = _render_sidebar()

    if nav == "Dashboard":
        _render_dashboard()
    elif nav == "Analysis Workspace":
        _render_analysis_workspace()
    elif nav == "Results Dashboard":
        _render_results_dashboard()
    else:
        _render_reports()


if __name__ == "__main__":
    main()
