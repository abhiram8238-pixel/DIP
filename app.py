"""PixelMorph — Automatic Visual DIP Face Morphing Analysis Workstation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import streamlit as st

from modules.face_detection import (
    create_manual_candidate,
    detect_faces_haar,
    draw_face_detections,
)
from modules.pipeline import run_full_analysis_pipeline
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

VIEWS = ["Analysis", "Reports"]


def _inject_theme_css() -> None:
    if CSS_PATH.exists():
        st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "nav_view": "Analysis",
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


def _load_sample(sample_path: Path) -> None:
    if not sample_path.exists():
        st.error(f"Sample not found: {sample_path}")
        return
    st.session_state["loaded_bytes"] = sample_path.read_bytes()
    st.session_state["loaded_filename"] = sample_path.name
    st.session_state["last_result"] = None
    st.session_state["last_pdf_path"] = None
    st.session_state["last_pdf_bytes"] = None
    st.session_state["nav_view"] = "Analysis"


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


def _tier_badge(tier_code: str, label: str) -> str:
    cls = {
        "low": "badge-low",
        "moderate": "badge-moderate",
        "elevated": "badge-elevated",
    }.get(tier_code, "badge-moderate")
    return f'<span class="badge-pill {cls}">{label}</span>'


def _on_nav_change() -> None:
    picked = st.session_state.get("nav_segmented")
    if picked in VIEWS:
        st.session_state["nav_view"] = picked


def _render_top_bar() -> str:
    st.markdown(
        """
        <div class="brand-bar">
          <div>
            <div class="brand-title">PixelMorph</div>
            <div class="brand-subtitle">Automatic Pixel-Level Digital Image Processing Forensics</div>
          </div>
          <span class="brand-chip">Classical DIP · Zero AI / ML</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.session_state["nav_segmented"] = st.session_state["nav_view"]
    st.segmented_control(
        "Navigation",
        VIEWS,
        selection_mode="single",
        key="nav_segmented",
        on_change=_on_nav_change,
        label_visibility="collapsed",
    )
    return st.session_state["nav_view"]


def _render_analysis_view() -> None:
    # Clean single-row automatic input
    in_col, sample_col = st.columns([1.65, 1.0])
    with in_col:
        mode = st.radio(
            "Input",
            ["Upload Image", "Webcam"],
            horizontal=True,
            label_visibility="collapsed",
        )
        if mode == "Upload Image":
            uploaded = st.file_uploader(
                "Upload a JPG, JPEG, or PNG portrait — analysis runs automatically",
                type=["jpg", "jpeg", "png"],
                key="main_uploader",
            )
            if uploaded is not None:
                raw = uploaded.getvalue()
                if raw != st.session_state.get("loaded_bytes"):
                    st.session_state["loaded_bytes"] = raw
                    st.session_state["loaded_filename"] = uploaded.name
                    st.session_state["last_result"] = None
                    st.session_state["last_pdf_path"] = None
                    st.session_state["last_pdf_bytes"] = None
        else:
            cam = st.camera_input("Capture portrait frame")
            if cam is not None:
                raw = cam.getvalue()
                if raw != st.session_state.get("loaded_bytes"):
                    st.session_state["loaded_bytes"] = raw
                    st.session_state["loaded_filename"] = "webcam_capture.jpg"
                    st.session_state["last_result"] = None
                    st.session_state["last_pdf_path"] = None
                    st.session_state["last_pdf_bytes"] = None

    with sample_col:
        st.markdown(
            "<div style='font-size:0.84rem;color:#4B5563;margin-bottom:0.45rem;font-weight:500;'>Try a Sample Image</div>",
            unsafe_allow_html=True,
        )
        s1, s2 = st.columns(2)
        if s1.button("Genuine Sample", width="stretch"):
            _load_sample(SAMPLES_DIR / "sample_genuine.png")
            st.rerun()
        if s2.button("Morphed Sample", width="stretch"):
            _load_sample(SAMPLES_DIR / "sample_morphed_sim.png")
            st.rerun()
        st.caption("Automatic Haar face detection, visual graphs, and plain-English explanations.")

    raw_bytes = st.session_state.get("loaded_bytes")
    filename = st.session_state.get("loaded_filename") or "image.png"

    if not raw_bytes:
        st.info("Upload a portrait or click Genuine Sample / Morphed Sample above to see visual graphs and explanations.")
        return

    try:
        rgb_image, metadata = load_image_from_bytes(raw_bytes, filename=filename)
    except ImageValidationError as exc:
        st.error(f"Invalid image: {exc}")
        return

    img_h, img_w = rgb_image.shape[:2]

    # Automatic Haar Cascade detection; only prompt manual box if automatic fails
    auto_candidates = detect_faces_haar(rgb_image)
    manual_bbox: tuple[int, int, int, int] | None = None
    selected_face_index = 0

    if auto_candidates:
        if len(auto_candidates) > 1:
            labels = [f"Face #{c.index + 1} ({c.w}x{c.h} px)" for c in auto_candidates]
            chosen = st.selectbox("Multiple faces found — select face:", labels)
            selected_face_index = labels.index(chosen)
        preview_vis = draw_face_detections(
            rgb_image, auto_candidates, selected_index=selected_face_index
        )
    else:
        st.warning("Automatic Haar face detector could not find a frontal face. Adjust the box around the face:")
        mc1, mc2, mc3, mc4 = st.columns(4)
        def_w = max(48, img_w // 2)
        def_h = max(48, img_h // 2)
        max_x = max(1, img_w - 32)
        max_y = max(1, img_h - 32)
        mx = mc1.slider("X", 0, max_x, min(max_x, max(0, (img_w - def_w) // 2)))
        my = mc2.slider("Y", 0, max_y, min(max_y, max(0, (img_h - def_h) // 2)))
        max_w = max(33, img_w - mx)
        max_h = max(33, img_h - my)
        mw = mc3.slider("Width", 32, max_w, min(max_w, max(32, def_w)))
        mh = mc4.slider("Height", 32, max_h, min(max_h, max(32, def_h)))
        manual_bbox = (mx, my, mw, mh)
        preview_vis = draw_face_detections(
            rgb_image,
            [create_manual_candidate(rgb_image, mx, my, mw, mh, index=0)],
            selected_index=0,
        )

    result = run_full_analysis_pipeline(
        rgb_image=rgb_image,
        metadata=metadata,
        selected_face_index=selected_face_index,
        manual_bbox=manual_bbox,
    )
    st.session_state["last_result"] = result
    _record_history_once(result)

    morph = result["morphing"]
    rgb_res = result["rgb"]
    tex_res = result["texture"]
    smo_res = result["smoothness"]
    edg_res = result["edge"]
    reg_res = result["region"]

    # Primary Overview: Face Detection + Clear Score & Explanation
    face_col, score_col = st.columns([1.05, 1.25])
    with face_col:
        f1, f2 = st.columns(2)
        f1.image(preview_vis, caption="Detected Face (Haar Cascade)", width="stretch")
        f2.image(result["face_rgb"], caption="Cropped Face Analyzed", width="stretch")

    with score_col:
        st.markdown(
            f"""
            <div class="surface-card">
              <div class="metric-item-label">Heuristic Morphing Screening Score · {metadata['filename']}</div>
              <div style="display:flex;align-items:baseline;gap:0.45rem;flex-wrap:wrap;margin:0.3rem 0 0.6rem 0;">
                <span style="font-family:ui-monospace,monospace;font-size:2.3rem;font-weight:800;color:#111827;white-space:nowrap;">
                  {morph['suspicion_score']:.1f}
                </span>
                <span style="color:#6B7280;font-size:1rem;white-space:nowrap;">/ 100</span>
                <span style="margin-left:auto;">{_tier_badge(morph['tier_code'], morph['risk_tier'])}</span>
              </div>
              <p style="font-size:0.92rem;color:#374151;line-height:1.5;margin:0;">
                {morph['summary_statement']}
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Quick one-click PDF button right here
        b_pdf, b_dl = st.columns(2)
        if b_pdf.button("Generate PDF Report", type="primary", width="stretch"):
            with st.spinner("Creating 5-page PDF..."):
                pdf_path = generate_pdf_report(result)
                st.session_state["last_pdf_path"] = str(pdf_path)
                st.session_state["last_pdf_bytes"] = pdf_path.read_bytes()
                _record_history_once(result, pdf_path=str(pdf_path))
        if st.session_state.get("last_pdf_bytes"):
            pdf_name = Path(st.session_state["last_pdf_path"]).name
            b_dl.download_button(
                label="Download PDF",
                data=st.session_state["last_pdf_bytes"],
                file_name=pdf_name,
                mime="application/pdf",
                width="stretch",
            )

    st.markdown(
        f'<div class="disclaimer-note"><strong>Note:</strong> {morph["disclaimer"]}</div>',
        unsafe_allow_html=True,
    )

    # Visual Graphs & Clear Explanations (all on the same automatic screen via 3 clean tabs)
    tab_score, tab_color_tex, tab_smooth_edge = st.tabs(
        ["Why This Score? (Indicators & Face Regions)", "Color & Skin Texture Graphs", "Smoothness, Edges & Filters"]
    )

    with tab_score:
        g_left, g_right = st.columns([1.2, 1.0])
        with g_left:
            fig_ind = plot_morphing_indicators(morph, theme="light")
            st.pyplot(fig_ind, width="stretch")
            plt.close(fig_ind)
        with g_right:
            st.markdown("**How the Score Breaks Down**")
            for ind in morph["indicators"]:
                if ind["normalized_score"] >= 0.45:
                    icon = "🔴"
                elif ind["normalized_score"] >= 0.20:
                    icon = "🟡"
                else:
                    icon = "🟢"
                st.markdown(
                    f"**{icon} {ind['name']}** ({ind['weighted_contribution']:.1f} / {ind['weight']*100:.0f} pts)  \n"
                    f"<span style='color:#4B5563;font-size:0.88rem;'>{ind['explanation']}</span>",
                    unsafe_allow_html=True,
                )

        st.markdown("---")
        fig_reg = plot_regional_analysis(reg_res, theme="light")
        st.pyplot(fig_reg, width="stretch")
        plt.close(fig_reg)

        if morph["region_findings"]:
            st.markdown("**Regions Highlighted in the Overlay**")
            for rf in morph["region_findings"]:
                css_cls = "flagged" if rf["status"] == "flagged" else "watch"
                st.markdown(
                    f'<div class="finding-row {css_cls}"><strong>{rf["label"]}</strong> — '
                    f'<span style="color:#4B5563;font-size:0.9rem;">{rf["reason"]}</span></div>',
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                '<div class="finding-row clear"><strong>All Facial Regions Look Consistent</strong> — '
                '<span style="color:#4B5563;font-size:0.9rem;">Skin texture and local smoothness across forehead, eyes, cheeks, nose, mouth, and chin sit within normal variation.</span></div>',
                unsafe_allow_html=True,
            )

    with tab_color_tex:
        st.markdown(
            "**RGB Color Distribution:** Compares Red, Green, and Blue pixel intensities across the face. "
            "Morph blending often narrows color spread or creates slight distribution shifts between the inner face and outer border."
        )
        fig_rgb = plot_rgb_analysis(rgb_res, theme="light")
        st.pyplot(fig_rgb, width="stretch")
        plt.close(fig_rgb)

        st.markdown(
            "**Local Binary Pattern (LBP) Skin Texture:** Captures tiny pore-level brightness transitions around every pixel. "
            "Genuine photos retain rich uniform texture entropy; morphed or airbrushed composites show smoother patches and fewer micro-transitions."
        )
        fig_tex = plot_texture_analysis(result["face_gray"], tex_res, theme="light")
        st.pyplot(fig_tex, width="stretch")
        plt.close(fig_tex)

    with tab_smooth_edge:
        st.markdown(
            "**Surface Smoothness & Laplacian Decay:** Measures how much fine detail exists across the facial core and how sharply "
            "it drops when blurred. Over-smoothed morphed skin has lower normalized Laplacian detail and larger flat zones."
        )
        fig_smo = plot_smoothness_analysis(result["face_gray"], smo_res, theme="light")
        st.pyplot(fig_smo, width="stretch")
        plt.close(fig_smo)

        st.markdown(
            "**Classical Edge & Boundary Continuity:** Uses Sobel gradients, Canny edges, and Laplacian zero-crossings to check "
            "whether interior facial edges look faded while the jawline or hairline boundary shows stronger blending transitions."
        )
        fig_edg = plot_edge_analysis(edg_res, theme="light")
        st.pyplot(fig_edg, width="stretch")
        plt.close(fig_edg)

        st.markdown(
            "**Preprocessing Filter Comparison:** Shows grayscale conversion, CLAHE contrast enhancement, Gaussian/Median smoothing, "
            "and extracted high-frequency noise residuals."
        )
        fig_prep = plot_preprocessing_grid(result["preprocessing"], theme="light")
        st.pyplot(fig_prep, width="stretch")
        plt.close(fig_prep)


def _render_reports_view() -> None:
    result = st.session_state.get("last_result")
    if result is not None:
        meta = result["metadata"]
        morph = result["morphing"]
        st.markdown(
            f"""
            <div class="surface-card">
              <div class="metric-item-label">Active Portrait</div>
              <div style="font-size:1.05rem;font-weight:600;margin:0.2rem 0;">{meta['filename']} — Score: {morph['suspicion_score']:.1f}/100 ({morph['risk_tier']})</div>
              <div style="font-size:0.86rem;color:#4B5563;">{morph['summary_statement']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2, _ = st.columns([1.0, 1.0, 1.5])
        if c1.button("Generate 5-Page PDF Report", type="primary", width="stretch"):
            with st.spinner("Building PDF report..."):
                pdf_path = generate_pdf_report(result)
                st.session_state["last_pdf_path"] = str(pdf_path)
                st.session_state["last_pdf_bytes"] = pdf_path.read_bytes()
                _record_history_once(result, pdf_path=str(pdf_path))
            st.success(f"Saved {pdf_path.name}")
        if st.session_state.get("last_pdf_bytes"):
            pdf_name = Path(st.session_state["last_pdf_path"]).name
            c2.download_button(
                label=f"Download {pdf_name}",
                data=st.session_state["last_pdf_bytes"],
                file_name=pdf_name,
                mime="application/pdf",
                width="stretch",
            )
    else:
        st.info("Analyze an image in the Analysis view first to export a PDF report.")

    st.markdown("### Saved PDF Reports")
    pdf_files = sorted(REPORTS_DIR.glob("*.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)
    if pdf_files:
        for p in pdf_files:
            r1, r2 = st.columns([3.0, 1.0])
            r1.markdown(f"**{p.name}**")
            r2.download_button(
                "Download PDF",
                data=p.read_bytes(),
                file_name=p.name,
                mime="application/pdf",
                key=f"dl_{p.name}",
                width="stretch",
            )
    else:
        st.caption("No PDF reports saved yet.")

    history = load_analysis_history()
    if history:
        st.markdown("### Recent Analyses")
        for item in history[:10]:
            st.markdown(
                f"- **{item['filename']}** ({item['timestamp']}) — Score: **{item['suspicion_score']:.1f}/100** ({item['risk_tier']})"
            )


def main() -> None:
    st.set_page_config(
        page_title="PixelMorph — Classical DIP Face Forensics",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _init_session_state()
    _inject_theme_css()
    active_view = _render_top_bar()

    if active_view == "Analysis":
        _render_analysis_view()
    else:
        _render_reports_view()


if __name__ == "__main__":
    main()
