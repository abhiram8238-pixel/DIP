"""Face Morphing Detection — Classical Digital Image Processing Dashboard."""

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
    plot_regional_rgb_spread,
    plot_rgb_analysis,
    plot_smoothness_analysis,
    plot_texture_analysis,
)

PROJECT_ROOT = Path(__file__).resolve().parent
CSS_PATH = PROJECT_ROOT / "assets" / "styles" / "forensic.css"
SAMPLES_DIR = PROJECT_ROOT / "samples"

VIEWS = ["Upload & Before/After", "Results Dashboard", "Reports"]


def _inject_theme_css() -> None:
    if CSS_PATH.exists():
        st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "nav_view": "Upload & Before/After",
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
    st.session_state["nav_view"] = "Upload & Before/After"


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


def _render_top_bar() -> tuple[str, Any]:
    st.markdown(
        """
        <div class="brand-bar">
          <div>
            <div class="brand-title">Face Morphing Detection</div>
            <div class="brand-subtitle">Classical Pixel-Level Digital Image Processing Screening Workstation</div>
          </div>
          <span class="brand-chip">Pure DIP · Zero AI / ML</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nav_col, stat_col = st.columns([1.25, 1.15])
    with nav_col:
        st.session_state["nav_segmented"] = st.session_state["nav_view"]
        st.segmented_control(
            "Navigation",
            VIEWS,
            selection_mode="single",
            key="nav_segmented",
            on_change=_on_nav_change,
            label_visibility="collapsed",
        )
    with stat_col:
        stat_slot = st.empty()

    return st.session_state["nav_view"], stat_slot


def _update_top_stats(slot: Any) -> None:
    history = load_analysis_history()
    pdf_count = len(list(REPORTS_DIR.glob("*.pdf")))
    res = st.session_state.get("last_result")
    score_txt = f"{res['morphing']['suspicion_score']:.1f}/100" if res else "--"
    slot.markdown(
        f"""
        <div class="metric-strip" style="justify-content:flex-end; padding-top:0.2rem;">
          <div><span class="metric-item-label">Analyzed </span><span class="metric-item-val">{len(history)}</span></div>
          <div><span class="metric-item-label">PDFs </span><span class="metric-item-val">{pdf_count}</span></div>
          <div><span class="metric-item-label">Score </span><span class="metric-item-val">{score_txt}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_upload_and_before_after() -> None:
    # Upload Panel + Optional Test Samples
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
                "Upload a JPG, JPEG, or PNG face image — analysis runs automatically",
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
            "<div style='font-size:0.84rem;color:#94A3B8;margin-bottom:0.45rem;font-weight:500;'>Built-in Real-Computation Samples</div>",
            unsafe_allow_html=True,
        )
        s1, s2 = st.columns(2)
        if s1.button("Genuine Sample", width="stretch"):
            _load_sample(SAMPLES_DIR / "sample_genuine.png")
            st.rerun()
        if s2.button("Morphed Sample", width="stretch"):
            _load_sample(SAMPLES_DIR / "sample_morphed_sim.png")
            st.rerun()
        st.caption("Haar Cascade detection, RGB, LBP texture, smoothness, edges, and scoring run live on pixels.")

    raw_bytes = st.session_state.get("loaded_bytes")
    filename = st.session_state.get("loaded_filename") or "image.png"

    if not raw_bytes:
        st.info("Upload a real face image above (or load a sample) to run the classical DIP pipeline.")
        return

    try:
        rgb_image, metadata = load_image_from_bytes(raw_bytes, filename=filename)
    except ImageValidationError as exc:
        st.error(f"Invalid image: {exc}")
        return

    img_h, img_w = rgb_image.shape[:2]

    # Step 3: Haar Cascade Face Detection (with multi-face picker or manual fallback if detection fails)
    auto_candidates = detect_faces_haar(rgb_image)
    manual_bbox: tuple[int, int, int, int] | None = None
    selected_face_index = 0

    if auto_candidates:
        c_pick, c_override = st.columns([1.6, 1.0])
        if len(auto_candidates) > 1:
            labels = [f"Face #{c.index + 1} ({c.w}x{c.h} px)" for c in auto_candidates]
            chosen = c_pick.selectbox("Multiple faces detected — choose target face:", labels)
            selected_face_index = labels.index(chosen)
        use_manual = c_override.checkbox("Adjust face region manually", value=False)
    else:
        st.warning("Haar Cascade could not locate a frontal face automatically. Select the face region manually below:")
        use_manual = True

    if use_manual:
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
    else:
        preview_vis = draw_face_detections(
            rgb_image, auto_candidates, selected_index=selected_face_index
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

    # Side-by-side Face Detection + Instant Score Card
    face_col, score_col = st.columns([1.25, 1.0])
    with face_col:
        f1, f2, f3 = st.columns([1.15, 1.15, 0.85])
        f1.image(rgb_image, caption=f"Original ({img_w}x{img_h})", width="stretch")
        f2.image(preview_vis, caption=f"Haar Box ({result['selected_face_source']})", width="stretch")
        f3.image(result["face_rgb"], caption="256x256 Crop", width="stretch")

    with score_col:
        st.markdown(
            f"""
            <div class="surface-card">
              <div class="metric-item-label">Heuristic Suspicion Score · {metadata['filename']}</div>
              <div style="display:flex;align-items:baseline;gap:0.45rem;flex-wrap:wrap;margin:0.3rem 0 0.6rem 0;">
                <span style="font-family:ui-monospace,monospace;font-size:2.3rem;font-weight:800;color:#F8FAFC;white-space:nowrap;">
                  {morph['suspicion_score']:.1f}
                </span>
                <span style="color:#94A3B8;font-size:1rem;white-space:nowrap;">/ 100</span>
                <span style="margin-left:auto;">{_tier_badge(morph['tier_code'], morph['risk_tier'])}</span>
              </div>
              <p style="font-size:0.9rem;color:#CBD5E1;line-height:1.48;margin:0;">
                {morph['summary_statement']}
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        act1, act2 = st.columns(2)
        if act1.button("Results Dashboard →", type="primary", width="stretch"):
            st.session_state["nav_view"] = "Results Dashboard"
            st.rerun()
        if act2.button("Generate PDF Report", width="stretch"):
            with st.spinner("Generating 5-page PDF..."):
                pdf_path = generate_pdf_report(result)
                st.session_state["last_pdf_path"] = str(pdf_path)
                st.session_state["last_pdf_bytes"] = pdf_path.read_bytes()
                _record_history_once(result, pdf_path=str(pdf_path))
                st.session_state["nav_view"] = "Reports"
                st.rerun()

    st.markdown(
        f'<div class="disclaimer-note"><strong>Heuristic Screening Tool:</strong> {morph["disclaimer"]}</div>',
        unsafe_allow_html=True,
    )

    # Before & After Preprocessing View
    st.markdown("### Before & After Preprocessing View")
    st.caption(
        "Resized RGB face compared with grayscale luminance, CLAHE histogram equalization, Gaussian smoothing, "
        "Median denoising, and high-frequency noise residual."
    )
    fig_prep = plot_preprocessing_grid(result["preprocessing"], theme="dark")
    st.pyplot(fig_prep, width="stretch")
    plt.close(fig_prep)


def _render_results_dashboard() -> None:
    result = st.session_state.get("last_result")
    if result is None:
        st.info("Upload an image in Upload & Before/After first to inspect the Results Dashboard.")
        if st.button("Go to Upload & Before/After", type="primary"):
            st.session_state["nav_view"] = "Upload & Before/After"
            st.rerun()
        return

    morph = result["morphing"]
    rgb_res = result["rgb"]
    tex_res = result["texture"]
    smo_res = result["smoothness"]
    edg_res = result["edge"]
    reg_res = result["region"]

    # Score + Indicator Breakdown Chart
    c_score, c_chart = st.columns([1.0, 1.65])
    with c_score:
        st.markdown(
            f"""
            <div class="surface-card" style="height:100%;">
              <div class="metric-item-label">{result['metadata']['filename']} · {result['selected_face_source']}</div>
              <div style="display:flex;align-items:baseline;gap:0.45rem;flex-wrap:wrap;margin:0.35rem 0 0.55rem 0;">
                <span style="font-family:ui-monospace,monospace;font-size:2.4rem;font-weight:800;color:#F8FAFC;white-space:nowrap;">
                  {morph['suspicion_score']:.1f}
                </span>
                <span style="color:#94A3B8;white-space:nowrap;">/ 100</span>
              </div>
              <div style="margin-bottom:0.7rem;">{_tier_badge(morph['tier_code'], morph['risk_tier'])}</div>
              <p style="font-size:0.89rem;color:#CBD5E1;line-height:1.48;margin:0;">
                {morph['summary_statement']}
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_chart:
        fig_ind = plot_morphing_indicators(morph, theme="dark")
        st.pyplot(fig_ind, width="stretch")
        plt.close(fig_ind)

    st.markdown(
        f'<div class="disclaimer-note"><strong>Heuristic Screening Tool:</strong> {morph["disclaimer"]}</div>',
        unsafe_allow_html=True,
    )

    tab_regions, tab_rgb_tex, tab_smo_edge = st.tabs(
        ["Indicators & 8 Regions", "RGB & Texture (LBP)", "Smoothness & Edge Continuity"]
    )

    with tab_regions:
        fig_reg = plot_regional_analysis(reg_res, theme="dark")
        st.pyplot(fig_reg, width="stretch")
        plt.close(fig_reg)

        r_col, i_col = st.columns([1.0, 1.1])
        with r_col:
            st.markdown("**Plain-English Regional Findings**")
            if morph["region_findings"]:
                for rf in morph["region_findings"]:
                    css_cls = "flagged" if rf["status"] == "flagged" else "watch"
                    st.markdown(
                        f'<div class="finding-row {css_cls}"><strong>{rf["label"]}</strong> ({rf["status"].upper()})<br/>'
                        f'<span style="font-size:0.88rem;color:#CBD5E1;">{rf["reason"]}</span></div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(
                    '<div class="finding-row clear"><strong>All 8 Regions Within Baseline</strong><br/>'
                    '<span style="font-size:0.88rem;color:#CBD5E1;">Skin texture and local smoothness across forehead, eyes, nose, cheeks, mouth, and chin look consistent.</span></div>',
                    unsafe_allow_html=True,
                )

        with i_col:
            st.markdown("**Why Each Indicator Scored This Way**")
            for ind in morph["indicators"]:
                dot = "🔴" if ind["normalized_score"] >= 0.45 else ("🟡" if ind["normalized_score"] >= 0.20 else "🟢")
                st.markdown(
                    f"**{dot} {ind['name']}** — `{ind['weighted_contribution']:.1f} / {ind['weight']*100:.0f} pts`  \n"
                    f"<span style='font-size:0.87rem;color:#94A3B8;'>{ind['explanation']}</span>",
                    unsafe_allow_html=True,
                )

    with tab_rgb_tex:
        st.markdown(
            "**RGB Distributions & Cross-Region Shifts:** Displays R/G/B intensity curves (mean and std dev) alongside "
            "Chi-Square/Bhattacharyya differences and per-region RGB dispersion."
        )
        fig_rgb = plot_rgb_analysis(rgb_res, theme="dark")
        st.pyplot(fig_rgb, width="stretch")
        plt.close(fig_rgb)

        fig_reg_rgb = plot_regional_rgb_spread(reg_res, theme="dark")
        st.pyplot(fig_reg_rgb, width="stretch")
        plt.close(fig_reg_rgb)

        st.markdown(
            "**Local Binary Patterns (LBP) Texture & Uniformity:** Encodes 8-neighbor micro-brightness transitions around every pixel. "
            "Blended morph skin loses natural pore transitions, lowering 59-bin uniform LBP entropy."
        )
        fig_tex = plot_texture_analysis(result["face_gray"], tex_res, theme="dark")
        st.pyplot(fig_tex, width="stretch")
        plt.close(fig_tex)

    with tab_smo_edge:
        st.markdown(
            "**Smoothness Analysis (Laplacian Variance, Local Variance & Gradient Magnitude):** "
            "Identifies over-smoothed facial skin zones and measures how strongly fine detail drops under Gaussian blur."
        )
        fig_smo = plot_smoothness_analysis(result["face_gray"], smo_res, theme="dark")
        st.pyplot(fig_smo, width="stretch")
        plt.close(fig_smo)

        st.markdown(
            "**Edge Continuity Analysis (Sobel, Canny & Laplacian):** Checks for broken edge fragments, "
            "faded interior facial edges, or sharp blending transitions around the boundary."
        )
        fig_edg = plot_edge_analysis(edg_res, theme="dark")
        st.pyplot(fig_edg, width="stretch")
        plt.close(fig_edg)

        for flag_msg in edg_res.get("continuity_flags", []):
            is_alert = any(k in flag_msg.lower() for k in ("broken", "faded", "jump"))
            cls_name = "watch" if is_alert else "clear"
            st.markdown(
                f'<div class="finding-row {cls_name}"><strong>Edge Continuity Check:</strong> '
                f'<span style="color:#CBD5E1;font-size:0.89rem;">{flag_msg}</span></div>',
                unsafe_allow_html=True,
            )


def _render_reports_view() -> None:
    result = st.session_state.get("last_result")
    if result is not None:
        meta = result["metadata"]
        morph = result["morphing"]
        st.markdown(
            f"""
            <div class="surface-card">
              <div class="metric-item-label">Active Analysis Ready for Export</div>
              <div style="font-size:1.06rem;font-weight:600;margin:0.2rem 0;">
                {meta['filename']} ({meta['width']}x{meta['height']} {meta['format']}) — Score: {morph['suspicion_score']:.1f}/100 ({morph['risk_tier']})
              </div>
              <div style="font-size:0.86rem;color:#94A3B8;">
                Includes original/processed images, Haar localization, all analysis charts, regional explanations, and mathematical formulas.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2, _ = st.columns([1.0, 1.0, 1.4])
        if c1.button("Generate 5-Page PDF Report", type="primary", width="stretch"):
            with st.spinner("Rendering forensic PDF..."):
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
        st.info("Analyze an image in Upload & Before/After first to export a PDF report.")

    st.markdown("### Saved PDF Reports")
    pdf_files = sorted(REPORTS_DIR.glob("*.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)
    if pdf_files:
        for p in pdf_files:
            r1, r2 = st.columns([3.0, 1.0])
            r1.markdown(f"**{p.name}** ({round(p.stat().st_size / 1024.0, 1)} KB)")
            r2.download_button(
                "Download PDF",
                data=p.read_bytes(),
                file_name=p.name,
                mime="application/pdf",
                key=f"dl_{p.name}",
                width="stretch",
            )
    else:
        st.caption("No PDF reports archived yet.")

    history = load_analysis_history()
    if history:
        st.markdown("### Recent Screening History")
        for item in history[:10]:
            st.markdown(
                f"- **{item['filename']}** ({item['timestamp']}) — **{item['suspicion_score']:.1f}/100** · {item['risk_tier']}"
            )


def main() -> None:
    st.set_page_config(
        page_title="Face Morphing Detection — Classical DIP",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _init_session_state()
    _inject_theme_css()
    active_view, stat_slot = _render_top_bar()

    if active_view == "Upload & Before/After":
        with st.container(key="view_upload_before_after"):
            _render_upload_and_before_after()
    elif active_view == "Results Dashboard":
        with st.container(key="view_results_dashboard"):
            _render_results_dashboard()
    else:
        with st.container(key="view_reports_archive"):
            _render_reports_view()

    _update_top_stats(stat_slot)


if __name__ == "__main__":
    main()
