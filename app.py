"""PixelMorph — Clean Classical DIP Face Morphing Detection Workstation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from modules.face_detection import (
    FaceCandidate,
    create_manual_candidate,
    detect_faces_haar,
    draw_face_detections,
)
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

VIEWS = ["Analyze", "Forensic Breakdown", "Reports"]


def _inject_theme_css() -> None:
    if CSS_PATH.exists():
        st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "nav_view": "Analyze",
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
        st.error(f"Sample fixture not found: {sample_path}")
        return
    st.session_state["loaded_bytes"] = sample_path.read_bytes()
    st.session_state["loaded_filename"] = sample_path.name
    st.session_state["last_result"] = None
    st.session_state["last_pdf_path"] = None
    st.session_state["last_pdf_bytes"] = None
    st.session_state["nav_view"] = "Analyze"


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
          <div><span class="metric-item-label">Active Score </span><span class="metric-item-val">{score_txt}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_top_bar() -> tuple[str, Any]:
    st.markdown(
        """
        <div class="brand-bar">
          <div>
            <div class="brand-title">PixelMorph</div>
            <div class="brand-subtitle">Face Morphing Detection via Pixel-Level Digital Image Processing</div>
          </div>
          <span class="brand-chip">Pure DIP · Zero AI / ML</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nav_col, stat_col = st.columns([1.15, 1.25])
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


def _render_analyze_view() -> None:
    in_col, sample_col = st.columns([1.55, 1.0])
    with in_col:
        input_mode = st.radio(
            "Input",
            ["Upload Image", "Webcam"],
            horizontal=True,
            label_visibility="collapsed",
        )
        if input_mode == "Upload Image":
            uploaded = st.file_uploader(
                "Drop a JPG, JPEG, or PNG portrait (max 20 MB)",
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
            "<div style='font-size:0.84rem;color:#4B5563;margin-bottom:0.45rem;font-weight:500;'>Quick Test Samples</div>",
            unsafe_allow_html=True,
        )
        s1, s2 = st.columns(2)
        if s1.button("Genuine Sample", width="stretch"):
            _load_sample(SAMPLES_DIR / "sample_genuine.png")
            st.rerun()
        if s2.button("Morphed Sample", width="stretch"):
            _load_sample(SAMPLES_DIR / "sample_morphed_sim.png")
            st.rerun()
        st.caption("Haar Cascade detection, RGB moments, LBP texture, smoothness, edges, and 8-region scoring run locally.")

    raw_bytes = st.session_state.get("loaded_bytes")
    filename = st.session_state.get("loaded_filename") or "image.png"

    if not raw_bytes:
        st.info("Upload an image above or click a quick test sample to run the DIP analysis.")
        return

    try:
        rgb_image, metadata = load_image_from_bytes(raw_bytes, filename=filename)
    except ImageValidationError as exc:
        st.error(f"Invalid image: {exc}")
        return

    img_h, img_w = rgb_image.shape[:2]

    # Advanced filter & Haar settings collapsed by default to keep UI uncluttered
    with st.expander("Detection & Preprocessing Settings", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            loc_mode = st.radio("Face Localization", ["Automatic (Haar)", "Manual ROI"])
            haar_scale = st.slider("Haar scaleFactor", 1.05, 1.30, 1.10, 0.01)
            haar_neighbors = st.slider("Haar minNeighbors", 2, 10, 5, 1)
        with c2:
            padding_ratio = st.slider("Crop Padding", 0.05, 0.35, 0.20, 0.05)
            gauss_ksize = st.select_slider("Gaussian Kernel", options=[3, 5, 7, 9], value=5)
            gauss_sigma = st.slider("Gaussian Sigma", 0.5, 3.0, 1.2, 0.1)
        with c3:
            median_ksize = st.select_slider("Median Kernel", options=[3, 5, 7], value=5)
            clahe_clip = st.slider("CLAHE Clip Limit", 1.0, 5.0, 2.0, 0.25)
            bilateral_sc = st.slider("Bilateral sigmaColor", 15.0, 90.0, 45.0, 5.0)

    auto_candidates: list[FaceCandidate] = []
    if loc_mode == "Automatic (Haar)":
        auto_candidates = detect_faces_haar(
            rgb_image,
            scale_factor=haar_scale,
            min_neighbors=haar_neighbors,
        )

    manual_bbox: tuple[int, int, int, int] | None = None
    selected_face_index = 0

    if loc_mode == "Automatic (Haar)" and auto_candidates:
        if len(auto_candidates) > 1:
            labels = [
                f"Face #{c.index + 1} ({c.w}x{c.h} px via {c.source})"
                for c in auto_candidates
            ]
            chosen = st.selectbox("Multiple faces detected:", labels)
            selected_face_index = labels.index(chosen)
        preview_vis = draw_face_detections(
            rgb_image, auto_candidates, selected_index=selected_face_index
        )
    else:
        if loc_mode == "Automatic (Haar)" and not auto_candidates:
            st.warning("Haar Cascade found no frontal face automatically. Adjust the manual ROI sliders below.")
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
        preview_vis = draw_face_detections(
            rgb_image,
            [create_manual_candidate(rgb_image, mx, my, mw, mh, index=0)],
            selected_index=0,
        )

    cfg = PreprocessingConfig(
        target_size=(256, 256),
        gaussian_ksize=int(gauss_ksize),
        gaussian_sigma=float(gauss_sigma),
        median_ksize=int(median_ksize),
        clahe_clip_limit=float(clahe_clip),
        bilateral_sigma_color=float(bilateral_sc),
        bilateral_sigma_space=float(bilateral_sc),
    )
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
    morph = result["morphing"]

    # Clean 2-column primary stage: Visual Localization + Instant Result Card
    left_stage, right_stage = st.columns([1.25, 1.0])

    with left_stage:
        v1, v2, v3 = st.columns([1.15, 1.15, 0.85])
        v1.image(rgb_image, caption=f"Original ({img_w}x{img_h})", width="stretch")
        v2.image(preview_vis, caption=f"Localized ({result['selected_face_source']})", width="stretch")
        v3.image(result["face_rgb"], caption="256x256 Raw Crop", width="stretch")

    with right_stage:
        st.markdown(
            f"""
            <div class="surface-card">
              <div class="metric-item-label">Heuristic Suspicion Score</div>
              <div style="display:flex;align-items:baseline;gap:0.45rem;flex-wrap:wrap;margin:0.25rem 0 0.55rem 0;">
                <span style="font-family:ui-monospace,monospace;font-size:2.2rem;font-weight:800;color:#111827;white-space:nowrap;">
                  {morph['suspicion_score']:.2f}
                </span>
                <span style="color:#6B7280;font-size:0.98rem;white-space:nowrap;">/ 100</span>
                <span style="margin-left:auto;">{_tier_badge(morph['tier_code'], morph['risk_tier'])}</span>
              </div>
              <p style="font-size:0.88rem;color:#4B5563;margin:0 0 0.75rem 0;line-height:1.45;">
                {morph['summary_statement']}
              </p>
              <div style="font-size:0.8rem;color:#6B7280;font-family:ui-monospace,monospace;">
                File: {metadata['filename']} · Size: {metadata['file_size_kb']} KB · Flagged Zones: {len(morph['flagged_regions'])}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        act1, act2 = st.columns(2)
        if act1.button("Full Breakdown →", type="primary", width="stretch"):
            st.session_state["nav_view"] = "Forensic Breakdown"
            st.rerun()
        if act2.button("Export PDF Report", width="stretch"):
            pdf_path = generate_pdf_report(result)
            st.session_state["last_pdf_path"] = str(pdf_path)
            st.session_state["last_pdf_bytes"] = pdf_path.read_bytes()
            _record_history_once(result, pdf_path=str(pdf_path))
            st.session_state["nav_view"] = "Reports"
            st.rerun()

    st.markdown(
        f'<div class="disclaimer-note"><strong>Disclaimer:</strong> {morph["disclaimer"]}</div>',
        unsafe_allow_html=True,
    )

    with st.expander("Preprocessing Before & After Comparisons (Gaussian, Median, CLAHE, Noise Residual)", expanded=False):
        fig_prep = plot_preprocessing_grid(result["preprocessing"], theme="light")
        st.pyplot(fig_prep, width="stretch")
        plt.close(fig_prep)
        cmp_rows = [
            {"Comparison": name.replace("_", " ").title(), **metrics}
            for name, metrics in result["preprocessing"]["comparisons"].items()
        ]
        st.dataframe(pd.DataFrame(cmp_rows), width="stretch", hide_index=True)


def _render_breakdown_view() -> None:
    result = st.session_state.get("last_result")
    if result is None:
        st.info("No active image analyzed yet. Load or upload an image in the Analyze view first.")
        if st.button("Go to Analyze", type="primary"):
            st.session_state["nav_view"] = "Analyze"
            st.rerun()
        return

    morph = result["morphing"]
    rgb_res = result["rgb"]
    tex_res = result["texture"]
    smo_res = result["smoothness"]
    edg_res = result["edge"]
    reg_res = result["region"]

    # Clean balanced top row: Score summary + Indicator chart
    c_score, c_chart = st.columns([1.0, 1.7])
    with c_score:
        st.markdown(
            f"""
            <div class="surface-card" style="height:100%;">
              <div class="metric-item-label">{result['metadata']['filename']} · {result['selected_face_source']}</div>
              <div style="display:flex;align-items:baseline;gap:0.5rem;margin:0.35rem 0 0.55rem 0;">
                <span style="font-family:ui-monospace,monospace;font-size:2.4rem;font-weight:800;color:#111827;">
                  {morph['suspicion_score']:.2f}
                </span>
                <span style="color:#6B7280;">/ 100</span>
              </div>
              <div style="margin-bottom:0.7rem;">{_tier_badge(morph['tier_code'], morph['risk_tier'])}</div>
              <p style="font-size:0.88rem;color:#4B5563;line-height:1.45;margin:0;">
                {morph['summary_statement']}
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_chart:
        fig_ind = plot_morphing_indicators(morph, theme="light")
        st.pyplot(fig_ind, width="stretch")
        plt.close(fig_ind)

    st.markdown(
        f'<div class="disclaimer-note"><strong>Disclaimer:</strong> {morph["disclaimer"]}</div>',
        unsafe_allow_html=True,
    )

    tab_ind, tab_rgb_tex, tab_smo_edg, tab_metrics = st.tabs(
        ["Indicators & 8 Regions", "RGB & LBP Texture", "Smoothness & Edges", "Full Telemetry"]
    )

    with tab_ind:
        fig_reg = plot_regional_analysis(reg_res, theme="light")
        st.pyplot(fig_reg, width="stretch")
        plt.close(fig_reg)

        col_findings, col_ind = st.columns([1.0, 1.15])
        with col_findings:
            st.markdown("**Regional Explanations**")
            if morph["region_findings"]:
                for rf in morph["region_findings"]:
                    css_cls = "flagged" if rf["status"] == "flagged" else "watch"
                    st.markdown(
                        f'<div class="finding-row {css_cls}"><strong>{rf["label"]}</strong> ({rf["status"].upper()})<br/>'
                        f'<span style="font-size:0.85rem;color:#4B5563;">{rf["reason"]}</span></div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(
                    '<div class="finding-row clear"><strong>All 8 Regions Within Baseline</strong><br/>'
                    '<span style="font-size:0.85rem;color:#4B5563;">No regional over-smoothing or LBP entropy collapse detected.</span></div>',
                    unsafe_allow_html=True,
                )

        with col_ind:
            st.markdown("**Weighted Indicator Details**")
            for ind in morph["indicators"]:
                with st.expander(
                    f"{ind['name']} — {ind['weighted_contribution']:.2f}/{ind['weight']*100:.0f} pts",
                    expanded=False,
                ):
                    st.write(ind["explanation"])
                    st.json(ind["measurements"])

        reg_rows = [
            {
                "Region": r["label"],
                "Status": r["status"].upper(),
                "RGB Std": r["mean_rgb_std"],
                "LBP Entropy": r["lbp_entropy_59"],
                "Local Var": r["local_variance_mean"],
                "Laplacian Var": r["laplacian_variance"],
                "Sobel Mean": r["sobel_mean"],
                "Deviation": r["deviation_score"],
            }
            for r in reg_res["regions"].values()
        ]
        st.dataframe(pd.DataFrame(reg_rows), width="stretch", hide_index=True)

    with tab_rgb_tex:
        fig_rgb = plot_rgb_analysis(rgb_res, theme="light")
        st.pyplot(fig_rgb, width="stretch")
        plt.close(fig_rgb)

        c_rows = [{"Channel": k, **v} for k, v in rgb_res["channel_stats"].items()]
        st.dataframe(pd.DataFrame(c_rows), width="stretch", hide_index=True)

        fig_tex = plot_texture_analysis(result["face_gray"], tex_res, theme="light")
        st.pyplot(fig_tex, width="stretch")
        plt.close(fig_tex)

    with tab_smo_edg:
        fig_smo = plot_smoothness_analysis(result["face_gray"], smo_res, theme="light")
        st.pyplot(fig_smo, width="stretch")
        plt.close(fig_smo)

        sm = smo_res["metrics"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Norm Laplacian Var", f"{sm['core_lap_var_normalized']:.4f}")
        m2.metric("Gaussian Blur Decay", f"{sm['blur_attenuation_ratio']*100:.1f}%")
        m3.metric("Flat Pixel Ratio", f"{sm['flat_pixel_ratio']*100:.1f}%")
        m4.metric("Gradient Mean", f"{sm['gradient_mean']:.2f}")

        fig_edg = plot_edge_analysis(edg_res, theme="light")
        st.pyplot(fig_edg, width="stretch")
        plt.close(fig_edg)

        em = edg_res["metrics"]
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Sobel Mean", f"{em['sobel_mean_magnitude']:.2f}")
        e2.metric("Canny Density", f"{em['canny_fixed_density']*100:.2f}%")
        e3.metric("Core Zero-Crossings", f"{em['interior_zero_crossing_density']:.4f}")
        e4.metric("Boundary / Core Ratio", f"{em['boundary_transition_ratio']:.2f}x")

    with tab_metrics:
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


def _render_reports_view() -> None:
    result = st.session_state.get("last_result")

    if result is not None:
        meta = result["metadata"]
        morph = result["morphing"]
        st.markdown(
            f"""
            <div class="surface-card">
              <div class="metric-item-label">Current Analysis Ready for Export</div>
              <div style="font-size:1.08rem;font-weight:600;margin:0.2rem 0;">{meta['filename']} ({meta['width']}x{meta['height']} {meta['format']})</div>
              <div style="font-size:0.86rem;color:#4B5563;">
                Score: <strong>{morph['suspicion_score']:.2f}/100</strong> ({morph['risk_tier']}) · SHA-256: <code>{meta['sha256'][:16]}...</code>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2, _ = st.columns([1.0, 1.0, 1.5])
        if c1.button("Generate 5-Page PDF Report", type="primary", width="stretch"):
            with st.spinner("Generating forensic PDF..."):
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
        st.info("Analyze an image first to export a new 5-page PDF report.")

    st.markdown("### Saved PDF Reports")
    pdf_files = sorted(REPORTS_DIR.glob("*.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)
    if pdf_files:
        for p in pdf_files:
            r1, r2, r3 = st.columns([2.4, 0.8, 1.0])
            r1.markdown(f"**{p.name}**")
            r2.caption(f"{round(p.stat().st_size / 1024.0, 1)} KB")
            r3.download_button(
                "Download PDF",
                data=p.read_bytes(),
                file_name=p.name,
                mime="application/pdf",
                key=f"dl_{p.name}",
                width="stretch",
            )
    else:
        st.caption("No PDF files archived yet.")

    history = load_analysis_history()
    if history:
        st.markdown("### Analysis History")
        df_h = pd.DataFrame(history)[
            ["timestamp", "filename", "dimensions", "face_source", "suspicion_score", "risk_tier"]
        ]
        df_h.columns = ["Timestamp", "Filename", "Dimensions", "Localization", "Score", "Tier"]
        st.dataframe(df_h, width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="PixelMorph — Classical DIP Face Forensics",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _init_session_state()
    _inject_theme_css()
    active_view, stat_slot = _render_top_bar()

    if active_view == "Analyze":
        _render_analyze_view()
    elif active_view == "Forensic Breakdown":
        _render_breakdown_view()
    else:
        _render_reports_view()

    _update_top_stats(stat_slot)


if __name__ == "__main__":
    main()
