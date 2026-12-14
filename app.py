"""Presentable Light-Theme Streamlit UI Shell for Classical RGB Face Morphing Screening."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

from modules.colour_preprocessing import (
    create_manual_face_box,
    detect_faces_rgb,
    draw_face_boxes_rgb,
)
from modules.input_validation import ImageValidationError, validate_and_load_bytes
from modules.rule_reporting import (
    DEFAULT_SCREENING_THRESHOLD,
    build_before_after_figure,
    build_block_ranking_figure,
    build_histogram_figure,
    build_lbp_figure,
    evaluate_labelled_dataset,
    generate_visual_pdf_report,
    run_complete_pipeline,
)

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLES_DIR = PROJECT_ROOT / "samples"
DATASET_DIR = PROJECT_ROOT / "dataset"

_PRESENTABLE_LIGHT_CSS = """
<style>
.stApp {
  background: linear-gradient(180deg, #F1F5F9 0%, #F8FAFC 45%, #FFFFFF 100%);
  color: #0F172A;
}

#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
div[data-testid="stToolbarActions"] { display: none; }
header[data-testid="stHeader"] {
  background: rgba(248, 250, 252, 0.85);
  backdrop-filter: blur(8px);
}

div[data-testid="stMainBlockContainer"],
.block-container {
  padding-top: 2.8rem !important;
  padding-bottom: 2.8rem !important;
  max-width: 1060px !important;
}

/* Header Card */
.app-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-left: 5px solid #2563EB;
  border-radius: 14px;
  padding: 1.15rem 1.5rem;
  margin-bottom: 1.1rem;
  box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
}
.app-title {
  font-size: 1.55rem;
  font-weight: 800;
  color: #0F172A;
  letter-spacing: -0.02em;
  margin: 0;
  line-height: 1.2;
}
.app-subtitle {
  font-size: 0.9rem;
  color: #475569;
  margin: 0.25rem 0 0 0;
}
.tech-badge {
  font-size: 0.74rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: #0F766E;
  background: #F0FDFA;
  border: 1px solid #99F6E4;
  border-radius: 999px;
  padding: 0.35rem 0.85rem;
  white-space: nowrap;
}

/* Native bordered Streamlit containers styled cleanly */
[class*="st-key-upload_panel"] {
  background: #FFFFFF;
  border: 1px solid #E2E8F0 !important;
  border-radius: 14px !important;
  padding: 0.9rem 1.1rem !important;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
  margin-bottom: 0.9rem;
}

[class*="st-key-face_panel"] {
  background: #FFFFFF;
  border: 1px solid #BFDBFE !important;
  border-top: 4px solid #2563EB !important;
  border-radius: 14px !important;
  padding: 0.9rem !important;
  box-shadow: 0 4px 14px rgba(37, 99, 235, 0.06);
}

[class*="st-key-score_panel"] {
  background: #FFFFFF;
  border: 1px solid #E2E8F0 !important;
  border-radius: 14px !important;
  padding: 1.1rem 1.25rem !important;
  box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
}

/* Scoped sample button palettes */
[class*="st-key-sample_col"] .stButton:nth-of-type(1) > button,
[class*="st-key-btn_genuine"] .stButton > button {
  background-color: #ECFDF5;
  color: #065F46;
  border: 1px solid #6EE7B7;
  border-radius: 10px;
  font-weight: 600;
}
[class*="st-key-btn_genuine"] .stButton > button:hover {
  background-color: #D1FAE5;
  border-color: #10B981;
}

[class*="st-key-btn_morphed"] .stButton > button {
  background-color: #FFF7ED;
  color: #9A3412;
  border: 1px solid #FDBA74;
  border-radius: 10px;
  font-weight: 600;
}
[class*="st-key-btn_morphed"] .stButton > button:hover {
  background-color: #FFEDD5;
  border-color: #EA580C;
}

/* Primary PDF CTA in rich Indigo-Violet */
.stButton > button[kind="primary"],
.stDownloadButton > button[kind="primary"] {
  background: linear-gradient(135deg, #4F46E5 0%, #6D28D9 100%);
  color: #FFFFFF;
  border: 1px solid #4338CA;
  border-radius: 10px;
  font-weight: 600;
  padding: 0.55rem 1rem;
}
.stButton > button[kind="primary"]:hover,
.stDownloadButton > button[kind="primary"]:hover {
  background: linear-gradient(135deg, #4338CA 0%, #5B21B6 100%);
  box-shadow: 0 6px 16px rgba(79, 70, 229, 0.22);
}

[class*="st-key-eval_section"] .stButton > button {
  background-color: #0D9488;
  color: #FFFFFF;
  border: 1px solid #0F766E;
  border-radius: 10px;
  font-weight: 600;
}
[class*="st-key-eval_section"] .stButton > button:hover {
  background-color: #0F766E;
}

.mod-pill {
  display: inline-block;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  padding: 0.22rem 0.65rem;
  border-radius: 999px;
}
.pill-blue   { background: #EFF6FF; color: #1D4ED8; border: 1px solid #93C5FD; }
.pill-indigo { background: #EEF2FF; color: #4338CA; border: 1px solid #A5B4FC; }
.pill-teal   { background: #F0FDFA; color: #0F766E; border: 1px solid #5EEAD4; }
.pill-purple { background: #FAF5FF; color: #6D28D9; border: 1px solid #C4B5FD; }

.sem-badge {
  display: inline-block;
  font-size: 0.78rem;
  font-weight: 700;
  padding: 0.24rem 0.72rem;
  border-radius: 999px;
}
.sem-low  { background: #ECFDF5; color: #065F46; border: 1px solid #6EE7B7; }
.sem-med  { background: #FFFBEB; color: #92400E; border: 1px solid #FCD34D; }
.sem-high { background: #FEF2F2; color: #991B1B; border: 1px solid #FCA5A5; }

.sem-bar-track {
  width: 100%;
  height: 12px;
  background: #E2E8F0;
  border-radius: 999px;
  overflow: hidden;
  margin: 0.5rem 0 0.75rem 0;
}
.sem-bar-fill {
  height: 100%;
  border-radius: 999px;
}

.chart-header {
  display: flex;
  align-items: center;
  gap: 0.55rem;
  padding: 0.45rem 0.8rem;
  border-radius: 9px;
  margin: 0.65rem 0 0.4rem 0;
  font-weight: 600;
}
</style>
"""


def _load_sample(path: Path) -> None:
    st.session_state["img_bytes"] = path.read_bytes()
    st.session_state["img_name"] = path.name
    st.session_state["pdf_bytes"] = None


def main() -> None:
    st.set_page_config(page_title="Face Morphing Detection", layout="wide")
    st.markdown(_PRESENTABLE_LIGHT_CSS, unsafe_allow_html=True)

    if "img_bytes" not in st.session_state:
        st.session_state["img_bytes"] = None
        st.session_state["img_name"] = None
        st.session_state["pdf_bytes"] = None
        st.session_state["pdf_name"] = None

    st.markdown(
        """
        <div class="app-header">
          <div>
            <div class="app-title">Face Morphing Detection</div>
            <p class="app-subtitle">Classical 8-bit RGB colour, histogram &amp; LBP texture screening</p>
          </div>
          <span class="tech-badge">Classical DIP · Zero AI / ML</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Clean Upload & Quick Samples Card
    with st.container(key="upload_panel", border=True):
        up_col, sample_col = st.columns([2.1, 1.0], gap="medium")
        with up_col:
            uploaded = st.file_uploader(
                "Upload a face photo (JPG, JPEG, PNG)",
                type=["jpg", "jpeg", "png"],
            )
            if uploaded is not None:
                raw = uploaded.getvalue()
                if raw != st.session_state["img_bytes"]:
                    st.session_state["img_bytes"] = raw
                    st.session_state["img_name"] = uploaded.name
                    st.session_state["pdf_bytes"] = None

        with sample_col:
            st.markdown(
                "<div style='font-size:0.82rem;font-weight:600;color:#475569;margin-bottom:0.45rem;'>Quick Demo Samples</div>",
                unsafe_allow_html=True,
            )
            gen_sample = SAMPLES_DIR / "genuine" / "genuine_01.png"
            mor_sample = SAMPLES_DIR / "morphed" / "morphed_01.png"
            with st.container(key="btn_genuine"):
                if gen_sample.exists() and st.button("Try Genuine", width="stretch"):
                    _load_sample(gen_sample)
                    st.rerun()
            with st.container(key="btn_morphed"):
                if mor_sample.exists() and st.button("Try Morphed", width="stretch"):
                    _load_sample(mor_sample)
                    st.rerun()

    raw_bytes = st.session_state.get("img_bytes")
    filename = st.session_state.get("img_name") or "input.png"

    if raw_bytes:
        try:
            rgb, metadata = validate_and_load_bytes(raw_bytes, filename=filename)
        except ImageValidationError as exc:
            st.error(f"Could not read image: {exc}")
            return

        img_h, img_w = rgb.shape[:2]
        auto_boxes = detect_faces_rgb(rgb)
        selected_box = auto_boxes[0] if auto_boxes else None

        # Optional face selection / manual adjustment tucked quietly away unless needed
        if len(auto_boxes) > 1 or selected_box is None:
            with st.expander("Face Region Selection", expanded=(selected_box is None)):
                if len(auto_boxes) > 1:
                    opts = [f"Face #{b.index + 1} ({b.w}x{b.h})" for b in auto_boxes]
                    picked = st.selectbox("Detected faces", opts)
                    selected_box = auto_boxes[opts.index(picked)]
                if st.checkbox("Adjust box manually", value=(selected_box is None)):
                    mc1, mc2, mc3, mc4 = st.columns(4)
                    def_w, def_h = max(48, img_w // 2), max(48, img_h // 2)
                    max_x, max_y = max(1, img_w - 32), max(1, img_h - 32)
                    mx = mc1.slider("X", 0, max_x, min(max_x, max(0, (img_w - def_w) // 2)))
                    my = mc2.slider("Y", 0, max_y, min(max_y, max(0, (img_h - def_h) // 2)))
                    mw = mc3.slider("W", 32, max(33, img_w - mx), min(max(33, img_w - mx), def_w))
                    mh = mc4.slider("H", 32, max(33, img_h - my), min(max(33, img_h - my), def_h))
                    selected_box = create_manual_face_box(rgb, mx, my, mw, mh, source="manual")

        active_threshold = float(st.session_state.get("active_threshold", DEFAULT_SCREENING_THRESHOLD))
        result = run_complete_pipeline(
            rgb=rgb,
            metadata=metadata,
            face_box=selected_box,
            threshold=active_threshold,
        )
        preproc = result["preprocessing"]
        rules = result["rules"]

        # Semantic color scale aligned cleanly with active threshold
        suspicion = float(rules["overall_score"])
        validity = round(max(0.0, min(100.0, 100.0 - suspicion)), 1)
        high_cutoff = max(active_threshold + 10.0, 56.0)
        if suspicion < active_threshold:
            sem_cls, sem_label = "sem-low", "Low Suspicion"
            bar_color, msg_color = "#059669", "#065F46"
            summary_txt = "Looks consistent with natural colour & skin texture."
        elif suspicion < high_cutoff:
            sem_cls, sem_label = "sem-med", "Medium Suspicion"
            bar_color, msg_color = "#D97706", "#92400E"
            summary_txt = "Moderate smoothing or colour-blending clues detected — review recommended."
        else:
            sem_cls, sem_label = "sem-high", "High Suspicion"
            bar_color, msg_color = "#DC2626", "#991B1B"
            summary_txt = "Strong smoothing or colour-blending clues detected — review recommended."

        col_img, col_score = st.columns([1.0, 1.4], gap="medium")

        with col_img:
            with st.container(key="face_panel", border=True):
                st.markdown(
                    '<span class="mod-pill pill-blue" style="margin-bottom:0.45rem;">Face Detection · RGB</span>',
                    unsafe_allow_html=True,
                )
                st.image(
                    draw_face_boxes_rgb(rgb, [preproc["selected_box"]], selected_index=0),
                    caption=f"{metadata['filename']} ({metadata['width']}x{metadata['height']})",
                    width="stretch",
                )

        with col_score:
            with st.container(key="score_panel", border=True):
                st.markdown(
                    f"""
                    <div style="display:flex;align-items:center;justify-content:space-between;">
                      <span style="font-size:0.8rem;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.05em;">
                        Face Validity Score
                      </span>
                      <span class="sem-badge {sem_cls}">{sem_label}</span>
                    </div>
                    <div style="font-size:2.55rem;font-weight:800;color:#0F172A;margin-top:0.25rem;line-height:1.1;">
                      {validity:.1f} <span style="font-size:1.15rem;font-weight:500;color:#64748B;">/ 100</span>
                    </div>
                    <div class="sem-bar-track">
                      <div class="sem-bar-fill" style="width:{validity:.1f}%;background-color:{bar_color};"></div>
                    </div>
                    <p style="color:{msg_color};font-weight:600;margin:0.25rem 0 0.55rem 0;font-size:0.96rem;">
                      {summary_txt}
                    </p>
                    <div style="font-size:0.8rem;color:#64748B;margin-bottom:0.85rem;">
                      Heuristic screening only (morph clue index: {suspicion:.1f}/100, cutoff: {active_threshold:.1f}). Download the PDF report for full histograms, LBP maps, and formulas.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if st.session_state.get("pdf_bytes") is None:
                    if st.button("Prepare Technical PDF Report", type="primary", width="stretch"):
                        with st.spinner("Generating PDF report..."):
                            pdf_p = generate_visual_pdf_report(result)
                            st.session_state["pdf_bytes"] = pdf_p.read_bytes()
                            st.session_state["pdf_name"] = pdf_p.name
                        st.rerun()
                else:
                    st.download_button(
                        "Download Full Technical PDF Report",
                        data=st.session_state["pdf_bytes"],
                        file_name=st.session_state["pdf_name"],
                        mime="application/pdf",
                        type="primary",
                        width="stretch",
                    )

        # Optional signal-processing visuals collapsed cleanly below
        with st.expander("View Signal-Processing Charts", expanded=False):
            chart_sections = [
                (
                    "Smoothness & Region Ranking",
                    "pill-purple",
                    "#FAF5FF",
                    "#C4B5FD",
                    "#5B21B6",
                    build_block_ranking_figure(preproc["face_rgb"], rules),
                ),
                (
                    "RGB Histogram Analysis",
                    "pill-indigo",
                    "#EEF2FF",
                    "#A5B4FC",
                    "#3730A3",
                    build_histogram_figure(result["histogram"]),
                ),
                (
                    "LBP Texture Analysis (Per RGB Channel)",
                    "pill-teal",
                    "#F0FDFA",
                    "#5EEAD4",
                    "#0F766E",
                    build_lbp_figure(preproc["face_rgb"], result["lbp"]),
                ),
                (
                    "Face Detection & Colour Preprocessing",
                    "pill-blue",
                    "#EFF6FF",
                    "#93C5FD",
                    "#1D4ED8",
                    build_before_after_figure(preproc),
                ),
            ]
            for label, pill_cls, bg_hex, border_hex, text_hex, fig in chart_sections:
                st.markdown(
                    f'<div class="chart-header" style="background:{bg_hex};border:1px solid {border_hex};color:{text_hex};">'
                    f'<span class="mod-pill {pill_cls}" style="margin:0;">{label}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                st.pyplot(fig, width="stretch")
                plt.close(fig)

    # Secondary collapsed dataset benchmark & non-ML statistical calibration
    has_eval = st.session_state.get("last_eval") is not None
    with st.expander("Dataset Calibration & Evaluation (No ML)", expanded=has_eval):
        with st.container(key="eval_section"):
            st.caption(
                "Calibrates cutoff threshold τ strictly on the Development split (sample statistics & "
                "balanced-error sweep — zero ML/AI models) and validates unchanged on Evaluation."
            )
            default_ds = str(DATASET_DIR if DATASET_DIR.exists() else SAMPLES_DIR)
            preset = st.radio(
                "Choose dataset",
                ["Benchmark Dataset (dataset/)", "Quick Fixture (samples/)", "Custom folder"],
                horizontal=True,
                index=0 if DATASET_DIR.exists() else 1,
            )
            if preset == "Benchmark Dataset (dataset/)":
                ds_dir = str(DATASET_DIR)
            elif preset == "Quick Fixture (samples/)":
                ds_dir = str(SAMPLES_DIR)
            else:
                ds_dir = st.text_input("Dataset folder (genuine/ & morphed/)", value=default_ds)

            col_cal, col_rst = st.columns([2.2, 1.0])
            with col_cal:
                run_cal = st.button("Calibrate & Run Dev / Eval Split", width="stretch")
            with col_rst:
                active_t = float(st.session_state.get("active_threshold", DEFAULT_SCREENING_THRESHOLD))
                if abs(active_t - DEFAULT_SCREENING_THRESHOLD) > 1e-6:
                    if st.button(f"Reset Default ({DEFAULT_SCREENING_THRESHOLD:.1f})", width="stretch"):
                        st.session_state["active_threshold"] = DEFAULT_SCREENING_THRESHOLD
                        st.session_state["pdf_bytes"] = None
                        st.rerun()

            if run_cal:
                try:
                    ev = evaluate_labelled_dataset(ds_dir, dev_ratio=0.5, seed=42)
                    st.session_state["last_eval"] = ev
                    st.session_state["active_threshold"] = float(ev["tuned_threshold"])
                    st.session_state["pdf_bytes"] = None
                    st.rerun()
                except (FileNotFoundError, ValueError, ImageValidationError) as exc:
                    st.error(str(exc))

            ev = st.session_state.get("last_eval")
            if ev is not None:
                cnt = ev["counts"]
                gb = ev["genuine_baseline"]
                def_eval = ev["default_threshold_eval"]
                st.caption(
                    f"Dataset: {cnt['total']} images ({cnt['genuine']} genuine, {cnt['morphed']} morphed) | "
                    f"Calibrated τ = {ev['tuned_threshold']:.2f} (active) | "
                    f"Dev genuine baseline: {gb['mean_score']:.1f} ± {gb['std_score']:.1f}"
                )
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Dev FAR", f"{ev['dev']['far']*100:.1f}%")
                c2.metric("Dev Miss", f"{ev['dev']['miss_rate']*100:.1f}%")
                c3.metric("Eval FAR", f"{ev['eval']['far']*100:.1f}%")
                c4.metric("Eval Miss", f"{ev['eval']['miss_rate']*100:.1f}%")
                st.caption(
                    f"Uncalibrated default ({DEFAULT_SCREENING_THRESHOLD:.1f}) Eval Miss: {def_eval['miss_rate']*100:.1f}% "
                    f"→ Calibrated ({ev['tuned_threshold']:.2f}) Eval Miss: {ev['eval']['miss_rate']*100:.1f}%"
                )


if __name__ == "__main__":
    main()
