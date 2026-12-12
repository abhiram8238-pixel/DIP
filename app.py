"""Minimalist Streamlit UI Shell for Classical RGB Face Morphing Screening."""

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

_LIGHT_PALETTE_CSS = """
<style>
.stApp {
  background-color: #F8FAFC;
  color: #0F172A;
}

/* Sample button color distinction (scoped cleanly to sample_btns_row) */
[class*="st-key-sample_btns_row"] div[data-testid="stHorizontalBlock"] > div:nth-child(1) .stButton > button {
  background-color: #ECFDF5;
  color: #065F46;
  border: 1px solid #6EE7B7;
  font-weight: 600;
}
[class*="st-key-sample_btns_row"] div[data-testid="stHorizontalBlock"] > div:nth-child(1) .stButton > button:hover {
  background-color: #D1FAE5;
  border-color: #10B981;
}
[class*="st-key-sample_btns_row"] div[data-testid="stHorizontalBlock"] > div:nth-child(2) .stButton > button {
  background-color: #FFF7ED;
  color: #9A3412;
  border: 1px solid #FDBA74;
  font-weight: 600;
}
[class*="st-key-sample_btns_row"] div[data-testid="stHorizontalBlock"] > div:nth-child(2) .stButton > button:hover {
  background-color: #FFEDD5;
  border-color: #EA580C;
}
[class*="st-key-eval_section"] .stButton > button {
  background-color: #0D9488;
  color: #FFFFFF;
  border: 1px solid #0F766E;
  font-weight: 600;
}
[class*="st-key-eval_section"] .stButton > button:hover {
  background-color: #0F766E;
}

/* Primary PDF CTA in rich Indigo-Violet */
.stButton > button[kind="primary"],
.stDownloadButton > button[kind="primary"] {
  background: linear-gradient(135deg, #4F46E5 0%, #6D28D9 100%);
  color: #FFFFFF;
  border: 1px solid #4338CA;
  font-weight: 600;
}
.stButton > button[kind="primary"]:hover,
.stDownloadButton > button[kind="primary"]:hover {
  background: linear-gradient(135deg, #4338CA 0%, #5B21B6 100%);
  border-color: #3730A3;
}

/* Module-coded light cards & badges */
.face-card {
  background: #FFFFFF;
  border: 1px solid #BFDBFE;
  border-top: 3px solid #2563EB;
  border-radius: 10px;
  padding: 0.75rem 0.75rem 0.45rem 0.75rem;
}

.score-card {
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-radius: 10px;
  padding: 1.05rem 1.15rem;
  margin-bottom: 0.7rem;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
}

.mod-pill {
  display: inline-block;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  padding: 0.2rem 0.6rem;
  border-radius: 999px;
  margin-bottom: 0.35rem;
}
.pill-blue   { background: #EFF6FF; color: #1D4ED8; border: 1px solid #93C5FD; }
.pill-indigo { background: #EEF2FF; color: #4338CA; border: 1px solid #A5B4FC; }
.pill-teal   { background: #F0FDFA; color: #0F766E; border: 1px solid #5EEAD4; }
.pill-amber  { background: #FFFBEB; color: #B45309; border: 1px solid #FCD34D; }
.pill-purple { background: #FAF5FF; color: #6D28D9; border: 1px solid #C4B5FD; }

.sem-badge {
  display: inline-block;
  font-size: 0.76rem;
  font-weight: 700;
  padding: 0.22rem 0.65rem;
  border-radius: 999px;
}
.sem-low  { background: #ECFDF5; color: #065F46; border: 1px solid #6EE7B7; }
.sem-med  { background: #FFFBEB; color: #92400E; border: 1px solid #FCD34D; }
.sem-high { background: #FEF2F2; color: #991B1B; border: 1px solid #FCA5A5; }

.sem-bar-track {
  width: 100%;
  height: 10px;
  background: #E2E8F0;
  border-radius: 999px;
  overflow: hidden;
  margin: 0.45rem 0 0.65rem 0;
}
.sem-bar-fill {
  height: 100%;
  border-radius: 999px;
}

.chart-header {
  display: flex;
  align-items: center;
  gap: 0.55rem;
  padding: 0.45rem 0.75rem;
  border-radius: 8px;
  margin: 0.6rem 0 0.35rem 0;
  font-weight: 600;
  font-size: 0.92rem;
}
</style>
"""


def _load_sample(path: Path) -> None:
    st.session_state["img_bytes"] = path.read_bytes()
    st.session_state["img_name"] = path.name
    st.session_state["pdf_bytes"] = None


def main() -> None:
    st.set_page_config(page_title="Face Morphing Detection", layout="centered")
    st.markdown(_LIGHT_PALETTE_CSS, unsafe_allow_html=True)

    if "img_bytes" not in st.session_state:
        st.session_state["img_bytes"] = None
        st.session_state["img_name"] = None
        st.session_state["pdf_bytes"] = None
        st.session_state["pdf_name"] = None

    st.title("Face Morphing Detection")
    st.caption("Classical RGB colour & texture screening (no AI/ML/DL)")

    # Upload + quick test sample triggers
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

    with st.container(key="sample_btns_row"):
        s1, s2, _ = st.columns([1.0, 1.0, 2.0])
        gen_sample = SAMPLES_DIR / "genuine" / "genuine_01.png"
        mor_sample = SAMPLES_DIR / "morphed" / "morphed_01.png"
        if gen_sample.exists() and s1.button("Try Genuine", width="stretch"):
            _load_sample(gen_sample)
            st.rerun()
        if mor_sample.exists() and s2.button("Try Morphed", width="stretch"):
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

        result = run_complete_pipeline(
            rgb=rgb,
            metadata=metadata,
            face_box=selected_box,
            threshold=DEFAULT_SCREENING_THRESHOLD,
        )
        preproc = result["preprocessing"]
        rules = result["rules"]

        # Semantic color scale derived directly from computed morphing suspicion score
        suspicion = float(rules["overall_score"])
        validity = round(max(0.0, min(100.0, 100.0 - suspicion)), 1)
        if suspicion < 45.0:
            sem_cls, sem_label = "sem-low", "Low Suspicion"
            bar_color, card_border = "#059669", "#10B981"
            msg_color = "#065F46"
            summary_txt = "Looks consistent with natural colour & skin texture."
        elif suspicion < 58.0:
            sem_cls, sem_label = "sem-med", "Medium Suspicion"
            bar_color, card_border = "#D97706", "#F59E0B"
            msg_color = "#92400E"
            summary_txt = "Moderate smoothing or colour-blending clues detected — review recommended."
        else:
            sem_cls, sem_label = "sem-high", "High Suspicion"
            bar_color, card_border = "#DC2626", "#EF4444"
            msg_color = "#991B1B"
            summary_txt = "Strong smoothing or colour-blending clues detected — review recommended."

        st.divider()
        col_img, col_score = st.columns([1.0, 1.35])

        with col_img:
            st.markdown(
                '<div class="face-card"><span class="mod-pill pill-blue">Face Detection · RGB</span>',
                unsafe_allow_html=True,
            )
            st.image(
                draw_face_boxes_rgb(rgb, [preproc["selected_box"]], selected_index=0),
                caption=metadata["filename"],
                width="stretch",
            )
            st.markdown("</div>", unsafe_allow_html=True)

        with col_score:
            st.markdown(
                f"""
                <div class="score-card" style="border-top: 3px solid {card_border};">
                  <div style="display:flex;align-items:center;justify-content:space-between;">
                    <span style="font-size:0.82rem;font-weight:600;color:#475569;text-transform:uppercase;letter-spacing:0.05em;">
                      Face Validity Score
                    </span>
                    <span class="sem-badge {sem_cls}">{sem_label}</span>
                  </div>
                  <div style="font-size:2.3rem;font-weight:700;color:#0F172A;margin-top:0.2rem;line-height:1.1;">
                    {validity:.1f} <span style="font-size:1.1rem;font-weight:500;color:#64748B;">/ 100</span>
                  </div>
                  <div class="sem-bar-track">
                    <div class="sem-bar-fill" style="width:{validity:.1f}%;background-color:{bar_color};"></div>
                  </div>
                  <p style="color:{msg_color};font-weight:600;margin:0.3rem 0 0.45rem 0;font-size:0.95rem;">
                    {summary_txt}
                  </p>
                  <div style="font-size:0.78rem;color:#64748B;">
                    Heuristic screening only (morph clue index: {suspicion:.1f}/100). Download the PDF report for full histograms, LBP maps, and formulas.
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # One-click PDF generation containing all technical data & plots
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

        # Keep visual charts neatly tucked away unless user wants to inspect them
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

    # Secondary collapsed dataset benchmark (zero clutter on main screen)
    with st.expander("Dataset Dev / Eval Evaluation", expanded=False):
        with st.container(key="eval_section"):
            ds_dir = st.text_input("Dataset folder (genuine/ & morphed/)", value=str(SAMPLES_DIR))
            if st.button("Run Dev / Eval Split"):
                try:
                    ev = evaluate_labelled_dataset(ds_dir, dev_ratio=0.5, seed=42)
                    st.caption(f"Threshold tuned on Dev only: {ev['tuned_threshold']:.2f}")
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Dev FAR", f"{ev['dev']['far']*100:.1f}%")
                    c2.metric("Dev Miss", f"{ev['dev']['miss_rate']*100:.1f}%")
                    c3.metric("Eval FAR", f"{ev['eval']['far']*100:.1f}%")
                    c4.metric("Eval Miss", f"{ev['eval']['miss_rate']*100:.1f}%")
                except (FileNotFoundError, ValueError, ImageValidationError) as exc:
                    st.error(str(exc))


if __name__ == "__main__":
    main()
