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


def _load_sample(path: Path) -> None:
    st.session_state["img_bytes"] = path.read_bytes()
    st.session_state["img_name"] = path.name
    st.session_state["pdf_bytes"] = None


def main() -> None:
    st.set_page_config(page_title="Face Morphing Detection", layout="centered")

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

        # Validity score derived directly from computed morphing suspicion score
        suspicion = float(rules["overall_score"])
        validity = round(max(0.0, min(100.0, 100.0 - suspicion)), 1)

        st.divider()
        col_img, col_score = st.columns([1.0, 1.35])

        with col_img:
            st.image(
                draw_face_boxes_rgb(rgb, [preproc["selected_box"]], selected_index=0),
                caption=metadata["filename"],
                width="stretch",
            )

        with col_score:
            st.metric("Face Validity Score", f"{validity:.1f} / 100")
            st.progress(int(round(validity)))

            if not rules["flagged"]:
                st.markdown(
                    "<p style='color:#059669;font-weight:600;margin:0.4rem 0;'>"
                    "Looks consistent with natural colour & skin texture.</p>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    "<p style='color:#D97706;font-weight:600;margin:0.4rem 0;'>"
                    "Smoothing or colour-blending clues detected — review recommended.</p>",
                    unsafe_allow_html=True,
                )

            st.caption(
                f"Heuristic screening only (morph clue index: {suspicion:.1f}/100). "
                "Download the PDF report for full histograms, LBP maps, and formulas."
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
            for fig in (
                build_block_ranking_figure(preproc["face_rgb"], rules),
                build_histogram_figure(result["histogram"]),
                build_lbp_figure(preproc["face_rgb"], result["lbp"]),
                build_before_after_figure(preproc),
            ):
                st.pyplot(fig, width="stretch")
                plt.close(fig)

    # Secondary collapsed dataset benchmark (zero clutter on main screen)
    with st.expander("Dataset Dev / Eval Evaluation", expanded=False):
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
