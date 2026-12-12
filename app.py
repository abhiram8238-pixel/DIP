"""Lightweight Streamlit UI Shell for Classical RGB Face Morphing Screening."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

from modules.colour_preprocessing import (
    create_manual_face_box,
    detect_faces_rgb,
    draw_face_boxes_rgb,
)
from modules.histogram_analysis import CHANNELS
from modules.input_validation import ImageValidationError, validate_and_load_bytes
from modules.rule_reporting import (
    DEFAULT_SCREENING_THRESHOLD,
    SENSITIVITY_NOTES,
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


def _load_sample_bytes(path: Path) -> None:
    st.session_state["img_bytes"] = path.read_bytes()
    st.session_state["img_name"] = path.name
    st.session_state["pdf_bytes"] = None


def main() -> None:
    st.set_page_config(page_title="Face Morphing Detection (Classical DIP)", layout="wide")
    st.title("Face Morphing Detection — Classical RGB Digital Image Processing")
    st.caption(
        "Screens 8-bit RGB face images using colour histograms, per-channel 3x3 LBP texture, "
        "and block-level RGB smoothness indicators. No AI/ML/DL; no grayscale conversion."
    )

    if "img_bytes" not in st.session_state:
        st.session_state["img_bytes"] = None
        st.session_state["img_name"] = None
        st.session_state["pdf_bytes"] = None
        st.session_state["pdf_name"] = None

    tab_screen, tab_eval = st.tabs(["Single-Image Screening", "Dataset Dev / Eval Benchmark"])

    # ============================================================
    # TAB 1: SINGLE-IMAGE SCREENING
    # ============================================================
    with tab_screen:
        up_col, samp_col = st.columns([2.0, 1.0])
        with up_col:
            uploaded = st.file_uploader(
                "Upload an 8-bit RGB JPG, JPEG, or PNG face image",
                type=["jpg", "jpeg", "png"],
            )
            if uploaded is not None:
                raw = uploaded.getvalue()
                if raw != st.session_state["img_bytes"]:
                    st.session_state["img_bytes"] = raw
                    st.session_state["img_name"] = uploaded.name
                    st.session_state["pdf_bytes"] = None

        with samp_col:
            st.markdown("**Quick Samples**")
            b1, b2 = st.columns(2)
            gen_sample = SAMPLES_DIR / "genuine" / "genuine_01.png"
            mor_sample = SAMPLES_DIR / "morphed" / "morphed_01.png"
            if gen_sample.exists() and b1.button("Genuine Sample", width="stretch"):
                _load_sample_bytes(gen_sample)
                st.rerun()
            if mor_sample.exists() and b2.button("Morphed Sample", width="stretch"):
                _load_sample_bytes(mor_sample)
                st.rerun()
            threshold = st.slider(
                "Screening Flag Threshold",
                min_value=20.0,
                max_value=80.0,
                value=float(DEFAULT_SCREENING_THRESHOLD),
                step=1.0,
            )

        raw_bytes = st.session_state.get("img_bytes")
        filename = st.session_state.get("img_name") or "input.png"
        if not raw_bytes:
            st.info("Upload an image or load a sample above to begin.")
        else:
            try:
                rgb, metadata = validate_and_load_bytes(raw_bytes, filename=filename)
            except ImageValidationError as exc:
                st.error(f"Validation failed: {exc}")
                return

            img_h, img_w = rgb.shape[:2]
            auto_boxes = detect_faces_rgb(rgb)
            selected_box = None

            if auto_boxes:
                c_sel, c_man = st.columns([1.8, 1.0])
                chosen_idx = 0
                if len(auto_boxes) > 1:
                    opts = [f"Face #{b.index + 1} ({b.w}x{b.h} at [{b.x},{b.y}])" for b in auto_boxes]
                    picked = c_sel.selectbox("Multiple faces detected — choose one:", opts)
                    chosen_idx = opts.index(picked)
                use_manual = c_man.checkbox("Select region manually", value=False)
                if not use_manual:
                    selected_box = auto_boxes[chosen_idx]
            else:
                st.warning("Automatic face detection found no frontal face. Specify face region manually:")
                use_manual = True

            if use_manual:
                mc1, mc2, mc3, mc4 = st.columns(4)
                def_w, def_h = max(48, img_w // 2), max(48, img_h // 2)
                max_x, max_y = max(1, img_w - 32), max(1, img_h - 32)
                mx = mc1.slider("X", 0, max_x, min(max_x, max(0, (img_w - def_w) // 2)))
                my = mc2.slider("Y", 0, max_y, min(max_y, max(0, (img_h - def_h) // 2)))
                mw = mc3.slider("Width", 32, max(33, img_w - mx), min(max(33, img_w - mx), def_w))
                mh = mc4.slider("Height", 32, max(33, img_h - my), min(max(33, img_h - my), def_h))
                selected_box = create_manual_face_box(rgb, mx, my, mw, mh, source="manual")

            result = run_complete_pipeline(
                rgb=rgb,
                metadata=metadata,
                face_box=selected_box,
                threshold=threshold,
            )
            preproc = result["preprocessing"]
            hist_res = result["histogram"]
            lbp_res = result["lbp"]
            rule_res = result["rules"]

            # Original + Flag Summary
            c_img, c_sum = st.columns([1.15, 1.25])
            with c_img:
                i1, i2 = st.columns(2)
                i1.image(
                    draw_face_boxes_rgb(rgb, [preproc["selected_box"]], selected_index=0),
                    caption=f"Original {metadata['width']}x{metadata['height']} ({metadata['format']} 8-bit RGB)",
                    width="stretch",
                )
                i2.image(preproc["face_rgb"], caption="Cropped 256x256 8-bit RGB", width="stretch")

            with c_sum:
                st.subheader(f"Score: {rule_res['overall_score']:.2f} / 100")
                if rule_res["flagged"]:
                    st.warning(rule_res["flag_label"])
                else:
                    st.success(rule_res["flag_label"])

                st.write(
                    f"- **Flagged Blocks:** {rule_res['flagged_block_count']} / {len(rule_res['block_rankings'])}\n"
                    f"- **Core Normalized RGB Laplacian Variance:** `{rule_res['core_metrics']['core_lap_var_norm']:.4f}`\n"
                    f"- **Gaussian Blur Decay:** `{rule_res['core_metrics']['core_blur_decay']*100:.1f}%`\n"
                    f"- **Whole-Face RGB Occupied Bins / Entropy:** "
                    f"`{hist_res['summary']['whole_mean_occupied_fraction']:.3f}` / `{hist_res['summary']['whole_mean_entropy_bits']:.2f} bits`\n"
                    f"- **Whole-Face RGB LBP 59-bin Entropy:** `{lbp_res['summary']['whole_mean_entropy_59']:.3f} bits`"
                )
                st.info(rule_res["notice"])

                p_col1, p_col2 = st.columns(2)
                if p_col1.button("Generate Visual PDF Report", width="stretch"):
                    pdf_p = generate_visual_pdf_report(result)
                    st.session_state["pdf_bytes"] = pdf_p.read_bytes()
                    st.session_state["pdf_name"] = pdf_p.name
                if st.session_state.get("pdf_bytes"):
                    p_col2.download_button(
                        "Download PDF Report",
                        data=st.session_state["pdf_bytes"],
                        file_name=st.session_state["pdf_name"],
                        mime="application/pdf",
                        width="stretch",
                    )

            st.divider()
            st.subheader("1. Before & After Colour Preprocessing (8-bit RGB)")
            fig_prep = build_before_after_figure(preproc)
            st.pyplot(fig_prep, width="stretch")
            plt.close(fig_prep)

            st.subheader("2. Whole-Face & Block-Level RGB Histograms")
            fig_hist = build_histogram_figure(hist_res)
            st.pyplot(fig_hist, width="stretch")
            plt.close(fig_hist)
            st.write(
                " | ".join(
                    f"**{c}:** mean={hist_res['whole_face'][c]['mean']:.1f}, "
                    f"std={hist_res['whole_face'][c]['std']:.1f}, "
                    f"var={hist_res['whole_face'][c]['variance']:.1f}, "
                    f"occ={hist_res['whole_face'][c]['occupied_bin_fraction']:.2f}, "
                    f"H={hist_res['whole_face'][c]['entropy_bits']:.2f}"
                    for c in CHANNELS
                )
            )

            st.subheader("3. Manual 3x3 LBP Texture Per Colour Channel")
            fig_lbp = build_lbp_figure(preproc["face_rgb"], lbp_res)
            st.pyplot(fig_lbp, width="stretch")
            plt.close(fig_lbp)

            st.subheader("4. Smoothness Ranking & Supporting Block Evidence")
            fig_rank = build_block_ranking_figure(preproc["face_rgb"], rule_res)
            st.pyplot(fig_rank, width="stretch")
            plt.close(fig_rank)

            with st.expander("Block-by-Block Measurements & Supporting Reasons", expanded=True):
                rows = [
                    {
                        "Rank": b["rank"],
                        "Block": b["label"],
                        "Score": b["suspicion_score"],
                        "Flagged": "YES" if b["flagged"] else "NO",
                        "Norm LapVar": b["norm_lap_var"],
                        "Flat %": round(b["flat_pixel_ratio"] * 100.0, 1),
                        "Grad Mean": b["gradient_mean"],
                        "LBP H59": b["lbp_entropy_59"],
                        "Hist Occ": b["hist_occupied_frac"],
                        "Reason": b["supporting_reason"],
                    }
                    for b in rule_res["block_rankings"]
                ]
                st.dataframe(rows, width="stretch", hide_index=True)

    # ============================================================
    # TAB 2: LABELLED DATASET DEV / EVAL BENCHMARK
    # ============================================================
    with tab_eval:
        st.subheader("Labelled Dataset Dev / Eval Threshold Evaluation")
        st.write(
            "Loads a directory containing `genuine/` and `morphed/` subfolders, splits into "
            "**Development** and **Evaluation** subsets, tunes the screening threshold **only on Development**, "
            "and reports **False-Alarm Rate (FAR)** and **Miss Rate** unchanged on **Evaluation**."
        )

        d_col1, d_col2, d_col3 = st.columns([2.0, 1.0, 1.0])
        dataset_path_str = d_col1.text_input("Dataset Directory", value=str(SAMPLES_DIR))
        dev_ratio = d_col2.slider("Dev Split Ratio", 0.30, 0.80, 0.50, 0.10)
        seed = int(d_col3.number_input("Split Seed", min_value=0, max_value=9999, value=42, step=1))

        if st.button("Run Dev / Eval Benchmark", type="primary"):
            try:
                ev = evaluate_labelled_dataset(dataset_path_str, dev_ratio=dev_ratio, seed=seed)
                st.success(f"Threshold tuned on Development subset ONLY: tau* = {ev['tuned_threshold']:.2f}")

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Dev False-Alarm Rate", f"{ev['dev']['far']*100:.1f}%")
                m2.metric("Dev Miss Rate", f"{ev['dev']['miss_rate']*100:.1f}%")
                m3.metric("Eval False-Alarm Rate", f"{ev['eval']['far']*100:.1f}%")
                m4.metric("Eval Miss Rate", f"{ev['eval']['miss_rate']*100:.1f}%")

                c_dev, c_eval = st.columns(2)
                with c_dev:
                    st.markdown(f"**Development Subset** (`TP={ev['dev']['tp']}, FP={ev['dev']['fp']}, TN={ev['dev']['tn']}, FN={ev['dev']['fn']}`)")
                    st.dataframe(ev["dev_records"], width="stretch", hide_index=True)
                with c_eval:
                    st.markdown(f"**Evaluation Subset (Unchanged tau*)** (`TP={ev['eval']['tp']}, FP={ev['eval']['fp']}, TN={ev['eval']['tn']}, FN={ev['eval']['fn']}`)")
                    st.dataframe(ev["eval_records"], width="stretch", hide_index=True)
            except (FileNotFoundError, ValueError, ImageValidationError) as exc:
                st.error(str(exc))

        st.divider()
        st.subheader("Known Signal-Processing Sensitivity Limitations")
        for key, desc in SENSITIVITY_NOTES.items():
            st.markdown(f"- **{key.title()}:** {desc}")


if __name__ == "__main__":
    main()
