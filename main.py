"""CLI Entry Point for Classical RGB Face Morphing Screening & Dev/Eval Evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from modules.colour_preprocessing import (
    create_manual_face_box,
    detect_faces_rgb,
)
from modules.input_validation import ImageValidationError, validate_and_load_path
from modules.rule_reporting import (
    DEFAULT_SCREENING_THRESHOLD,
    SENSITIVITY_NOTES,
    evaluate_labelled_dataset,
    generate_visual_pdf_report,
    run_complete_pipeline,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Face Morphing Detection — Classical RGB Digital Image Processing"
    )
    parser.add_argument("image_path", nargs="?", help="Path to 8-bit RGB JPG, JPEG, or PNG image")
    parser.add_argument(
        "--evaluate",
        type=str,
        default=None,
        help="Path to labelled dataset directory containing genuine/ and morphed/ subfolders",
    )
    parser.add_argument("--dev-ratio", type=float, default=0.5, help="Development split ratio (default 0.5)")
    parser.add_argument("--seed", type=int, default=42, help="Split seed (default 42)")
    parser.add_argument("--threshold", type=float, default=DEFAULT_SCREENING_THRESHOLD, help="Flag threshold")
    parser.add_argument("--face-index", type=int, default=0, help="Detected face index (default 0)")
    parser.add_argument(
        "--roi",
        nargs=4,
        type=int,
        metavar=("X", "Y", "W", "H"),
        default=None,
        help="Manual face bounding box X Y W H",
    )
    parser.add_argument("--pdf-out", type=str, default=None, help="Output path for visual PDF report")
    parser.add_argument("--no-pdf", action="store_true", help="Skip PDF export")
    parser.add_argument("--json-out", type=str, default=None, help="Optional JSON summary export")

    args = parser.parse_args()

    try:
        if args.evaluate:
            ev = evaluate_labelled_dataset(
                args.evaluate, dev_ratio=args.dev_ratio, seed=args.seed
            )
            print("\n========== LABELLED DATASET DEV / EVAL EVALUATION ==========")
            print(f"Dataset:               {ev['dataset_dir']}")
            print(f"Tuned Threshold (dev): {ev['tuned_threshold']}")
            print(
                f"Dev  (n={ev['dev']['total_genuine']+ev['dev']['total_morphed']}): "
                f"FAR={ev['dev']['far']:.4f} | MissRate={ev['dev']['miss_rate']:.4f} "
                f"(TP={ev['dev']['tp']}, FP={ev['dev']['fp']}, TN={ev['dev']['tn']}, FN={ev['dev']['fn']})"
            )
            print(
                f"Eval (n={ev['eval']['total_genuine']+ev['eval']['total_morphed']}): "
                f"FAR={ev['eval']['far']:.4f} | MissRate={ev['eval']['miss_rate']:.4f} "
                f"(TP={ev['eval']['tp']}, FP={ev['eval']['fp']}, TN={ev['eval']['tn']}, FN={ev['eval']['fn']})"
            )
            print("\nSensitivity Notes:")
            for k, v in SENSITIVITY_NOTES.items():
                print(f"  - {k.title()}: {v}")
            print("============================================================\n")
            if args.json_out:
                Path(args.json_out).write_text(json.dumps(ev, indent=2), encoding="utf-8")
            return

        if not args.image_path:
            print("Usage: python main.py <image_path>  OR  python main.py --evaluate <dataset_dir>")
            print("For Streamlit UI: streamlit run app.py")
            return

        rgb, meta = validate_and_load_path(args.image_path)
        if args.roi:
            face_box = create_manual_face_box(rgb, *args.roi, source="manual")
        else:
            boxes = detect_faces_rgb(rgb)
            face_box = boxes[min(args.face_index, len(boxes) - 1)] if boxes else None

        res = run_complete_pipeline(rgb, meta, face_box=face_box, threshold=args.threshold)
        rules = res["rules"]
        print("\n========== RGB SCREENING SUMMARY ==========")
        print(f"File:           {meta['filename']} ({meta['width']}x{meta['height']} {meta['format']} 8-bit RGB)")
        print(f"Face ROI:       {res['preprocessing']['selected_box'].source} {res['preprocessing']['crop_box']}")
        print(f"Score:          {rules['overall_score']:.2f} / 100 (Threshold={rules['threshold_used']:.1f})")
        print(f"Status:         {rules['flag_label']}")
        print(f"Flagged Blocks: {rules['flagged_block_count']} / {len(rules['block_rankings'])}")
        print("Top Ranked Blocks:")
        for b in rules["block_rankings"][:5]:
            print(f"  #{b['rank']} {b['label']} score={b['suspicion_score']:.1f} -> {b['supporting_reason']}")
        print(f"\n[{rules['notice']}]")
        print("===========================================\n")

        if not args.no_pdf:
            pdf_p = generate_visual_pdf_report(res, output_path=args.pdf_out)
            print(f"[SUCCESS] Visual PDF report saved: {pdf_p}")

        if args.json_out:
            summary = {
                "metadata": meta,
                "rules": {
                    k: v
                    for k, v in rules.items()
                    if k not in ("suspicion_grid", "smoothness_maps")
                },
            }
            Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    except (ImageValidationError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
