"""CLI Runner for Classical Digital Image Processing Face Morphing Analysis.

Preserves interactive CLI, webcam capture, and OpenCV manual ROI selection
while connecting to the full modular DIP pipeline and PDF report generator.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from modules.face_detection import detect_faces_haar, select_faces_opencv_gui
from modules.pipeline import run_full_analysis_pipeline
from modules.reporting import append_analysis_history, generate_pdf_report
from utils.image_utils import (
    ImageValidationError,
    capture_webcam_frame,
    encode_rgb_to_png_bytes,
    load_image_from_bytes,
    load_image_from_path,
)


def _run_and_report(
    rgb,
    metadata: dict,
    face_index: int = 0,
    manual_roi: bool = False,
    export_pdf: bool = True,
    pdf_path: str | None = None,
    json_path: str | None = None,
) -> None:
    manual_bbox = None
    if manual_roi:
        print("[INFO] Launching OpenCV manual ROI selector...")
        selected = select_faces_opencv_gui(rgb)
        if not selected:
            raise RuntimeError("No face ROI selected.")
        c = selected[0]
        manual_bbox = (c.x, c.y, c.w, c.h)
    else:
        cands = detect_faces_haar(rgb)
        if not cands:
            print("[WARNING] Haar Cascade found no faces automatically.")
            print("[INFO] Falling back to OpenCV manual ROI selection...")
            selected = select_faces_opencv_gui(rgb)
            if not selected:
                raise RuntimeError("No faces detected and manual ROI selection cancelled.")
            c = selected[0]
            manual_bbox = (c.x, c.y, c.w, c.h)
        else:
            print(f"[INFO] Haar Cascade localized {len(cands)} face(s).")

    result = run_full_analysis_pipeline(
        rgb_image=rgb,
        metadata=metadata,
        selected_face_index=face_index,
        manual_bbox=manual_bbox,
    )

    morph = result["morphing"]
    print("\n================ FORENSIC DIP SUMMARY ================")
    print(f"File:             {metadata['filename']} ({metadata['width']}x{metadata['height']})")
    print(f"Localization:     {result['selected_face_source']} {result['selected_bbox']}")
    print(f"Suspicion Score:  {morph['suspicion_score']:.2f} / 100.0")
    print(f"Heuristic Tier:   {morph['risk_tier']}")
    print("Indicators:")
    for ind in morph["indicators"]:
        print(f"  - {ind['name']:<40s} {ind['weighted_contribution']:5.2f} / {ind['weight']*100:4.0f} pts")
    print(f"Flagged Regions:  {morph['flagged_regions'] or 'None'}")
    print(f"Watch Regions:    {morph['watch_regions'] or 'None'}")
    print(f"\n[NOTICE] {morph['disclaimer']}")
    print("======================================================\n")

    saved_pdf = None
    if export_pdf:
        saved_pdf = generate_pdf_report(result, output_path=pdf_path)
        print(f"[SUCCESS] PDF forensic report saved to: {saved_pdf}")

    append_analysis_history(
        {
            "timestamp": result["timestamp"],
            "filename": metadata["filename"],
            "dimensions": f"{metadata['width']}x{metadata['height']}",
            "sha256": metadata["sha256"],
            "face_source": result["selected_face_source"],
            "faces_detected": len(result["candidates"]),
            "suspicion_score": morph["suspicion_score"],
            "risk_tier": morph["risk_tier"],
            "tier_code": morph["tier_code"],
            "flagged_regions": morph["flagged_regions"],
            "pdf_path": str(saved_pdf) if saved_pdf else None,
        }
    )

    if json_path:
        payload = {
            "timestamp": result["timestamp"],
            "metadata": metadata,
            "selected_face_source": result["selected_face_source"],
            "selected_bbox": result["selected_bbox"],
            "rgb_summary": result["rgb"]["summary"],
            "texture_stats": {
                k: v for k, v in result["texture"]["stats"].items() if not k.startswith("hist_")
            },
            "smoothness_metrics": result["smoothness"]["metrics"],
            "edge_metrics": result["edge"]["metrics"],
            "region_comparisons": result["region"]["comparisons"],
            "morphing": morph,
        }
        out_j = Path(json_path)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[SUCCESS] JSON telemetry saved to: {out_j}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Face Morphing Detection Using Traditional Digital Image Processing (CLI)"
    )
    parser.add_argument("image_path", nargs="?", help="Path to JPG, JPEG, or PNG image")
    parser.add_argument("--camera", action="store_true", help="Capture frame from webcam")
    parser.add_argument(
        "--manual-roi",
        action="store_true",
        help="Force manual OpenCV ROI selection instead of automatic Haar Cascade",
    )
    parser.add_argument("--face-index", type=int, default=0, help="Index of detected face (default 0)")
    parser.add_argument("--no-pdf", action="store_true", help="Skip PDF report generation")
    parser.add_argument("--pdf-out", type=str, default=None, help="Custom PDF output file path")
    parser.add_argument("--json-out", type=str, default=None, help="Optional JSON metrics export path")

    args = parser.parse_args()

    try:
        if args.camera:
            frame = capture_webcam_frame()
            if frame is None:
                print("[INFO] Webcam capture cancelled.")
                return
            png_bytes = encode_rgb_to_png_bytes(frame)
            rgb, metadata = load_image_from_bytes(png_bytes, filename="webcam_capture.png")
        elif args.image_path:
            rgb, metadata = load_image_from_path(args.image_path)
        else:
            print("Usage: python main.py <image_path>  OR  python main.py --camera")
            print("For the full web workstation, run: streamlit run app.py")
            return

        _run_and_report(
            rgb=rgb,
            metadata=metadata,
            face_index=args.face_index,
            manual_roi=args.manual_roi,
            export_pdf=not args.no_pdf,
            pdf_path=args.pdf_out,
            json_path=args.json_out,
        )
    except (ImageValidationError, ValueError, RuntimeError, FileNotFoundError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
