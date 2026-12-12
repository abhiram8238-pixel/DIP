"""Automated verification suite for classical DIP modules and zero-AI/ML compliance."""

from __future__ import annotations

import ast
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from modules.edge_analysis import analyze_edges
from modules.face_detection import (
    create_manual_candidate,
    crop_and_normalize_face,
    detect_faces_haar,
    draw_face_detections,
)
from modules.morphing_analysis import analyze_morphing_suspicion
from modules.pipeline import run_full_analysis_pipeline
from modules.preprocessing import PreprocessingConfig, run_preprocessing
from modules.region_analysis import analyze_regions
from modules.reporting import generate_pdf_report
from modules.rgb_analysis import analyze_rgb
from modules.smoothness_analysis import analyze_smoothness
from modules.texture_analysis import analyze_texture, compute_lbp_map
from utils.image_utils import (
    ImageValidationError,
    calculate_iou,
    encode_rgb_to_png_bytes,
    load_image_from_bytes,
    load_image_from_path,
    remove_duplicate_detections,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = PROJECT_ROOT / "samples"

PROHIBITED_MODULES = {
    "tensorflow",
    "torch",
    "torchvision",
    "torchaudio",
    "keras",
    "sklearn",
    "scikit-learn",
    "onnx",
    "onnxruntime",
    "mediapipe",
    "dlib",
    "transformers",
    "timm",
    "xgboost",
    "lightgbm",
    "catboost",
    "openai",
    "anthropic",
    "google.generativeai",
    "ultralytics",
    "insightface",
    "facenet_pytorch",
    "deepface",
}


class TestClassicalDIPPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.genuine_path = SAMPLES_DIR / "sample_genuine.png"
        cls.morphed_path = SAMPLES_DIR / "sample_morphed_sim.png"
        cls.genuine_rgb, cls.genuine_meta = load_image_from_path(cls.genuine_path)
        cls.morphed_rgb, cls.morphed_meta = load_image_from_path(cls.morphed_path)

    def test_module1_input_validation_and_error_handling(self) -> None:
        raw_png = encode_rgb_to_png_bytes(self.genuine_rgb)
        rgb, meta = load_image_from_bytes(raw_png, "portrait.png")
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertEqual(rgb.shape[2], 3)
        self.assertEqual(meta["format"], "PNG")
        self.assertEqual(len(meta["sha256"]), 64)

        with self.assertRaises(ImageValidationError):
            load_image_from_bytes(b"", "empty.png")
        with self.assertRaises(ImageValidationError):
            load_image_from_bytes(b"not an image at all", "corrupt.jpg")
        with self.assertRaises(ImageValidationError):
            load_image_from_bytes(raw_png, "invalid.bmp")

        tiny = np.zeros((32, 32, 3), dtype=np.uint8)
        with self.assertRaises(ImageValidationError):
            load_image_from_bytes(encode_rgb_to_png_bytes(tiny), "tiny.png")

    def test_module2_preprocessing(self) -> None:
        cfg = PreprocessingConfig(target_size=(256, 256), gaussian_ksize=5, median_ksize=5)
        res = run_preprocessing(self.genuine_rgb, config=cfg)
        self.assertEqual(res["resized_rgb"].shape, (256, 256, 3))
        self.assertEqual(res["grayscale"].shape, (256, 256))
        self.assertEqual(res["clahe_rgb"].shape, (256, 256, 3))
        self.assertEqual(res["gaussian_rgb"].shape, (256, 256, 3))
        self.assertEqual(res["median_rgb"].shape, (256, 256, 3))
        self.assertIn("psnr_db", res["comparisons"]["gaussian_vs_raw"])
        self.assertGreater(res["comparisons"]["gaussian_vs_raw"]["psnr_db"], 15.0)

    def test_module3_haar_face_detection_and_manual_fallback(self) -> None:
        cands = detect_faces_haar(self.genuine_rgb)
        self.assertGreaterEqual(len(cands), 1)
        vis = draw_face_detections(self.genuine_rgb, cands)
        self.assertEqual(vis.shape, self.genuine_rgb.shape)

        crop = crop_and_normalize_face(self.genuine_rgb, cands[0], target_size=(256, 256))
        self.assertEqual(crop["face_rgb"].shape, (256, 256, 3))
        self.assertEqual(crop["face_gray"].shape, (256, 256))

        # Manual ROI clamping & IoU suppression
        manual = create_manual_candidate(self.genuine_rgb, -10, -5, 220, 220)
        self.assertGreaterEqual(manual.x, 0)
        self.assertGreaterEqual(manual.y, 0)

        boxes = [(10, 10, 100, 100, 50.0), (12, 12, 100, 100, 30.0), (250, 250, 90, 90, 40.0)]
        self.assertGreater(calculate_iou(boxes[0], boxes[1]), 0.8)
        deduped = remove_duplicate_detections(boxes, threshold=0.4)
        self.assertEqual(len(deduped), 2)

    def test_module4_rgb_statistics(self) -> None:
        cands = detect_faces_haar(self.genuine_rgb)
        crop = crop_and_normalize_face(self.genuine_rgb, cands[0])
        rgb_res = analyze_rgb(crop["face_rgb"])

        for cname in ("Red", "Green", "Blue"):
            self.assertAlmostEqual(float(np.sum(rgb_res["histograms"]["normalized"][cname])), 1.0, places=5)
            self.assertAlmostEqual(
                rgb_res["channel_stats"][cname]["variance"],
                rgb_res["channel_stats"][cname]["std"] ** 2,
                delta=1.0,
            )
        self.assertGreaterEqual(rgb_res["summary"]["core_boundary_chi2"], 0.0)

    def test_module5_lbp_exact_math_and_stats(self) -> None:
        # Hand-verifiable 3x3 patch with center=10, neighbors all >=10 except bottom-left (<10)
        patch = np.array(
            [
                [12, 11, 10],
                [5, 10, 15],
                [20, 14, 18],
            ],
            dtype=np.uint8,
        )
        lbp = compute_lbp_map(patch)
        # Neighbor weights: TL(1)=1, T(2)=1, TR(4)=1, R(8)=1, BR(16)=1, B(32)=1, BL(64)=1, L(128)=0 -> 127
        self.assertEqual(int(lbp[1, 1]), 127)

        cands = detect_faces_haar(self.genuine_rgb)
        crop = crop_and_normalize_face(self.genuine_rgb, cands[0])
        tex = analyze_texture(crop["face_gray"])
        self.assertAlmostEqual(float(np.sum(tex["stats"]["hist_59"])), 1.0, places=5)
        self.assertTrue(0.0 <= tex["stats"]["uniform_ratio"] <= 1.0)

    def test_module6_and_8_smoothness_and_edges(self) -> None:
        c_gen = detect_faces_haar(self.genuine_rgb)[0]
        c_mor = detect_faces_haar(self.morphed_rgb)[0]
        g_crop = crop_and_normalize_face(self.genuine_rgb, c_gen)
        m_crop = crop_and_normalize_face(self.morphed_rgb, c_mor)

        smo_g = analyze_smoothness(g_crop["face_gray"])
        smo_m = analyze_smoothness(m_crop["face_gray"])
        self.assertGreater(
            smo_g["metrics"]["core_lap_var_normalized"],
            smo_m["metrics"]["core_lap_var_normalized"],
        )

        edg_g = analyze_edges(g_crop["face_gray"])
        edg_m = analyze_edges(m_crop["face_gray"])
        self.assertGreater(
            edg_g["metrics"]["interior_zero_crossing_density"],
            edg_m["metrics"]["interior_zero_crossing_density"],
        )

    def test_module7_eight_anatomical_regions(self) -> None:
        res = run_full_analysis_pipeline(self.genuine_rgb, self.genuine_meta)
        expected_regions = {
            "forehead",
            "left_eye",
            "right_eye",
            "nose",
            "left_cheek",
            "right_cheek",
            "mouth",
            "chin",
        }
        regions = res["region"]["regions"]
        self.assertEqual(set(regions.keys()), expected_regions)
        self.assertEqual(res["region"]["overlay_rgb"].shape, (256, 256, 3))
        for rinfo in regions.values():
            self.assertGreater(rinfo["pixel_count"], 100)
            self.assertIn(rinfo["status"], ("normal", "watch", "flagged"))

    def test_module9_and_10_pipeline_scoring_and_pdf(self) -> None:
        res_gen = run_full_analysis_pipeline(self.genuine_rgb, self.genuine_meta)
        res_mor = run_full_analysis_pipeline(self.morphed_rgb, self.morphed_meta)

        score_g = res_gen["morphing"]["suspicion_score"]
        score_m = res_mor["morphing"]["suspicion_score"]
        self.assertTrue(0.0 <= score_g <= 100.0)
        self.assertTrue(0.0 <= score_m <= 100.0)
        self.assertGreater(score_m, score_g)

        weight_sum = sum(ind["weight"] for ind in res_gen["morphing"]["indicators"])
        self.assertAlmostEqual(weight_sum, 1.0, places=5)
        self.assertIn("NOT scientifically validated proof", res_gen["morphing"]["disclaimer"])

        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_out = generate_pdf_report(res_mor, output_path=Path(tmpdir) / "report.pdf")
            self.assertTrue(pdf_out.exists())
            self.assertGreater(pdf_out.stat().st_size, 50_000)
            self.assertTrue(pdf_out.read_bytes().startswith(b"%PDF-"))

    def test_strict_no_ai_ml_dl_audit(self) -> None:
        py_files = [
            p
            for p in PROJECT_ROOT.rglob("*.py")
            if "venv" not in p.parts and ".git" not in p.parts
        ]
        self.assertGreaterEqual(len(py_files), 12)

        for py_file in py_files:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root_pkg = alias.name.split(".")[0].lower()
                        self.assertNotIn(
                            root_pkg,
                            PROHIBITED_MODULES,
                            f"Prohibited import '{alias.name}' found in {py_file}",
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root_pkg = node.module.split(".")[0].lower()
                    self.assertNotIn(
                        root_pkg,
                        PROHIBITED_MODULES,
                        f"Prohibited import '{node.module}' found in {py_file}",
                    )

        req_txt = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
        for bad in PROHIBITED_MODULES | {"fastapi", "uvicorn"}:
            self.assertNotIn(bad, req_txt, f"Unapproved requirement '{bad}' in requirements.txt")


if __name__ == "__main__":
    unittest.main()
