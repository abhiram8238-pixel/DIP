"""Automated tests enforcing the 5-module RGB-only synopsis, math correctness, and dev/eval discipline."""

from __future__ import annotations

import ast
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from modules.colour_preprocessing import (
    calculate_iou,
    create_manual_face_box,
    preprocess_face_rgb,
    remove_duplicate_detections,
)
from modules.histogram_analysis import CHANNELS, analyze_rgb_histograms
from modules.input_validation import (
    ImageValidationError,
    validate_and_load_bytes,
    validate_and_load_path,
)
from modules.lbp_texture import analyze_rgb_lbp_texture, compute_channel_lbp
from modules.rule_reporting import (
    SENSITIVITY_NOTES,
    evaluate_labelled_dataset,
    generate_visual_pdf_report,
    load_calibration_profile,
    run_complete_pipeline,
    save_calibration_profile,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = PROJECT_ROOT / "samples"
DATASET_DIR = PROJECT_ROOT / "dataset"

EXPECTED_MODULES = {
    "__init__.py",
    "input_validation.py",
    "colour_preprocessing.py",
    "histogram_analysis.py",
    "lbp_texture.py",
    "rule_reporting.py",
}

PROHIBITED_PACKAGES = {
    "pil",
    "pillow",
    "tensorflow",
    "torch",
    "torchvision",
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
    "openai",
    "anthropic",
    "google.generativeai",
    "scipy",
    "pandas",
}

GRAYSCALE_MARKERS = (
    "COLOR_BGR2GRAY",
    "COLOR_RGB2GRAY",
    "IMREAD_GRAYSCALE",
    "COLOR_RGBA2GRAY",
    "COLOR_BGRA2GRAY",
)


class TestRGBMorphingSynopsis(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gen_path = SAMPLES_DIR / "genuine" / "genuine_01.png"
        cls.mor_path = SAMPLES_DIR / "morphed" / "morphed_01.png"
        cls.gen_rgb, cls.gen_meta = validate_and_load_path(cls.gen_path)
        cls.mor_rgb, cls.mor_meta = validate_and_load_path(cls.mor_path)

    def test_exact_five_module_structure_and_strict_stack(self) -> None:
        actual_mod_files = {p.name for p in (PROJECT_ROOT / "modules").glob("*.py")}
        self.assertEqual(actual_mod_files, EXPECTED_MODULES)

        req_lines = {
            line.strip().split(">")[0].split("<")[0].split("=")[0].lower()
            for line in (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        self.assertEqual(req_lines, {"opencv-python", "numpy", "matplotlib", "streamlit"})

        py_files = [
            p
            for p in PROJECT_ROOT.rglob("*.py")
            if "venv" not in p.parts and ".git" not in p.parts
        ]
        for py_file in py_files:
            source = py_file.read_text(encoding="utf-8")
            if py_file.resolve() != Path(__file__).resolve():
                for marker in GRAYSCALE_MARKERS:
                    self.assertNotIn(marker, source, f"Forbidden grayscale marker '{marker}' in {py_file}")
            tree = ast.parse(source, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0].lower()
                        self.assertNotIn(root, PROHIBITED_PACKAGES, f"Prohibited import '{alias.name}' in {py_file}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root = node.module.split(".")[0].lower()
                    self.assertNotIn(root, PROHIBITED_PACKAGES, f"Prohibited import '{node.module}' in {py_file}")

    def test_module1_input_validation_rejects_bad_and_grayscale(self) -> None:
        self.assertEqual(self.gen_rgb.dtype, np.uint8)
        self.assertEqual(self.gen_rgb.ndim, 3)
        self.assertEqual(self.gen_rgb.shape[2], 3)

        with self.assertRaises(ImageValidationError):
            validate_and_load_bytes(b"", "empty.png")
        with self.assertRaises(ImageValidationError):
            validate_and_load_bytes(b"\x89PNG\r\n\x1a\ncorrupted", "bad.png")
        with self.assertRaises(ImageValidationError):
            validate_and_load_bytes(self.gen_path.read_bytes(), "bad.bmp")

        # Reject 1-channel grayscale PNG
        gray_img = np.full((128, 128), 120, dtype=np.uint8)
        _, gray_buf = cv2.imencode(".png", gray_img)
        with self.assertRaises(ImageValidationError):
            validate_and_load_bytes(bytes(gray_buf), "gray.png")

        # Reject 16-bit PNG
        u16_img = np.full((128, 128, 3), 30000, dtype=np.uint16)
        _, u16_buf = cv2.imencode(".png", u16_img)
        with self.assertRaises(ImageValidationError):
            validate_and_load_bytes(bytes(u16_buf), "16bit.png")

    def test_module2_colour_preprocessing_preserves_rgb(self) -> None:
        prep = preprocess_face_rgb(self.gen_rgb)
        for key in ("face_rgb", "clahe_rgb", "gaussian_rgb", "median_rgb", "bilateral_rgb"):
            arr = prep[key]
            self.assertEqual(arr.shape, (256, 256, 3))
            self.assertEqual(arr.dtype, np.uint8)
        self.assertEqual(len(prep["blocks"]), 16)
        self.assertGreater(calculate_iou((0, 0, 100, 100, 1), (10, 10, 100, 100, 1)), 0.6)
        self.assertEqual(len(remove_duplicate_detections([(0, 0, 50, 50, 10.0), (2, 2, 50, 50, 5.0)])), 1)
        m_box = create_manual_face_box(self.gen_rgb, -15, -10, 200, 200)
        self.assertGreaterEqual(m_box.x, 0)
        self.assertGreaterEqual(m_box.y, 0)

    def test_module3_histograms_occupied_bins_and_entropy(self) -> None:
        prep = preprocess_face_rgb(self.gen_rgb)
        hist = analyze_rgb_histograms(prep["face_rgb"], prep["blocks"], prep["grid_shape"])
        self.assertEqual(len(hist["blocks"]), 16)
        for cname in CHANNELS:
            wf = hist["whole_face"][cname]
            self.assertAlmostEqual(float(np.sum(wf["pdf"])), 1.0, places=5)
            self.assertTrue(0.0 < wf["occupied_bin_fraction"] <= 1.0)
            self.assertGreater(wf["entropy_bits"], 0.0)
        self.assertEqual(hist["occupied_grid"].shape, (4, 4))
        self.assertEqual(hist["entropy_grid"].shape, (4, 4))

    def test_module4_manual_lbp_per_colour_channel(self) -> None:
        patch = np.array([[12, 11, 10], [5, 10, 15], [20, 14, 18]], dtype=np.uint8)
        self.assertEqual(int(compute_channel_lbp(patch)[1, 1]), 127)

        prep = preprocess_face_rgb(self.gen_rgb)
        lbp = analyze_rgb_lbp_texture(prep["face_rgb"], prep["blocks"], prep["grid_shape"])
        self.assertEqual(lbp["lbp_rgb_map"].shape, (256, 256, 3))
        self.assertEqual(lbp["lbp_rgb_map"].dtype, np.uint8)
        self.assertEqual(len(lbp["blocks"]), 16)
        for cname in CHANNELS:
            self.assertAlmostEqual(float(np.sum(lbp["whole_face"][cname]["hist_59"])), 1.0, places=5)

    def test_module5_block_ranking_pdf_and_dev_eval_split(self) -> None:
        res_g = run_complete_pipeline(self.gen_rgb, self.gen_meta)
        res_m = run_complete_pipeline(self.mor_rgb, self.mor_meta)

        self.assertGreater(res_m["rules"]["overall_score"], res_g["rules"]["overall_score"])
        self.assertFalse(res_g["rules"]["flagged"])
        self.assertTrue(res_m["rules"]["flagged"])
        self.assertIn("NOT a final verdict", res_g["rules"]["notice"])
        self.assertIn("clean_blends", SENSITIVITY_NOTES)
        self.assertIn("core_ghost_ratio", res_m["rules"]["core_metrics"])
        self.assertIn("core_ms_edge_sharpness", res_m["rules"]["core_metrics"])

        subtle_rgb, subtle_meta = validate_and_load_path(SAMPLES_DIR / "morphed" / "morphed_subtle_01.png")
        res_subtle = run_complete_pipeline(subtle_rgb, subtle_meta)
        self.assertGreater(res_subtle["rules"]["overall_score"], res_g["rules"]["overall_score"])

        # Pure 50/50 warp + alpha blend on realistic camera-grain portraits (no extra blur) must also flag
        from samples.generate_dataset import _make_portrait
        p1 = _make_portrait(101, 118, 48, (202, 162, 138), (32, 44, 62), 2.2, smooth=False)
        p2 = _make_portrait(102, 112, 45, (186, 142, 118), (42, 50, 68), 2.2, smooth=False)
        mat = cv2.getRotationMatrix2D((256.0, 256.0), 2.5, 0.98)
        w2 = cv2.warpAffine(p2, mat, (512, 512), borderMode=cv2.BORDER_REFLECT_101)
        pure_blend = cv2.addWeighted(p1, 0.5, w2, 0.5, 0)
        res_p1 = run_complete_pipeline(p1, dict(self.gen_meta, filename="p1.png"))
        res_blend = run_complete_pipeline(pure_blend, dict(self.gen_meta, filename="pure_blend.png"))
        self.assertFalse(res_p1["rules"]["flagged"])
        self.assertTrue(res_blend["rules"]["flagged"])
        self.assertGreater(res_blend["rules"]["overall_score"], res_p1["rules"]["overall_score"])

        ranks = [b["rank"] for b in res_m["rules"]["block_rankings"]]
        self.assertEqual(ranks, list(range(1, 17)))
        scores = [b["suspicion_score"] for b in res_m["rules"]["block_rankings"]]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertIn("ghost_ratio", res_m["rules"]["block_rankings"][0])
        self.assertIn("edge_doubling", res_m["rules"]["block_rankings"][0]["sub_scores"])

        with tempfile.TemporaryDirectory() as tmp:
            pdf_out = generate_visual_pdf_report(res_m, Path(tmp) / "report.pdf")
            self.assertTrue(pdf_out.exists())
            self.assertTrue(pdf_out.read_bytes().startswith(b"%PDF-"))

        ev = evaluate_labelled_dataset(SAMPLES_DIR, dev_ratio=0.5, seed=42)
        # Ensure threshold tuned on dev is applied unchanged on eval
        self.assertEqual(ev["dev"]["threshold"], ev["tuned_threshold"])
        self.assertEqual(ev["eval"]["threshold"], ev["tuned_threshold"])
        self.assertEqual(ev["eval"]["far"], 0.0)
        self.assertEqual(ev["eval"]["miss_rate"], 0.0)

        # Verify 40-image non-ML benchmark dataset calibration and profile persistence
        self.assertTrue(DATASET_DIR.is_dir())
        ev_ds = evaluate_labelled_dataset(DATASET_DIR, dev_ratio=0.5, seed=42)
        self.assertGreaterEqual(ev_ds["counts"]["genuine"], 20)
        self.assertGreaterEqual(ev_ds["counts"]["morphed"], 20)
        self.assertIn("Non-ML", ev_ds["calibration_method"])
        self.assertIn("mean_score", ev_ds["genuine_baseline"])
        self.assertLessEqual(ev_ds["eval"]["balanced_error"], ev_ds["default_threshold_eval"]["balanced_error"])
        self.assertLessEqual(ev_ds["eval"]["far"], 0.15)
        self.assertLessEqual(ev_ds["eval"]["miss_rate"], 0.15)

        with tempfile.TemporaryDirectory() as tmp:
            cal_path = save_calibration_profile(ev_ds, Path(tmp) / "cal.json")
            loaded = load_calibration_profile(cal_path)
            self.assertAlmostEqual(loaded["tuned_threshold"], ev_ds["tuned_threshold"], places=3)


if __name__ == "__main__":
    unittest.main()
