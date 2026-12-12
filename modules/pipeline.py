"""End-to-End Traditional DIP Analysis Pipeline Orchestrator."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np

from modules.edge_analysis import analyze_edges
from modules.face_detection import (
    FaceCandidate,
    create_manual_candidate,
    crop_and_normalize_face,
    detect_faces_haar,
    draw_face_detections,
)
from modules.morphing_analysis import analyze_morphing_suspicion
from modules.preprocessing import PreprocessingConfig, run_preprocessing
from modules.region_analysis import analyze_regions
from modules.rgb_analysis import analyze_rgb
from modules.smoothness_analysis import analyze_smoothness
from modules.texture_analysis import analyze_texture


def run_full_analysis_pipeline(
    rgb_image: np.ndarray,
    metadata: dict[str, Any],
    selected_face_index: int = 0,
    manual_bbox: tuple[int, int, int, int] | None = None,
    preproc_config: PreprocessingConfig | None = None,
    haar_scale_factor: float = 1.1,
    haar_min_neighbors: int = 5,
    padding_ratio: float = 0.20,
) -> dict[str, Any]:
    """Execute Modules 1-9 in sequence on an input RGB image and return structured results."""
    # Module 3: Face Localization (Manual ROI override or Automatic Haar Cascade)
    if manual_bbox is not None:
        x, y, w, h = manual_bbox
        candidates = [create_manual_candidate(rgb_image, x, y, w, h, index=0)]
        selected_idx = 0
    else:
        candidates = detect_faces_haar(
            rgb_image,
            scale_factor=haar_scale_factor,
            min_neighbors=haar_min_neighbors,
        )
        if not candidates:
            raise ValueError(
                "No faces were localized automatically by Haar Cascade Classifiers. "
                "Please switch to Manual ROI Selection or adjust Haar parameters."
            )
        selected_idx = max(0, min(selected_face_index, len(candidates) - 1))

    selected_candidate: FaceCandidate = candidates[selected_idx]
    detection_vis = draw_face_detections(rgb_image, candidates, selected_index=selected_idx)

    # Face Crop & Normalization (extracted directly from raw RGB pixels)
    cfg = preproc_config or PreprocessingConfig()
    crop_data = crop_and_normalize_face(
        rgb_image,
        selected_candidate,
        padding_ratio=padding_ratio,
        target_size=cfg.target_size,
    )
    face_rgb = crop_data["face_rgb"]
    face_gray = crop_data["face_gray"]
    mapped_eyes = crop_data["mapped_eyes"]

    # Module 2: Spatial Preprocessing Comparisons
    preprocessing_res = run_preprocessing(face_rgb, config=cfg)

    # Module 4: RGB Statistical Analysis
    rgb_res = analyze_rgb(face_rgb)

    # Module 5: LBP Texture Analysis
    texture_res = analyze_texture(face_gray)

    # Module 6: Smoothness Analysis
    smoothness_res = analyze_smoothness(face_gray)

    # Module 8: Edge Analysis
    edge_res = analyze_edges(face_gray)

    # Module 7: 8-Region Anatomical Analysis
    region_res = analyze_regions(
        face_rgb=face_rgb,
        face_gray=face_gray,
        texture_res=texture_res,
        smoothness_res=smoothness_res,
        edge_res=edge_res,
        mapped_eyes=mapped_eyes,
    )

    # Module 9: Explainable Heuristic Morphing Suspicion Assessment
    morphing_res = analyze_morphing_suspicion(
        rgb_res=rgb_res,
        texture_res=texture_res,
        smoothness_res=smoothness_res,
        edge_res=edge_res,
        region_res=region_res,
    )

    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "metadata": metadata,
        "original_rgb": rgb_image,
        "candidates": candidates,
        "selected_face_index": selected_idx,
        "selected_face_source": selected_candidate.source,
        "selected_bbox": (
            selected_candidate.x,
            selected_candidate.y,
            selected_candidate.w,
            selected_candidate.h,
        ),
        "crop_box": crop_data["crop_box"],
        "detection_vis": detection_vis,
        "face_rgb": face_rgb,
        "face_gray": face_gray,
        "mapped_eyes": mapped_eyes,
        "preprocessing": preprocessing_res,
        "rgb": rgb_res,
        "texture": texture_res,
        "smoothness": smoothness_res,
        "edge": edge_res,
        "region": region_res,
        "morphing": morphing_res,
    }
