"""Deterministic synthetic RGB dataset generator (genuine/ & morphed/) using OpenCV + NumPy only."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def _make_portrait(
    seed: int,
    jaw_w: int,
    eye_dx: int,
    skin_rgb: tuple[int, int, int],
    bg_rgb: tuple[int, int, int],
    pore_sigma: float,
    smooth: bool,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((512, 512, 3), bg_rgb, dtype=np.float32)

    # Neck & collar
    cv2.rectangle(img, (214, 360), (298, 512), tuple(int(c * 0.82) for c in skin_rgb), -1)
    cv2.ellipse(img, (256, 505), (165, 90), 0, 0, 360, (30, 58, 92), -1)

    # Hair & face oval
    cv2.ellipse(img, (256, 200), (jaw_w + 14, 155), 0, 0, 360, (34, 28, 26), -1)
    cv2.ellipse(img, (256, 248), (jaw_w, 152), 0, 0, 360, skin_rgb, -1)
    cv2.ellipse(
        img,
        (256, 175),
        (int(jaw_w * 0.65), 40),
        0,
        0,
        360,
        tuple(min(255, c + 14) for c in skin_rgb),
        -1,
    )

    # Eyes & brows
    for sign in (-1, 1):
        cx = 256 + sign * eye_dx
        cv2.ellipse(img, (cx, 218), (34, 18), 0, 0, 360, tuple(max(0, c - 36) for c in skin_rgb), -1)
        cv2.ellipse(img, (cx, 192), (36, 7), sign * 4, 0, 360, (44, 34, 30), -1)
        cv2.ellipse(img, (cx, 218), (22, 11), 0, 0, 360, (238, 236, 232), -1)
        cv2.circle(img, (cx, 218), 10, (72, 54, 42), -1)
        cv2.circle(img, (cx, 218), 5, (16, 14, 14), -1)
        cv2.circle(img, (cx - 3, 215), 2, (252, 252, 252), -1)

    # Nose & mouth
    cv2.ellipse(img, (256, 254), (15, 40), 0, 0, 360, tuple(min(255, c + 12) for c in skin_rgb), -1)
    cv2.ellipse(img, (256, 286), (23, 9), 0, 0, 360, tuple(max(0, c - 32) for c in skin_rgb), -1)
    cv2.ellipse(img, (256, 326), (38, 13), 0, 0, 360, (166, 86, 84), -1)
    cv2.line(img, (220, 326), (292, 326), (92, 44, 44), 2)

    img = cv2.GaussianBlur(img, (5, 5), 1.2)
    for sign in (-1, 1):
        cx = 256 + sign * eye_dx
        cv2.circle(img, (cx, 218), 5, (16, 14, 14), -1)
        cv2.circle(img, (cx - 3, 215), 2, (252, 252, 252), -1)

    if not smooth:
        # Fine natural micro-grain & subtle skin colour variation
        grain = rng.normal(0.0, pore_sigma, img.shape)
        img = np.clip(img + grain, 0.0, 255.0)
    return img.astype(np.uint8)


def generate_dataset(samples_root: str | Path = "samples") -> None:
    root = Path(samples_root)
    gen_dir = root / "genuine"
    mor_dir = root / "morphed"
    gen_dir.mkdir(parents=True, exist_ok=True)
    mor_dir.mkdir(parents=True, exist_ok=True)

    configs = [
        (101, 118, 48, (202, 162, 138), (32, 44, 62), 5.2),
        (102, 112, 45, (186, 142, 118), (42, 50, 68), 5.5),
        (103, 122, 50, (214, 174, 150), (28, 38, 56), 5.0),
        (104, 115, 47, (172, 128, 106), (36, 46, 60), 5.4),
        (105, 120, 49, (194, 152, 130), (30, 42, 58), 5.1),
        (106, 114, 46, (208, 168, 144), (38, 48, 66), 5.3),
    ]

    genuine_imgs: list[np.ndarray] = []
    for idx, (seed, jaw, edx, skin, bg, sigma) in enumerate(configs, start=1):
        img = _make_portrait(seed, jaw, edx, skin, bg, sigma, smooth=False)
        genuine_imgs.append(img)
        cv2.imwrite(str(gen_dir / f"genuine_{idx:02d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    # Build 6 clean-blend (warp + 50/50 alpha) and 6 smoothed morphed composites
    for idx in range(len(genuine_imgs)):
        a = genuine_imgs[idx]
        b = genuine_imgs[(idx + 1) % len(genuine_imgs)]
        mat = cv2.getRotationMatrix2D((256, 256), 2.0 + 0.4 * idx, 0.97)
        b_warp = cv2.warpAffine(b, mat, (512, 512), borderMode=cv2.BORDER_REFLECT_101)
        clean_blend = cv2.addWeighted(a, 0.5, b_warp, 0.5, 0)
        cv2.imwrite(
            str(mor_dir / f"morphed_subtle_{idx + 1:02d}.png"),
            cv2.cvtColor(clean_blend, cv2.COLOR_RGB2BGR),
        )

        blended = cv2.addWeighted(cv2.GaussianBlur(a, (9, 9), 2.2), 0.5, b_warp, 0.5, 0)

        mask = np.zeros((512, 512), dtype=np.float32)
        cv2.ellipse(mask, (256, 256), (102, 134), 0, 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (27, 27), 8.5)[..., None]
        smoothed = cv2.bilateralFilter(blended, 9, 55, 55)
        smoothed = cv2.GaussianBlur(smoothed, (7, 7), 1.8)
        morphed = np.clip(smoothed * mask + blended * (1.0 - mask), 0, 255).astype(np.uint8)
        cv2.imwrite(str(mor_dir / f"morphed_{idx + 1:02d}.png"), cv2.cvtColor(morphed, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    generate_dataset(Path(__file__).resolve().parent)
    print("Generated samples/genuine/ and samples/morphed/ fixtures.")
