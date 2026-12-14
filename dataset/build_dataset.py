"""Deterministic 40-image labelled RGB portrait dataset builder (20 genuine + 20 morphed).

Uses OpenCV and NumPy only — strictly 8-bit RGB, zero grayscale conversions,
zero AI/ML/DL models or pretrained generators.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def make_benchmark_portrait(
    seed: int,
    jaw_w: int,
    eye_dx: int,
    nose_h: int,
    mouth_w: int,
    skin_rgb: tuple[int, int, int],
    bg_rgb: tuple[int, int, int],
    light_dir: tuple[float, float],
    pore_sigma: float,
    shift_x: int = 0,
    shift_y: int = 0,
) -> np.ndarray:
    """Render an 8-bit RGB studio portrait with shading, hair, facial geometry & skin grain."""
    rng = np.random.default_rng(seed)
    h, w = 512, 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    lx = (xx - 256.0) / 256.0
    ly = (yy - 256.0) / 256.0

    bg_grad = 1.0 + 0.14 * (light_dir[0] * lx + light_dir[1] * ly)
    img = np.empty((h, w, 3), dtype=np.float32)
    for c in range(3):
        img[:, :, c] = np.clip(bg_rgb[c] * bg_grad, 0.0, 255.0)

    cx0 = 256 + shift_x
    cy0 = 248 + shift_y

    # Neck and shoulders
    cv2.rectangle(
        img,
        (cx0 - 44, cy0 + 107),
        (cx0 + 44, 512),
        tuple(int(c * 0.80) for c in skin_rgb),
        -1,
    )
    cv2.ellipse(img, (cx0, 508), (170, 92), 0, 0, 360, (34, 52, 78), -1)

    # Hair and facial contour
    hair_rgb = (
        int(rng.integers(24, 56)),
        int(rng.integers(20, 44)),
        int(rng.integers(18, 38)),
    )
    cv2.ellipse(img, (cx0, cy0 - 50), (jaw_w + 16, 158), 0, 0, 360, hair_rgb, -1)
    cv2.ellipse(img, (cx0, cy0), (jaw_w, 150), 0, 0, 360, skin_rgb, -1)

    # Soft directional facial illumination & forehead highlight
    shading = 1.0 + 0.08 * light_dir[0] * lx - 0.05 * ly
    face_mask = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(face_mask, (cx0, cy0), (jaw_w - 2, 148), 0, 0, 360, 1.0, -1)
    for c in range(3):
        img[:, :, c] = np.where(
            face_mask > 0.5, np.clip(img[:, :, c] * shading, 0.0, 255.0), img[:, :, c]
        )
    cv2.ellipse(
        img,
        (cx0, cy0 - 74),
        (int(jaw_w * 0.62), 36),
        0,
        0,
        360,
        tuple(min(255, c + 12) for c in skin_rgb),
        -1,
    )

    # Eyes & brows
    for sign in (-1, 1):
        cx = cx0 + sign * eye_dx
        cv2.ellipse(
            img, (cx, cy0 - 30), (34, 18), 0, 0, 360, tuple(max(0, c - 34) for c in skin_rgb), -1
        )
        cv2.ellipse(img, (cx, cy0 - 58), (36, 7), sign * 4, 0, 360, hair_rgb, -1)
        cv2.ellipse(img, (cx, cy0 - 30), (22, 11), 0, 0, 360, (238, 236, 232), -1)
        cv2.circle(img, (cx, cy0 - 30), 10, (68, 52, 42), -1)
        cv2.circle(img, (cx, cy0 - 30), 5, (16, 14, 14), -1)
        cv2.circle(img, (cx - 3, cy0 - 33), 2, (252, 252, 252), -1)

    # Nose & mouth
    cv2.ellipse(
        img, (cx0, cy0 + 4), (14, nose_h), 0, 0, 360, tuple(min(255, c + 14) for c in skin_rgb), -1
    )
    cv2.ellipse(
        img,
        (cx0, cy0 + 4 + nose_h - 6),
        (22, 9),
        0,
        0,
        360,
        tuple(max(0, c - 30) for c in skin_rgb),
        -1,
    )
    lip_col = (
        min(220, int(skin_rgb[0] * 0.85)),
        max(50, int(skin_rgb[1] * 0.55)),
        max(50, int(skin_rgb[2] * 0.60)),
    )
    cv2.ellipse(img, (cx0, cy0 + 78), (mouth_w, 12), 0, 0, 360, lip_col, -1)
    cv2.line(img, (cx0 - mouth_w + 4, cy0 + 78), (cx0 + mouth_w - 4, cy0 + 78), (86, 40, 40), 2)

    img = cv2.GaussianBlur(img, (5, 5), 1.1)
    for sign in (-1, 1):
        cx = cx0 + sign * eye_dx
        cv2.circle(img, (cx, cy0 - 30), 5, (16, 14, 14), -1)
        cv2.circle(img, (cx - 3, cy0 - 33), 2, (252, 252, 252), -1)

    # Natural pore & camera sensor micro-grain
    pores = cv2.GaussianBlur(rng.normal(0.0, pore_sigma * 0.7, (h, w)), (3, 3), 0.6)[:, :, None]
    sensor = rng.normal(0.0, pore_sigma * 0.85, img.shape)
    return np.clip(img + pores + sensor, 0.0, 255.0).astype(np.uint8)


def build_dataset(dataset_root: str | Path = "dataset") -> tuple[int, int]:
    """Generate 20 genuine and 20 morphed 8-bit RGB portraits under dataset_root."""
    root = Path(dataset_root)
    gen_dir = root / "genuine"
    mor_dir = root / "morphed"
    gen_dir.mkdir(parents=True, exist_ok=True)
    mor_dir.mkdir(parents=True, exist_ok=True)

    skins = [
        (224, 186, 162),
        (206, 164, 138),
        (188, 144, 118),
        (168, 124, 98),
        (142, 102, 80),
    ]
    bgs = [
        (210, 216, 224),
        (42, 54, 72),
        (182, 192, 200),
        (54, 62, 74),
    ]

    genuine_imgs: list[np.ndarray] = []
    for i in range(20):
        img = make_benchmark_portrait(
            seed=500 + i,
            jaw_w=112 + (i % 5) * 3,
            eye_dx=44 + (i % 5) * 2,
            nose_h=36 + (i % 4) * 3,
            mouth_w=34 + (i % 4) * 3,
            skin_rgb=skins[i % 5],
            bg_rgb=bgs[i % 4],
            light_dir=((-1.0 if i % 2 == 0 else 1.0) * 0.6, -0.4 if i % 3 == 0 else 0.3),
            pore_sigma=3.4 + 0.15 * (i % 5),
            shift_x=(i % 3 - 1) * 6,
            shift_y=(i % 2) * 4 - 2,
        )
        genuine_imgs.append(img)
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        if i % 4 == 3:
            cv2.imwrite(
                str(gen_dir / f"gen_{i + 1:02d}.jpg"),
                bgr,
                [cv2.IMWRITE_JPEG_QUALITY, 96],
            )
        else:
            cv2.imwrite(str(gen_dir / f"gen_{i + 1:02d}.png"), bgr)

    for i in range(20):
        a = genuine_imgs[i]
        b = genuine_imgs[(i + 3) % 20]
        mat = cv2.getRotationMatrix2D((256.0, 256.0), 2.2 + 0.35 * (i % 5), 0.97)
        b_warp = cv2.warpAffine(b, mat, (512, 512), borderMode=cv2.BORDER_REFLECT_101)
        mode = i % 3
        if mode == 0:
            # Mild skin-retouched 50/50 warp composite
            blend = cv2.addWeighted(a, 0.5, b_warp, 0.5, 0)
            mask = np.zeros((512, 512), dtype=np.float32)
            cv2.ellipse(mask, (256, 250), (96, 126), 0, 0, 360, 1.0, -1)
            mask = cv2.GaussianBlur(mask, (21, 21), 6.0)[:, :, None]
            sm = cv2.GaussianBlur(blend, (5, 5), 1.2)
            morphed = np.clip(sm * mask + blend * (1.0 - mask), 0.0, 255.0).astype(np.uint8)
        elif mode == 1:
            # Inner-face oval spliced morph onto crisp outer head
            blend = cv2.addWeighted(a, 0.5, b_warp, 0.5, 0)
            mask = np.zeros((512, 512), dtype=np.float32)
            cv2.ellipse(mask, (256, 252), (100, 130), 0, 0, 360, 1.0, -1)
            mask = cv2.GaussianBlur(mask, (25, 25), 7.5)[:, :, None]
            sm = cv2.GaussianBlur(blend, (5, 5), 1.45)
            morphed = np.clip(sm * mask + a * (1.0 - mask), 0.0, 255.0).astype(np.uint8)
        else:
            # Bilateral + Gaussian smoothed composite morph
            blend = cv2.addWeighted(cv2.GaussianBlur(a, (7, 7), 1.8), 0.5, b_warp, 0.5, 0)
            mask = np.zeros((512, 512), dtype=np.float32)
            cv2.ellipse(mask, (256, 256), (105, 136), 0, 0, 360, 1.0, -1)
            mask = cv2.GaussianBlur(mask, (27, 27), 8.5)[:, :, None]
            sm = cv2.bilateralFilter(blend, 9, 50, 50)
            morphed = np.clip(sm * mask + blend * (1.0 - mask), 0.0, 255.0).astype(np.uint8)

        bgr = cv2.cvtColor(morphed, cv2.COLOR_RGB2BGR)
        if i % 4 == 3:
            cv2.imwrite(
                str(mor_dir / f"morph_{i + 1:02d}.jpg"),
                bgr,
                [cv2.IMWRITE_JPEG_QUALITY, 96],
            )
        else:
            cv2.imwrite(str(mor_dir / f"morph_{i + 1:02d}.png"), bgr)

    return len(genuine_imgs), 20


if __name__ == "__main__":
    n_g, n_m = build_dataset(Path(__file__).resolve().parent)
    print(f"Built classical RGB benchmark dataset: {n_g} genuine, {n_m} morphed images.")
