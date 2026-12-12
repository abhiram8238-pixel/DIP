"""Deterministic synthetic face phantom generator for offline DIP verification."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def build_synthetic_portrait(
    seed: int = 42,
    jaw_w: int = 118,
    eye_dx: int = 48,
    skin_rgb: tuple[int, int, int] = (198, 158, 134),
    pore_sigma: float = 5.2,
    smooth: bool = False,
) -> np.ndarray:
    """Build an algorithmic portrait phantom detectable by Haar Cascades."""
    rng = np.random.default_rng(seed)
    img = np.full((512, 512, 3), (30, 42, 62), dtype=np.float32)

    yy, xx = np.mgrid[:512, :512]
    rad = np.sqrt(((yy - 230) / 260.0) ** 2 + ((xx - 256) / 260.0) ** 2)
    img[:, :, 0] += np.clip(1.0 - rad, 0.0, 1.0) * 28.0
    img[:, :, 1] += np.clip(1.0 - rad, 0.0, 1.0) * 38.0
    img[:, :, 2] += np.clip(1.0 - rad, 0.0, 1.0) * 52.0

    # Neck & shoulders
    cv2.rectangle(
        img,
        (215, 360),
        (297, 512),
        (skin_rgb[0] * 0.82, skin_rgb[1] * 0.82, skin_rgb[2] * 0.82),
        -1,
    )
    cv2.ellipse(img, (256, 505), (165, 90), 0, 0, 360, (24, 54, 88), -1)

    # Hair crown
    cv2.ellipse(img, (256, 200), (jaw_w + 14, 155), 0, 0, 360, (32, 26, 24), -1)

    # Head oval & shading
    cv2.ellipse(img, (256, 248), (jaw_w, 152), 0, 0, 360, skin_rgb, -1)
    cv2.ellipse(
        img,
        (256, 175),
        (int(jaw_w * 0.64), 40),
        0,
        0,
        360,
        (min(255, skin_rgb[0] + 14), min(255, skin_rgb[1] + 14), min(255, skin_rgb[2] + 12)),
        -1,
    )

    # Eye sockets, brows, sclera, iris, pupil, specular dot
    for sign in (-1, 1):
        cx = 256 + sign * eye_dx
        cv2.ellipse(
            img,
            (cx, 218),
            (34, 18),
            0,
            0,
            360,
            (skin_rgb[0] - 40, skin_rgb[1] - 36, skin_rgb[2] - 32),
            -1,
        )
        cv2.ellipse(img, (cx, 192), (36, 7), sign * 4, 0, 360, (42, 32, 28), -1)
        cv2.ellipse(img, (cx, 218), (22, 11), 0, 0, 360, (238, 236, 232), -1)
        cv2.circle(img, (cx, 218), 10, (72, 54, 42), -1)
        cv2.circle(img, (cx, 218), 5, (16, 14, 14), -1)
        cv2.circle(img, (cx - 3, 215), 2, (252, 252, 252), -1)

    # Nose & mouth
    cv2.ellipse(
        img,
        (256, 254),
        (15, 40),
        0,
        0,
        360,
        (min(255, skin_rgb[0] + 14), min(255, skin_rgb[1] + 12), min(255, skin_rgb[2] + 10)),
        -1,
    )
    cv2.ellipse(
        img,
        (256, 286),
        (23, 9),
        0,
        0,
        360,
        (skin_rgb[0] - 36, skin_rgb[1] - 34, skin_rgb[2] - 30),
        -1,
    )
    cv2.ellipse(img, (256, 326), (38, 13), 0, 0, 360, (164, 84, 82), -1)
    cv2.line(img, (220, 326), (292, 326), (92, 44, 44), 2)

    img = cv2.GaussianBlur(img, (5, 5), 1.3)
    for sign in (-1, 1):
        cx = 256 + sign * eye_dx
        cv2.circle(img, (cx, 218), 5, (16, 14, 14), -1)
        cv2.circle(img, (cx - 3, 215), 2, (252, 252, 252), -1)

    if not smooth:
        micro = rng.normal(0.0, pore_sigma, img.shape)
        img = np.clip(img + micro, 0.0, 255.0)
    return img.astype(np.uint8)


def generate_sample_fixtures(output_dir: str | Path = "samples") -> tuple[Path, Path]:
    """Create sample genuine and simulated-morphed test portraits in samples/."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    genuine = build_synthetic_portrait(
        seed=42, jaw_w=118, eye_dx=48, skin_rgb=(198, 158, 134), pore_sigma=5.2, smooth=False
    )
    face_b = build_synthetic_portrait(
        seed=99, jaw_w=108, eye_dx=53, skin_rgb=(180, 140, 120), pore_sigma=2.0, smooth=True
    )
    mat = cv2.getRotationMatrix2D((256, 256), 2.2, 0.97)
    warped_b = cv2.warpAffine(face_b, mat, (512, 512), borderMode=cv2.BORDER_REFLECT_101)
    blended = cv2.addWeighted(cv2.GaussianBlur(genuine, (11, 11), 2.6), 0.5, warped_b, 0.5, 0)

    # Interior facial morph smoothing + blend boundary ring
    mask = np.zeros((512, 512), dtype=np.float32)
    cv2.ellipse(mask, (256, 256), (98, 132), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (29, 29), 9.0)[..., None]
    smoothed = cv2.bilateralFilter(blended, 9, 55, 55)
    smoothed = cv2.GaussianBlur(smoothed, (7, 7), 1.8)
    morphed = np.clip(smoothed * mask + blended * (1.0 - mask), 0, 255).astype(np.uint8)

    p_genuine = out / "sample_genuine.png"
    p_morph = out / "sample_morphed_sim.png"
    cv2.imwrite(str(p_genuine), cv2.cvtColor(genuine, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(p_morph), cv2.cvtColor(morphed, cv2.COLOR_RGB2BGR))
    return p_genuine, p_morph


if __name__ == "__main__":
    g_path, m_path = generate_sample_fixtures(Path(__file__).resolve().parent)
    print(f"Generated sample fixtures:\n  - {g_path}\n  - {m_path}")
