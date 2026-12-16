"""Generate synthetic underwater test images and clean reference pairs for testing."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "data" / "samples"
REFS_DIR = ROOT / "data" / "references"


def _make_coral_reef_scene(width: int = 640, height: int = 420) -> np.ndarray:
    """Create a rich, colorful synthetic underwater reef scene as ground-truth reference."""
    img = np.zeros((height, width, 3), dtype=np.uint8)

    # Water background gradient (natural bright cyan-blue)
    y_grad = np.linspace(0, 1, height)[:, None]
    img[:, :, 0] = (210 - 60 * y_grad).astype(np.uint8)  # B
    img[:, :, 1] = (175 - 50 * y_grad).astype(np.uint8)  # G
    img[:, :, 2] = (120 - 40 * y_grad).astype(np.uint8)  # R

    # Sandy sea floor
    floor_y = int(height * 0.72)
    cv2.rectangle(img, (0, floor_y), (width, height), (135, 185, 210), -1)

    # Corals & rocks (warm reds, oranges, yellows, purples)
    cv2.ellipse(img, (130, floor_y + 10), (75, 45), 0, 180, 360, (60, 80, 220), -1)
    cv2.ellipse(img, (260, floor_y + 15), (60, 55), 0, 180, 360, (40, 165, 240), -1)
    cv2.ellipse(img, (480, floor_y + 10), (90, 50), 0, 180, 360, (160, 75, 190), -1)

    # Sea plants
    for x_base in (70, 95, 360, 385, 560):
        pts = np.array(
            [[x_base, floor_y], [x_base - 12, floor_y - 70], [x_base + 8, floor_y - 130], [x_base + 18, floor_y - 70]],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [pts], (45, 165, 65))

    # Colorful fish
    cv2.ellipse(img, (210, 160), (42, 22), 0, 0, 360, (35, 145, 245), -1)
    cv2.fillPoly(img, [np.array([[168, 160], [142, 142], [142, 178]])], (35, 120, 230))
    cv2.circle(img, (235, 155), 4, (20, 20, 20), -1)

    cv2.ellipse(img, (430, 125), (35, 18), 0, 0, 360, (60, 215, 240), -1)
    cv2.fillPoly(img, [np.array([[465, 125], [488, 110], [488, 140]])], (50, 185, 225))
    cv2.circle(img, (410, 121), 3, (20, 20, 20), -1)

    # Fine texture on sand
    rng = np.random.default_rng(42)
    sand_noise = rng.integers(-12, 13, size=(height - floor_y, width, 3), dtype=np.int16)
    img[floor_y:] = np.clip(img[floor_y:].astype(np.int16) + sand_noise, 0, 255).astype(np.uint8)
    return img


def _degrade_underwater(
    ref_bgr: np.ndarray,
    channel_gains_bgr: tuple[float, float, float],
    veil_bgr: tuple[float, float, float],
    haze_alpha: float,
    noise_std: float,
    seed: int,
) -> np.ndarray:
    """Simulate underwater light absorption, scattering haze, and particle noise."""
    rng = np.random.default_rng(seed)
    img = ref_bgr.astype(np.float32) / 255.0
    gains = np.array(channel_gains_bgr, dtype=np.float32)
    veil = np.array(veil_bgr, dtype=np.float32)

    attenuated = img * gains
    hazy = (1.0 - haze_alpha) * attenuated + haze_alpha * veil
    noisy = hazy + rng.normal(0.0, noise_std, size=hazy.shape).astype(np.float32)
    return (np.clip(noisy, 0.0, 1.0) * 255.0).astype(np.uint8)


def main() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    REFS_DIR.mkdir(parents=True, exist_ok=True)

    ref = _make_coral_reef_scene()

    scenarios = {
        "sample_blue_cast.png": _degrade_underwater(
            ref, channel_gains_bgr=(0.95, 0.72, 0.25), veil_bgr=(0.75, 0.45, 0.12), haze_alpha=0.35, noise_std=0.025, seed=1
        ),
        "sample_green_murky.png": _degrade_underwater(
            ref, channel_gains_bgr=(0.55, 0.90, 0.28), veil_bgr=(0.30, 0.62, 0.18), haze_alpha=0.40, noise_std=0.030, seed=2
        ),
        "sample_low_light_hazy.png": _degrade_underwater(
            ref, channel_gains_bgr=(0.65, 0.55, 0.20), veil_bgr=(0.38, 0.35, 0.15), haze_alpha=0.48, noise_std=0.035, seed=3
        ),
    }

    for name, degraded in scenarios.items():
        cv2.imwrite(str(SAMPLES_DIR / name), degraded)
        cv2.imwrite(str(REFS_DIR / name), ref)

    print(f"Generated {len(scenarios)} sample pairs in {SAMPLES_DIR} and {REFS_DIR}")


if __name__ == "__main__":
    main()
