"""Classical Digital Image Processing pipeline for underwater image enhancement."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import EnhancementConfig


@dataclass
class PipelineResult:
    """Holds final enhanced image, intermediate stage images, and timing data."""

    original: np.ndarray
    enhanced: np.ndarray
    stages: dict[str, np.ndarray] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def total_time_ms(self) -> float:
        return sum(self.timings_ms.values())


def load_and_resize(source: str | Path | np.ndarray, max_dim: int = 1024) -> np.ndarray:
    """Load a BGR image from path or array and resize if larger than max_dim."""
    if isinstance(source, (str, Path)):
        img = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read image at: {source}")
    elif isinstance(source, np.ndarray):
        img = source.copy()
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    else:
        raise TypeError(f"Unsupported image source type: {type(source)}")

    if max_dim > 0:
        h, w = img.shape[:2]
        longest = max(h, w)
        if longest > max_dim:
            scale = max_dim / float(longest)
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return img


def _ensure_odd(value: int, minimum: int = 3) -> int:
    v = max(minimum, int(value))
    return v if v % 2 == 1 else v + 1


def reduce_noise(bgr: np.ndarray, config: EnhancementConfig) -> np.ndarray:
    """Stage 2: Suppress underwater particle/sensor noise while preserving edges."""
    method = config.denoise_method
    if method == "none":
        return bgr.copy()
    if method == "median":
        k = _ensure_odd(config.median_ksize, 3)
        return cv2.medianBlur(bgr, k)
    if method == "bilateral":
        d = max(3, int(config.bilateral_d))
        return cv2.bilateralFilter(
            bgr,
            d=d,
            sigmaColor=float(config.bilateral_sigma_color),
            sigmaSpace=float(config.bilateral_sigma_space),
        )
    if method == "gaussian":
        k = _ensure_odd(config.gaussian_ksize, 3)
        return cv2.GaussianBlur(bgr, (k, k), 0)
    raise ValueError(f"Unknown denoise_method: {method}")


def correct_color(bgr: np.ndarray, config: EnhancementConfig) -> np.ndarray:
    """Stage 3: Red-channel compensation + Gray World white balance."""
    if not config.color_correction:
        return bgr.copy()

    img = bgr.astype(np.float32) / 255.0
    b, g, r = cv2.split(img)

    # Underwater red-channel compensation using the better-preserved green channel
    alpha = float(config.red_compensation_alpha)
    if alpha > 0.0:
        mean_r = float(np.mean(r))
        mean_g = float(np.mean(g))
        if mean_g > mean_r:
            r = r + alpha * (mean_g - mean_r) * (1.0 - r) * g
            r = np.clip(r, 0.0, 1.0)

    balanced = cv2.merge([b, g, r])

    # Gray World white balance: scale channels so their means match the global mean
    if config.white_balance:
        eps = 1e-6
        channel_means = np.mean(balanced, axis=(0, 1))
        gray_mean = float(np.mean(channel_means))
        scale = gray_mean / (channel_means + eps)
        # Prevent extreme amplification on heavily clipped channels
        scale = np.clip(scale, 0.5, 2.5)
        balanced = np.clip(balanced * scale, 0.0, 1.0)

    return (balanced * 255.0).astype(np.uint8)


def enhance_contrast(bgr: np.ndarray, config: EnhancementConfig) -> np.ndarray:
    """Stage 4: Histogram equalization or CLAHE on the L channel of CIELAB."""
    method = config.contrast_method
    if method == "none":
        return bgr.copy()

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    if method == "he":
        l_eq = cv2.equalizeHist(l_ch)
    elif method == "clahe":
        grid = max(2, int(config.clahe_tile_grid))
        clahe = cv2.createCLAHE(
            clipLimit=max(0.5, float(config.clahe_clip_limit)),
            tileGridSize=(grid, grid),
        )
        l_eq = clahe.apply(l_ch)
    else:
        raise ValueError(f"Unknown contrast_method: {method}")

    merged = cv2.merge([l_eq, a_ch, b_ch])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def dehaze_and_gamma(bgr: np.ndarray, config: EnhancementConfig) -> np.ndarray:
    """Stage 5: Dark Channel Prior (DCP) dehazing + gamma brightness adjustment."""
    img = bgr.astype(np.float32) / 255.0

    if config.dehaze_enabled:
        patch = _ensure_odd(config.dehaze_patch_size, 3)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))

        # Dark channel = local minimum across RGB channels
        min_channel = np.min(img, axis=2)
        dark_channel = cv2.erode(min_channel, kernel)

        # Estimate atmospheric light from brightest 0.1% pixels in dark channel
        num_pixels = dark_channel.size
        top_k = max(1, int(num_pixels * 0.001))
        flat_dark = dark_channel.ravel()
        indices = np.argpartition(flat_dark, -top_k)[-top_k:]
        flat_img = img.reshape(-1, 3)
        atmospheric_light = np.max(flat_img[indices], axis=0)
        atmospheric_light = np.clip(atmospheric_light, 0.1, 1.0)

        # Estimate and smooth transmission map
        norm_img = img / atmospheric_light
        norm_dark = cv2.erode(np.min(norm_img, axis=2), kernel)
        transmission = 1.0 - float(config.dehaze_omega) * norm_dark
        # Smooth transmission with a box filter to reduce block artifacts
        smooth_k = max(patch, 15)
        transmission = cv2.boxFilter(transmission, ddepth=-1, ksize=(smooth_k, smooth_k))
        transmission = np.clip(transmission, float(config.dehaze_t_min), 1.0)

        # Recover scene radiance
        t_3 = transmission[:, :, np.newaxis]
        img = (img - atmospheric_light) / t_3 + atmospheric_light
        img = np.clip(img, 0.0, 1.0)

    gamma = float(config.gamma)
    if abs(gamma - 1.0) > 1e-3 and gamma > 0.0:
        # gamma > 1 brightens dark underwater scenes using inv_gamma = 1 / gamma
        img = np.power(np.clip(img, 0.0, 1.0), 1.0 / gamma)

    return (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)


def sharpen_image(bgr: np.ndarray, config: EnhancementConfig) -> np.ndarray:
    """Stage 6: Unsharp masking or Laplacian sharpening to restore fine edges."""
    method = config.sharpen_method
    amount = float(config.sharpen_amount)
    if method == "none" or amount <= 0.0:
        return bgr.copy()

    img_f = bgr.astype(np.float32)

    if method == "unsharp":
        sigma = max(0.3, float(config.sharpen_radius))
        blurred = cv2.GaussianBlur(img_f, (0, 0), sigmaX=sigma, sigmaY=sigma)
        sharpened = img_f + amount * (img_f - blurred)
        return np.clip(sharpened, 0.0, 255.0).astype(np.uint8)

    if method == "laplacian":
        lap = cv2.Laplacian(img_f, cv2.CV_32F, ksize=3)
        sharpened = img_f - amount * lap
        return np.clip(sharpened, 0.0, 255.0).astype(np.uint8)

    raise ValueError(f"Unknown sharpen_method: {method}")


def enhance_image(
    source: str | Path | np.ndarray,
    config: EnhancementConfig | None = None,
) -> PipelineResult:
    """Run the full 6-stage underwater enhancement pipeline with timing."""
    cfg = config or EnhancementConfig()
    timings: dict[str, float] = {}
    stages: dict[str, np.ndarray] = {}

    t0 = time.perf_counter()
    original = load_and_resize(source, max_dim=cfg.max_dim)
    timings["1. Acquisition & Resize"] = (time.perf_counter() - t0) * 1000.0
    stages["1. Original"] = original

    t1 = time.perf_counter()
    denoised = reduce_noise(original, cfg)
    timings["2. Noise Reduction"] = (time.perf_counter() - t1) * 1000.0
    stages["2. Denoised"] = denoised

    t2 = time.perf_counter()
    color_corrected = correct_color(denoised, cfg)
    timings["3. Colour Correction"] = (time.perf_counter() - t2) * 1000.0
    stages["3. Colour Corrected"] = color_corrected

    t3 = time.perf_counter()
    contrast_enhanced = enhance_contrast(color_corrected, cfg)
    timings["4. Contrast (CLAHE/HE)"] = (time.perf_counter() - t3) * 1000.0
    stages["4. Contrast Enhanced"] = contrast_enhanced

    t4 = time.perf_counter()
    dehazed = dehaze_and_gamma(contrast_enhanced, cfg)
    timings["5. Dehazing & Gamma"] = (time.perf_counter() - t4) * 1000.0
    stages["5. Dehazed & Gamma"] = dehazed

    t5 = time.perf_counter()
    final = sharpen_image(dehazed, cfg)
    timings["6. Sharpening"] = (time.perf_counter() - t5) * 1000.0
    stages["6. Final Enhanced"] = final

    return PipelineResult(
        original=original,
        enhanced=final,
        stages=stages,
        timings_ms=timings,
    )
