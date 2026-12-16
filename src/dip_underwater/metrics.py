"""Full-reference (MSE, PSNR, SSIM) and no-reference (UIQM, UCIQE) image quality metrics."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def _match_size(ref: np.ndarray, test: np.ndarray) -> np.ndarray:
    if ref.shape[:2] != test.shape[:2]:
        return cv2.resize(ref, (test.shape[1], test.shape[0]), interpolation=cv2.INTER_AREA)
    return ref


def compute_mse(reference_bgr: np.ndarray, test_bgr: np.ndarray) -> float:
    """Mean Squared Error (lower is closer to reference)."""
    ref = _match_size(reference_bgr, test_bgr).astype(np.float64)
    test = test_bgr.astype(np.float64)
    return float(np.mean((ref - test) ** 2))


def compute_psnr(reference_bgr: np.ndarray, test_bgr: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio in dB (higher is better)."""
    ref = _match_size(reference_bgr, test_bgr)
    return float(peak_signal_noise_ratio(ref, test_bgr, data_range=255))


def compute_ssim(reference_bgr: np.ndarray, test_bgr: np.ndarray) -> float:
    """Structural Similarity Index in [-1, 1] (higher is better)."""
    ref = _match_size(reference_bgr, test_bgr)
    return float(structural_similarity(ref, test_bgr, channel_axis=2, data_range=255))


def compute_uciqe(bgr: np.ndarray) -> float:
    """
    Underwater Colour Image Quality Evaluation (Yang & Sowmya, 2015).
    UCIQE = 0.4680 * sigma_c + 0.2745 * con_l + 0.2576 * mu_s
    Higher values indicate better balance of chroma, contrast, and saturation.
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float64)
    l_ch = lab[:, :, 0] * (100.0 / 255.0)
    a_ch = lab[:, :, 1] - 128.0
    b_ch = lab[:, :, 2] - 128.0

    chroma = np.sqrt(a_ch ** 2 + b_ch ** 2)
    sigma_c = float(np.std(chroma))

    # Top 1% - Bottom 1% luminance contrast
    l_flat = np.sort(l_ch.ravel())
    n = l_flat.size
    k = max(1, int(0.01 * n))
    con_l = float(np.mean(l_flat[-k:]) - np.mean(l_flat[:k]))

    # Saturation in CIELab: chroma / luminance
    sat = chroma / (l_ch + 1e-6)
    mu_s = float(np.mean(sat))

    return float(0.4680 * sigma_c + 0.2745 * con_l + 0.2576 * mu_s)


def _uicm(rgb: np.ndarray) -> float:
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    rg = r - g
    yb = 0.5 * (r + g) - b

    def _alpha_trimmed_stats(arr: np.ndarray, alpha: float = 0.1) -> tuple[float, float]:
        flat = np.sort(arr.ravel())
        n = flat.size
        t = int(alpha * n)
        trimmed = flat[t : max(t + 1, n - t)]
        return float(np.mean(trimmed)), float(np.var(trimmed))

    mu_rg, var_rg = _alpha_trimmed_stats(rg)
    mu_yb, var_yb = _alpha_trimmed_stats(yb)
    return float(-0.0268 * np.sqrt(mu_rg ** 2 + mu_yb ** 2) + 0.1586 * np.sqrt(var_rg + var_yb))


def _uism(rgb: np.ndarray) -> float:
    weights = (0.299, 0.587, 0.114)
    eme_total = 0.0
    for c_idx, w in enumerate(weights):
        ch = rgb[:, :, c_idx]
        sx = ndimage.sobel(ch, axis=1)
        sy = ndimage.sobel(ch, axis=0)
        edge_map = np.hypot(sx, sy) * ch / 255.0

        # Block-wise EME (10x10 blocks)
        h, v = edge_map.shape
        bh, bv = max(1, h // 10), max(1, v // 10)
        eme = 0.0
        blocks = 0
        for i in range(0, h - bh + 1, bh):
            for j in range(0, v - bv + 1, bv):
                block = edge_map[i : i + bh, j : j + bv]
                b_min = float(np.min(block))
                b_max = float(np.max(block))
                if b_max > 1e-6 and b_min > 1e-6:
                    eme += 20.0 * np.log10(b_max / b_min)
                elif b_max > 1e-6:
                    eme += 20.0 * np.log10(b_max / 1e-3)
                blocks += 1
        if blocks > 0:
            eme_total += w * (eme / blocks)
    return float(eme_total)


def _uiconm(rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float64)
    h, w = gray.shape
    bh, bv = max(1, h // 10), max(1, w // 10)
    log_amee = 0.0
    blocks = 0
    for i in range(0, h - bh + 1, bh):
        for j in range(0, w - bv + 1, bv):
            block = gray[i : i + bh, j : j + bv]
            b_min = float(np.min(block))
            b_max = float(np.max(block))
            if b_max + b_min > 1e-6 and (b_max - b_min) > 1e-6:
                ratio = (b_max - b_min) / (b_max + b_min)
                log_amee += ratio * np.log(ratio + 1e-6)
            blocks += 1
    return float(-log_amee / blocks) if blocks > 0 else 0.0


def compute_uiqm(bgr: np.ndarray) -> float:
    """
    Underwater Image Quality Measure (Panetta et al., 2016).
    UIQM = 0.0282 * UICM + 0.2953 * UISM + 3.5753 * UIConM
    Higher values indicate better underwater perceptual quality.
    """
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float64)
    uicm = _uicm(rgb)
    uism = _uism(rgb)
    uiconm = _uiconm(rgb)
    return float(0.0282 * uicm + 0.2953 * uism + 3.5753 * uiconm)


def evaluate_enhancement(
    original_bgr: np.ndarray,
    enhanced_bgr: np.ndarray,
    reference_bgr: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Compute all applicable quality metrics for original vs enhanced images."""
    results: dict[str, float | None] = {
        "Original UIQM": compute_uiqm(original_bgr),
        "Enhanced UIQM": compute_uiqm(enhanced_bgr),
        "Original UCIQE": compute_uciqe(original_bgr),
        "Enhanced UCIQE": compute_uciqe(enhanced_bgr),
        "Original MSE": None,
        "Enhanced MSE": None,
        "Original PSNR (dB)": None,
        "Enhanced PSNR (dB)": None,
        "Original SSIM": None,
        "Enhanced SSIM": None,
    }

    if reference_bgr is not None:
        results["Original MSE"] = compute_mse(reference_bgr, original_bgr)
        results["Enhanced MSE"] = compute_mse(reference_bgr, enhanced_bgr)
        results["Original PSNR (dB)"] = compute_psnr(reference_bgr, original_bgr)
        results["Enhanced PSNR (dB)"] = compute_psnr(reference_bgr, enhanced_bgr)
        results["Original SSIM"] = compute_ssim(reference_bgr, original_bgr)
        results["Enhanced SSIM"] = compute_ssim(reference_bgr, enhanced_bgr)

    return results
