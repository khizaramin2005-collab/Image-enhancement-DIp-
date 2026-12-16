"""Configuration dataclass and presets for underwater image enhancement."""

from dataclasses import dataclass
from typing import Literal

DenoiseMethod = Literal["none", "median", "bilateral", "gaussian"]
ContrastMethod = Literal["none", "he", "clahe"]
SharpenMethod = Literal["none", "unsharp", "laplacian"]


@dataclass
class EnhancementConfig:
    """Tunable parameters for each stage of the underwater DIP pipeline."""

    # Stage 1: Acquisition & Preprocessing
    max_dim: int = 1024

    # Stage 2: Noise Reduction
    denoise_method: DenoiseMethod = "bilateral"
    median_ksize: int = 3
    bilateral_d: int = 7
    bilateral_sigma_color: float = 35.0
    bilateral_sigma_space: float = 35.0
    gaussian_ksize: int = 3

    # Stage 3: Colour Correction
    color_correction: bool = True
    red_compensation_alpha: float = 1.0
    white_balance: bool = True

    # Stage 4: Contrast Enhancement
    contrast_method: ContrastMethod = "clahe"
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: int = 8

    # Stage 5: Dehazing & Brightness
    dehaze_enabled: bool = True
    dehaze_patch_size: int = 15
    dehaze_omega: float = 0.65
    dehaze_t_min: float = 0.25
    gamma: float = 1.05

    # Stage 6: Sharpening
    sharpen_method: SharpenMethod = "unsharp"
    sharpen_amount: float = 0.6
    sharpen_radius: float = 1.2


PRESETS: dict[str, EnhancementConfig] = {
    "Balanced Default": EnhancementConfig(),
    "Deep Blue Cast": EnhancementConfig(
        denoise_method="bilateral",
        red_compensation_alpha=1.25,
        clahe_clip_limit=2.4,
        dehaze_omega=0.70,
        gamma=1.08,
        sharpen_amount=0.7,
    ),
    "Green / Murky Water": EnhancementConfig(
        denoise_method="median",
        median_ksize=3,
        red_compensation_alpha=0.85,
        clahe_clip_limit=2.5,
        dehaze_omega=0.75,
        gamma=1.10,
        sharpen_amount=0.65,
    ),
    "Low Light / Hazy": EnhancementConfig(
        denoise_method="bilateral",
        bilateral_sigma_color=45.0,
        red_compensation_alpha=1.0,
        clahe_clip_limit=3.0,
        dehaze_omega=0.80,
        gamma=1.25,
        sharpen_amount=0.5,
    ),
}
