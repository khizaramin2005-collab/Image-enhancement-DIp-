"""Underwater Image Enhancement package for CEN 444 (Digital Image Processing)."""

from .config import PRESETS, EnhancementConfig
from .metrics import (
    compute_mse,
    compute_psnr,
    compute_ssim,
    compute_uciqe,
    compute_uiqm,
    evaluate_enhancement,
)
from .pipeline import PipelineResult, enhance_image

__all__ = [
    "EnhancementConfig",
    "PRESETS",
    "PipelineResult",
    "enhance_image",
    "compute_mse",
    "compute_psnr",
    "compute_ssim",
    "compute_uciqe",
    "compute_uiqm",
    "evaluate_enhancement",
]
