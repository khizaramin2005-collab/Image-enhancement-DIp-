"""Matplotlib visualization helpers for comparisons, histograms, and stage grids."""

from __future__ import annotations

import cv2
import matplotlib.pyplot as plt
import numpy as np


def bgr_to_rgb(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def plot_histogram_comparison(original_bgr: np.ndarray, enhanced_bgr: np.ndarray) -> plt.Figure:
    """Create a 2-row figure comparing RGB channel and Luminance histograms."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), dpi=110)

    for col_idx, (title, img) in enumerate([("Original", original_bgr), ("Enhanced", enhanced_bgr)]):
        # RGB histogram
        ax_rgb = axes[0, col_idx]
        for ch_idx, (color_name, line_color) in enumerate([("B", "tab:blue"), ("G", "tab:green"), ("R", "tab:red")]):
            hist = cv2.calcHist([img], [ch_idx], None, [256], [0, 256]).ravel()
            ax_rgb.plot(hist, color=line_color, label=color_name, linewidth=1.3, alpha=0.85)
        ax_rgb.set_title(f"{title} — RGB Histogram")
        ax_rgb.set_xlim(0, 255)
        ax_rgb.set_xlabel("Pixel Intensity")
        ax_rgb.set_ylabel("Pixel Count")
        ax_rgb.legend(loc="upper right")
        ax_rgb.grid(alpha=0.25)

        # LAB Lightness histogram
        ax_l = axes[1, col_idx]
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_hist = cv2.calcHist([lab], [0], None, [256], [0, 256]).ravel()
        ax_l.fill_between(np.arange(256), l_hist, color="dimgray", alpha=0.45)
        ax_l.plot(l_hist, color="black", linewidth=1.2)
        ax_l.set_title(f"{title} — Luminance (L) Histogram")
        ax_l.set_xlim(0, 255)
        ax_l.set_xlabel("Luminance Level")
        ax_l.set_ylabel("Pixel Count")
        ax_l.grid(alpha=0.25)

    fig.tight_layout()
    return fig


def save_side_by_side(
    original_bgr: np.ndarray,
    enhanced_bgr: np.ndarray,
    output_path: str,
    title_left: str = "Original",
    title_right: str = "Enhanced",
) -> None:
    """Save a clean side-by-side comparison figure to disk."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=130)
    axes[0].imshow(bgr_to_rgb(original_bgr))
    axes[0].set_title(title_left)
    axes[0].axis("off")

    axes[1].imshow(bgr_to_rgb(enhanced_bgr))
    axes[1].set_title(title_right)
    axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
