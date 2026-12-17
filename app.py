"""Streamlit GUI for Underwater Image Enhancement (CEN 444)."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from dip_underwater import PRESETS, EnhancementConfig, enhance_image, evaluate_enhancement
from dip_underwater.db import (
    get_audit_logs,
    get_preset_summary,
    get_ranked_runs_by_water_type,
    get_run_history,
    save_enhancement_run,
)
from dip_underwater.pipeline import load_and_resize
from dip_underwater.visualization import bgr_to_rgb, plot_histogram_comparison

SAMPLES_DIR = ROOT / "data" / "samples"
REFS_DIR = ROOT / "data" / "references"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

st.set_page_config(
    page_title="Underwater Image Enhancement — CEN 444",
    page_icon="🌊",
    layout="wide",
)

st.title("Underwater Image Enhancement Using Digital Image Processing")
st.caption("Bahria University Islamabad | CEN 444 — Khizar Amin & Saif Jahangir")


def _pil_to_bgr(pil_img: Image.Image) -> np.ndarray:
    rgb = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _encode_png(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        return b""
    return buf.tobytes()


# Sidebar: Input & Parameters
with st.sidebar:
    st.header("1. Image Input")
    input_mode = st.radio("Source", ["Sample Images", "Upload Image"], horizontal=True)

    input_bgr: np.ndarray | None = None
    ref_bgr: np.ndarray | None = None
    image_label = "uploaded_image"

    if input_mode == "Sample Images":
        sample_files = (
            sorted(p for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTS)
            if SAMPLES_DIR.exists()
            else []
        )
        if sample_files:
            selected_name = st.selectbox("Choose sample", [p.name for p in sample_files])
            selected_path = SAMPLES_DIR / selected_name
            input_bgr = cv2.imread(str(selected_path), cv2.IMREAD_COLOR)
            image_label = selected_path.stem
            ref_candidate = REFS_DIR / selected_name
            if ref_candidate.exists():
                ref_bgr = cv2.imread(str(ref_candidate), cv2.IMREAD_COLOR)
        else:
            st.warning("No sample images found in `data/samples/`. Switch to Upload Image.")
    else:
        uploaded = st.file_uploader("Upload underwater image", type=["png", "jpg", "jpeg", "bmp"])
        if uploaded is not None:
            input_bgr = _pil_to_bgr(Image.open(uploaded))
            image_label = Path(uploaded.name).stem

        ref_uploaded = st.file_uploader(
            "Optional reference image (for MSE / PSNR / SSIM)",
            type=["png", "jpg", "jpeg", "bmp"],
        )
        if ref_uploaded is not None:
            ref_bgr = _pil_to_bgr(Image.open(ref_uploaded))

    st.divider()
    st.header("2. Pipeline Parameters")
    preset_name = st.selectbox("Preset", list(PRESETS.keys()))
    base = PRESETS[preset_name]

    max_dim = st.select_slider("Max Dimension (px)", options=[512, 768, 1024, 1536, 2048], value=base.max_dim)

    with st.expander("Stage 2: Noise Reduction", expanded=True):
        denoise_method = st.selectbox(
            "Filter",
            ["bilateral", "median", "gaussian", "none"],
            index=["bilateral", "median", "gaussian", "none"].index(base.denoise_method),
        )
        median_ksize = st.select_slider("Median Kernel", options=[3, 5, 7], value=base.median_ksize)
        bilateral_sigma = st.slider("Bilateral Sigma Color", 10.0, 90.0, float(base.bilateral_sigma_color), 5.0)
        gaussian_ksize = st.select_slider("Gaussian Kernel", options=[3, 5, 7], value=base.gaussian_ksize)

    with st.expander("Stage 3: Colour Correction", expanded=True):
        color_correction = st.checkbox("Enable Colour Correction", value=base.color_correction)
        red_alpha = st.slider("Red-Channel Compensation (α)", 0.0, 1.5, float(base.red_compensation_alpha), 0.05)
        white_balance = st.checkbox("Gray World White Balance", value=base.white_balance)

    with st.expander("Stage 4: Contrast (LAB)", expanded=True):
        contrast_method = st.selectbox(
            "Contrast Method",
            ["clahe", "he", "none"],
            index=["clahe", "he", "none"].index(base.contrast_method),
        )
        clahe_clip = st.slider("CLAHE Clip Limit", 0.5, 5.0, float(base.clahe_clip_limit), 0.1)
        clahe_grid = st.select_slider("CLAHE Tile Grid", options=[4, 8, 12, 16], value=base.clahe_tile_grid)

    with st.expander("Stage 5: Dehazing & Gamma", expanded=True):
        dehaze_enabled = st.checkbox("Dark Channel Prior (DCP)", value=base.dehaze_enabled)
        dehaze_omega = st.slider("Dehaze Strength (ω)", 0.2, 0.95, float(base.dehaze_omega), 0.05)
        gamma = st.slider("Gamma Correction", 0.6, 1.6, float(base.gamma), 0.05)

    with st.expander("Stage 6: Sharpening", expanded=True):
        sharpen_method = st.selectbox(
            "Sharpening Method",
            ["unsharp", "laplacian", "none"],
            index=["unsharp", "laplacian", "none"].index(base.sharpen_method),
        )
        sharpen_amount = st.slider("Sharpening Amount", 0.0, 1.5, float(base.sharpen_amount), 0.05)


if input_bgr is None:
    st.info("Select a sample image or upload an underwater photograph from the sidebar to begin.")
    st.stop()

config = EnhancementConfig(
    max_dim=max_dim,
    denoise_method=denoise_method,
    median_ksize=median_ksize,
    bilateral_sigma_color=bilateral_sigma,
    bilateral_sigma_space=bilateral_sigma,
    gaussian_ksize=gaussian_ksize,
    color_correction=color_correction,
    red_compensation_alpha=red_alpha,
    white_balance=white_balance,
    contrast_method=contrast_method,
    clahe_clip_limit=clahe_clip,
    clahe_tile_grid=clahe_grid,
    dehaze_enabled=dehaze_enabled,
    dehaze_omega=dehaze_omega,
    gamma=gamma,
    sharpen_method=sharpen_method,
    sharpen_amount=sharpen_amount,
)

result = enhance_image(input_bgr, config=config)
ref_resized = load_and_resize(ref_bgr, max_dim=max_dim) if ref_bgr is not None else None
metrics = evaluate_enhancement(result.original, result.enhanced, reference_bgr=ref_resized)

tab_main, tab_stages, tab_hist, tab_ablation, tab_db = st.tabs(
    ["Before & After + Metrics", "Stage-by-Stage Pipeline", "Histograms", "Ablation Comparison", "Database & History"]
)

with tab_main:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Original Image")
        st.image(bgr_to_rgb(result.original), use_container_width=True)
    with c2:
        st.subheader("Enhanced Image")
        st.image(bgr_to_rgb(result.enhanced), use_container_width=True)

    st.download_button(
        label="Download Enhanced PNG",
        data=_encode_png(result.enhanced),
        file_name=f"{image_label}_enhanced.png",
        mime="image/png",
    )

    st.subheader("Quantitative Evaluation & Timing")
    m1, m2, m3 = st.columns(3)
    uiqm_orig = metrics["Original UIQM"] or 0.0
    uiqm_enh = metrics["Enhanced UIQM"] or 0.0
    uciqe_orig = metrics["Original UCIQE"] or 0.0
    uciqe_enh = metrics["Enhanced UCIQE"] or 0.0

    m1.metric("UIQM (No-Reference)", f"{uiqm_enh:.3f}", delta=f"{uiqm_enh - uiqm_orig:+.3f}")
    m2.metric("UCIQE (No-Reference)", f"{uciqe_enh:.3f}", delta=f"{uciqe_enh - uciqe_orig:+.3f}")
    m3.metric("Total Execution Time", f"{result.total_time_ms:.1f} ms")

    if ref_resized is not None:
        r1, r2, r3 = st.columns(3)
        psnr_orig = metrics["Original PSNR (dB)"] or 0.0
        psnr_enh = metrics["Enhanced PSNR (dB)"] or 0.0
        ssim_orig = metrics["Original SSIM"] or 0.0
        ssim_enh = metrics["Enhanced SSIM"] or 0.0
        mse_orig = metrics["Original MSE"] or 0.0
        mse_enh = metrics["Enhanced MSE"] or 0.0

        r1.metric("PSNR (dB)", f"{psnr_enh:.2f}", delta=f"{psnr_enh - psnr_orig:+.2f}")
        r2.metric("SSIM", f"{ssim_enh:.4f}", delta=f"{ssim_enh - ssim_orig:+.4f}")
        r3.metric("MSE (lower is better)", f"{mse_enh:.1f}", delta=f"{mse_enh - mse_orig:+.1f}", delta_color="inverse")
    else:
        st.caption("MSE / PSNR / SSIM are shown when a reference target image is available.")

    with st.expander("Per-Stage Execution Time Breakdown"):
        timing_df = pd.DataFrame(
            [{"Stage": k, "Time (ms)": round(v, 2)} for k, v in result.timings_ms.items()]
        )
        st.dataframe(timing_df, use_container_width=True, hide_index=True)

with tab_stages:
    st.subheader("Intermediate Output After Each DIP Stage")
    stage_items = list(result.stages.items())
    for row_start in range(0, len(stage_items), 3):
        cols = st.columns(3)
        for col, (name, img) in zip(cols, stage_items[row_start : row_start + 3]):
            with col:
                st.markdown(f"**{name}**")
                st.image(bgr_to_rgb(img), use_container_width=True)

with tab_hist:
    st.subheader("RGB & Luminance (L) Histogram Comparison")
    fig = plot_histogram_comparison(result.original, result.enhanced)
    st.pyplot(fig, use_container_width=True)

with tab_ablation:
    st.subheader("Ablation Study: Individual Stages vs Full Pipeline")
    variants: dict[str, EnhancementConfig] = {
        "Denoise Only": EnhancementConfig(
            max_dim=max_dim,
            denoise_method=denoise_method,
            color_correction=False,
            contrast_method="none",
            dehaze_enabled=False,
            gamma=1.0,
            sharpen_method="none",
        ),
        "Colour Correction Only": EnhancementConfig(
            max_dim=max_dim,
            denoise_method="none",
            color_correction=True,
            red_compensation_alpha=red_alpha,
            white_balance=white_balance,
            contrast_method="none",
            dehaze_enabled=False,
            gamma=1.0,
            sharpen_method="none",
        ),
        "CLAHE Only": EnhancementConfig(
            max_dim=max_dim,
            denoise_method="none",
            color_correction=False,
            contrast_method="clahe",
            clahe_clip_limit=clahe_clip,
            clahe_tile_grid=clahe_grid,
            dehaze_enabled=False,
            gamma=1.0,
            sharpen_method="none",
        ),
        "Full Pipeline": config,
    }

    ablation_rows = []
    ablation_cols = st.columns(len(variants))
    for col, (label, v_cfg) in zip(ablation_cols, variants.items()):
        v_res = enhance_image(result.original, config=v_cfg)
        v_met = evaluate_enhancement(result.original, v_res.enhanced, reference_bgr=ref_resized)
        with col:
            st.markdown(f"**{label}**")
            st.image(bgr_to_rgb(v_res.enhanced), use_container_width=True)
        ablation_rows.append(
            {
                "Variant": label,
                "UIQM": round(v_met["Enhanced UIQM"] or 0.0, 4),
                "UCIQE": round(v_met["Enhanced UCIQE"] or 0.0, 4),
                "PSNR (dB)": round(v_met["Enhanced PSNR (dB)"], 2) if v_met["Enhanced PSNR (dB)"] is not None else None,
                "SSIM": round(v_met["Enhanced SSIM"], 4) if v_met["Enhanced SSIM"] is not None else None,
                "Time (ms)": round(v_res.total_time_ms, 2),
            }
        )

    st.dataframe(pd.DataFrame(ablation_rows), use_container_width=True, hide_index=True)


with tab_db:
    st.subheader("Experiment Database & Analytics (SQLite)")
    st.caption("Normalized 3NF schema, ACID transactions, SQL View (vw_preset_summary), Window Function RANK(), and Audit Trigger.")

    c_wt, c_btn = st.columns([2, 1])
    with c_wt:
        default_wt = "Blue Cast" if "blue" in image_label.lower() else (
            "Green / Murky" if "green" in image_label.lower() else (
                "Low Light / Hazy" if "low" in image_label.lower() else "General Underwater"
            )
        )
        water_options = ["Blue Cast", "Green / Murky", "Low Light / Hazy", "General Underwater"]
        water_type = st.selectbox("Water Condition Tag", water_options, index=water_options.index(default_wt))
    with c_btn:
        st.write("")
        st.write("")
        if st.button("Save Current Run to Database", type="primary", use_container_width=True):
            h_img, w_img = result.original.shape[:2]
            run_id = save_enhancement_run(
                file_name=image_label,
                water_type=water_type,
                width=w_img,
                height=h_img,
                has_reference=ref_resized is not None,
                preset_name=preset_name,
                config=config,
                execution_time_ms=result.total_time_ms,
                metrics=metrics,
            )
            st.success(f"Saved Run #{run_id} atomically (and logged via DB trigger).")

    st.markdown("#### 1. Saved Enhancement Runs (Normalized Join)")
    filter_wt = st.selectbox("Filter by Water Type", ["All"] + water_options, key="db_filter_wt")
    history_rows = get_run_history(water_type=filter_wt)
    if history_rows:
        st.dataframe(pd.DataFrame(history_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No runs saved yet. Click 'Save Current Run to Database' above to log your first experiment.")

    col_v, col_r = st.columns(2)
    with col_v:
        st.markdown("#### 2. Preset Summary (`vw_preset_summary` View)")
        summary_rows = get_preset_summary()
        if summary_rows:
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
    with col_r:
        st.markdown("#### 3. Top Runs per Water Type (`RANK()` Window Function)")
        ranked_rows = get_ranked_runs_by_water_type()
        if ranked_rows:
            st.dataframe(pd.DataFrame(ranked_rows), use_container_width=True, hide_index=True)
        else:
            st.caption("Save runs to see per-water-type rankings.")

    with st.expander("4. Automatic Audit Logs (Populated by SQL Trigger `trg_log_enhancement_run`)"):
        audit_rows = get_audit_logs()
        if audit_rows:
            st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)
        else:
            st.caption("Audit entries appear automatically whenever a new run is inserted.")
