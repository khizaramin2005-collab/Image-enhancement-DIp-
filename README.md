# Underwater Image Enhancement Using Digital Image Processing (CEN 444)

**Bahria University Islamabad Campus — Department of Computer Science**  
**Course:** Digital Image Processing (CEN 444) | **Section:** BS CS — 7A  
**Submitted To:** Sir Ihtasham Ullah  
**Students:** Khizar Amin (`01-134232-231`), Saif Jahangir (`01-134232-233`)

---

## Project Structure

```text
├── app.py                              # Streamlit interactive GUI (live tuning, stages, histograms, ablation)
├── evaluate_batch.py                   # CLI batch evaluation script (exports CSV & comparison images)
├── requirements.txt
├── data/
│   ├── samples/                        # Input underwater images (place UIEB/EUVP images here)
│   └── references/                     # Optional reference/ground-truth images (same filenames)
├── notebooks/
│   └── Underwater_DIP_Experiments.ipynb # Parameter study, CCP trade-offs & ablation notebook
├── scripts/
│   └── generate_samples.py             # Generates synthetic test pairs in data/samples & data/references
├── outputs/                            # Enhanced images, comparisons & evaluation_results.csv
└── src/dip_underwater/
    ├── config.py                       # EnhancementConfig dataclass & water-condition presets
    ├── pipeline.py                     # 6-stage DIP pipeline (Resize → Denoise → Colour → CLAHE → DCP/Gamma → Sharpen)
    ├── metrics.py                      # MSE, PSNR, SSIM (full-reference) + UIQM, UCIQE (no-reference)
    └── visualization.py                # Matplotlib RGB/Luminance histograms & side-by-side figures
```

## Setup & Usage

1. **Activate the virtual environment** (already created in `.venv`):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. **Generate sample test images** (or copy your UIEB/EUVP images into `data/samples/` and `data/references/`):
   ```powershell
   python scripts/generate_samples.py
   ```
3. **Run the Streamlit GUI**:
   ```powershell
   streamlit run app.py
   ```
4. **Run batch evaluation (CLI)**:
   ```powershell
   python evaluate_batch.py --input-dir data/samples --reference-dir data/references --output-dir outputs
   ```
5. **Open the Jupyter Notebook** (`notebooks/Underwater_DIP_Experiments.ipynb`) for parameter sensitivity experiments and ablation tables.
