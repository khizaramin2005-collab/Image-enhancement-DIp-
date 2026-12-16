"""Batch evaluation CLI for underwater image enhancement (CEN 444)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from dip_underwater import PRESETS, enhance_image, evaluate_enhancement
from dip_underwater.pipeline import load_and_resize
from dip_underwater.visualization import save_side_by_side

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-evaluate underwater image enhancement.")
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data" / "samples")
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "data" / "references")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--preset", type=str, default="Balanced Default", choices=list(PRESETS.keys()))
    args = parser.parse_args()

    if not args.input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {args.input_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparisons_dir = args.output_dir / "comparisons"
    comparisons_dir.mkdir(parents=True, exist_ok=True)

    config = PRESETS[args.preset]
    image_paths = sorted(p for p in args.input_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not image_paths:
        print(f"No images found in {args.input_dir}")
        return

    rows: list[dict[str, object]] = []
    for img_path in image_paths:
        result = enhance_image(img_path, config=config)

        ref_bgr = None
        if args.reference_dir and args.reference_dir.exists():
            # Match by exact filename or stem
            candidate = args.reference_dir / img_path.name
            if not candidate.exists():
                matches = [p for p in args.reference_dir.iterdir() if p.stem == img_path.stem]
                candidate = matches[0] if matches else None
            if candidate and candidate.exists():
                ref_bgr = load_and_resize(candidate, max_dim=config.max_dim)

        metrics = evaluate_enhancement(result.original, result.enhanced, reference_bgr=ref_bgr)

        out_img = args.output_dir / f"{img_path.stem}_enhanced.png"
        cv2.imwrite(str(out_img), result.enhanced)
        save_side_by_side(
            result.original,
            result.enhanced,
            str(comparisons_dir / f"{img_path.stem}_comparison.png"),
        )

        row: dict[str, object] = {
            "Image": img_path.name,
            "Time (ms)": round(result.total_time_ms, 2),
        }
        for k, v in metrics.items():
            row[k] = round(v, 4) if isinstance(v, float) else v
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = args.output_dir / "evaluation_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"Processed {len(rows)} images. Results saved to {csv_path}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
