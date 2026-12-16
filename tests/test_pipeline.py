"""Basic verification tests for the underwater DIP pipeline and metrics."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dip_underwater import (
    PRESETS,
    EnhancementConfig,
    compute_mse,
    compute_psnr,
    compute_ssim,
    compute_uciqe,
    compute_uiqm,
    enhance_image,
    evaluate_enhancement,
)


class TestUnderwaterPipeline(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.dummy_bgr = rng.integers(20, 220, size=(120, 160, 3), dtype=np.uint8)

    def test_all_presets_run(self) -> None:
        for name, cfg in PRESETS.items():
            with self.subTest(preset=name):
                res = enhance_image(self.dummy_bgr, config=cfg)
                self.assertEqual(res.enhanced.shape, self.dummy_bgr.shape)
                self.assertEqual(res.enhanced.dtype, np.uint8)
                self.assertEqual(len(res.stages), 6)
                self.assertGreater(res.total_time_ms, 0.0)

    def test_metrics(self) -> None:
        res = enhance_image(self.dummy_bgr, config=EnhancementConfig())
        metrics = evaluate_enhancement(res.original, res.enhanced, reference_bgr=self.dummy_bgr)
        self.assertIsNotNone(metrics["Enhanced UIQM"])
        self.assertIsNotNone(metrics["Enhanced UCIQE"])
        self.assertIsNotNone(metrics["Enhanced PSNR (dB)"])
        self.assertIsNotNone(metrics["Enhanced SSIM"])
        self.assertEqual(compute_mse(self.dummy_bgr, self.dummy_bgr), 0.0)
        self.assertGreater(compute_psnr(self.dummy_bgr, res.enhanced), 0.0)
        self.assertLessEqual(compute_ssim(self.dummy_bgr, res.enhanced), 1.0)
        self.assertIsInstance(compute_uiqm(res.enhanced), float)
        self.assertIsInstance(compute_uciqe(res.enhanced), float)


if __name__ == "__main__":
    unittest.main()
