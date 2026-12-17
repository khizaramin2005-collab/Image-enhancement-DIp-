"""Unit tests for the SQLite Advanced Database layer (schema, ACID, trigger, view, ranking)."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dip_underwater.config import EnhancementConfig
from dip_underwater.db import (
    get_audit_logs,
    get_connection,
    get_preset_summary,
    get_ranked_runs_by_water_type,
    get_run_history,
    init_db,
    save_enhancement_run,
)


class TestDatabaseLayer(unittest.TestCase):
    def test_acid_save_trigger_view_and_ranking(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            init_db(db_path)

            metrics = {
                "Original UIQM": 24.0,
                "Enhanced UIQM": 27.5,
                "Original UCIQE": 11.5,
                "Enhanced UCIQE": 18.2,
                "Enhanced MSE": 3000.0,
                "Enhanced PSNR (dB)": 13.4,
                "Enhanced SSIM": 0.49,
            }
            run_id = save_enhancement_run(
                file_name="sample_blue_cast.png",
                water_type="Blue Cast",
                width=640,
                height=420,
                has_reference=True,
                preset_name="Deep Blue Cast",
                config=EnhancementConfig(),
                execution_time_ms=320.5,
                metrics=metrics,
                db_path=db_path,
            )
            self.assertEqual(run_id, 1)

            # Verify history join
            history = get_run_history(db_path=db_path)
            self.assertEqual(len(history), 1)
            self.assertEqual(history[0]["Image"], "sample_blue_cast.png")

            # Verify trigger auto-populated audit_logs
            logs = get_audit_logs(db_path=db_path)
            self.assertEqual(len(logs), 1)
            self.assertEqual(logs[0]["Action"], "INSERT")
            self.assertEqual(logs[0]["Run ID"], 1)

            # Verify SQL view (vw_preset_summary)
            summary = get_preset_summary(db_path=db_path)
            deep_blue = [r for r in summary if r["preset_name"] == "Deep Blue Cast"][0]
            self.assertEqual(deep_blue["total_runs"], 1)
            self.assertAlmostEqual(deep_blue["avg_uiqm_gain"], 3.5, places=2)

            # Verify window function ranking
            ranked = get_ranked_runs_by_water_type(db_path=db_path)
            self.assertEqual(len(ranked), 1)
            self.assertEqual(ranked[0]["Rank"], 1)

            # Verify index is used in EXPLAIN QUERY PLAN
            with get_connection(db_path) as conn:
                plan = conn.execute(
                    "EXPLAIN QUERY PLAN SELECT * FROM enhancement_runs WHERE image_id = 1 ORDER BY created_at DESC"
                ).fetchall()
                plan_text = " ".join(str(row["detail"]) for row in plan)
                self.assertIn("idx_runs_image_created", plan_text)


if __name__ == "__main__":
    unittest.main()
