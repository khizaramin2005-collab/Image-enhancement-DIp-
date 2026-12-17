"""SQLite database helper for storing runs, metrics, views, and audit logs."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Iterator

from .config import PRESETS, EnhancementConfig

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "dip_experiments.db"
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"

PRESET_DESCRIPTIONS = {
    "Balanced Default": "General-purpose underwater enhancement preset",
    "Deep Blue Cast": "Stronger red-channel compensation for deep blue water",
    "Green / Murky Water": "Median denoising + dehazing for green turbid water",
    "Low Light / Hazy": "Higher CLAHE clip limit and gamma for dark hazy scenes",
    "Custom": "User-tuned custom parameters",
}


@contextmanager
def get_connection(db_path: Path = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection inside an ACID transaction and close it on exit."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Create tables, index, view, trigger, and seed preset rows."""
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with get_connection(db_path) as conn:
        conn.executescript(schema_sql)
        for name in list(PRESETS.keys()) + ["Custom"]:
            desc = PRESET_DESCRIPTIONS.get(name, "Preset configuration")
            conn.execute(
                "INSERT OR IGNORE INTO presets (name, description) VALUES (?, ?)",
                (name, desc),
            )


def save_enhancement_run(
    *,
    file_name: str,
    water_type: str,
    width: int,
    height: int,
    has_reference: bool,
    preset_name: str,
    config: EnhancementConfig,
    execution_time_ms: float,
    metrics: dict[str, float | None],
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Atomically insert image metadata, enhancement run, and quality metrics."""
    init_db(db_path)
    params_json = json.dumps(asdict(config), sort_keys=True)

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO images (file_name, water_type, width, height, has_reference)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(file_name) DO UPDATE SET
                water_type = excluded.water_type,
                width = excluded.width,
                height = excluded.height,
                has_reference = excluded.has_reference
            """,
            (file_name, water_type, int(width), int(height), int(has_reference)),
        )
        img_row = conn.execute(
            "SELECT image_id FROM images WHERE file_name = ?", (file_name,)
        ).fetchone()
        image_id = int(img_row["image_id"])

        preset_row = conn.execute(
            "SELECT preset_id FROM presets WHERE name = ?", (preset_name,)
        ).fetchone()
        if preset_row is None:
            preset_row = conn.execute(
                "SELECT preset_id FROM presets WHERE name = 'Custom'"
            ).fetchone()
        preset_id = int(preset_row["preset_id"])

        cur = conn.execute(
            """
            INSERT INTO enhancement_runs (image_id, preset_id, params_json, execution_time_ms)
            VALUES (?, ?, ?, ?)
            """,
            (image_id, preset_id, params_json, float(execution_time_ms)),
        )
        run_id = int(cur.lastrowid)

        conn.execute(
            """
            INSERT INTO quality_metrics (
                run_id, uiqm_orig, uiqm_enh, uciqe_orig, uciqe_enh, mse_enh, psnr_enh, ssim_enh
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                float(metrics["Original UIQM"] or 0.0),
                float(metrics["Enhanced UIQM"] or 0.0),
                float(metrics["Original UCIQE"] or 0.0),
                float(metrics["Enhanced UCIQE"] or 0.0),
                metrics["Enhanced MSE"],
                metrics["Enhanced PSNR (dB)"],
                metrics["Enhanced SSIM"],
            ),
        )
    return run_id


def get_run_history(water_type: str = "All", db_path: Path = DEFAULT_DB_PATH) -> list[dict]:
    """Fetch joined enhancement run history, optionally filtered by water_type."""
    init_db(db_path)
    query = """
        SELECT
            r.run_id AS "Run ID",
            i.file_name AS "Image",
            i.water_type AS "Water Type",
            p.name AS "Preset",
            ROUND(m.uiqm_enh, 3) AS "UIQM (Enh)",
            ROUND(m.uciqe_enh, 3) AS "UCIQE (Enh)",
            ROUND(m.psnr_enh, 2) AS "PSNR (dB)",
            ROUND(m.ssim_enh, 4) AS "SSIM",
            ROUND(r.execution_time_ms, 1) AS "Time (ms)",
            r.created_at AS "Saved At"
        FROM enhancement_runs r
        JOIN images i ON r.image_id = i.image_id
        JOIN presets p ON r.preset_id = p.preset_id
        JOIN quality_metrics m ON r.run_id = m.run_id
    """
    params: tuple = ()
    if water_type != "All":
        query += " WHERE i.water_type = ?"
        params = (water_type,)
    query += " ORDER BY r.run_id DESC LIMIT 100"

    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def get_preset_summary(db_path: Path = DEFAULT_DB_PATH) -> list[dict]:
    """Query the vw_preset_summary SQL view."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM vw_preset_summary ORDER BY total_runs DESC").fetchall()
    return [dict(row) for row in rows]


def get_ranked_runs_by_water_type(db_path: Path = DEFAULT_DB_PATH) -> list[dict]:
    """Use SQL Window Function RANK() to rank runs per water condition."""
    init_db(db_path)
    query = """
        SELECT
            RANK() OVER (PARTITION BY i.water_type ORDER BY m.uiqm_enh DESC) AS "Rank",
            i.water_type AS "Water Type",
            i.file_name AS "Image",
            p.name AS "Preset",
            ROUND(m.uiqm_enh, 3) AS "UIQM (Enh)",
            ROUND(m.psnr_enh, 2) AS "PSNR (dB)"
        FROM enhancement_runs r
        JOIN images i ON r.image_id = i.image_id
        JOIN presets p ON r.preset_id = p.preset_id
        JOIN quality_metrics m ON r.run_id = m.run_id
        ORDER BY i.water_type, "Rank"
    """
    with get_connection(db_path) as conn:
        rows = conn.execute(query).fetchall()
    return [dict(row) for row in rows]


def get_audit_logs(limit: int = 25, db_path: Path = DEFAULT_DB_PATH) -> list[dict]:
    """Fetch recent audit entries created automatically by the DB trigger."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT log_id AS "Log ID", table_name AS "Table", operation AS "Action",
                   record_id AS "Run ID", details AS "Details", logged_at AS "Timestamp"
            FROM audit_logs
            ORDER BY log_id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
    return [dict(row) for row in rows]
