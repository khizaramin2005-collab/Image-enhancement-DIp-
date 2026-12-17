-- Advanced Database Schema for Underwater Image Enhancement (SQLite)
-- Features:
--   1. Normalized 3NF Tables with Primary & Foreign Keys
--   2. Index for fast run-history lookups
--   3. SQL View (vw_preset_summary) for aggregate analytics
--   4. Automatic Audit Trigger (trg_log_enhancement_run)

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS images (
    image_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    file_name     TEXT NOT NULL UNIQUE,
    water_type    TEXT NOT NULL DEFAULT 'unknown',
    width         INTEGER NOT NULL,
    height        INTEGER NOT NULL,
    has_reference INTEGER NOT NULL DEFAULT 0 CHECK (has_reference IN (0, 1)),
    created_at    TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS presets (
    preset_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT NOT NULL UNIQUE,
    description   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS enhancement_runs (
    run_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id          INTEGER NOT NULL,
    preset_id         INTEGER NOT NULL,
    params_json       TEXT NOT NULL,
    execution_time_ms REAL NOT NULL CHECK (execution_time_ms >= 0),
    created_at        TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (image_id)  REFERENCES images(image_id)   ON DELETE CASCADE,
    FOREIGN KEY (preset_id) REFERENCES presets(preset_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS quality_metrics (
    metric_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id     INTEGER NOT NULL UNIQUE,
    uiqm_orig  REAL NOT NULL,
    uiqm_enh   REAL NOT NULL,
    uciqe_orig REAL NOT NULL,
    uciqe_enh  REAL NOT NULL,
    mse_enh    REAL,
    psnr_enh   REAL,
    ssim_enh   REAL,
    FOREIGN KEY (run_id) REFERENCES enhancement_runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS audit_logs (
    log_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    table_name TEXT NOT NULL,
    operation  TEXT NOT NULL,
    record_id  INTEGER NOT NULL,
    details    TEXT NOT NULL,
    logged_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Index for fast lookup of enhancement runs per image
CREATE INDEX IF NOT EXISTS idx_runs_image_created
ON enhancement_runs (image_id, created_at DESC);

-- Analytical View: average performance per preset
CREATE VIEW IF NOT EXISTS vw_preset_summary AS
SELECT
    p.name AS preset_name,
    COUNT(r.run_id) AS total_runs,
    ROUND(AVG(m.uiqm_enh - m.uiqm_orig), 4) AS avg_uiqm_gain,
    ROUND(AVG(m.uciqe_enh - m.uciqe_orig), 4) AS avg_uciqe_gain,
    ROUND(AVG(m.psnr_enh), 2) AS avg_psnr_db,
    ROUND(AVG(r.execution_time_ms), 2) AS avg_time_ms
FROM presets p
LEFT JOIN enhancement_runs r ON p.preset_id = r.preset_id
LEFT JOIN quality_metrics m ON r.run_id = m.run_id
GROUP BY p.preset_id, p.name;

-- Trigger: automatically log every new enhancement run in audit_logs
CREATE TRIGGER IF NOT EXISTS trg_log_enhancement_run
AFTER INSERT ON enhancement_runs
FOR EACH ROW
BEGIN
    INSERT INTO audit_logs (table_name, operation, record_id, details)
    VALUES (
        'enhancement_runs',
        'INSERT',
        NEW.run_id,
        'Logged run #' || NEW.run_id || ' for image_id=' || NEW.image_id || ', preset_id=' || NEW.preset_id
    );
END;
