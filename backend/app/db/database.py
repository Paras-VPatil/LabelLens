"""
Database layer for LabelLens using SQLite with WAL mode.
Provides persistent, ACID-compliant relational storage for Datasets, Jobs, Results, Corrections, and Audit Logs.
"""

import sqlite3
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from contextlib import contextmanager

from backend.app.config import settings

logger = logging.getLogger(__name__)

DB_PATH = settings.STORAGE_DIR / "labellens.db"


def get_db_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Create a SQLite connection configured for high performance and concurrency."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    # Enable Write-Ahead Logging (WAL) for concurrent reads while writing
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session(db_path: Path = DB_PATH):
    """Context manager for SQLite database transactions."""
    conn = get_db_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH):
    """Initialize database tables and indexes if they do not exist."""
    with db_session(db_path) as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS datasets (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            filename TEXT NOT NULL,
            file_path TEXT NOT NULL,
            file_type TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            target_column TEXT NOT NULL,
            task_type TEXT NOT NULL,
            num_rows INTEGER NOT NULL,
            num_features INTEGER NOT NULL,
            classes TEXT NOT NULL,               -- JSON list
            class_distribution TEXT NOT NULL,    -- JSON object
            created_at TEXT NOT NULL,
            status TEXT NOT NULL,
            metadata_json TEXT                   -- Optional extra metadata
        );

        CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY,
            dataset_id TEXT NOT NULL,
            dataset_name TEXT NOT NULL,
            status TEXT NOT NULL,
            stage TEXT NOT NULL,
            progress_pct INTEGER NOT NULL DEFAULT 0,
            current_step TEXT NOT NULL,
            steps TEXT NOT NULL,                  -- JSON list of JobStep
            config TEXT NOT NULL,                 -- JSON object
            created_at TEXT NOT NULL,
            started_at TEXT,
            completed_at TEXT,
            duration_seconds REAL,
            result_id TEXT,
            error TEXT,
            execution_logs TEXT NOT NULL,         -- JSON list of strings
            FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS results (
            result_id TEXT PRIMARY KEY,
            job_id TEXT NOT NULL,
            data_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (job_id) REFERENCES jobs(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS corrections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_id TEXT NOT NULL,
            record_id TEXT NOT NULL,
            original_label TEXT NOT NULL,
            corrected_label TEXT NOT NULL,
            action TEXT NOT NULL,
            reviewer TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            notes TEXT,
            confidence REAL,
            priority_score REAL,
            FOREIGN KEY (job_id) REFERENCES jobs(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_id TEXT NOT NULL,
            event_type TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            FOREIGN KEY (job_id) REFERENCES jobs(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_jobs_dataset_id ON jobs(dataset_id);
        CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
        CREATE INDEX IF NOT EXISTS idx_corrections_job_id ON corrections(job_id);
        CREATE INDEX IF NOT EXISTS idx_audit_logs_job_id ON audit_logs(job_id);
        """)

