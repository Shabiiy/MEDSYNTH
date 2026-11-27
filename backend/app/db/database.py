import sqlite3
import threading
from pathlib import Path
from backend.app.config import get_settings

_db_lock = threading.Lock()


def get_db_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Get a SQLite connection with row factory configured."""
    if db_path is None:
        db_path = get_settings().database_path

    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path | None = None) -> None:
    """Initialize the SQLite schema for datasets, models, training jobs, cohorts, evaluations, and reports."""
    with _db_lock:
        conn = get_db_connection(db_path)
        try:
            with conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS datasets (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        filename TEXT NOT NULL,
                        storage_path TEXT NOT NULL,
                        file_size_bytes INTEGER NOT NULL,
                        row_count INTEGER NOT NULL,
                        column_count INTEGER NOT NULL,
                        columns_json TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'ready',
                        modality TEXT NOT NULL DEFAULT 'tabular',
                        is_derived INTEGER NOT NULL DEFAULT 0,
                        parent_dataset_id TEXT,
                        preprocessing_config TEXT,
                        artifact_path TEXT,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        FOREIGN KEY (parent_dataset_id) REFERENCES datasets(id) ON DELETE SET NULL
                    );
                """)
                # Migrate older databases that predate the modality column
                cols = {
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(datasets)").fetchall()
                }
                if "modality" not in cols:
                    conn.execute(
                        "ALTER TABLE datasets ADD COLUMN modality TEXT NOT NULL DEFAULT 'tabular';"
                    )

                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_datasets_created_at ON datasets(created_at);"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_datasets_parent ON datasets(parent_dataset_id);"
                )

                conn.execute("""
                    CREATE TABLE IF NOT EXISTS models (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        model_type TEXT NOT NULL,
                        modality TEXT NOT NULL,
                        dataset_id TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'training',
                        hyperparameters_json TEXT NOT NULL,
                        privacy_config_json TEXT NOT NULL,
                        metrics_json TEXT NOT NULL,
                        checkpoint_path TEXT,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
                    );
                """)

                conn.execute("""
                    CREATE TABLE IF NOT EXISTS training_jobs (
                        id TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        model_id TEXT NOT NULL,
                        dataset_id TEXT NOT NULL,
                        model_type TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'pending',
                        current_epoch INTEGER NOT NULL DEFAULT 0,
                        total_epochs INTEGER NOT NULL,
                        progress REAL NOT NULL DEFAULT 0.0,
                        loss_history_json TEXT NOT NULL DEFAULT '[]',
                        device TEXT NOT NULL DEFAULT 'cpu',
                        error_message TEXT,
                        created_at TEXT NOT NULL,
                        completed_at TEXT,
                        FOREIGN KEY (model_id) REFERENCES models(id) ON DELETE CASCADE
                    );
                """)

                conn.execute("""
                    CREATE TABLE IF NOT EXISTS generated_cohorts (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        model_id TEXT NOT NULL,
                        source_dataset_id TEXT NOT NULL,
                        modality TEXT NOT NULL,
                        sample_count INTEGER NOT NULL,
                        storage_path TEXT NOT NULL,
                        file_size_bytes INTEGER NOT NULL DEFAULT 0,
                        generation_params_json TEXT NOT NULL DEFAULT '{}',
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (model_id) REFERENCES models(id) ON DELETE CASCADE
                    );
                """)

                conn.execute("""
                    CREATE TABLE IF NOT EXISTS evaluations (
                        id TEXT PRIMARY KEY,
                        cohort_id TEXT NOT NULL,
                        source_dataset_id TEXT NOT NULL,
                        model_id TEXT NOT NULL,
                        modality TEXT NOT NULL,
                        statistical_metrics_json TEXT NOT NULL,
                        utility_metrics_json TEXT NOT NULL,
                        privacy_metrics_json TEXT NOT NULL,
                        overall_score REAL NOT NULL DEFAULT 0.0,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (cohort_id) REFERENCES generated_cohorts(id) ON DELETE CASCADE
                    );
                """)

                conn.execute("""
                    CREATE TABLE IF NOT EXISTS reports (
                        id TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        evaluation_id TEXT NOT NULL,
                        cohort_id TEXT NOT NULL,
                        storage_path TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (evaluation_id) REFERENCES evaluations(id) ON DELETE CASCADE
                    );
                """)
        finally:
            conn.close()
