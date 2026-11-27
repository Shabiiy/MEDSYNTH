import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from backend.app.db.database import get_db_connection, init_db


class PipelineRepository:
    """SQLite persistence for generative models, training jobs, generated cohorts, evaluations, and reports."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path
        init_db(self.db_path)

    # --- Models ---
    def create_model(self, record: Dict[str, Any]) -> Dict[str, Any]:
        conn = get_db_connection(self.db_path)
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO models (
                        id, name, model_type, modality, dataset_id, status,
                        hyperparameters_json, privacy_config_json, metrics_json,
                        checkpoint_path, created_at, updated_at
                    ) VALUES (
                        :id, :name, :model_type, :modality, :dataset_id, :status,
                        :hyperparameters_json, :privacy_config_json, :metrics_json,
                        :checkpoint_path, :created_at, :updated_at
                    )
                    """,
                    record,
                )
            return self.get_model(record["id"])  # type: ignore
        finally:
            conn.close()

    def update_model(
        self,
        model_id: str,
        status: Optional[str] = None,
        metrics: Optional[Dict[str, Any]] = None,
        checkpoint_path: Optional[str] = None,
    ) -> None:
        fields = ["updated_at = ?"]
        values: List[Any] = [datetime.now(timezone.utc).isoformat()]
        if status is not None:
            fields.append("status = ?")
            values.append(status)
        if metrics is not None:
            fields.append("metrics_json = ?")
            values.append(json.dumps(metrics))
        if checkpoint_path is not None:
            fields.append("checkpoint_path = ?")
            values.append(checkpoint_path)
        values.append(model_id)

        conn = get_db_connection(self.db_path)
        try:
            with conn:
                conn.execute(
                    f"UPDATE models SET {', '.join(fields)} WHERE id = ?",
                    tuple(values),
                )
        finally:
            conn.close()

    def get_model(self, model_id: str) -> Optional[Dict[str, Any]]:
        conn = get_db_connection(self.db_path)
        try:
            row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
            return self._parse_model(row) if row else None
        finally:
            conn.close()

    def list_models(self) -> List[Dict[str, Any]]:
        conn = get_db_connection(self.db_path)
        try:
            rows = conn.execute("SELECT * FROM models ORDER BY created_at DESC").fetchall()
            return [self._parse_model(r) for r in rows]
        finally:
            conn.close()

    def count_ready_models(self) -> int:
        conn = get_db_connection(self.db_path)
        try:
            row = conn.execute("SELECT COUNT(*) FROM models WHERE status = 'ready'").fetchone()
            return int(row[0]) if row else 0
        finally:
            conn.close()

    def _parse_model(self, row) -> Dict[str, Any]:
        d = dict(row)
        d["hyperparameters"] = json.loads(d.pop("hyperparameters_json", "{}") or "{}")
        d["privacy_config"] = json.loads(d.pop("privacy_config_json", "{}") or "{}")
        d["metrics"] = json.loads(d.pop("metrics_json", "{}") or "{}")
        return d

    # --- Training Jobs ---
    def create_job(self, record: Dict[str, Any]) -> Dict[str, Any]:
        conn = get_db_connection(self.db_path)
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO training_jobs (
                        id, title, model_id, dataset_id, model_type, status,
                        current_epoch, total_epochs, progress, loss_history_json,
                        device, error_message, created_at, completed_at
                    ) VALUES (
                        :id, :title, :model_id, :dataset_id, :model_type, :status,
                        :current_epoch, :total_epochs, :progress, :loss_history_json,
                        :device, :error_message, :created_at, :completed_at
                    )
                    """,
                    record,
                )
            return self.get_job(record["id"])  # type: ignore
        finally:
            conn.close()

    def update_job(
        self,
        job_id: str,
        status: Optional[str] = None,
        current_epoch: Optional[int] = None,
        progress: Optional[float] = None,
        loss_history: Optional[List[Dict[str, Any]]] = None,
        error_message: Optional[str] = None,
        completed_at: Optional[str] = None,
    ) -> None:
        fields = []
        values: List[Any] = []
        if status is not None:
            fields.append("status = ?")
            values.append(status)
        if current_epoch is not None:
            fields.append("current_epoch = ?")
            values.append(current_epoch)
        if progress is not None:
            fields.append("progress = ?")
            values.append(progress)
        if loss_history is not None:
            fields.append("loss_history_json = ?")
            values.append(json.dumps(loss_history))
        if error_message is not None:
            fields.append("error_message = ?")
            values.append(error_message)
        if completed_at is not None:
            fields.append("completed_at = ?")
            values.append(completed_at)
        if not fields:
            return
        values.append(job_id)

        conn = get_db_connection(self.db_path)
        try:
            with conn:
                conn.execute(
                    f"UPDATE training_jobs SET {', '.join(fields)} WHERE id = ?",
                    tuple(values),
                )
        finally:
            conn.close()

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        conn = get_db_connection(self.db_path)
        try:
            row = conn.execute("SELECT * FROM training_jobs WHERE id = ?", (job_id,)).fetchone()
            return self._parse_job(row) if row else None
        finally:
            conn.close()

    def list_jobs(self, limit: int = 20) -> List[Dict[str, Any]]:
        conn = get_db_connection(self.db_path)
        try:
            rows = conn.execute(
                "SELECT * FROM training_jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [self._parse_job(r) for r in rows]
        finally:
            conn.close()

    def count_active_jobs(self) -> int:
        conn = get_db_connection(self.db_path)
        try:
            row = conn.execute(
                "SELECT COUNT(*) FROM training_jobs WHERE status IN ('pending', 'running')"
            ).fetchone()
            return int(row[0]) if row else 0
        finally:
            conn.close()

    def _parse_job(self, row) -> Dict[str, Any]:
        d = dict(row)
        d["loss_history"] = json.loads(d.pop("loss_history_json", "[]") or "[]")
        return d

    # --- Generated Cohorts ---
    def create_cohort(self, record: Dict[str, Any]) -> Dict[str, Any]:
        conn = get_db_connection(self.db_path)
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO generated_cohorts (
                        id, name, model_id, source_dataset_id, modality,
                        sample_count, storage_path, file_size_bytes,
                        generation_params_json, created_at
                    ) VALUES (
                        :id, :name, :model_id, :source_dataset_id, :modality,
                        :sample_count, :storage_path, :file_size_bytes,
                        :generation_params_json, :created_at
                    )
                    """,
                    record,
                )
            return self.get_cohort(record["id"])  # type: ignore
        finally:
            conn.close()

    def get_cohort(self, cohort_id: str) -> Optional[Dict[str, Any]]:
        conn = get_db_connection(self.db_path)
        try:
            row = conn.execute(
                "SELECT * FROM generated_cohorts WHERE id = ?", (cohort_id,)
            ).fetchone()
            return self._parse_cohort(row) if row else None
        finally:
            conn.close()

    def list_cohorts(self) -> List[Dict[str, Any]]:
        conn = get_db_connection(self.db_path)
        try:
            rows = conn.execute(
                "SELECT * FROM generated_cohorts ORDER BY created_at DESC"
            ).fetchall()
            return [self._parse_cohort(r) for r in rows]
        finally:
            conn.close()

    def delete_cohort(self, cohort_id: str) -> bool:
        conn = get_db_connection(self.db_path)
        try:
            with conn:
                cur = conn.execute("DELETE FROM generated_cohorts WHERE id = ?", (cohort_id,))
                return cur.rowcount > 0
        finally:
            conn.close()

    def total_synthetic_samples(self) -> int:
        conn = get_db_connection(self.db_path)
        try:
            row = conn.execute(
                "SELECT COALESCE(SUM(sample_count), 0) FROM generated_cohorts"
            ).fetchone()
            return int(row[0]) if row else 0
        finally:
            conn.close()

    def _parse_cohort(self, row) -> Dict[str, Any]:
        d = dict(row)
        d["generation_params"] = json.loads(d.pop("generation_params_json", "{}") or "{}")
        return d

    # --- Evaluations ---
    def create_evaluation(self, record: Dict[str, Any]) -> Dict[str, Any]:
        conn = get_db_connection(self.db_path)
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO evaluations (
                        id, cohort_id, source_dataset_id, model_id, modality,
                        statistical_metrics_json, utility_metrics_json,
                        privacy_metrics_json, overall_score, created_at
                    ) VALUES (
                        :id, :cohort_id, :source_dataset_id, :model_id, :modality,
                        :statistical_metrics_json, :utility_metrics_json,
                        :privacy_metrics_json, :overall_score, :created_at
                    )
                    """,
                    record,
                )
            return self.get_evaluation(record["id"])  # type: ignore
        finally:
            conn.close()

    def get_evaluation(self, eval_id: str) -> Optional[Dict[str, Any]]:
        conn = get_db_connection(self.db_path)
        try:
            row = conn.execute("SELECT * FROM evaluations WHERE id = ?", (eval_id,)).fetchone()
            return self._parse_evaluation(row) if row else None
        finally:
            conn.close()

    def list_evaluations(self) -> List[Dict[str, Any]]:
        conn = get_db_connection(self.db_path)
        try:
            rows = conn.execute(
                "SELECT * FROM evaluations ORDER BY created_at DESC"
            ).fetchall()
            return [self._parse_evaluation(r) for r in rows]
        finally:
            conn.close()

    def _parse_evaluation(self, row) -> Dict[str, Any]:
        d = dict(row)
        d["statistical_metrics"] = json.loads(d.pop("statistical_metrics_json", "{}") or "{}")
        d["utility_metrics"] = json.loads(d.pop("utility_metrics_json", "{}") or "{}")
        d["privacy_metrics"] = json.loads(d.pop("privacy_metrics_json", "{}") or "{}")
        return d

    # --- Reports ---
    def create_report(self, record: Dict[str, Any]) -> Dict[str, Any]:
        conn = get_db_connection(self.db_path)
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO reports (
                        id, title, evaluation_id, cohort_id, storage_path, created_at
                    ) VALUES (
                        :id, :title, :evaluation_id, :cohort_id, :storage_path, :created_at
                    )
                    """,
                    record,
                )
            return self.get_report(record["id"])  # type: ignore
        finally:
            conn.close()

    def get_report(self, report_id: str) -> Optional[Dict[str, Any]]:
        conn = get_db_connection(self.db_path)
        try:
            row = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def list_reports(self) -> List[Dict[str, Any]]:
        conn = get_db_connection(self.db_path)
        try:
            rows = conn.execute("SELECT * FROM reports ORDER BY created_at DESC").fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


pipeline_repository = PipelineRepository()
