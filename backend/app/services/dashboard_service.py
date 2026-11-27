from datetime import datetime, timezone
from pathlib import Path
from backend.app.config import get_settings
from backend.app.schemas.dashboard import DashboardSummaryResponse, JobSummary
from backend.app.services.dataset_repository import dataset_repository
from backend.app.services.pipeline_repository import pipeline_repository


class DashboardService:
    """Service to compute real dashboard metrics from the workspace state."""

    def __init__(self):
        self.settings = get_settings()

    def get_summary(self) -> DashboardSummaryResponse:
        """Inspect storage directory and database repository to return authentic application metrics."""
        storage_dir: Path = self.settings.STORAGE_DIR

        # Calculate real disk usage for stored datasets and artifacts (excluding DB engine files)
        storage_used_bytes = 0
        tracked_subdirs = ["datasets", "generated", "models", "reports"]

        for sub in tracked_subdirs:
            target = storage_dir / sub
            if target.exists():
                for item in target.rglob("*"):
                    if item.is_file() and not item.name.startswith("."):
                        storage_used_bytes += item.stat().st_size

        try:
            total_datasets = dataset_repository.count()
            breakdown = dataset_repository.count_by_modality()
        except Exception:
            total_datasets = 0
            breakdown = {"tabular_records": 0, "medical_imaging": 0}

        try:
            total_synthetic_samples = pipeline_repository.total_synthetic_samples()
            total_models_trained = pipeline_repository.count_ready_models()
            active_training_jobs = pipeline_repository.count_active_jobs()
            raw_jobs = pipeline_repository.list_jobs(limit=6)
            recent_jobs = [
                JobSummary(
                    id=j["id"],
                    title=j["title"],
                    job_type=j["model_type"],
                    status=j["status"],
                    progress=j["progress"],
                    created_at=datetime.fromisoformat(j["created_at"]),
                    completed_at=(
                        datetime.fromisoformat(j["completed_at"])
                        if j.get("completed_at")
                        else None
                    ),
                )
                for j in raw_jobs
            ]
        except Exception:
            total_synthetic_samples = 0
            total_models_trained = 0
            active_training_jobs = 0
            recent_jobs = []

        return DashboardSummaryResponse(
            total_datasets=total_datasets,
            total_synthetic_samples=total_synthetic_samples,
            total_models_trained=total_models_trained,
            active_training_jobs=active_training_jobs,
            storage_used_bytes=storage_used_bytes,
            system_status="operational",
            recent_jobs=recent_jobs,
            dataset_breakdown=breakdown,
            last_updated=datetime.now(timezone.utc),
        )


dashboard_service = DashboardService()
