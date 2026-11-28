from typing import Any, Dict, List, Optional
from fastapi import APIRouter, status
from fastapi.responses import FileResponse
from pydantic import BaseModel
from backend.app.schemas.pipeline import (
    EvaluationRequest,
    EvaluationResponse,
    GenerateCohortRequest,
    GeneratedCohortPreviewResponse,
    GeneratedCohortResponse,
    ModelResponse,
    ReportGenerateRequest,
    ReportResponse,
    RuntimeInfoResponse,
    TrainingJobResponse,
    TrainingStartRequest,
)
from backend.app.services.blind_test_service import blind_test_service
from backend.app.services.evaluation_service import evaluation_service
from backend.app.services.generation_service import generation_service
from backend.app.services.training_service import training_service

router = APIRouter(tags=["Generative Pipeline & Auditing"])


# --- Runtime & Training ---
@router.get("/training/runtime", response_model=RuntimeInfoResponse)
async def get_runtime_info() -> RuntimeInfoResponse:
    return training_service.get_runtime_info()


@router.post(
    "/training/start",
    response_model=TrainingJobResponse,
    status_code=status.HTTP_201_CREATED,
)
async def start_training(request: TrainingStartRequest) -> TrainingJobResponse:
    return training_service.start_training(request)


@router.get("/training/jobs", response_model=List[TrainingJobResponse])
async def list_training_jobs() -> List[TrainingJobResponse]:
    return training_service.list_jobs()


@router.get("/training/jobs/{job_id}", response_model=TrainingJobResponse)
async def get_training_job(job_id: str) -> TrainingJobResponse:
    return training_service.get_job(job_id)


@router.post("/training/jobs/{job_id}/stop", response_model=TrainingJobResponse)
async def stop_training_job(job_id: str) -> TrainingJobResponse:
    return training_service.stop_job(job_id)


@router.get("/models", response_model=List[ModelResponse])
async def list_models() -> List[ModelResponse]:
    return training_service.list_models()


# --- Synthetic Generation & Export ---
@router.post(
    "/generate",
    response_model=GeneratedCohortResponse,
    status_code=status.HTTP_201_CREATED,
)
async def generate_synthetic_cohort(
    request: GenerateCohortRequest,
) -> GeneratedCohortResponse:
    return generation_service.generate_cohort(request)


@router.get("/generated", response_model=List[GeneratedCohortResponse])
async def list_generated_cohorts() -> List[GeneratedCohortResponse]:
    return generation_service.list_cohorts()


@router.get(
    "/generated/{cohort_id}/preview",
    response_model=GeneratedCohortPreviewResponse,
)
async def preview_generated_cohort(
    cohort_id: str, limit: int = 25
) -> GeneratedCohortPreviewResponse:
    return generation_service.preview_cohort(cohort_id, limit=limit)


@router.get("/generated/{cohort_id}/images/{filename}")
async def get_generated_image(cohort_id: str, filename: str):
    path = generation_service.get_image_path(cohort_id, filename)
    return FileResponse(path, media_type="image/png")


@router.get("/generated/{cohort_id}/download")
async def download_generated_cohort(cohort_id: str):
    path = generation_service.get_download_artifact(cohort_id)
    media = "text/csv" if path.suffix == ".csv" else "application/zip"
    return FileResponse(path, media_type=media, filename=path.name)


@router.delete("/generated/{cohort_id}")
async def delete_generated_cohort(cohort_id: str):
    ok = generation_service.delete_cohort(cohort_id)
    return {"deleted": ok, "cohort_id": cohort_id}


# --- Evaluation, Privacy & Reports ---
@router.post(
    "/evaluations/run",
    response_model=EvaluationResponse,
    status_code=status.HTTP_201_CREATED,
)
async def run_evaluation(request: EvaluationRequest) -> EvaluationResponse:
    return evaluation_service.evaluate_cohort(request)


@router.get("/evaluations", response_model=List[EvaluationResponse])
async def list_evaluations() -> List[EvaluationResponse]:
    return evaluation_service.list_evaluations()


@router.post(
    "/reports/generate",
    response_model=ReportResponse,
    status_code=status.HTTP_201_CREATED,
)
async def generate_report(request: ReportGenerateRequest) -> ReportResponse:
    return evaluation_service.generate_report(request)


@router.get("/reports", response_model=List[ReportResponse])
async def list_reports() -> List[ReportResponse]:
    return evaluation_service.list_reports()


@router.get("/reports/{report_id}/download")
async def download_report(report_id: str):
    path = evaluation_service.get_report_path(report_id)
    return FileResponse(path, media_type="text/markdown", filename=path.name)


@router.get("/experiments/epsilon-sweep")
async def get_epsilon_sweep():
    import csv
    from pathlib import Path

    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    csv_path = repo_root / "results" / "epsilon_sweep.csv"
    if not csv_path.exists():
        return {"available": False, "rows": []}
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {"available": True, "rows": rows}


@router.get("/experiments/tabular-baselines")
async def get_tabular_baselines():
    import csv
    from pathlib import Path

    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    csv_path = repo_root / "results" / "tabular_baselines.csv"
    if not csv_path.exists():
        return {"available": False, "rows": []}
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {"available": True, "rows": rows}


@router.get("/experiments/imaging-multiseed")
async def get_imaging_multiseed():
    import csv
    import json
    from pathlib import Path

    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    csv_path = repo_root / "results" / "imaging_multiseed.csv"
    summary_path = repo_root / "results" / "imaging_multiseed_summary.json"
    if not csv_path.exists() and not summary_path.exists():
        return {"available": False, "rows": [], "summary": None}
    rows = []
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else None
    )
    return {"available": True, "rows": rows, "summary": summary}


class BlindTestAnswerItem(BaseModel):
    item_id: str
    guess: str


class BlindTestSubmitRequest(BaseModel):
    session_id: str
    answers: List[BlindTestAnswerItem]


@router.get("/blind-test/sample")
async def get_blind_test_sample(cohort_id: Optional[str] = None, count: int = 12) -> Dict[str, Any]:
    return blind_test_service.create_sample(cohort_id=cohort_id, count=count)


@router.get("/blind-test/image/{session_id}/{item_id}")
async def get_blind_test_image(session_id: str, item_id: str):
    path = blind_test_service.get_image_path(session_id, item_id)
    return FileResponse(path, media_type="image/png")


@router.post("/blind-test/submit")
async def submit_blind_test(request: BlindTestSubmitRequest) -> Dict[str, Any]:
    return blind_test_service.submit_answers(
        request.session_id, [a.model_dump() for a in request.answers]
    )
