import pytest
from backend.app.schemas.pipeline import (
    EvaluationRequest,
    GenerateCohortRequest,
    ReportGenerateRequest,
    TrainingStartRequest,
)
from backend.app.services.evaluation_service import evaluation_service
from backend.app.services.generation_service import generation_service
from backend.app.services.sample_dataset_service import sample_dataset_service
from backend.app.services.training_service import training_service


def test_tabular_end_to_end_medgan_dp_evaluation_and_report():
    """Full vertical slice: sample EHR -> DP-MedGAN -> synthesis -> KS + TSTR + Privacy -> report."""
    ds = sample_dataset_service.seed_sample_tabular_dataset(rows=80)
    assert ds.row_count == 80
    assert ds.modality == "tabular"

    job = training_service.start_training(
        TrainingStartRequest(
            dataset_id=ds.id,
            model_name="Test DP-MedGAN",
            model_type="medgan",
            epochs=6,
            batch_size=16,
            latent_dim=16,
            dp_enabled=True,
            target_epsilon=2.0,
        ),
        run_sync=True,
    )
    assert job.status == "completed"
    assert job.progress == 100.0
    assert len(job.loss_history) == 6
    assert job.loss_history[-1].epsilon is not None

    models = training_service.list_models()
    assert len(models) == 1
    assert models[0].status == "ready"

    cohort = generation_service.generate_cohort(
        GenerateCohortRequest(model_id=models[0].id, sample_count=40)
    )
    assert cohort.sample_count == 40
    assert cohort.modality == "tabular"

    preview = generation_service.preview_cohort(cohort.id, limit=10)
    assert len(preview.rows) == 10
    assert "synthetic_id" in preview.columns

    ev = evaluation_service.evaluate_cohort(
        EvaluationRequest(cohort_id=cohort.id, target_column="diabetes")
    )
    assert ev.modality == "tabular"
    assert len(ev.statistical_metrics["ks_tests"]) > 0
    assert ev.utility_metrics["available"] is True
    assert ev.utility_metrics["leakage_check"]["train_test_overlap"] == 0
    assert ev.utility_metrics["leakage_check"]["test_unseen_during_training"] is True
    assert "regimes" in ev.utility_metrics
    for rk in ("trtr", "tstr", "augmented"):
        reg = ev.utility_metrics["regimes"][rk]
        assert "train" in reg and "validation" in reg and "test" in reg
        assert "precision" in reg["test"] and "recall" in reg["test"] and "confusion_matrix" in reg["test"]
        assert len(reg["models"]) >= 2
    assert ev.privacy_metrics.dp_enabled is True
    assert ev.privacy_metrics.mean_dcr >= 0.0

    report = evaluation_service.generate_report(
        ReportGenerateRequest(evaluation_id=ev.id)
    )
    assert report.markdown_content is not None
    assert "Differential Privacy" in report.markdown_content
    assert "TSTR" in report.markdown_content


def test_imaging_end_to_end_xray_dcgan_ssim_fid():
    """Full imaging vertical slice: sample X-rays -> Conditional DCGAN -> synthesis -> SSIM, FID & CNN utility."""
    ds = sample_dataset_service.seed_sample_imaging_dataset(count_per_class=8)
    assert ds.row_count == 24
    assert ds.modality == "imaging"

    job = training_service.start_training(
        TrainingStartRequest(
            dataset_id=ds.id,
            model_name="Test XRay DCGAN",
            model_type="xray_dcgan",
            epochs=5,
            batch_size=4,
            latent_dim=16,
            dp_enabled=True,
            target_epsilon=2.5,
        ),
        run_sync=True,
    )
    assert job.status == "completed"

    models = training_service.list_models()
    assert models[0].modality == "imaging"

    cohort = generation_service.generate_cohort(
        GenerateCohortRequest(
            model_id=models[0].id, sample_count=6, condition_label="Pneumonia"
        )
    )
    assert cohort.modality == "imaging"
    assert cohort.sample_count == 6

    preview = generation_service.preview_cohort(cohort.id, limit=6)
    assert len(preview.images) == 6

    ev = evaluation_service.evaluate_cohort(EvaluationRequest(cohort_id=cohort.id))
    assert ev.modality == "imaging"
    assert "ssim_mean" in ev.statistical_metrics
    assert "fid_score" in ev.statistical_metrics
    assert ev.utility_metrics["available"] is True
    assert ev.utility_metrics["leakage_check"]["train_test_overlap"] == 0


@pytest.mark.anyio
async def test_pipeline_http_endpoints(async_client):
    """Verify REST endpoints for runtime, sample seeding, models, cohorts, and dashboard telemetry."""
    rt = await async_client.get("/api/training/runtime")
    assert rt.status_code == 200
    assert "torch_version" in rt.json()

    seed = await async_client.post("/api/datasets/seed-sample?modality=tabular")
    assert seed.status_code == 201
    assert seed.json()["row_count"] == 400

    seed_bc = await async_client.post("/api/datasets/seed-sample?modality=breast_cancer")
    assert seed_bc.status_code == 201
    assert seed_bc.json()["row_count"] == 569

    dash = await async_client.get("/api/dashboard/summary")
    assert dash.status_code == 200
    assert dash.json()["total_datasets"] == 2
    assert dash.json()["dataset_breakdown"]["tabular_records"] == 2
