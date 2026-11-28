"""Reproducible epsilon-sweep experiment (No-DP, 8.0, 3.0, 1.5, 1.0) for tabular and imaging."""
import csv
import json
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

from backend.app.config import get_settings
from backend.app.db.database import init_db
from backend.app.schemas.pipeline import (
    EvaluationRequest,
    GenerateCohortRequest,
    TrainingStartRequest,
)
from backend.app.services.dataset_repository import dataset_repository
from backend.app.services.evaluation_service import evaluation_service
from backend.app.services.generation_service import generation_service
from backend.app.services.inspection_service import inspection_service
from backend.app.services.pipeline_repository import pipeline_repository
from backend.app.services.sample_dataset_service import sample_dataset_service
from backend.app.services.training_service import training_service


def _register_csv(src: Path, name: str):
    ds_id = f"ds_{uuid.uuid4().hex[:12]}"
    ds_dir = get_settings().datasets_dir / ds_id
    ds_dir.mkdir(parents=True, exist_ok=True)
    dst = ds_dir / src.name
    shutil.copy2(src, dst)
    profile = inspection_service.profile_csv(dst)
    now_iso = datetime.now(timezone.utc).isoformat()
    created = dataset_repository.create(
        {
            "id": ds_id,
            "name": name,
            "filename": src.name,
            "storage_path": str(dst),
            "file_size_bytes": dst.stat().st_size,
            "row_count": profile.row_count,
            "column_count": profile.column_count,
            "columns_json": json.dumps([c.model_dump() for c in profile.columns]),
            "status": "ready",
            "modality": "tabular",
            "is_derived": 0,
            "parent_dataset_id": None,
            "preprocessing_config": None,
            "artifact_path": None,
            "created_at": now_iso,
            "updated_at": now_iso,
        }
    )
    return sample_dataset_service._to_summary(created)


def main():
    repo_root = Path(__file__).resolve().parent.parent
    cfg = yaml.safe_load((repo_root / "configs" / "experiment_config.yaml").read_text(encoding="utf-8"))
    results_dir = repo_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        get_settings().STORAGE_DIR = tmp
        db_path = tmp / "sweep.db"
        init_db(db_path)
        dataset_repository.db_path = db_path
        pipeline_repository.db_path = db_path

        pima_ds = _register_csv(repo_root / cfg["tabular"]["pima_dataset"], "PIMA Benchmark")
        for eps in cfg["tabular"]["epsilon_sweep"]:
            dp_on = eps is not None
            setting = "No-DP" if not dp_on else f"eps={eps}"
            job = training_service.start_training(
                TrainingStartRequest(
                    dataset_id=pima_ds.id,
                    model_name=f"MedGAN {setting}",
                    model_type="medgan",
                    target_column="Outcome",
                    epochs=60,
                    batch_size=32,
                    latent_dim=64,
                    learning_rate=0.0003,
                    dp_enabled=dp_on,
                    target_epsilon=float(eps) if dp_on else 10.0,
                    delta=float(cfg["tabular"]["delta"]),
                    max_grad_norm=float(cfg["tabular"]["max_grad_norm"]),
                ),
                run_sync=True,
            )
            cohort = generation_service.generate_cohort(
                GenerateCohortRequest(model_id=job.model_id, sample_count=pima_ds.row_count)
            )
            ev = evaluation_service.evaluate_cohort(
                EvaluationRequest(cohort_id=cohort.id, target_column="Outcome")
            )
            p = ev.privacy_metrics
            sm = ev.statistical_metrics
            um = ev.utility_metrics
            if dp_on:
                assert p.achieved_epsilon is not None and p.achieved_epsilon <= eps, (
                    f"DP violation: achieved {p.achieved_epsilon} > target {eps}"
                )
            row = {
                "modality": "tabular",
                "dataset": "pima_indians_diabetes",
                "epsilon_setting": setting,
                "epsilon_target": "" if not dp_on else eps,
                "epsilon_achieved": "" if not dp_on else p.achieved_epsilon,
                "budget_satisfied": p.budget_satisfied,
                "tstr_accuracy": um["tstr"]["accuracy"],
                "trtr_accuracy": um["trtr"]["accuracy"],
                "ks_pass_rate_pct": sm["ks_pass_rate_pct"],
                "correlation_mae": sm["correlation_mae"],
                "ssim_mean": "",
                "fid_score": "",
                "mia_dcr_auc": p.mia_dcr_auc if p.mia_dcr_auc is not None else "",
                "mia_disc_auc": p.mia_disc_auc if p.mia_disc_auc is not None else "",
            }
            rows.append(row)
            print("TABULAR", setting, "achieved=", row["epsilon_achieved"], "tstr=", row["tstr_accuracy"], "ks%=", row["ks_pass_rate_pct"], "corr_mae=", row["correlation_mae"], "mia_dcr=", row["mia_dcr_auc"], "mia_disc=", row["mia_disc_auc"])

        xray_ds = sample_dataset_service.seed_sample_imaging_dataset(count_per_class=30)
        for eps in cfg["imaging"]["epsilon_sweep"]:
            dp_on = eps is not None
            setting = "No-DP" if not dp_on else f"eps={eps}"
            job = training_service.start_training(
                TrainingStartRequest(
                    dataset_id=xray_ds.id,
                    model_name=f"XRayDCGAN {setting}",
                    model_type="xray_dcgan",
                    epochs=25,
                    batch_size=8,
                    latent_dim=64,
                    learning_rate=0.0003,
                    dp_enabled=dp_on,
                    target_epsilon=float(eps) if dp_on else 10.0,
                    delta=float(cfg["imaging"]["delta"]),
                    max_grad_norm=float(cfg["imaging"]["max_grad_norm"]),
                ),
                run_sync=True,
            )
            cohort = generation_service.generate_cohort(
                GenerateCohortRequest(model_id=job.model_id, sample_count=36)
            )
            ev = evaluation_service.evaluate_cohort(EvaluationRequest(cohort_id=cohort.id))
            p = ev.privacy_metrics
            sm = ev.statistical_metrics
            um = ev.utility_metrics
            if dp_on:
                assert p.achieved_epsilon is not None and p.achieved_epsilon <= eps, (
                    f"DP violation: achieved {p.achieved_epsilon} > target {eps}"
                )
            row = {
                "modality": "imaging",
                "dataset": "chest_xray_benchmark",
                "epsilon_setting": setting,
                "epsilon_target": "" if not dp_on else eps,
                "epsilon_achieved": "" if not dp_on else p.achieved_epsilon,
                "budget_satisfied": p.budget_satisfied,
                "tstr_accuracy": um["tstr"]["accuracy"],
                "trtr_accuracy": um["trtr"]["accuracy"],
                "ks_pass_rate_pct": "",
                "correlation_mae": "",
                "ssim_mean": sm["ssim_mean"],
                "fid_score": sm["fid_score"],
                "mia_dcr_auc": p.mia_dcr_auc if p.mia_dcr_auc is not None else "",
                "mia_disc_auc": p.mia_disc_auc if p.mia_disc_auc is not None else "",
            }
            rows.append(row)
            print("IMAGING", setting, "achieved=", row["epsilon_achieved"], "tstr=", row["tstr_accuracy"], "ssim=", row["ssim_mean"], "fid=", row["fid_score"], "mia_dcr=", row["mia_dcr_auc"], "mia_disc=", row["mia_disc_auc"])

    csv_path = results_dir / "epsilon_sweep.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    # Plot Privacy-Utility Trade-off figure
    tab_rows = [r for r in rows if r["modality"] == "tabular"]
    img_rows = [r for r in rows if r["modality"] == "imaging"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)

    xs_t = [r["epsilon_setting"] for r in tab_rows]
    ax1 = axes[0]
    ax1.plot(xs_t, [float(r["tstr_accuracy"]) * 100 for r in tab_rows], marker="o", linewidth=2, color="#0d9488", label="TSTR Acc (%)")
    ax1.plot(xs_t, [float(r["ks_pass_rate_pct"]) for r in tab_rows], marker="s", linewidth=2, linestyle="--", color="#6366f1", label="KS Pass Rate (%)")
    ax1.set_title("Tabular PIMA: Privacy vs. Utility & Fidelity")
    ax1.set_xlabel("Privacy Setting")
    ax1.set_ylabel("Percentage (%)")
    ax1.set_ylim(0, 105)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1_r = ax1.twinx()
    ax1_r.plot(xs_t, [float(r["correlation_mae"]) for r in tab_rows], marker="^", linewidth=1.8, color="#f59e0b", label="Corr MAE")
    ax1_r.set_ylabel("Correlation MAE (lower better)")
    ax1.legend(loc="lower left", fontsize=8)
    ax1_r.legend(loc="upper right", fontsize=8)

    xs_i = [r["epsilon_setting"] for r in img_rows]
    ax2 = axes[1]
    ax2.plot(xs_i, [float(r["tstr_accuracy"]) * 100 for r in img_rows], marker="o", linewidth=2, color="#0d9488", label="XRayCNN TSTR (%)")
    ax2.plot(xs_i, [float(r["ssim_mean"]) * 100 for r in img_rows], marker="s", linewidth=2, linestyle="--", color="#6366f1", label="NN-SSIM x 100")
    ax2.set_title("Chest X-Ray Benchmark: Privacy vs. Utility & SSIM")
    ax2.set_xlabel("Privacy Setting")
    ax2.set_ylabel("Percentage / Scaled SSIM")
    ax2.set_ylim(0, 105)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="lower left", fontsize=8)

    plt.tight_layout()
    plt.savefig(results_dir / "epsilon_sweep.png")
    plt.close(fig)
    print("Saved:", csv_path, "and", results_dir / "epsilon_sweep.png")


if __name__ == "__main__":
    main()
