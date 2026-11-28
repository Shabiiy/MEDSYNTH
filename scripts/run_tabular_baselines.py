"""Reproducible tabular baseline & MedGAN dynamics comparison on PIMA Diabetes."""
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
import numpy as np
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
    medgan_histories = {}

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        get_settings().STORAGE_DIR = tmp
        db_path = tmp / "baselines.db"
        init_db(db_path)
        dataset_repository.db_path = db_path
        pipeline_repository.db_path = db_path

        pima_ds = _register_csv(repo_root / cfg["tabular"]["pima_dataset"], "PIMA Benchmark")
        specs = [
            ("MedGAN (No-DP)", "medgan", False, 10.0, int(cfg["tabular"]["epochs"])),
            ("MedGAN (DP eps=3.0)", "medgan", True, 3.0, int(cfg["tabular"]["epochs"])),
            ("CTGAN (Baseline)", "ctgan", False, 10.0, 120),
            ("TVAE (Baseline)", "tvae", False, 10.0, 120),
        ]

        for label, mtype, dp_on, eps, ep_cnt in specs:
            job = training_service.start_training(
                TrainingStartRequest(
                    dataset_id=pima_ds.id,
                    model_name=label,
                    model_type=mtype,
                    target_column="Outcome",
                    epochs=ep_cnt,
                    batch_size=int(cfg["tabular"]["batch_size"]),
                    latent_dim=int(cfg["tabular"]["latent_dim"]),
                    learning_rate=float(cfg["tabular"]["learning_rate"]),
                    dp_enabled=dp_on,
                    target_epsilon=eps,
                    delta=float(cfg["tabular"]["delta"]),
                    max_grad_norm=float(cfg["tabular"]["max_grad_norm"]),
                ),
                run_sync=True,
            )
            if mtype == "medgan":
                medgan_histories[label] = job.loss_history

            cohort = generation_service.generate_cohort(
                GenerateCohortRequest(model_id=job.model_id, sample_count=pima_ds.row_count)
            )
            ev = evaluation_service.evaluate_cohort(
                EvaluationRequest(cohort_id=cohort.id, target_column="Outcome")
            )
            sm = ev.statistical_metrics
            um = ev.utility_metrics
            pm = ev.privacy_metrics

            d_vals = [pt.d_loss for pt in job.loss_history]
            g_vals = [pt.g_loss for pt in job.loss_history]
            d_std = round(float(np.std(d_vals)), 4) if d_vals else 0.0
            row = {
                "model": label,
                "dp_enabled": pm.dp_enabled,
                "epsilon_achieved": pm.achieved_epsilon if pm.achieved_epsilon is not None else "Unbounded",
                "trtr_accuracy": um["trtr"]["accuracy"],
                "tstr_accuracy": um["tstr"]["accuracy"],
                "tstr_f1": um["tstr"]["f1_score"],
                "tstr_auc": um["tstr"]["roc_auc"],
                "ks_pass_rate_pct": sm["ks_pass_rate_pct"],
                "mean_ks_p_value": sm["mean_ks_p_value"],
                "correlation_mae": sm["correlation_mae"],
                "mia_dcr_auc": pm.mia_dcr_auc,
                "d_loss_std": d_std,
                "composite_score": ev.overall_score,
            }
            rows.append(row)
            print(
                f"{label:22s}: TSTR={row['tstr_accuracy']:.4f} KS%={row['ks_pass_rate_pct']:5.1f} "
                f"CorrMAE={row['correlation_mae']:.4f} D_std={d_std:.4f} MIA={row['mia_dcr_auc']}"
            )
            if mtype == "medgan" and job.loss_history:
                last = job.loss_history[-1]
                print(
                    f"   Telemetry last epoch: d_loss={last.d_loss} g_loss={last.g_loss} "
                    f"grad_norm_d={last.grad_norm_d} grad_norm_g={last.grad_norm_g} "
                    f"noise_mult={last.noise_multiplier} clip={last.clip_norm} lr={last.lr}"
                )

    csv_path = results_dir / "tabular_baselines.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Plot MedGAN Non-DP vs DP training losses + gradient norms
    if medgan_histories:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), dpi=150)
        for idx, (lbl, hist) in enumerate(medgan_histories.items()):
            eps_x = [p.epoch for p in hist]
            axes[0].plot(eps_x, [p.d_loss for p in hist], label=f"{lbl} D-loss", linewidth=1.8)
            axes[0].plot(eps_x, [p.g_loss for p in hist], linestyle="--", label=f"{lbl} G-loss", linewidth=1.6)
            axes[1].plot(eps_x, [p.grad_norm_d or 0.0 for p in hist], label=f"{lbl} ||∇D||", linewidth=1.8)
            axes[1].plot(eps_x, [p.grad_norm_g or 0.0 for p in hist], linestyle="--", label=f"{lbl} ||∇G||", linewidth=1.6)
        axes[0].set_title("PIMA MedGAN Adversarial Loss (Non-DP vs DP)")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].grid(True, linestyle=":", alpha=0.5)
        axes[0].legend(fontsize=7)

        axes[1].set_title("Gradient L2 Norms per Epoch")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Gradient Norm")
        axes[1].grid(True, linestyle=":", alpha=0.5)
        axes[1].legend(fontsize=7)

        plt.tight_layout()
        plt.savefig(results_dir / "medgan_dynamics.png")
        plt.close(fig)
    print("Saved:", csv_path)


if __name__ == "__main__":
    main()
