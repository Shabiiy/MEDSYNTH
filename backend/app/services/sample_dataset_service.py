import io
import json
import shutil
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from fastapi import HTTPException, UploadFile, status
from PIL import Image
from backend.app.config import get_settings
from backend.app.ml.xray_gan import XRAY_CLASSES, generate_sample_chest_xray_images
from backend.app.schemas.dataset import DatasetSummary
from backend.app.services.dataset_repository import dataset_repository
from backend.app.services.inspection_service import inspection_service


class SampleDatasetService:
    """Provides clinical EHR, real Breast Cancer Wisconsin, and Chest X-ray benchmark datasets."""

    def __init__(self):
        self.settings = get_settings()

    def seed_sample_tabular_dataset(self, rows: int = 400) -> DatasetSummary:
        """Generate a physiologically correlated clinical EHR dataset with realistic diagnostic signal."""
        rng = np.random.default_rng(42)
        age = rng.integers(22, 85, size=rows)
        sex = rng.choice(["M", "F"], size=rows)
        bmi = np.round(np.clip(rng.normal(27.5, 5.2, size=rows), 16.5, 48.0), 1)
        systolic_bp = np.round(
            np.clip(95 + 0.45 * age + 0.8 * (bmi - 24) + rng.normal(0, 8, size=rows), 90, 200)
        ).astype(int)
        cholesterol = np.round(
            np.clip(145 + 0.65 * age + 1.4 * (bmi - 25) + rng.normal(0, 18, size=rows), 110, 340),
            1,
        )
        fasting_glucose = np.round(
            np.clip(78 + 0.45 * age + 2.1 * (bmi - 24) + rng.normal(0, 16, size=rows), 65, 290),
            1,
        )
        hba1c = np.round(
            np.clip(4.2 + 0.022 * fasting_glucose + rng.normal(0, 0.2, size=rows), 4.2, 12.5),
            2,
        )
        smoking_status = rng.choice(["never", "former", "current"], size=rows, p=[0.55, 0.25, 0.20])

        # Well-defined clinical threshold score (ADA HbA1c / fasting glucose / metabolic risk)
        risk_score = (
            0.03 * (age - 45)
            + 0.14 * (bmi - 27.5)
            + 0.065 * (fasting_glucose - 108)
            + 2.4 * (hba1c - 6.35)
            + rng.normal(0, 0.45, size=rows)
        )
        diabetes = (risk_score > 0.0).astype(int)

        df = pd.DataFrame(
            {
                "patient_id": [f"PAT_{i + 1:04d}" for i in range(rows)],
                "age": age,
                "sex": sex,
                "bmi": bmi,
                "systolic_bp": systolic_bp,
                "cholesterol": cholesterol,
                "fasting_glucose": fasting_glucose,
                "hba1c": hba1c,
                "smoking_status": smoking_status,
                "diabetes": diabetes,
            }
        )

        dataset_id = f"ds_{uuid.uuid4().hex[:12]}"
        dataset_dir = self.settings.datasets_dir / dataset_id
        dataset_dir.mkdir(parents=True, exist_ok=True)
        storage_file = dataset_dir / "clinical_ehr_sample.csv"
        df.to_csv(storage_file, index=False)

        profile = inspection_service.profile_csv(storage_file)
        now_iso = datetime.now(timezone.utc).isoformat()
        created = dataset_repository.create(
            {
                "id": dataset_id,
                "name": f"Clinical EHR Diabetes & Cardio Cohort ({rows} rows)",
                "filename": "clinical_ehr_sample.csv",
                "storage_path": str(storage_file),
                "file_size_bytes": storage_file.stat().st_size,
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
        return self._to_summary(created)

    def seed_sample_breast_cancer_dataset(self) -> DatasetSummary:
        """Load the real 569-patient UCI Breast Cancer Wisconsin diagnostic dataset."""
        repo_root = Path(__file__).resolve().parent.parent.parent.parent
        src_csv = repo_root / "sample_real_datasets" / "breast_cancer_wisconsin_real.csv"
        if not src_csv.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Real Breast Cancer Wisconsin CSV not found in sample_real_datasets/.",
            )

        dataset_id = f"ds_{uuid.uuid4().hex[:12]}"
        dataset_dir = self.settings.datasets_dir / dataset_id
        dataset_dir.mkdir(parents=True, exist_ok=True)
        storage_file = dataset_dir / "breast_cancer_wisconsin_real.csv"
        shutil.copy2(src_csv, storage_file)

        profile = inspection_service.profile_csv(storage_file)
        now_iso = datetime.now(timezone.utc).isoformat()
        created = dataset_repository.create(
            {
                "id": dataset_id,
                "name": "Breast Cancer Wisconsin Diagnostic (Real, 569 rows)",
                "filename": "breast_cancer_wisconsin_real.csv",
                "storage_path": str(storage_file),
                "file_size_bytes": storage_file.stat().st_size,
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
        return self._to_summary(created)

    def seed_sample_imaging_dataset(self, count_per_class: int = 500) -> DatasetSummary:
        """Create a Simulated Phantom Chest X-ray benchmark dataset (Normal, Pneumonia, Effusion)."""
        dataset_id = f"ds_img_{uuid.uuid4().hex[:10]}"
        dataset_dir = self.settings.datasets_dir / dataset_id
        images_dir = dataset_dir / "images"
        records, total_bytes = generate_sample_chest_xray_images(
            images_dir, count_per_class=count_per_class
        )

        manifest_path = dataset_dir / "manifest.json"
        manifest = {
            "dataset_id": dataset_id,
            "source_type": "simulated_phantom_benchmark",
            "source_note": "Simulated Phantom Benchmark (procedurally synthesized radiographs for offline reproducibility when Kaggle/NIH X-ray datasets are unavailable)",
            "classes": XRAY_CLASSES,
            "image_size": [64, 64],
            "images": records,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        now_iso = datetime.now(timezone.utc).isoformat()
        created = dataset_repository.create(
            {
                "id": dataset_id,
                "name": f"Simulated Phantom Chest X-Ray Benchmark ({len(records)} Radiographs)",
                "filename": "chest_xray_manifest.json",
                "storage_path": str(manifest_path),
                "file_size_bytes": total_bytes + manifest_path.stat().st_size,
                "row_count": len(records),
                "column_count": 3,
                "columns_json": json.dumps([]),
                "status": "ready",
                "modality": "imaging",
                "is_derived": 0,
                "parent_dataset_id": None,
                "preprocessing_config": None,
                "artifact_path": str(images_dir),
                "created_at": now_iso,
                "updated_at": now_iso,
            }
        )
        return self._to_summary(created)

    async def upload_imaging_zip(
        self, file: UploadFile, custom_name: Optional[str] = None
    ) -> DatasetSummary:
        """Ingest a ZIP archive of PNG/JPG chest X-rays, resize to 64x64 grayscale, and register."""
        filename = file.filename or "xray_cohort.zip"
        if not filename.lower().endswith(".zip"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Imaging cohort upload expects a .zip archive containing PNG/JPG radiographs.",
            )

        raw_bytes = await file.read()
        if len(raw_bytes) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded ZIP archive is empty.",
            )
        if len(raw_bytes) > self.settings.MAX_UPLOAD_SIZE_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail="Uploaded ZIP exceeds 50 MB limit.",
            )

        dataset_id = f"ds_img_{uuid.uuid4().hex[:10]}"
        dataset_dir = self.settings.datasets_dir / dataset_id
        images_dir = dataset_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)

        records: List[Dict[str, str]] = []
        total_bytes = 0

        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                idx = 0
                for member in zf.infolist():
                    if member.is_dir():
                        continue
                    lower = member.filename.lower()
                    if not lower.endswith((".png", ".jpg", ".jpeg")):
                        continue
                    with zf.open(member) as img_stream:
                        img = Image.open(img_stream).convert("L").resize((64, 64))
                        label = "Normal"
                        for cls_name in XRAY_CLASSES:
                            if cls_name.lower() in lower:
                                label = cls_name
                                break
                        idx += 1
                        out_name = f"img_{idx:04d}_{label.lower()}.png"
                        out_path = images_dir / out_name
                        img.save(out_path)
                        total_bytes += out_path.stat().st_size
                        records.append(
                            {"filename": out_name, "label": label, "path": str(out_path)}
                        )
        except HTTPException:
            shutil.rmtree(dataset_dir, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(dataset_dir, ignore_errors=True)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Failed to extract images from ZIP archive: {exc}",
            )

        if not records:
            shutil.rmtree(dataset_dir, ignore_errors=True)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="ZIP archive contained no PNG or JPG images.",
            )

        manifest_path = dataset_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "dataset_id": dataset_id,
                    "classes": XRAY_CLASSES,
                    "image_size": [64, 64],
                    "images": records,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        now_iso = datetime.now(timezone.utc).isoformat()
        display_name = custom_name.strip() if custom_name and custom_name.strip() else filename
        created = dataset_repository.create(
            {
                "id": dataset_id,
                "name": display_name,
                "filename": filename,
                "storage_path": str(manifest_path),
                "file_size_bytes": total_bytes + manifest_path.stat().st_size,
                "row_count": len(records),
                "column_count": 3,
                "columns_json": json.dumps([]),
                "status": "ready",
                "modality": "imaging",
                "is_derived": 0,
                "parent_dataset_id": None,
                "preprocessing_config": None,
                "artifact_path": str(images_dir),
                "created_at": now_iso,
                "updated_at": now_iso,
            }
        )
        return self._to_summary(created)

    def _to_summary(self, created: Dict) -> DatasetSummary:
        return DatasetSummary(
            id=created["id"],
            name=created["name"],
            filename=created["filename"],
            file_size_bytes=created["file_size_bytes"],
            row_count=created["row_count"],
            column_count=created["column_count"],
            status=created["status"],
            modality=created.get("modality", "tabular"),
            is_derived=created["is_derived"],
            parent_dataset_id=created["parent_dataset_id"],
            created_at=created["created_at"],
            updated_at=created["updated_at"],
        )


sample_dataset_service = SampleDatasetService()
