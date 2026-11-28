import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from fastapi import HTTPException, status
from PIL import Image
import torch
import torch.nn.functional as F

from backend.app.config import get_settings
from backend.app.ml.medgan import (
    MedGANAutoencoder,
    MedGANGenerator,
    TabularTransform,
    postprocess_synthetic_dataframe,
)
from backend.app.ml.xray_gan import LegacyXRayGenerator, XRAY_CLASSES, XRayGenerator
from backend.app.schemas.pipeline import (
    GenerateCohortRequest,
    GeneratedCohortPreviewResponse,
    GeneratedCohortResponse,
)
from backend.app.services.pipeline_repository import pipeline_repository


class GenerationService:
    """Generates synthetic tabular cohorts and chest radiographs from trained checkpoints."""

    def __init__(self):
        self.settings = get_settings()

    def generate_cohort(self, request: GenerateCohortRequest) -> GeneratedCohortResponse:
        model = pipeline_repository.get_model(request.model_id)
        if not model:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Model '{request.model_id}' not found.",
            )
        if model["status"] != "ready" or not model.get("checkpoint_path"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Model '{request.model_id}' is not ready for synthesis (status={model['status']}).",
            )

        ckpt_path = Path(model["checkpoint_path"])
        if not ckpt_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Trained model checkpoint file is missing on disk.",
            )

        if model["model_type"] in ("ctgan", "tvae"):
            ckpt = {}
        else:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cohort_id = f"syn_{uuid.uuid4().hex[:10]}"
        cohort_dir = self.settings.generated_dir / cohort_id
        cohort_dir.mkdir(parents=True, exist_ok=True)
        now_iso = datetime.now(timezone.utc).isoformat()
        cohort_name = (
            request.name.strip()
            if request.name and request.name.strip()
            else f"Synthetic {model['name']} ({request.sample_count})"
        )

        if model["model_type"] == "medgan":
            transform = TabularTransform.from_state_dict(ckpt["transform"])
            latent_dim = int(ckpt["latent_dim"])
            hidden_dim = int(ckpt["hidden_dim"])
            num_classes = int(ckpt.get("num_classes", 0))
            class_probs = ckpt.get("class_probs", [])

            ae = MedGANAutoencoder(
                transform.input_dim, hidden_dim=hidden_dim, num_classes=num_classes
            )
            gen = MedGANGenerator(
                latent_dim=latent_dim, hidden_dim=hidden_dim, num_classes=num_classes
            )
            ae.load_state_dict(ckpt["ae_state"])
            gen.load_state_dict(ckpt["gen_state"])
            ae.eval()
            gen.eval()

            y_indices: Optional[np.ndarray] = None
            with torch.no_grad():
                z = torch.randn(request.sample_count, latent_dim)
                if num_classes >= 2:
                    probs = (
                        np.array(class_probs, dtype=np.float64)
                        if len(class_probs) == num_classes
                        else np.ones(num_classes) / num_classes
                    )
                    probs = probs / probs.sum()
                    y_indices = np.random.default_rng(42).choice(
                        num_classes, size=request.sample_count, p=probs
                    )
                    y_t = torch.from_numpy(y_indices).long()
                    y_oh = F.one_hot(y_t, num_classes=num_classes).float()
                    synth_tensor = ae.decode(gen(z, y_oh), y_oh).numpy()
                else:
                    synth_tensor = ae.decode(gen(z)).numpy()

            synth_df = transform.inverse_transform(synth_tensor, y_indices=y_indices)
            synth_df.insert(0, "synthetic_id", [f"SYN_{i + 1:05d}" for i in range(len(synth_df))])
            out_csv = cohort_dir / "synthetic_cohort.csv"
            synth_df.to_csv(out_csv, index=False)
            storage_path = str(out_csv)
            file_size = out_csv.stat().st_size
            params = {"sample_count": request.sample_count, "columns": list(synth_df.columns)}
        elif model["model_type"] in ("ctgan", "tvae"):
            import pickle

            with open(ckpt_path, "rb") as fh:
                bundle = pickle.load(fh)
            synth_obj = bundle["synthesizer"]
            train_ref = pd.DataFrame(bundle["train_reference"])
            raw_syn = synth_obj.sample(request.sample_count)
            synth_df = postprocess_synthetic_dataframe(
                raw_syn, train_ref, target_column=bundle.get("target_column")
            )
            synth_df.insert(0, "synthetic_id", [f"SYN_{i + 1:05d}" for i in range(len(synth_df))])
            out_csv = cohort_dir / "synthetic_cohort.csv"
            synth_df.to_csv(out_csv, index=False)
            storage_path = str(out_csv)
            file_size = out_csv.stat().st_size
            params = {"sample_count": request.sample_count, "columns": list(synth_df.columns)}
        else:
            latent_dim = int(ckpt["latent_dim"])
            classes = ckpt.get("classes", XRAY_CLASSES)
            if ckpt.get("arch") in ("pixelshuffle_v2", "pixelshuffle_v3"):
                gen: Any = XRayGenerator(latent_dim=latent_dim, num_classes=len(classes))
            else:
                gen = LegacyXRayGenerator(latent_dim=latent_dim, num_classes=len(classes))
            gen.load_state_dict(ckpt["gen_state"])
            gen.eval()

            if request.condition_label and request.condition_label in classes:
                target_idx = classes.index(request.condition_label)
                labels = torch.full((request.sample_count,), target_idx, dtype=torch.long)
            else:
                labels = torch.arange(request.sample_count, dtype=torch.long) % len(classes)

            with torch.no_grad():
                z = torch.randn(request.sample_count, latent_dim)
                imgs = gen(z, labels).numpy()

            images_meta: List[Dict[str, str]] = []
            file_size = 0
            for idx in range(request.sample_count):
                arr = np.clip((imgs[idx, 0] + 1.0) * 127.5, 0, 255).astype(np.uint8)
                lbl = classes[int(labels[idx].item())]
                fname = f"syn_xray_{idx + 1:04d}_{lbl.lower()}.png"
                fpath = cohort_dir / fname
                Image.fromarray(arr, mode="L").save(fpath)
                file_size += fpath.stat().st_size
                images_meta.append({"filename": fname, "label": lbl, "path": str(fpath)})

            manifest_path = cohort_dir / "manifest.json"
            manifest_path.write_text(
                json.dumps({"cohort_id": cohort_id, "images": images_meta}, indent=2),
                encoding="utf-8",
            )
            file_size += manifest_path.stat().st_size
            storage_path = str(manifest_path)
            params = {
                "sample_count": request.sample_count,
                "condition_label": request.condition_label or "Balanced",
            }

        created = pipeline_repository.create_cohort(
            {
                "id": cohort_id,
                "name": cohort_name,
                "model_id": model["id"],
                "source_dataset_id": model["dataset_id"],
                "modality": model["modality"],
                "sample_count": request.sample_count,
                "storage_path": storage_path,
                "file_size_bytes": file_size,
                "generation_params_json": json.dumps(params),
                "created_at": now_iso,
            }
        )
        return GeneratedCohortResponse(**created)

    def list_cohorts(self) -> List[GeneratedCohortResponse]:
        return [GeneratedCohortResponse(**c) for c in pipeline_repository.list_cohorts()]

    def preview_cohort(
        self, cohort_id: str, limit: int = 25
    ) -> GeneratedCohortPreviewResponse:
        cohort = pipeline_repository.get_cohort(cohort_id)
        if not cohort:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Synthetic cohort '{cohort_id}' not found.",
            )

        storage_path = Path(cohort["storage_path"])
        if not storage_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Synthetic cohort artifact is missing on disk.",
            )

        if cohort["modality"] == "tabular":
            df = pd.read_csv(storage_path, nrows=limit)
            rows = df.where(pd.notna(df), None).to_dict(orient="records")
            return GeneratedCohortPreviewResponse(
                cohort_id=cohort_id,
                modality="tabular",
                columns=[str(c) for c in df.columns],
                rows=rows,
                images=[],
                total_samples=cohort["sample_count"],
            )

        manifest = json.loads(storage_path.read_text(encoding="utf-8"))
        imgs = manifest.get("images", [])[:limit]
        img_entries = [
            {
                "filename": item["filename"],
                "label": item.get("label", "Unknown"),
                "url": f"/api/generated/{cohort_id}/images/{item['filename']}",
            }
            for item in imgs
        ]
        return GeneratedCohortPreviewResponse(
            cohort_id=cohort_id,
            modality="imaging",
            columns=[],
            rows=[],
            images=img_entries,
            total_samples=cohort["sample_count"],
        )

    def get_image_path(self, cohort_id: str, filename: str) -> Path:
        cohort = pipeline_repository.get_cohort(cohort_id)
        if not cohort:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Cohort '{cohort_id}' not found.",
            )
        safe_name = Path(filename).name
        target = (Path(cohort["storage_path"]).parent / safe_name).resolve()
        base = self.settings.generated_dir.resolve()
        if not str(target).startswith(str(base)) or not target.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Requested synthetic radiograph not found.",
            )
        return target

    def get_download_artifact(self, cohort_id: str) -> Path:
        cohort = pipeline_repository.get_cohort(cohort_id)
        if not cohort:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Cohort '{cohort_id}' not found.",
            )
        storage_path = Path(cohort["storage_path"])
        if cohort["modality"] == "tabular":
            if not storage_path.exists():
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="CSV artifact missing.",
                )
            return storage_path

        zip_path = storage_path.parent / f"{cohort_id}_radiographs.zip"
        if not zip_path.exists():
            shutil.make_archive(
                str(zip_path.with_suffix("")), "zip", root_dir=str(storage_path.parent)
            )
        return zip_path

    def delete_cohort(self, cohort_id: str) -> bool:
        cohort = pipeline_repository.get_cohort(cohort_id)
        if not cohort:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Cohort '{cohort_id}' not found.",
            )
        folder = Path(cohort["storage_path"]).parent.resolve()
        base = self.settings.generated_dir.resolve()
        if str(folder).startswith(str(base)) and folder.exists():
            shutil.rmtree(folder, ignore_errors=True)
        return pipeline_repository.delete_cohort(cohort_id)


generation_service = GenerationService()
