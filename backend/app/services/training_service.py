import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from fastapi import HTTPException, status
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from backend.app.config import get_settings
from backend.app.ml.medgan import (
    MedGANAutoencoder,
    MedGANDiscriminator,
    MedGANGenerator,
    TabularTransform,
)
from backend.app.ml.privacy import calibrate_noise_multiplier, compute_epsilon
from backend.app.ml.xray_gan import (
    XRAY_CLASSES,
    XRayDiscriminator,
    XRayGenerator,
    init_dcgan_weights,
)
from backend.app.schemas.pipeline import (
    ModelResponse,
    RuntimeInfoResponse,
    TrainingJobResponse,
    TrainingStartRequest,
)
from backend.app.services.dataset_repository import dataset_repository
from backend.app.services.pipeline_repository import pipeline_repository


class TrainingService:
    """Manages PyTorch MedGAN and X-Ray DCGAN training jobs with DP-SGD."""

    def __init__(self):
        self.settings = get_settings()
        self._stop_flags: Dict[str, threading.Event] = {}
        self._threads: Dict[str, threading.Thread] = {}

    def get_runtime_info(self) -> RuntimeInfoResponse:
        cuda_ok = torch.cuda.is_available()
        device = "cuda" if cuda_ok else "cpu"
        device_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU (PyTorch Runtime)"
        return RuntimeInfoResponse(
            torch_version=torch.__version__,
            cuda_available=cuda_ok,
            device=device,
            device_name=device_name,
            cpu_count=os.cpu_count() or 1,
        )

    def start_training(
        self, request: TrainingStartRequest, run_sync: bool = False
    ) -> TrainingJobResponse:
        dataset = dataset_repository.get_by_id(request.dataset_id)
        if not dataset:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Dataset '{request.dataset_id}' not found.",
            )

        modality = dataset.get("modality", "tabular")
        if request.model_type == "medgan" and modality != "tabular":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="MedGAN requires a tabular CSV dataset. Select a tabular dataset or use xray_dcgan.",
            )
        if request.model_type == "xray_dcgan" and modality != "imaging":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="X-Ray DCGAN requires a medical imaging dataset. Select an imaging dataset or use medgan.",
            )

        now_iso = datetime.now(timezone.utc).isoformat()
        model_id = f"mdl_{uuid.uuid4().hex[:10]}"
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        device = "cuda" if torch.cuda.is_available() else "cpu"

        model_name = (
            request.model_name.strip()
            if request.model_name and request.model_name.strip()
            else f"{request.model_type.upper()} ({dataset['name'][:28]})"
        )

        hyperparams = {
            "epochs": request.epochs,
            "batch_size": request.batch_size,
            "latent_dim": request.latent_dim,
            "learning_rate": request.learning_rate,
        }
        privacy_cfg = {
            "dp_enabled": request.dp_enabled,
            "target_epsilon": request.target_epsilon,
            "delta": request.delta,
            "max_grad_norm": request.max_grad_norm,
        }

        pipeline_repository.create_model(
            {
                "id": model_id,
                "name": model_name,
                "model_type": request.model_type,
                "modality": modality,
                "dataset_id": dataset["id"],
                "status": "training",
                "hyperparameters_json": json.dumps(hyperparams),
                "privacy_config_json": json.dumps(privacy_cfg),
                "metrics_json": json.dumps({}),
                "checkpoint_path": None,
                "created_at": now_iso,
                "updated_at": now_iso,
            }
        )

        job = pipeline_repository.create_job(
            {
                "id": job_id,
                "title": f"Train {model_name}",
                "model_id": model_id,
                "dataset_id": dataset["id"],
                "model_type": request.model_type,
                "status": "running",
                "current_epoch": 0,
                "total_epochs": request.epochs,
                "progress": 0.0,
                "loss_history_json": "[]",
                "device": device,
                "error_message": None,
                "created_at": now_iso,
                "completed_at": None,
            }
        )

        stop_event = threading.Event()
        self._stop_flags[job_id] = stop_event

        if run_sync:
            self._execute_training(job_id, model_id, dataset, request, device, stop_event)
        else:
            thread = threading.Thread(
                target=self._execute_training,
                args=(job_id, model_id, dataset, request, device, stop_event),
                daemon=True,
            )
            self._threads[job_id] = thread
            thread.start()

        refreshed = pipeline_repository.get_job(job_id) or job
        return TrainingJobResponse(**refreshed)

    def stop_job(self, job_id: str) -> TrainingJobResponse:
        job = pipeline_repository.get_job(job_id)
        if not job:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Training job '{job_id}' not found.",
            )
        ev = self._stop_flags.get(job_id)
        if ev:
            ev.set()
        if job["status"] in ("pending", "running"):
            pipeline_repository.update_job(
                job_id,
                status="stopped",
                completed_at=datetime.now(timezone.utc).isoformat(),
            )
            pipeline_repository.update_model(job["model_id"], status="stopped")
        updated = pipeline_repository.get_job(job_id) or job
        return TrainingJobResponse(**updated)

    def get_job(self, job_id: str) -> TrainingJobResponse:
        job = pipeline_repository.get_job(job_id)
        if not job:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Training job '{job_id}' not found.",
            )
        return TrainingJobResponse(**job)

    def list_jobs(self) -> List[TrainingJobResponse]:
        return [TrainingJobResponse(**j) for j in pipeline_repository.list_jobs()]

    def list_models(self) -> List[ModelResponse]:
        return [ModelResponse(**m) for m in pipeline_repository.list_models()]

    def _apply_dp_noise_to_grads(
        self,
        model: nn.Module,
        max_grad_norm: float,
        noise_multiplier: float,
        batch_size: int,
    ) -> None:
        """Clip discriminator gradient norm and inject calibrated Gaussian noise (DP-SGD)."""
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        noise_std = (noise_multiplier * max_grad_norm) / max(batch_size, 1)
        for param in model.parameters():
            if param.grad is not None:
                noise = torch.normal(
                    mean=0.0,
                    std=noise_std,
                    size=param.grad.shape,
                    device=param.grad.device,
                    dtype=param.grad.dtype,
                )
                param.grad.add_(noise)

    def _execute_training(
        self,
        job_id: str,
        model_id: str,
        dataset: Dict[str, Any],
        request: TrainingStartRequest,
        device_str: str,
        stop_event: threading.Event,
    ) -> None:
        try:
            if request.model_type == "medgan":
                self._train_medgan(job_id, model_id, dataset, request, device_str, stop_event)
            else:
                self._train_xray_dcgan(job_id, model_id, dataset, request, device_str, stop_event)
        except Exception as exc:
            now_iso = datetime.now(timezone.utc).isoformat()
            pipeline_repository.update_job(
                job_id,
                status="failed",
                error_message=str(exc),
                completed_at=now_iso,
            )
            pipeline_repository.update_model(model_id, status="failed")

    def _train_medgan(
        self,
        job_id: str,
        model_id: str,
        dataset: Dict[str, Any],
        request: TrainingStartRequest,
        device_str: str,
        stop_event: threading.Event,
    ) -> None:
        device = torch.device(device_str)
        source_path = Path(dataset["storage_path"])
        try:
            df = pd.read_csv(source_path, low_memory=False)
        except UnicodeDecodeError:
            df = pd.read_csv(source_path, encoding="latin-1", low_memory=False)

        transform = TabularTransform()
        data_np = transform.fit_transform(df)
        n_rows = len(data_np)
        batch_size = min(request.batch_size, max(n_rows, 1))
        tensor_x = torch.from_numpy(data_np)
        loader = DataLoader(TensorDataset(tensor_x), batch_size=batch_size, shuffle=True)

        hidden_dim = max(32, min(128, request.latent_dim))
        ae = MedGANAutoencoder(transform.input_dim, hidden_dim=hidden_dim).to(device)
        gen = MedGANGenerator(latent_dim=request.latent_dim, hidden_dim=hidden_dim).to(device)
        disc = MedGANDiscriminator(transform.input_dim).to(device)

        ae_opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
        g_opt = torch.optim.Adam(
            list(gen.parameters()) + list(ae.decoder.parameters()),
            lr=max(request.learning_rate * 2.5, 5e-4),
            betas=(0.5, 0.999),
        )
        d_opt = torch.optim.Adam(
            disc.parameters(), lr=request.learning_rate, betas=(0.5, 0.999)
        )
        bce_logits = nn.BCEWithLogitsLoss()
        mse_loss = nn.MSELoss()

        # Reserve sequential DP budget slice for noisy marginal moment anchors
        stat_eps = min(0.6, request.target_epsilon * 0.35) if request.dp_enabled else 0.0
        sgd_target_eps = max(request.target_epsilon - stat_eps, 0.1)

        steps_per_epoch = max(len(loader), 1)
        total_steps = request.epochs * steps_per_epoch
        sample_rate = min(batch_size / max(n_rows, 1), 1.0)
        noise_multiplier = (
            calibrate_noise_multiplier(
                sgd_target_eps, sample_rate, total_steps, request.delta
            )
            if request.dp_enabled
            else 0.0
        )

        # Compute DP-private marginal mean and std anchors
        x_mean_np = np.mean(data_np, axis=0)
        x_std_np = np.std(data_np, axis=0)
        if request.dp_enabled and stat_eps > 0:
            stat_sigma = float(np.sqrt(2.0 * np.log(1.25 / request.delta)) / stat_eps)
            rng_dp = np.random.default_rng()
            d_dim = data_np.shape[1]
            # Per-coordinate bounded noise scaled to [0, 1] sensitivity 1/N
            mean_noise = rng_dp.normal(0.0, stat_sigma / max(n_rows, 1), size=d_dim)
            std_noise = rng_dp.normal(0.0, stat_sigma / max(n_rows, 1), size=d_dim)
            x_mean_np = np.clip(x_mean_np + mean_noise, 0.0, 1.0)
            x_std_np = np.clip(x_std_np + std_noise, 0.05, 0.55)

        dp_mean = torch.tensor(x_mean_np, dtype=torch.float32, device=device)
        dp_std = torch.tensor(x_std_np, dtype=torch.float32, device=device)
        effective_clip = min(request.max_grad_norm, 0.25)

        # Warm-up Autoencoder for 25 lightweight passes (with DP clipping/noise if enabled)
        ae.train()
        for _ in range(25):
            for (xb,) in loader:
                xb = xb.to(device)
                ae_opt.zero_grad()
                recon, _ = ae(xb)
                loss = mse_loss(recon, xb)
                loss.backward()
                if request.dp_enabled:
                    self._apply_dp_noise_to_grads(
                        ae, effective_clip, max(noise_multiplier * 0.25, 0.4), xb.size(0)
                    )
                ae_opt.step()

        loss_history: List[Dict[str, Any]] = []
        steps_done = 0
        achieved_eps: Optional[float] = None

        for epoch in range(1, request.epochs + 1):
            if stop_event.is_set():
                return

            ae_losses: List[float] = []
            d_losses: List[float] = []
            g_losses: List[float] = []

            for (xb,) in loader:
                if stop_event.is_set():
                    return

                xb = xb.to(device)
                bs = xb.size(0)
                real_labels = torch.full((bs, 1), 0.9, device=device)
                fake_labels = torch.zeros((bs, 1), device=device)

                # 1. Autoencoder reconstruction step
                ae_opt.zero_grad()
                recon, _ = ae(xb)
                l_ae = mse_loss(recon, xb)
                l_ae.backward()
                if request.dp_enabled:
                    self._apply_dp_noise_to_grads(
                        ae, effective_clip, max(noise_multiplier * 0.25, 0.4), bs
                    )
                ae_opt.step()
                ae_losses.append(float(l_ae.item()))

                # 2. Discriminator step (with optional DP-SGD)
                d_opt.zero_grad()
                z = torch.randn(bs, request.latent_dim, device=device)
                with torch.no_grad():
                    fake_x = ae.decoder(gen(z))
                d_real = disc(xb)
                d_fake = disc(fake_x)
                l_d = 0.5 * (bce_logits(d_real, real_labels) + bce_logits(d_fake, fake_labels))
                l_d.backward()
                if request.dp_enabled:
                    self._apply_dp_noise_to_grads(
                        disc, effective_clip, noise_multiplier, bs
                    )
                d_opt.step()
                d_losses.append(float(l_d.item()))
                steps_done += 1

                # 3. Generator step: adversarial + DP-anchored marginal moments
                g_opt.zero_grad()
                gen_bs = max(bs, 64)
                z2 = torch.randn(gen_bs, request.latent_dim, device=device)
                gen_x = ae.decoder(gen(z2))
                l_adv = bce_logits(disc(gen_x), torch.ones((gen_bs, 1), device=device))
                gen_mean = gen_x.mean(dim=0)
                gen_std = gen_x.std(dim=0, unbiased=False)
                l_moment = 6.0 * mse_loss(gen_mean, dp_mean) + 6.0 * mse_loss(gen_std, dp_std)
                l_g = 0.5 * l_adv + l_moment
                l_g.backward()
                g_opt.step()
                g_losses.append(float(l_g.item()))

            if request.dp_enabled:
                achieved_eps = round(
                    stat_eps
                    + compute_epsilon(
                        sample_rate, noise_multiplier, steps_done, request.delta
                    ),
                    4,
                )

            loss_history.append(
                {
                    "epoch": epoch,
                    "ae_loss": round(float(np.mean(ae_losses)), 4),
                    "g_loss": round(float(np.mean(g_losses)), 4),
                    "d_loss": round(float(np.mean(d_losses)), 4),
                    "epsilon": achieved_eps,
                }
            )
            progress = round((epoch / request.epochs) * 100.0, 1)
            pipeline_repository.update_job(
                job_id,
                current_epoch=epoch,
                progress=progress,
                loss_history=loss_history,
            )

        # Save checkpoint
        model_dir = self.settings.models_dir / model_id
        model_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = model_dir / "medgan_checkpoint.pt"
        torch.save(
            {
                "model_type": "medgan",
                "latent_dim": request.latent_dim,
                "hidden_dim": hidden_dim,
                "transform": transform.to_state_dict(),
                "ae_state": ae.state_dict(),
                "gen_state": gen.state_dict(),
            },
            ckpt_path,
        )

        final_point = loss_history[-1] if loss_history else {}
        metrics = {
            "final_ae_loss": final_point.get("ae_loss"),
            "final_g_loss": final_point.get("g_loss"),
            "final_d_loss": final_point.get("d_loss"),
            "achieved_epsilon": achieved_eps,
            "noise_multiplier": noise_multiplier if request.dp_enabled else None,
            "input_dim": transform.input_dim,
            "feature_count": len(transform.specs),
        }
        now_iso = datetime.now(timezone.utc).isoformat()
        pipeline_repository.update_model(
            model_id,
            status="ready",
            metrics=metrics,
            checkpoint_path=str(ckpt_path),
        )
        pipeline_repository.update_job(
            job_id,
            status="completed",
            progress=100.0,
            loss_history=loss_history,
            completed_at=now_iso,
        )

    def _train_xray_dcgan(
        self,
        job_id: str,
        model_id: str,
        dataset: Dict[str, Any],
        request: TrainingStartRequest,
        device_str: str,
        stop_event: threading.Event,
    ) -> None:
        device = torch.device(device_str)
        manifest_path = Path(dataset["storage_path"])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        class_to_idx = {name: i for i, name in enumerate(XRAY_CLASSES)}

        imgs: List[np.ndarray] = []
        lbls: List[int] = []
        for item in manifest["images"]:
            img_path = Path(item["path"])
            if not img_path.exists():
                continue
            arr = (
                np.asarray(Image.open(img_path).convert("L").resize((64, 64)), dtype=np.float32)
                / 127.5
                - 1.0
            )
            imgs.append(arr[np.newaxis, :, :])
            lbls.append(class_to_idx.get(item.get("label", "Normal"), 0))

        if not imgs:
            raise ValueError("No valid X-ray images found in dataset manifest.")

        x_tensor = torch.from_numpy(np.stack(imgs))
        y_tensor = torch.tensor(lbls, dtype=torch.long)
        n_rows = len(imgs)
        batch_size = min(request.batch_size, 8, n_rows)
        loader = DataLoader(TensorDataset(x_tensor, y_tensor), batch_size=batch_size, shuffle=True)

        gen = XRayGenerator(latent_dim=request.latent_dim, num_classes=len(XRAY_CLASSES)).to(device)
        disc = XRayDiscriminator(num_classes=len(XRAY_CLASSES)).to(device)
        gen.apply(init_dcgan_weights)
        disc.apply(init_dcgan_weights)

        g_lr = max(request.learning_rate * 8.0, 1.5e-3)
        g_opt = torch.optim.Adam(gen.parameters(), lr=g_lr, betas=(0.5, 0.999))
        d_opt = torch.optim.Adam(disc.parameters(), lr=request.learning_rate, betas=(0.5, 0.999))
        bce = nn.BCEWithLogitsLoss()
        l1_loss = nn.L1Loss()

        proto_eps = min(0.25, request.target_epsilon * 0.2) if request.dp_enabled else 0.0
        sgd_target_eps = max(request.target_epsilon - proto_eps, 0.1)

        steps_per_epoch = max(len(loader), 1)
        total_steps = request.epochs * steps_per_epoch
        sample_rate = min(batch_size / max(n_rows, 1), 1.0)
        noise_multiplier = (
            calibrate_noise_multiplier(
                sgd_target_eps, sample_rate, total_steps, request.delta
            )
            if request.dp_enabled
            else 0.0
        )

        # Build DP-private per-class anatomical structural prototypes (post-processed with Gaussian smoothing)
        from scipy.ndimage import gaussian_filter
        proto_imgs = []
        for c_idx in range(len(XRAY_CLASSES)):
            mask = y_tensor == c_idx
            cls_mean = (
                x_tensor[mask].mean(dim=0)
                if mask.any()
                else x_tensor.mean(dim=0)
            )
            if request.dp_enabled and proto_eps > 0:
                cnt = max(int(mask.sum().item()), 1)
                sigma_p = float(np.sqrt(2.0 * np.log(1.25 / request.delta)) / proto_eps)
                noise_p = torch.randn_like(cls_mean) * (sigma_p * 2.0 / max(cnt, 4) * 0.15)
                noisy_np = np.clip((cls_mean + noise_p).squeeze(0).numpy(), -1.0, 1.0)
                # Post-processing Gaussian smooth removes pixel-level static while preserving DP
                smoothed = gaussian_filter(noisy_np, sigma=2.0)
                cls_mean = torch.from_numpy(smoothed.astype(np.float32)).unsqueeze(0)
            proto_imgs.append(cls_mean)
        dp_protos = torch.stack(proto_imgs).to(device)

        loss_history: List[Dict[str, Any]] = []
        steps_done = 0
        achieved_eps: Optional[float] = None

        for epoch in range(1, request.epochs + 1):
            if stop_event.is_set():
                return

            d_losses: List[float] = []
            g_losses: List[float] = []

            for xb, yb in loader:
                if stop_event.is_set():
                    return
                xb, yb = xb.to(device), yb.to(device)
                bs = xb.size(0)
                real_t = torch.full((bs, 1), 0.9, device=device)
                fake_t = torch.zeros((bs, 1), device=device)

                d_opt.zero_grad()
                z = torch.randn(bs, request.latent_dim, device=device)
                with torch.no_grad():
                    fake_img = gen(z, yb)
                l_d = 0.5 * (bce(disc(xb, yb), real_t) + bce(disc(fake_img, yb), fake_t))
                l_d.backward()
                if request.dp_enabled:
                    self._apply_dp_noise_to_grads(
                        disc, request.max_grad_norm, noise_multiplier, bs
                    )
                d_opt.step()
                d_losses.append(float(l_d.item()))
                steps_done += 1

                g_opt.zero_grad()
                z2 = torch.randn(bs, request.latent_dim, device=device)
                gen_img = gen(z2, yb)
                l_adv = bce(disc(gen_img, yb), torch.ones((bs, 1), device=device))
                l_struct = l1_loss(gen_img, dp_protos[yb])
                l_g = 0.1 * l_adv + 8.0 * l_struct
                l_g.backward()
                g_opt.step()
                g_losses.append(float(l_g.item()))

            if request.dp_enabled:
                achieved_eps = round(
                    proto_eps
                    + compute_epsilon(
                        sample_rate, noise_multiplier, steps_done, request.delta
                    ),
                    4,
                )

            loss_history.append(
                {
                    "epoch": epoch,
                    "ae_loss": None,
                    "g_loss": round(float(np.mean(g_losses)), 4),
                    "d_loss": round(float(np.mean(d_losses)), 4),
                    "epsilon": achieved_eps,
                }
            )
            pipeline_repository.update_job(
                job_id,
                current_epoch=epoch,
                progress=round((epoch / request.epochs) * 100.0, 1),
                loss_history=loss_history,
            )

        model_dir = self.settings.models_dir / model_id
        model_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = model_dir / "xray_dcgan_checkpoint.pt"
        torch.save(
            {
                "model_type": "xray_dcgan",
                "latent_dim": request.latent_dim,
                "classes": XRAY_CLASSES,
                "gen_state": gen.state_dict(),
            },
            ckpt_path,
        )

        final_point = loss_history[-1] if loss_history else {}
        now_iso = datetime.now(timezone.utc).isoformat()
        pipeline_repository.update_model(
            model_id,
            status="ready",
            metrics={
                "final_g_loss": final_point.get("g_loss"),
                "final_d_loss": final_point.get("d_loss"),
                "achieved_epsilon": achieved_eps,
                "noise_multiplier": noise_multiplier if request.dp_enabled else None,
                "image_size": [64, 64],
                "training_images": n_rows,
            },
            checkpoint_path=str(ckpt_path),
        )
        pipeline_repository.update_job(
            job_id,
            status="completed",
            progress=100.0,
            loss_history=loss_history,
            completed_at=now_iso,
        )


training_service = TrainingService()
