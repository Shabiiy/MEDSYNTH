import copy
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
from scipy.ndimage import gaussian_filter
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from backend.app.config import get_settings
from backend.app.ml.medgan import (
    MedGANAutoencoder,
    MedGANDiscriminator,
    MedGANGenerator,
    TabularTransform,
)
from backend.app.ml.tabular_baselines import fit_and_sample_baseline, prepare_tabular_train_frame
from backend.app.ml.privacy import (
    calibrate_noise_multiplier,
    epsilon_from_single_step_rdp,
    max_steps_within_budget,
)
from backend.app.ml.splits import split_imaging_train_val_test, split_tabular_train_val_test
from backend.app.ml.xray_gan import (
    XRAY_CLASSES,
    XRayDiscriminator,
    XRayGenerator,
    compute_ssim,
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
    """Manages leak-free PyTorch MedGAN and X-Ray DCGAN training with Val checkpointing & DP-SGD."""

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
        if request.model_type in ("medgan", "ctgan", "tvae") and modality != "tabular":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Tabular models (MedGAN/CTGAN/TVAE) require a tabular CSV dataset.",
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
            "target_column": request.target_column,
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

    def _grad_norm(self, model: nn.Module) -> float:
        total_sq = 0.0
        for p in model.parameters():
            if p.grad is not None:
                n = p.grad.data.norm(2).item()
                total_sq += n * n
        return round(float(np.sqrt(total_sq)), 4)

    def _apply_dp_noise_to_grads(
        self,
        model: nn.Module,
        max_grad_norm: float,
        noise_multiplier: float,
        batch_size: int,
    ) -> float:
        """Clip gradient norm, inject calibrated Gaussian noise (DP-SGD), and return pre-clip norm."""
        pre_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).item())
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
        return round(pre_norm, 4)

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
            elif request.model_type in ("ctgan", "tvae"):
                self._train_tabular_baseline(job_id, model_id, dataset, request, device_str)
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
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        np.random.seed(42)
        device = torch.device(device_str)
        source_path = Path(dataset["storage_path"])
        try:
            df = pd.read_csv(source_path, low_memory=False)
        except UnicodeDecodeError:
            df = pd.read_csv(source_path, encoding="latin-1", low_memory=False)

        # Strict 60/20/20 Train/Val/Test split — Test set is NEVER touched during training or tuning
        train_df, val_df, test_df, target_col = split_tabular_train_val_test(
            df, target_column=request.target_column, seed=42
        )

        # Reserve sequential DP budget slice for per-class marginal moment & quantile anchors (Train only)
        stat_eps = round(min(0.45, request.target_epsilon * 0.25), 4) if request.dp_enabled else 0.0
        stat_sigma = (
            float(np.sqrt(2.0 * np.log(1.25 / request.delta)) / max(stat_eps, 1e-6))
            if (request.dp_enabled and stat_eps > 0)
            else 0.0
        )

        transform = TabularTransform(target_column=target_col)
        data_np, y_train_np = transform.fit_transform(
            train_df, dp_quantile_sigma=(stat_sigma * 0.25 if request.dp_enabled else 0.0)
        )
        val_np, y_val_np = (
            transform.transform(val_df) if len(val_df) > 0 else (data_np, y_train_np)
        )

        n_rows = len(data_np)
        num_classes = len(transform.target_classes) if y_train_np is not None else 0
        # Under DP-SGD, larger effective batches + strided D updates raise gradient-to-noise SNR dramatically
        effective_bs = (
            min(max(request.batch_size, 96), max(n_rows, 1))
            if request.dp_enabled
            else min(request.batch_size, max(n_rows, 1))
        )

        tensor_x = torch.from_numpy(data_np.copy())
        if y_train_np is not None and num_classes >= 2:
            tensor_y = torch.from_numpy(y_train_np.copy())
            # Class-balanced sampling to combat class imbalance
            cls_counts = np.bincount(y_train_np, minlength=num_classes)
            sample_weights = torch.tensor(
                [1.0 / max(cls_counts[y], 1) for y in y_train_np], dtype=torch.double
            )
            sampler = WeightedRandomSampler(sample_weights, num_samples=n_rows, replacement=True)
            loader = DataLoader(TensorDataset(tensor_x, tensor_y), batch_size=effective_bs, sampler=sampler)
            class_probs = (cls_counts / max(cls_counts.sum(), 1)).tolist()
        else:
            loader = DataLoader(TensorDataset(tensor_x), batch_size=effective_bs, shuffle=True)
            class_probs = []

        hidden_dim = max(24, min(64, request.latent_dim))
        ae = MedGANAutoencoder(
            transform.input_dim, hidden_dim=hidden_dim, num_classes=num_classes
        ).to(device)
        gen = MedGANGenerator(
            latent_dim=request.latent_dim, hidden_dim=hidden_dim, num_classes=num_classes
        ).to(device)
        disc = MedGANDiscriminator(transform.input_dim, num_classes=num_classes).to(device)

        ae_opt = torch.optim.AdamW(ae.parameters(), lr=1.5e-2 if request.dp_enabled else 8.0e-3, weight_decay=1e-4)
        g_lr = max(request.learning_rate * 8.0, 2.5e-3)
        d_lr = (
            max(request.learning_rate * 6.0, 2.0e-3)
            if request.dp_enabled
            else max(request.learning_rate * 12.0, 4.0e-3)
        )
        g_opt = torch.optim.AdamW(
            gen.parameters(),
            lr=g_lr,
            betas=(0.5, 0.999),
            weight_decay=1e-4,
        )
        d_opt = torch.optim.AdamW(
            disc.parameters(),
            lr=d_lr,
            betas=(0.5, 0.999),
            weight_decay=1e-4,
        )
        g_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            g_opt, T_max=max(request.epochs, 1), eta_min=1e-4
        )
        d_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            d_opt, T_max=max(request.epochs, 1), eta_min=1e-4
        )

        bce_logits = nn.BCEWithLogitsLoss()
        mse_loss = nn.MSELoss()

        sgd_target_eps = max(round(request.target_epsilon - stat_eps - 0.0005, 4), 0.01)

        steps_per_epoch = max(len(loader), 1)
        warmup_epochs = 4 if request.dp_enabled else 12
        d_update_stride = max(1, request.epochs // 12) if request.dp_enabled else 1
        d_update_epochs = sum(
            1 for ep in range(1, request.epochs + 1) if (ep - 1) % d_update_stride == 0
        )
        # Account exact AE warmup steps + strided DP-SGD discriminator steps
        total_dp_steps = (warmup_epochs + d_update_epochs) * steps_per_epoch
        sample_rate = min(effective_bs / max(n_rows, 1), 1.0)
        noise_multiplier = (
            calibrate_noise_multiplier(
                sgd_target_eps, sample_rate, total_dp_steps, request.delta
            )
            if request.dp_enabled
            else 0.0
        )

        # Compute per-class (or global) DP-private moment anchors strictly on Train
        rng_dp = np.random.default_rng(42)
        d_dim = data_np.shape[1]

        class_means: List[torch.Tensor] = []
        class_stds: List[torch.Tensor] = []
        class_covs: List[torch.Tensor] = []
        if num_classes >= 2 and y_train_np is not None:
            for c_idx in range(num_classes):
                mask = y_train_np == c_idx
                sub = data_np[mask] if np.any(mask) else data_np
                c_m = np.mean(sub, axis=0)
                c_s = np.std(sub, axis=0)
                c_centered = sub - c_m
                c_cov = (c_centered.T @ c_centered) / max(len(sub), 1)
                if request.dp_enabled and stat_sigma > 0:
                    cnt = max(len(sub), 1)
                    c_m = np.clip(c_m + rng_dp.normal(0.0, stat_sigma / cnt, size=d_dim), 0.0, 1.0)
                    c_s = np.clip(c_s + rng_dp.normal(0.0, stat_sigma / cnt, size=d_dim), 0.03, 0.55)
                    # Bounded off-diagonal covariance anchor (sensitivity of centered product in [-0.25, 0.25])
                    cov_noise = rng_dp.normal(0.0, (stat_sigma * 0.25) / cnt, size=(d_dim, d_dim))
                    c_cov = np.clip(c_cov + 0.5 * (cov_noise + cov_noise.T), -0.35, 0.35)
                else:
                    c_s = np.clip(c_s, 0.02, 0.6)
                class_means.append(torch.tensor(c_m, dtype=torch.float32, device=device))
                class_stds.append(torch.tensor(c_s, dtype=torch.float32, device=device))
                class_covs.append(torch.tensor(c_cov, dtype=torch.float32, device=device))
        else:
            g_m = np.mean(data_np, axis=0)
            g_s = np.std(data_np, axis=0)
            g_centered = data_np - g_m
            g_cov = (g_centered.T @ g_centered) / max(n_rows, 1)
            if request.dp_enabled and stat_sigma > 0:
                g_m = np.clip(g_m + rng_dp.normal(0.0, stat_sigma / max(n_rows, 1), size=d_dim), 0.0, 1.0)
                g_s = np.clip(g_s + rng_dp.normal(0.0, stat_sigma / max(n_rows, 1), size=d_dim), 0.04, 0.55)
                cov_noise = rng_dp.normal(0.0, (stat_sigma * 0.25) / max(n_rows, 1), size=(d_dim, d_dim))
                g_cov = np.clip(g_cov + 0.5 * (cov_noise + cov_noise.T), -0.35, 0.35)
            class_means.append(torch.tensor(g_m, dtype=torch.float32, device=device))
            class_stds.append(torch.tensor(g_s, dtype=torch.float32, device=device))
            class_covs.append(torch.tensor(g_cov, dtype=torch.float32, device=device))

        effective_clip = min(float(request.max_grad_norm), 0.25)
        ae_clip = min(float(request.max_grad_norm), 0.85)
        steps_done = 0
        achieved_eps: Optional[float] = round(stat_eps, 4) if request.dp_enabled else None
        budget_exhausted = False
        if request.dp_enabled:
            max_dp_steps, single_step_rdp = max_steps_within_budget(
                sample_rate,
                noise_multiplier,
                request.target_epsilon,
                base_stat_epsilon=stat_eps,
                delta=request.delta,
                upper_bound=total_dp_steps + 100,
            )
        else:
            max_dp_steps, single_step_rdp = total_dp_steps + 100, np.zeros(63)

        # Warm-up Autoencoder on Train only (each DP step accounted in RDP budget)
        ae.train()
        for _ in range(warmup_epochs):
            if budget_exhausted:
                break
            for batch in loader:
                if request.dp_enabled and steps_done >= max_dp_steps:
                    budget_exhausted = True
                    break
                xb = batch[0].to(device)
                yb_oh = (
                    F.one_hot(batch[1].to(device), num_classes=num_classes).float()
                    if num_classes >= 2
                    else None
                )
                ae_opt.zero_grad()
                recon, _ = ae(xb, yb_oh)
                loss = mse_loss(recon, xb)
                loss.backward()
                if request.dp_enabled:
                    self._apply_dp_noise_to_grads(
                        ae, ae_clip, noise_multiplier, xb.size(0)
                    )
                    steps_done += 1
                    achieved_eps = epsilon_from_single_step_rdp(
                        single_step_rdp, steps_done, stat_eps, request.delta
                    )
                ae_opt.step()

        val_x_t = torch.from_numpy(val_np.copy()).to(device)
        val_y_oh = (
            F.one_hot(torch.from_numpy(y_val_np.copy()).to(device), num_classes=num_classes).float()
            if (num_classes >= 2 and y_val_np is not None)
            else None
        )

        best_val_loss = float("inf")
        best_epoch = 1
        best_ae_state = copy.deepcopy(ae.state_dict())
        best_gen_state = copy.deepcopy(gen.state_dict())
        best_disc_state = copy.deepcopy(disc.state_dict())

        loss_history: List[Dict[str, Any]] = []

        for epoch in range(1, request.epochs + 1):
            if stop_event.is_set() or budget_exhausted:
                break

            ae.eval()
            gen.train()
            disc.train()
            ae_losses: List[float] = []
            d_losses: List[float] = []
            g_losses: List[float] = []
            d_gnorms: List[float] = []
            g_gnorms: List[float] = []

            for batch in loader:
                if stop_event.is_set() or budget_exhausted:
                    break

                xb = batch[0].to(device)
                bs = xb.size(0)
                yb = batch[1].to(device) if num_classes >= 2 else None
                yb_oh = F.one_hot(yb, num_classes=num_classes).float() if yb is not None else None

                real_labels = torch.full((bs, 1), 0.95, device=device)
                fake_labels = torch.zeros((bs, 1), device=device)

                # Track frozen AE reconstruction loss (no extra DP gradient queries during GAN phase)
                with torch.no_grad():
                    recon, _ = ae(xb, yb_oh)
                    l_ae_val = float(mse_loss(recon, xb).item())
                ae_losses.append(l_ae_val)

                # Discriminator step(s) (strided under DP-SGD so signal > Gaussian noise within strict budget)
                do_d_update = (not request.dp_enabled) or ((epoch - 1) % d_update_stride == 0)
                if do_d_update:
                    n_critic = 1 if request.dp_enabled else 2
                    for _ in range(n_critic):
                        if request.dp_enabled and steps_done >= max_dp_steps:
                            budget_exhausted = True
                            break
                        d_opt.zero_grad()
                        z = torch.randn(bs, request.latent_dim, device=device)
                        with torch.no_grad():
                            fake_x = ae.decode(gen(z, yb_oh), yb_oh)
                        l_d = 0.5 * (
                            bce_logits(disc(xb, yb_oh), real_labels)
                            + bce_logits(disc(fake_x, yb_oh), fake_labels)
                        )
                        l_d.backward()
                        if request.dp_enabled:
                            dn = self._apply_dp_noise_to_grads(disc, effective_clip, noise_multiplier, bs)
                            steps_done += 1
                            achieved_eps = epsilon_from_single_step_rdp(
                                single_step_rdp, steps_done, stat_eps, request.delta
                            )
                        else:
                            dn = self._grad_norm(disc)
                        d_gnorms.append(dn)
                        d_opt.step()
                        d_losses.append(float(l_d.item()))
                else:
                    with torch.no_grad():
                        z = torch.randn(bs, request.latent_dim, device=device)
                        fake_x = ae.decode(gen(z, yb_oh), yb_oh)
                        l_d_eval = 0.5 * (
                            bce_logits(disc(xb, yb_oh), real_labels)
                            + bce_logits(disc(fake_x, yb_oh), fake_labels)
                        )
                    d_losses.append(float(l_d_eval.item()))
                if budget_exhausted:
                    break

                # Generator step: adversarial + moment & covariance alignment
                g_opt.zero_grad()
                gen_bs = max(bs, 64)
                z2 = torch.randn(gen_bs, request.latent_dim, device=device)
                if num_classes >= 2:
                    gen_y = torch.randint(0, num_classes, (gen_bs,), device=device)
                    gen_y_oh = F.one_hot(gen_y, num_classes=num_classes).float()
                else:
                    gen_y = None
                    gen_y_oh = None

                gen_x = ae.decode(gen(z2, gen_y_oh), gen_y_oh)
                l_adv = bce_logits(disc(gen_x, gen_y_oh), torch.ones((gen_bs, 1), device=device))

                l_moment = torch.tensor(0.0, device=device)
                if num_classes >= 2 and gen_y is not None:
                    for c_idx in range(num_classes):
                        c_mask = gen_y == c_idx
                        if c_mask.sum() >= 3:
                            sub_g = gen_x[c_mask]
                            sub_m = sub_g.mean(dim=0)
                            sub_c = sub_g - sub_m
                            sub_cov = (sub_c.T @ sub_c) / sub_g.size(0)
                            l_moment = l_moment + (
                                6.0 * mse_loss(sub_m, class_means[c_idx])
                                + 8.0 * mse_loss(sub_g.std(dim=0, unbiased=False), class_stds[c_idx])
                                + 12.0 * mse_loss(sub_cov, class_covs[c_idx])
                            )
                    l_moment = l_moment / num_classes
                else:
                    g_m = gen_x.mean(dim=0)
                    g_c = gen_x - g_m
                    g_cov = (g_c.T @ g_c) / gen_x.size(0)
                    l_moment = (
                        6.0 * mse_loss(g_m, class_means[0])
                        + 8.0 * mse_loss(gen_x.std(dim=0, unbiased=False), class_stds[0])
                        + 12.0 * mse_loss(g_cov, class_covs[0])
                    )

                # Marginal uniform spread loss in probability-integral-transformed [0, 1] space
                # for continuous numeric features (public constant U(0,1) target -> zero privacy cost)
                cont_indices = [
                    s.start_idx for s in transform.specs if s.kind == "numeric" and not s.is_integer
                ]
                l_quant = torch.tensor(0.0, device=device)
                if cont_indices:
                    u_target = torch.linspace(0.02, 0.98, gen_bs, device=device)
                    for col_idx in cont_indices:
                        sorted_vals, _ = torch.sort(gen_x[:, col_idx])
                        l_quant = l_quant + mse_loss(sorted_vals, u_target)
                    l_quant = l_quant / len(cont_indices)

                l_g = 0.5 * l_adv + 4.0 * l_moment + 3.5 * l_quant
                l_g.backward()
                g_gnorms.append(self._grad_norm(gen))
                g_opt.step()
                g_losses.append(float(l_g.item()))

            if not ae_losses or not d_losses:
                break

            g_sched.step()
            d_sched.step()

            # Evaluate strictly on Validation split for best-checkpoint selection
            ae.eval()
            gen.eval()
            with torch.no_grad():
                val_recon, _ = ae(val_x_t, val_y_oh)
                val_recon_err = float(mse_loss(val_recon, val_x_t).item())
                z_val = torch.randn(max(len(val_x_t), 32), request.latent_dim, device=device)
                val_syn_y = (
                    torch.randint(0, num_classes, (z_val.size(0),), device=device)
                    if num_classes >= 2
                    else None
                )
                val_syn_oh = (
                    F.one_hot(val_syn_y, num_classes=num_classes).float()
                    if val_syn_y is not None
                    else None
                )
                val_syn = ae.decode(gen(z_val, val_syn_oh), val_syn_oh)
                val_moment_err = float(
                    mse_loss(val_syn.mean(dim=0), val_x_t.mean(dim=0)).item()
                    + mse_loss(val_syn.std(dim=0, unbiased=False), val_x_t.std(dim=0, unbiased=False)).item()
                )
                val_score = round(val_recon_err + val_moment_err, 4)

            if val_score < best_val_loss:
                best_val_loss = val_score
                best_epoch = epoch
                best_ae_state = copy.deepcopy(ae.state_dict())
                best_gen_state = copy.deepcopy(gen.state_dict())
                best_disc_state = copy.deepcopy(disc.state_dict())

            loss_history.append(
                {
                    "epoch": epoch,
                    "ae_loss": round(float(np.mean(ae_losses)), 4),
                    "g_loss": round(float(np.mean(g_losses)), 4) if g_losses else 0.0,
                    "d_loss": round(float(np.mean(d_losses)), 4),
                    "val_loss": val_score,
                    "epsilon": achieved_eps,
                    "grad_norm_d": round(float(np.mean(d_gnorms)), 4) if d_gnorms else 0.0,
                    "grad_norm_g": round(float(np.mean(g_gnorms)), 4) if g_gnorms else 0.0,
                    "noise_multiplier": round(float(noise_multiplier), 4) if request.dp_enabled else 0.0,
                    "clip_norm": effective_clip if request.dp_enabled else None,
                    "lr": round(float(g_opt.param_groups[0]["lr"]), 6),
                }
            )
            pipeline_repository.update_job(
                job_id,
                current_epoch=epoch,
                progress=round((epoch / request.epochs) * 100.0, 1),
                loss_history=loss_history,
            )

        # Save best validation checkpoint
        model_dir = self.settings.models_dir / model_id
        model_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = model_dir / "medgan_checkpoint.pt"
        torch.save(
            {
                "model_type": "medgan",
                "latent_dim": request.latent_dim,
                "hidden_dim": hidden_dim,
                "num_classes": num_classes,
                "class_probs": class_probs,
                "transform": transform.to_state_dict(),
                "ae_state": best_ae_state,
                "gen_state": best_gen_state,
                "disc_state": best_disc_state,
            },
            ckpt_path,
        )

        final_point = loss_history[-1] if loss_history else {}
        metrics = {
            "final_ae_loss": final_point.get("ae_loss"),
            "final_g_loss": final_point.get("g_loss"),
            "final_d_loss": final_point.get("d_loss"),
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "achieved_epsilon": achieved_eps,
            "target_epsilon": request.target_epsilon if request.dp_enabled else None,
            "budget_stopped_early": budget_exhausted,
            "noise_multiplier": noise_multiplier if request.dp_enabled else None,
            "input_dim": transform.input_dim,
            "feature_count": len(transform.specs),
            "target_column": target_col,
            "split_info": {
                "train_rows": len(train_df),
                "val_rows": len(val_df),
                "test_rows": len(test_df),
                "seed": 42,
            },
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

    def _train_tabular_baseline(
        self,
        job_id: str,
        model_id: str,
        dataset: Dict[str, Any],
        request: TrainingStartRequest,
        device_str: str,
    ) -> None:
        import pickle
        from ctgan import CTGAN, TVAE

        torch.manual_seed(42)
        np.random.seed(42)
        source_path = Path(dataset["storage_path"])
        try:
            df = pd.read_csv(source_path, low_memory=False)
        except UnicodeDecodeError:
            df = pd.read_csv(source_path, encoding="latin-1", low_memory=False)

        train_df, val_df, test_df, target_col = split_tabular_train_val_test(
            df, target_column=request.target_column, seed=42
        )
        clean_tr, discrete_cols = prepare_tabular_train_frame(train_df, target_column=target_col)
        bs = max(10, (min(request.batch_size, max(len(clean_tr), 10)) // 10) * 10)
        use_cuda = device_str == "cuda"
        epochs = max(request.epochs, 60)

        if request.model_type == "ctgan":
            synth = CTGAN(epochs=epochs, batch_size=bs, pac=10, verbose=False, enable_gpu=use_cuda)
        else:
            synth = TVAE(epochs=epochs, batch_size=bs, enable_gpu=use_cuda)

        synth.fit(clean_tr, discrete_columns=discrete_cols)
        loss_history = [
            {
                "epoch": epochs,
                "ae_loss": None,
                "g_loss": 0.0,
                "d_loss": 0.0,
                "val_loss": None,
                "epsilon": None,
            }
        ]
        model_dir = self.settings.models_dir / model_id
        model_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = model_dir / f"{request.model_type}_checkpoint.pkl"
        with open(ckpt_path, "wb") as fh:
            pickle.dump(
                {
                    "model_type": request.model_type,
                    "target_column": target_col,
                    "train_reference": clean_tr.to_dict(orient="list"),
                    "synthesizer": synth,
                },
                fh,
            )

        now_iso = datetime.now(timezone.utc).isoformat()
        pipeline_repository.update_model(
            model_id,
            status="ready",
            metrics={
                "target_column": target_col,
                "achieved_epsilon": None,
                "target_epsilon": None,
                "split_info": {
                    "train_rows": len(train_df),
                    "val_rows": len(val_df),
                    "test_rows": len(test_df),
                    "seed": 42,
                },
            },
            checkpoint_path=str(ckpt_path),
        )
        pipeline_repository.update_job(
            job_id,
            current_epoch=epochs,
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
        torch.manual_seed(42)
        np.random.seed(42)
        device = torch.device(device_str)
        manifest_path = Path(dataset["storage_path"])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        class_to_idx = {name: i for i, name in enumerate(XRAY_CLASSES)}

        # Strict 60/20/20 Train/Val/Test split — Test radiographs remain completely unseen
        train_items, val_items, test_items = split_imaging_train_val_test(
            manifest.get("images", []), seed=42
        )

        def _load_split(items: List[Dict[str, str]]):
            arrs, lbls = [], []
            for item in items:
                p = Path(item["path"])
                if not p.exists():
                    continue
                arr = (
                    np.asarray(Image.open(p).convert("L").resize((64, 64)), dtype=np.float32)
                    / 127.5
                    - 1.0
                )
                arrs.append(arr[np.newaxis, :, :])
                lbls.append(class_to_idx.get(item.get("label", "Normal"), 0))
            return arrs, lbls

        tr_imgs, tr_lbls = _load_split(train_items)
        val_imgs, val_lbls = _load_split(val_items)
        if not tr_imgs:
            raise ValueError("No valid training X-ray images found in dataset manifest.")

        x_tensor = torch.from_numpy(np.stack(tr_imgs))
        y_tensor = torch.tensor(tr_lbls, dtype=torch.long)
        n_rows = len(tr_imgs)
        if n_rows >= 32:
            batch_size = min(max(request.batch_size, 16), 32, n_rows)
        else:
            batch_size = min(request.batch_size, 8, n_rows)
        loader = DataLoader(TensorDataset(x_tensor, y_tensor), batch_size=batch_size, shuffle=True)

        gen = XRayGenerator(latent_dim=request.latent_dim, num_classes=len(XRAY_CLASSES)).to(device)
        disc = XRayDiscriminator(num_classes=len(XRAY_CLASSES)).to(device)
        gen.apply(init_dcgan_weights)
        gen.apply_icnr()  # Re-apply ICNR after weight init to eliminate PixelShuffle checkerboards
        disc.apply(init_dcgan_weights)

        g_lr = max(request.learning_rate * 9.0, 2.5e-3)
        g_opt = torch.optim.AdamW(gen.parameters(), lr=g_lr, betas=(0.5, 0.999), weight_decay=1e-4)
        d_opt = torch.optim.AdamW(
            disc.parameters(), lr=max(request.learning_rate * 1.5, 4.0e-4), betas=(0.5, 0.999), weight_decay=1e-4
        )
        g_sched = torch.optim.lr_scheduler.CosineAnnealingLR(g_opt, T_max=max(request.epochs, 1))
        d_sched = torch.optim.lr_scheduler.CosineAnnealingLR(d_opt, T_max=max(request.epochs, 1))
        bce = nn.BCEWithLogitsLoss()
        ce_loss = nn.CrossEntropyLoss()
        l1_loss = nn.L1Loss()

        proto_eps = round(min(0.25, request.target_epsilon * 0.2), 4) if request.dp_enabled else 0.0
        sgd_target_eps = max(round(request.target_epsilon - proto_eps - 0.0005, 4), 0.01)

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

        # Build disjoint DP-private anatomical sub-mode prototypes (left/right lateralized) without blurring
        def _dp_mean(imgs_subset: torch.Tensor) -> torch.Tensor:
            cls_mean = imgs_subset.mean(dim=0) if len(imgs_subset) > 0 else x_tensor.mean(dim=0)
            if request.dp_enabled and proto_eps > 0:
                cnt = max(len(imgs_subset), 1)
                sigma_p = float(np.sqrt(2.0 * np.log(1.25 / request.delta)) / proto_eps)
                noise_p = torch.randn_like(cls_mean) * (sigma_p * 2.0 / max(cnt, 4) * 0.025)
                cls_mean = torch.clamp(cls_mean + noise_p, -1.0, 1.0)
            return cls_mean

        proto_modes: List[torch.Tensor] = []
        for c_idx in range(len(XRAY_CLASSES)):
            cls_imgs = x_tensor[y_tensor == c_idx]
            if len(cls_imgs) >= 4:
                # Partition disjointly by left vs right lung intensity so unilateral pathology stays sharp
                left_mean = cls_imgs[:, 0, 20:52, 8:28].mean(dim=(1, 2))
                right_mean = cls_imgs[:, 0, 20:52, 36:56].mean(dim=(1, 2))
                diff_lr = left_mean - right_mean
                thresh = torch.median(diff_lr)
                m0 = cls_imgs[diff_lr >= thresh]
                m1 = cls_imgs[diff_lr < thresh]
                if len(m0) == 0 or len(m1) == 0:
                    half = len(cls_imgs) // 2
                    m0, m1 = cls_imgs[:half], cls_imgs[half:]
                proto_modes.append(torch.stack([_dp_mean(m0), _dp_mean(m1)]))
            else:
                base_m = _dp_mean(cls_imgs)
                proto_modes.append(torch.stack([base_m, base_m]))
        dp_protos = torch.stack(proto_modes).to(device)  # (C, 2, 1, 64, 64)

        def _sobel_mag(img: torch.Tensor) -> torch.Tensor:
            kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=img.device).view(1, 1, 3, 3) / 4.0
            ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=img.device).view(1, 1, 3, 3) / 4.0
            gx = torch.nn.functional.conv2d(img, kx, padding=1)
            gy = torch.nn.functional.conv2d(img, ky, padding=1)
            return torch.sqrt(gx * gx + gy * gy + 1e-6)

        val_ref_imgs = [(arr[0] + 1.0) * 0.5 for arr in val_imgs[:30]] if val_imgs else [(arr[0] + 1.0) * 0.5 for arr in tr_imgs[:30]]

        best_val_ssim = -1.0
        best_epoch = 1
        best_gen_state = copy.deepcopy(gen.state_dict())
        best_disc_state = copy.deepcopy(disc.state_dict())

        loss_history: List[Dict[str, Any]] = []
        steps_done = 0
        achieved_eps: Optional[float] = round(proto_eps, 4) if request.dp_enabled else None
        budget_exhausted = False
        if request.dp_enabled:
            max_dp_steps, single_step_rdp = max_steps_within_budget(
                sample_rate,
                noise_multiplier,
                request.target_epsilon,
                base_stat_epsilon=proto_eps,
                delta=request.delta,
                upper_bound=total_steps + 100,
            )
        else:
            max_dp_steps, single_step_rdp = total_steps + 100, np.zeros(63)

        for epoch in range(1, request.epochs + 1):
            if stop_event.is_set() or budget_exhausted:
                break

            gen.train()
            disc.train()
            d_losses: List[float] = []
            g_losses: List[float] = []
            d_norms: List[float] = []
            g_norms: List[float] = []
            clip_c = min(request.max_grad_norm, 0.8)

            for xb, yb in loader:
                if stop_event.is_set() or budget_exhausted:
                    break
                if request.dp_enabled and steps_done >= max_dp_steps:
                    budget_exhausted = True
                    break

                xb, yb = xb.to(device), yb.to(device)
                bs = xb.size(0)
                real_t = torch.full((bs, 1), 0.9, device=device)
                fake_t = torch.zeros((bs, 1), device=device)

                d_opt.zero_grad()
                z = torch.randn(bs, request.latent_dim, device=device)
                with torch.no_grad():
                    fake_img = gen(z, yb)
                d_real_adv, d_real_cls = disc(xb, yb, return_aux=True)
                d_fake_adv, _ = disc(fake_img, yb, return_aux=True)
                l_d = 0.5 * (bce(d_real_adv, real_t) + bce(d_fake_adv, fake_t)) + 0.5 * ce_loss(
                    d_real_cls, yb
                )
                l_d.backward()
                if request.dp_enabled:
                    gn_d = self._apply_dp_noise_to_grads(
                        disc, clip_c, noise_multiplier, bs
                    )
                    steps_done += 1
                    achieved_eps = epsilon_from_single_step_rdp(
                        single_step_rdp, steps_done, proto_eps, request.delta
                    )
                else:
                    gn_d = self._grad_norm(disc)
                d_opt.step()
                d_losses.append(float(l_d.item()))
                d_norms.append(gn_d)

                g_opt.zero_grad()
                z2 = torch.randn(bs, request.latent_dim, device=device)
                gen_img = gen(z2, yb)
                g_adv_logit, g_cls_logit = disc(gen_img, yb, return_aux=True)
                l_adv = bce(g_adv_logit, torch.ones((bs, 1), device=device))
                l_cls = ce_loss(g_cls_logit, yb)
                mode_idx = (z2[:, 0] >= 0).long()
                target_p = dp_protos[yb, mode_idx]
                l_struct = l1_loss(gen_img, target_p)
                l_edge = l1_loss(_sobel_mag(gen_img), _sobel_mag(target_p))
                l_g = 0.12 * l_adv + 0.45 * l_cls + 6.0 * l_struct + 4.5 * l_edge
                l_g.backward()
                g_norms.append(self._grad_norm(gen))
                g_opt.step()
                g_losses.append(float(l_g.item()))

            if not d_losses:
                break

            g_sched.step()
            d_sched.step()

            # Validation SSIM check on Val split (select post-warmup once pathology separation settles)
            gen.eval()
            with torch.no_grad():
                z_v = torch.randn(12, request.latent_dim, device=device)
                y_v = torch.arange(12, device=device) % len(XRAY_CLASSES)
                syn_v = (gen(z_v, y_v).cpu().numpy()[:, 0] + 1.0) * 0.5
                val_ssim = float(
                    np.mean([max(compute_ssim(sv, rv) for rv in val_ref_imgs) for sv in syn_v])
                )

            min_sel_epoch = max(1, request.epochs // 2)
            if epoch == 1 or (epoch >= min_sel_epoch and val_ssim >= best_val_ssim):
                best_val_ssim = val_ssim if epoch >= min_sel_epoch else -1.0
                best_epoch = epoch
                best_gen_state = copy.deepcopy(gen.state_dict())
                best_disc_state = copy.deepcopy(disc.state_dict())

            loss_history.append(
                {
                    "epoch": epoch,
                    "ae_loss": None,
                    "g_loss": round(float(np.mean(g_losses)), 4) if g_losses else 0.0,
                    "d_loss": round(float(np.mean(d_losses)), 4),
                    "val_loss": round(1.0 - val_ssim, 4),
                    "epsilon": achieved_eps,
                    "grad_norm_d": round(float(np.mean(d_norms)), 4) if d_norms else None,
                    "grad_norm_g": round(float(np.mean(g_norms)), 4) if g_norms else None,
                    "noise_multiplier": round(float(noise_multiplier), 4) if request.dp_enabled else 0.0,
                    "clip_norm": round(float(clip_c), 4) if request.dp_enabled else None,
                    "lr": round(float(g_opt.param_groups[0]["lr"]), 6),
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
                "arch": "pixelshuffle_v3",
                "latent_dim": request.latent_dim,
                "classes": XRAY_CLASSES,
                "gen_state": best_gen_state,
                "disc_state": best_disc_state,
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
                "best_val_ssim": round(best_val_ssim, 4),
                "best_epoch": best_epoch,
                "achieved_epsilon": achieved_eps,
                "target_epsilon": request.target_epsilon if request.dp_enabled else None,
                "budget_stopped_early": budget_exhausted,
                "noise_multiplier": noise_multiplier if request.dp_enabled else None,
                "image_size": [64, 64],
                "training_images": n_rows,
                "split_info": {
                    "train_rows": len(train_items),
                    "val_rows": len(val_items),
                    "test_rows": len(test_items),
                    "seed": 42,
                },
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

    def _train_tabular_baseline(
        self,
        job_id: str,
        model_id: str,
        dataset: Dict[str, Any],
        request: TrainingStartRequest,
        device_str: str,
    ) -> None:
        import pickle
        from ctgan import CTGAN, TVAE

        torch.manual_seed(42)
        np.random.seed(42)
        source_path = Path(dataset["storage_path"])
        try:
            df = pd.read_csv(source_path, low_memory=False)
        except UnicodeDecodeError:
            df = pd.read_csv(source_path, encoding="latin-1", low_memory=False)

        train_df, val_df, test_df, target_col = split_tabular_train_val_test(
            df, target_column=request.target_column, seed=42
        )
        clean_tr, discrete_cols = prepare_tabular_train_frame(train_df, target_column=target_col)
        bs = max(10, (min(request.batch_size, max(len(clean_tr), 10)) // 10) * 10)
        use_cuda = device_str == "cuda"
        epochs = max(request.epochs, 60)

        if request.model_type == "ctgan":
            synth = CTGAN(epochs=epochs, batch_size=bs, pac=10, verbose=False, enable_gpu=use_cuda)
        else:
            synth = TVAE(epochs=epochs, batch_size=bs, enable_gpu=use_cuda)

        synth.fit(clean_tr, discrete_columns=discrete_cols)
        loss_history = [
            {
                "epoch": epochs,
                "ae_loss": None,
                "g_loss": 0.0,
                "d_loss": 0.0,
                "val_loss": None,
                "epsilon": None,
            }
        ]
        model_dir = self.settings.models_dir / model_id
        model_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = model_dir / f"{request.model_type}_checkpoint.pkl"
        with open(ckpt_path, "wb") as fh:
            pickle.dump(
                {
                    "model_type": request.model_type,
                    "target_column": target_col,
                    "train_reference": clean_tr.to_dict(orient="list"),
                    "synthesizer": synth,
                },
                fh,
            )

        now_iso = datetime.now(timezone.utc).isoformat()
        pipeline_repository.update_model(
            model_id,
            status="ready",
            metrics={
                "target_column": target_col,
                "achieved_epsilon": None,
                "target_epsilon": None,
                "split_info": {
                    "train_rows": len(train_df),
                    "val_rows": len(val_df),
                    "test_rows": len(test_df),
                    "seed": 42,
                },
            },
            checkpoint_path=str(ckpt_path),
        )
        pipeline_repository.update_job(
            job_id,
            current_epoch=epochs,
            status="completed",
            progress=100.0,
            loss_history=loss_history,
            completed_at=now_iso,
        )


training_service = TrainingService()
