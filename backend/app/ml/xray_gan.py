from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from PIL import Image
from scipy.linalg import sqrtm
from scipy.ndimage import gaussian_filter
import torch
import torch.nn as nn

XRAY_CLASSES = ["Normal", "Pneumonia", "Effusion"]


def init_dcgan_weights(module: nn.Module) -> None:
    """Standard DCGAN normal weight initialization."""
    classname = module.__class__.__name__
    if "Conv" in classname:
        nn.init.normal_(module.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname or "GroupNorm" in classname:
        nn.init.normal_(module.weight.data, 1.0, 0.02)
        if module.bias is not None:
            nn.init.constant_(module.bias.data, 0)


class XRayGenerator(nn.Module):
    """Conditional PixelShuffle+ReplicateConv generator synthesizing crisp 64x64 chest radiographs."""

    def __init__(self, latent_dim: int = 64, num_classes: int = 3):
        super().__init__()
        self.label_emb = nn.Embedding(num_classes, 32)
        in_dim = latent_dim + 32
        self.fc = nn.Sequential(
            nn.Linear(in_dim, 256 * 4 * 4),
            nn.ReLU(True),
        )

        def _up_block(in_c: int, out_c: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_c, out_c * 4, 3, padding=1, padding_mode="replicate", bias=False),
                nn.PixelShuffle(2),
                nn.BatchNorm2d(out_c),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(out_c, out_c, 3, padding=1, padding_mode="replicate", bias=False),
                nn.BatchNorm2d(out_c),
                nn.LeakyReLU(0.1, inplace=True),
            )

        self.up = nn.Sequential(
            _up_block(256, 128),
            _up_block(128, 64),
            _up_block(64, 32),
            _up_block(32, 16),
            nn.Conv2d(16, 1, 3, padding=1, padding_mode="replicate", bias=False),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        emb = self.label_emb(labels)
        x = torch.cat([z, emb], dim=1)
        feat = self.fc(x).view(-1, 256, 4, 4)
        return self.up(feat)


class LegacyXRayGenerator(nn.Module):
    """Backwards-compatible loader for earlier Upsample+Conv checkpoints."""

    def __init__(self, latent_dim: int = 64, num_classes: int = 3):
        super().__init__()
        self.label_emb = nn.Embedding(num_classes, 24)
        self.fc = nn.Sequential(nn.Linear(latent_dim + 24, 256 * 4 * 4), nn.ReLU(True))
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bicubic", align_corners=False),
            nn.Conv2d(256, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode="bicubic", align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode="bicubic", align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode="bicubic", align_corners=False),
            nn.Conv2d(32, 1, 3, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z, self.label_emb(labels)], dim=1)
        return self.up(self.fc(x).view(-1, 256, 4, 4))


class XRayDiscriminator(nn.Module):
    """Conditional Discriminator for 64x64 chest radiographs (GroupNorm for DP-SGD stability)."""

    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.label_emb = nn.Embedding(num_classes, 64 * 64)
        self.net = nn.Sequential(
            nn.Conv2d(2, 32, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, 4, 2, 1, bias=False),
            nn.GroupNorm(8, 64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.GroupNorm(8, 128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.GroupNorm(8, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 1, 4, 1, 0, bias=False),
        )

    def forward(self, img: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cond = self.label_emb(labels).view(-1, 1, 64, 64)
        x = torch.cat([img, cond], dim=1)
        return self.net(x).view(-1, 1)


def compute_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compute Wang et al. SSIM between two [0, 1] grayscale images."""
    a = img1.astype(np.float64)
    b = img2.astype(np.float64)
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    mu1 = gaussian_filter(a, sigma=1.5)
    mu2 = gaussian_filter(b, sigma=1.5)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = gaussian_filter(a * a, sigma=1.5) - mu1_sq
    sigma2_sq = gaussian_filter(b * b, sigma=1.5) - mu2_sq
    sigma12 = gaussian_filter(a * b, sigma=1.5) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / np.maximum(den, 1e-12)
    return float(np.clip(np.mean(ssim_map), -1.0, 1.0))


def _extract_image_features(images: np.ndarray) -> np.ndarray:
    """Extract deterministic multi-scale spatial + gradient descriptors (N, D) for FID."""
    feats: List[np.ndarray] = []
    for img in images:
        small = (
            np.array(
                Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((8, 8))
            )
            .astype(np.float64)
            .ravel()
            / 255.0
        )
        gx = np.abs(np.diff(img, axis=1, prepend=img[:, :1]))
        gy = np.abs(np.diff(img, axis=0, prepend=img[:1, :]))
        gmag = np.sqrt(gx ** 2 + gy ** 2)
        g_small = (
            np.array(
                Image.fromarray((np.clip(gmag, 0, 1) * 255).astype(np.uint8)).resize((8, 8))
            )
            .astype(np.float64)
            .ravel()
            / 255.0
        )
        feats.append(np.concatenate([small, g_small]))
    return np.vstack(feats)


def compute_fid(real_imgs: np.ndarray, syn_imgs: np.ndarray) -> float:
    """Compute Frechet Distance between real and synthetic image feature distributions."""
    if len(real_imgs) < 2 or len(syn_imgs) < 2:
        return 0.0

    f1 = _extract_image_features(real_imgs)
    f2 = _extract_image_features(syn_imgs)

    mu1, mu2 = np.mean(f1, axis=0), np.mean(f2, axis=0)
    sigma1 = np.cov(f1, rowvar=False) + np.eye(f1.shape[1]) * 1e-4
    sigma2 = np.cov(f2, rowvar=False) + np.eye(f2.shape[1]) * 1e-4

    diff = mu1 - mu2
    covmean = sqrtm(sigma1 @ sigma2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = float(diff @ diff + np.trace(sigma1 + sigma2 - 2.0 * covmean))
    return round(max(fid, 0.0), 4)


def generate_sample_chest_xray_images(
    output_dir: Path, count_per_class: int = 30, seed: int = 42
) -> Tuple[List[Dict[str, str]], int]:
    """Create a structured 64x64 chest X-ray benchmark cohort across Normal/Pneumonia/Effusion."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[-1:1:64j, -1:1:64j]

    records: List[Dict[str, str]] = []
    total_bytes = 0

    for label in XRAY_CLASSES:
        for i in range(count_per_class):
            canvas = np.full((64, 64), 0.14, dtype=np.float32)

            torso = ((xx / 0.88) ** 2 + ((yy - 0.08) / 0.92) ** 2) < 1.0
            canvas[torso] += 0.28

            shift_x = float(rng.normal(0.0, 0.02))
            left_lung = (((xx + 0.34 + shift_x) / 0.27) ** 2 + ((yy + 0.02) / 0.56) ** 2) < 1.0
            right_lung = (((xx - 0.34 + shift_x) / 0.27) ** 2 + ((yy + 0.02) / 0.56) ** 2) < 1.0
            canvas[left_lung | right_lung] -= 0.22

            spine = np.abs(xx - shift_x) < 0.09
            heart = (((xx - 0.11) / 0.20) ** 2 + ((yy - 0.24) / 0.24) ** 2) < 1.0
            canvas[spine] += 0.32
            canvas[heart] += 0.26

            ribs = 0.05 * np.sin((yy + 0.6) * 18.0) * torso.astype(np.float32)
            canvas += ribs

            if label == "Pneumonia":
                # Distinct lobar infiltrate opacity inside lung field
                cx = float(rng.choice([-0.34, 0.34]) + rng.normal(0, 0.04))
                cy = float(rng.uniform(-0.15, 0.15))
                infiltrate = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / 0.065))
                canvas += 0.45 * infiltrate.astype(np.float32)
            elif label == "Effusion":
                # Distinct costophrenic angle blunting / fluid meniscus at lung base
                side = float(rng.choice([-1.0, 1.0]))
                meniscus = (yy > (0.24 + 0.10 * side * xx)) & (
                    left_lung if side < 0 else right_lung
                )
                canvas[meniscus] += 0.48

            canvas = gaussian_filter(canvas, sigma=0.85)
            canvas += rng.normal(0.0, 0.015, size=(64, 64)).astype(np.float32)
            canvas = np.clip(canvas, 0.0, 1.0)

            fname = f"{label.lower()}_{i+1:03d}.png"
            fpath = output_dir / fname
            Image.fromarray((canvas * 255).astype(np.uint8), mode="L").save(fpath)
            total_bytes += fpath.stat().st_size
            records.append({"filename": fname, "label": label, "path": str(fpath)})

    return records, total_bytes
