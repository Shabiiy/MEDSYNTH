import math
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from PIL import Image
from scipy.linalg import sqrtm
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist
import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm

XRAY_CLASSES = ["Normal", "Pneumonia", "Effusion"]

NN_SSIM_DEFINITION = (
    "NN-SSIM computes the mean structural similarity between each synthetic image and its "
    "nearest real training neighbor: (1/M) * sum_i max_j SSIM(syn_i, real_train_j)."
)
SMALL_SAMPLE_FID_LIMITATION = (
    "FID proxy uses 128-dim multi-scale grayscale + gradient descriptors (not ImageNet Inception-v3). "
    "On small sample counts (N < 500), empirical covariance estimates carry finite-sample bias."
)


def icnr_init(tensor: torch.Tensor, scale: int = 2, initializer=nn.init.kaiming_normal_) -> None:
    """ICNR initialization (Aitken et al., 2017) to prevent PixelShuffle checkerboard artifacts."""
    ni, nf, h, w = tensor.shape
    ni2 = int(ni / (scale ** 2))
    k = initializer(torch.zeros([ni2, nf, h, w]))
    k = k.contiguous().view(ni2, nf, -1)
    k = k.repeat(1, 1, scale ** 2)
    k = k.contiguous().view([ni2, nf, h, w, scale ** 2]).permute(0, 4, 1, 2, 3)
    k = k.contiguous().view([ni, nf, h, w])
    with torch.no_grad():
        tensor.copy_(k)


def init_dcgan_weights(module: nn.Module) -> None:
    """Standard DCGAN initialization paired with ICNR on PixelShuffle expansion convs."""
    classname = module.__class__.__name__
    if "Conv" in classname:
        weight = getattr(module, "weight_orig", getattr(module, "weight", None))
        if weight is not None:
            nn.init.normal_(weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname or "GroupNorm" in classname:
        nn.init.normal_(module.weight.data, 1.0, 0.02)
        if module.bias is not None:
            nn.init.constant_(module.bias.data, 0)


class XRayGenerator(nn.Module):
    """Conditional PixelShuffle+ReplicateConv generator with ICNR init (no checkerboard artifacts)."""

    def __init__(self, latent_dim: int = 64, num_classes: int = 3):
        super().__init__()
        self.label_emb = nn.Embedding(num_classes, 32)
        in_dim = latent_dim + 32
        self.fc = nn.Sequential(
            nn.Linear(in_dim, 256 * 4 * 4),
            nn.ReLU(True),
        )

        def _up_block(in_c: int, out_c: int) -> nn.Sequential:
            conv_up = nn.Conv2d(in_c, out_c * 4, 3, padding=1, padding_mode="replicate", bias=False)
            icnr_init(conv_up.weight, scale=2)
            return nn.Sequential(
                conv_up,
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

    def apply_icnr(self) -> None:
        for seq in self.up:
            if isinstance(seq, nn.Sequential) and len(seq) > 0 and isinstance(seq[0], nn.Conv2d):
                icnr_init(seq[0].weight, scale=2)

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
    """Spectral-Norm Projection + Auxiliary-Classifier Conditional Discriminator."""

    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.backbone = nn.Sequential(
            spectral_norm(nn.Conv2d(1, 32, 4, 2, 1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(32, 64, 4, 2, 1, bias=False)),
            nn.GroupNorm(8, 64),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(64, 128, 4, 2, 1, bias=False)),
            nn.GroupNorm(8, 128),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(128, 256, 4, 2, 1, bias=False)),
            nn.GroupNorm(8, 256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.adv_head = spectral_norm(nn.Linear(256, 1))
        self.proj_emb = spectral_norm(nn.Embedding(num_classes, 256))
        self.aux_head = nn.Linear(256, num_classes)

    def forward(
        self, img: torch.Tensor, labels: torch.Tensor, return_aux: bool = False
    ):
        feat = self.backbone(img).mean(dim=(2, 3))  # Global Sum/Mean Pool -> (B, 256)
        adv_logit = self.adv_head(feat) + torch.sum(feat * self.proj_emb(labels), dim=1, keepdim=True)
        if return_aux:
            return adv_logit, self.aux_head(feat)
        return adv_logit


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

    sigma1_sq = np.maximum(gaussian_filter(a * a, sigma=1.5) - mu1_sq, 0.0)
    sigma2_sq = np.maximum(gaussian_filter(b * b, sigma=1.5) - mu2_sq, 0.0)
    sigma12 = gaussian_filter(a * b, sigma=1.5) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / np.maximum(den, 1e-12)
    return float(np.clip(np.mean(ssim_map), -1.0, 1.0))


def compute_ms_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """Multi-scale structural similarity across 64x64, 32x32, and 16x16 scales."""
    scores = []
    p1 = Image.fromarray((np.clip(img1, 0, 1) * 255).astype(np.uint8))
    p2 = Image.fromarray((np.clip(img2, 0, 1) * 255).astype(np.uint8))
    for sz in (64, 32, 16):
        a = np.asarray(p1.resize((sz, sz)), dtype=np.float64) / 255.0
        b = np.asarray(p2.resize((sz, sz)), dtype=np.float64) / 255.0
        scores.append(compute_ssim(a, b))
    return float(np.mean(scores))


def compute_intraclass_ms_ssim(
    syn_imgs: np.ndarray, syn_labels: np.ndarray, classes: List[str]
) -> Dict[str, object]:
    """Measure intra-class diversity via MS-SSIM across synthetic pairs (<0.98 indicates no collapse)."""
    per_class: Dict[str, float] = {}
    all_vals: List[float] = []
    for c_idx, cls_name in enumerate(classes):
        sub = syn_imgs[syn_labels == c_idx][:12]
        if len(sub) < 2:
            continue
        pair_vals = []
        for i in range(len(sub)):
            for j in range(i + 1, min(len(sub), i + 5)):
                pair_vals.append(compute_ms_ssim(sub[i], sub[j]))
        if pair_vals:
            m = round(float(np.mean(pair_vals)), 4)
            per_class[cls_name] = m
            all_vals.append(m)
    mean_intra = round(float(np.mean(all_vals)), 4) if all_vals else 0.0
    collapse_flag = bool(mean_intra > 0.98)
    return {
        "mean_intraclass_ms_ssim": mean_intra,
        "per_class": per_class,
        "mode_collapse_detected": collapse_flag,
        "status": "Mode Collapse Risk" if collapse_flag else "Healthy Diversity",
    }


def _extract_image_features(images: np.ndarray) -> np.ndarray:
    """Extract deterministic 128-dim multi-scale spatial + gradient descriptors (N, D)."""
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


def compute_precision_recall_manifold(
    real_imgs: np.ndarray, syn_imgs: np.ndarray, k: int = 3
) -> Dict[str, float]:
    """Improved Precision & Recall for generative models (Kynkäänniemi et al., 2019) in feature space."""
    if len(real_imgs) < 4 or len(syn_imgs) < 4:
        return {"generative_precision": 0.0, "generative_recall": 0.0}
    f_r = _extract_image_features(real_imgs[:200])
    f_s = _extract_image_features(syn_imgs[:200])
    k_eff = max(1, min(k, len(f_r) - 1, len(f_s) - 1))

    d_rr = np.sort(cdist(f_r, f_r, metric="euclidean"), axis=1)[:, k_eff]
    d_ss = np.sort(cdist(f_s, f_s, metric="euclidean"), axis=1)[:, k_eff]
    d_sr = cdist(f_s, f_r, metric="euclidean")
    d_rs = cdist(f_r, f_s, metric="euclidean")

    # Precision: fraction of synthetic samples inside any k-NN ball of real manifold
    prec = float(np.mean(np.any(d_sr <= d_rr[None, :], axis=1)))
    # Recall: fraction of real samples inside any k-NN ball of synthetic manifold
    rec = float(np.mean(np.any(d_rs <= d_ss[None, :], axis=1)))
    return {
        "generative_precision": round(prec, 4),
        "generative_recall": round(rec, 4),
    }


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
    output_dir: Path, count_per_class: int = 500, seed: int = 42
) -> Tuple[List[Dict[str, str]], int]:
    """Create a Simulated Phantom Chest X-Ray benchmark cohort across Normal/Pneumonia/Effusion."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[-1:1:64j, -1:1:64j]

    records: List[Dict[str, str]] = []
    total_bytes = 0

    for label in XRAY_CLASSES:
        for i in range(count_per_class):
            canvas = np.full((64, 64), float(rng.uniform(0.08, 0.12)), dtype=np.float32)

            sx = float(rng.normal(0.0, 0.025))
            sy = float(rng.normal(0.0, 0.020))
            torso_rx = float(rng.uniform(0.84, 0.90))
            torso = (((xx - sx) / torso_rx) ** 2 + ((yy - 0.06 - sy) / 0.92) ** 2) < 1.0
            canvas[torso] += float(rng.uniform(0.24, 0.29))

            # Clearer dark pulmonary fields with sharp mediastinal borders
            lung_w = float(rng.uniform(0.245, 0.275))
            left_lung = (((xx + 0.34 - sx) / lung_w) ** 2 + ((yy + 0.03 - sy) / 0.56) ** 2) < 1.0
            right_lung = (((xx - 0.34 - sx) / lung_w) ** 2 + ((yy + 0.03 - sy) / 0.56) ** 2) < 1.0
            lung_mask = left_lung | right_lung
            canvas[lung_mask] -= 0.25

            # Subtle branching vascular markings inside lung fields
            vascular = (
                0.035 * np.sin((xx - sx) * 26.0 + (yy - sy) * 14.0)
                + 0.025 * np.cos((yy - sy) * 22.0)
            ) * lung_mask.astype(np.float32)
            canvas += vascular

            # Crisper posterior/anterior rib cage arcs across thorax
            rib_arc_y = (yy - sy) + 0.14 * ((xx - sx) ** 2)
            ribs = 0.065 * np.power(np.maximum(np.sin((rib_arc_y + 0.55) * 21.0), 0.0), 1.6) * torso.astype(np.float32)
            canvas += ribs

            # Clavicles at upper thorax
            clav_left = (np.abs((yy + 0.48 - sy) - 0.18 * (xx + 0.15 - sx)) < 0.032) & (xx - sx < -0.06) & (xx - sx > -0.62)
            clav_right = (np.abs((yy + 0.48 - sy) + 0.18 * (xx - 0.15 - sx)) < 0.032) & (xx - sx > 0.06) & (xx - sx < 0.62)
            canvas[clav_left | clav_right] += 0.16

            # Central spine & dark tracheal air column + cardiac silhouette
            spine = np.abs(xx - sx) < 0.075
            trachea = (np.abs(xx - sx) < 0.032) & (yy - sy < -0.10)
            heart = (((xx - 0.11 - sx) / 0.19) ** 2 + ((yy - 0.22 - sy) / 0.23) ** 2) < 1.0
            diaphragm = (yy - sy > 0.56 - 0.14 * np.cos((xx - sx) * 2.5)) & torso
            canvas[spine] += 0.30
            canvas[trachea] -= 0.12
            canvas[heart] += 0.28
            canvas[diaphragm] += 0.18

            if label == "Pneumonia":
                cx = float(rng.choice([-0.34, 0.34]) + sx + rng.normal(0, 0.04))
                cy = float(rng.uniform(-0.14, 0.16) + sy)
                severity = float(rng.uniform(0.34, 0.52))
                spread = float(rng.uniform(0.038, 0.068))
                infiltrate = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / spread))
                bronchogram = 1.0 + 0.12 * np.sin((xx - cx) * 38.0)
                canvas += (severity * infiltrate * bronchogram).astype(np.float32)
            elif label == "Effusion":
                side = float(rng.choice([-1.0, 1.0]))
                level = float(rng.uniform(0.18, 0.27)) + sy
                severity = float(rng.uniform(0.38, 0.55))
                meniscus = (yy > (level + 0.11 * side * (xx - sx))) & (
                    left_lung if side < 0 else right_lung
                )
                canvas[meniscus] += severity

            canvas = gaussian_filter(canvas, sigma=0.45)
            canvas += rng.normal(0.0, 0.015, size=(64, 64)).astype(np.float32)
            canvas = np.clip(canvas, 0.0, 1.0)

            fname = f"{label.lower()}_{i+1:04d}.png"
            fpath = output_dir / fname
            Image.fromarray((canvas * 255).astype(np.uint8), mode="L").save(fpath)
            total_bytes += fpath.stat().st_size
            records.append({"filename": fname, "label": label, "path": str(fpath)})

    return records, total_bytes
