"""Reproducible 5-seed chest X-ray imaging evaluation benchmark with 300 held-out test images."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.db.database import init_db
from backend.app.ml.splits import split_imaging_train_val_test
from backend.app.ml.xray_classifier import evaluate_xray_multiseed
from backend.app.ml.xray_gan import (
    NN_SSIM_DEFINITION,
    SMALL_SAMPLE_FID_LIMITATION,
    XRAY_CLASSES,
    compute_fid,
    compute_intraclass_ms_ssim,
    compute_precision_recall_manifold,
    compute_ssim,
)
from backend.app.schemas.pipeline import GenerateCohortRequest, TrainingStartRequest
from backend.app.services.dataset_repository import dataset_repository
from backend.app.services.generation_service import generation_service
from backend.app.services.pipeline_repository import pipeline_repository
from backend.app.services.sample_dataset_service import sample_dataset_service
from backend.app.services.training_service import training_service


def _load_xy(items, class_to_idx):
    arrs, lbls = [], []
    for it in items:
        p = Path(it["path"])
        if p.exists():
            arrs.append(
                np.asarray(Image.open(p).convert("L").resize((64, 64)), dtype=np.float32) / 255.0
            )
            lbls.append(class_to_idx.get(it.get("label", "Normal"), 0))
    return np.stack(arrs), np.array(lbls, dtype=np.int64)


def main():
    init_db()
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "experiment_config.yaml").read_text(encoding="utf-8"))
    img_cfg = cfg["imaging"]
    seeds = [int(s) for s in img_cfg.get("seeds", [42, 7, 13, 21, 99])]
    # 500 per class -> 1500 total -> 900 Train / 300 Val / 300 Test (100 Test per class)
    count_per_class = 500

    ds = sample_dataset_service.seed_sample_imaging_dataset(count_per_class=count_per_class)
    ds_rec = dataset_repository.get_by_id(ds.id)
    real_manifest = json.loads(Path(ds_rec["storage_path"]).read_text(encoding="utf-8"))
    class_to_idx = {name: i for i, name in enumerate(XRAY_CLASSES)}
    train_items, val_items, test_items = split_imaging_train_val_test(
        real_manifest.get("images", []), seed=int(cfg.get("seed", 42))
    )
    X_tr, y_tr = _load_xy(train_items, class_to_idx)
    X_val, y_val = _load_xy(val_items, class_to_idx)
    X_te, y_te = _load_xy(test_items, class_to_idx)
    print(f"[Imaging Benchmark] Split: train={len(X_tr)}, val={len(X_val)}, test={len(X_te)} ({XRAY_CLASSES})")

    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    runs = [
        {"label": "XRay-DCGAN (No-DP)", "dp_enabled": False, "target_epsilon": 3.0},
        {"label": "XRay-DCGAN (DP <= 3.0)", "dp_enabled": True, "target_epsilon": 3.0},
    ]

    csv_rows = []
    summary_configs = []
    trtr_summary = None
    sample_grid_data = None

    for cfg_run in runs:
        print(f"Running {cfg_run['label']}...")
        job = training_service.start_training(
            TrainingStartRequest(
                dataset_id=ds.id,
                model_name=cfg_run["label"],
                model_type="xray_dcgan",
                epochs=12,
                batch_size=32,
                latent_dim=int(img_cfg["latent_dim"]),
                learning_rate=float(img_cfg["learning_rate"]),
                dp_enabled=cfg_run["dp_enabled"],
                target_epsilon=cfg_run["target_epsilon"],
                delta=float(img_cfg["delta"]),
                max_grad_norm=float(img_cfg["max_grad_norm"]),
            ),
            run_sync=True,
        )
        print(f"  Trained {cfg_run['label']} eps={job.loss_history[-1].epsilon if job.loss_history else None}")
        model = [m for m in training_service.list_models() if m.id == job.model_id][0]
        cohort = generation_service.generate_cohort(
            GenerateCohortRequest(model_id=model.id, sample_count=300)
        )
        cohort_rec = pipeline_repository.get_cohort(cohort.id)
        syn_manifest = json.loads(Path(cohort_rec["storage_path"]).read_text(encoding="utf-8"))
        X_syn, y_syn = _load_xy(syn_manifest.get("images", []), class_to_idx)

        ssim_vals = [
            max(compute_ssim(s_img, r_img) for r_img in X_val[:50])
            for s_img in X_syn[:50]
        ]
        ssim_mean = round(float(np.mean(ssim_vals)), 4)
        fid = compute_fid(X_val, X_syn)
        diversity = compute_intraclass_ms_ssim(X_syn, y_syn, XRAY_CLASSES)
        pr = compute_precision_recall_manifold(X_tr, X_syn)
        print(f"  Metrics: NN-SSIM={ssim_mean}, FID={fid}, MS-SSIM={diversity['mean_intraclass_ms_ssim']}, P/R={pr}")

        if trtr_summary is None:
            print("  Evaluating 5-seed TRTR...")
            trtr_summary = evaluate_xray_multiseed(
                X_tr, y_tr, X_val, y_val, X_te, y_te, seeds=seeds, epochs=20, num_classes=len(XRAY_CLASSES)
            )
            csv_rows.append(
                {
                    "config": cfg_run["label"],
                    "regime": "TRTR",
                    "achieved_epsilon": "No-DP" if not cfg_run["dp_enabled"] else str(model.metrics.get("achieved_epsilon")),
                    "acc_mean": trtr_summary["test_accuracy_mean"],
                    "acc_std": trtr_summary["test_accuracy_std"],
                    "acc_ci95_low": trtr_summary["test_accuracy_ci95"][0],
                    "acc_ci95_high": trtr_summary["test_accuracy_ci95"][1],
                    "auc_mean": trtr_summary["test_auc_mean"],
                    "auc_std": trtr_summary["test_auc_std"],
                    "nn_ssim": ssim_mean,
                    "fid": fid,
                    "intraclass_ms_ssim": diversity["mean_intraclass_ms_ssim"],
                    "gen_precision": pr["generative_precision"],
                    "gen_recall": pr["generative_recall"],
                }
            )

        print(f"  Evaluating 5-seed TSTR & Augmented for {cfg_run['label']}...")
        tstr_summary = evaluate_xray_multiseed(
            X_syn, y_syn, X_val, y_val, X_te, y_te, seeds=seeds, epochs=20, num_classes=len(XRAY_CLASSES)
        )
        aug_summary = evaluate_xray_multiseed(
            np.concatenate([X_tr, X_syn], axis=0),
            np.concatenate([y_tr, y_syn], axis=0),
            X_val,
            y_val,
            X_te,
            y_te,
            seeds=seeds,
            epochs=20,
            num_classes=len(XRAY_CLASSES),
        )

        eps_str = "No-DP" if not cfg_run["dp_enabled"] else str(model.metrics.get("achieved_epsilon"))
        for rname, rsum in [("TSTR", tstr_summary), ("Augmented", aug_summary)]:
            csv_rows.append(
                {
                    "config": cfg_run["label"],
                    "regime": rname,
                    "achieved_epsilon": eps_str,
                    "acc_mean": rsum["test_accuracy_mean"],
                    "acc_std": rsum["test_accuracy_std"],
                    "acc_ci95_low": rsum["test_accuracy_ci95"][0],
                    "acc_ci95_high": rsum["test_accuracy_ci95"][1],
                    "auc_mean": rsum["test_auc_mean"],
                    "auc_std": rsum["test_auc_std"],
                    "nn_ssim": ssim_mean,
                    "fid": fid,
                    "intraclass_ms_ssim": diversity["mean_intraclass_ms_ssim"],
                    "gen_precision": pr["generative_precision"],
                    "gen_recall": pr["generative_recall"],
                }
            )

        summary_configs.append(
            {
                "config": cfg_run["label"],
                "dp_enabled": cfg_run["dp_enabled"],
                "achieved_epsilon": model.metrics.get("achieved_epsilon"),
                "target_epsilon": cfg_run["target_epsilon"] if cfg_run["dp_enabled"] else None,
                "nn_ssim": ssim_mean,
                "fid": fid,
                "diversity": diversity,
                "manifold": pr,
                "trtr": trtr_summary,
                "tstr": tstr_summary,
                "augmented": aug_summary,
            }
        )
        if not cfg_run["dp_enabled"]:
            sample_grid_data = (X_tr, y_tr, X_syn, y_syn)

    csv_path = results_dir / "imaging_multiseed.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    summary_payload = {
        "source_benchmark": "Simulated Phantom Benchmark (Kaggle/NIH offline fallback)",
        "split_sizes": {"train": len(X_tr), "val": len(X_val), "test": len(X_te)},
        "seeds": seeds,
        "ssim_definition": NN_SSIM_DEFINITION,
        "fid_limitation": SMALL_SAMPLE_FID_LIMITATION,
        "configs": summary_configs,
    }
    (results_dir / "imaging_multiseed_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    # Bar plot with 95% CI error bars
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    labels = [f"{r['config'].replace('XRay-DCGAN ', '')}\n({r['regime']})" for r in csv_rows]
    means = [r["acc_mean"] * 100.0 for r in csv_rows]
    yerr_low = [(r["acc_mean"] - r["acc_ci95_low"]) * 100.0 for r in csv_rows]
    yerr_high = [(r["acc_ci95_high"] - r["acc_mean"]) * 100.0 for r in csv_rows]
    colors = ["#0f766e", "#2563eb", "#0284c7", "#7c3aed", "#9333ea"]
    bars = ax.bar(range(len(csv_rows)), means, yerr=[yerr_low, yerr_high], capsize=5, color=colors[: len(csv_rows)], alpha=0.88)
    ax.set_xticks(range(len(csv_rows)))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_ylim(0, 108)
    ax.set_title("5-Seed Chest X-Ray Benchmark (Simulated Phantom, N_test=300, 95% Bootstrap CI)")
    ax.grid(axis="y", alpha=0.25)
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 2.5, f"{m:.1f}%", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(results_dir / "imaging_multiseed.png", dpi=160)
    plt.close(fig)

    # Side-by-side class comparison grid (Real vs Synthetic Normal/Pneumonia/Effusion)
    if sample_grid_data is not None:
        xr, yr, xs, ys = sample_grid_data
        fig, axes = plt.subplots(2, 3, figsize=(7.5, 5.2))
        for c_idx, cname in enumerate(XRAY_CLASSES):
            r_idx = np.where(yr == c_idx)[0][0]
            s_idx = np.where(ys == c_idx)[0][0]
            axes[0, c_idx].imshow(xr[r_idx], cmap="gray", vmin=0, vmax=1)
            axes[0, c_idx].set_title(f"Real: {cname}", fontsize=9)
            axes[0, c_idx].axis("off")
            axes[1, c_idx].imshow(xs[s_idx], cmap="gray", vmin=0, vmax=1)
            axes[1, c_idx].set_title(f"Synthetic: {cname}", fontsize=9)
            axes[1, c_idx].axis("off")
        fig.suptitle("Conditional ICNR PixelShuffle DCGAN (Simulated Phantom Benchmark)", fontsize=10.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(results_dir / "xray_class_samples.png", dpi=160)
        plt.close(fig)

    print("Saved imaging_multiseed.csv, imaging_multiseed_summary.json, imaging_multiseed.png, and xray_class_samples.png")


if __name__ == "__main__":
    main()
