"""Unit tests covering privacy accounting bounds, zero-leakage splits, PIMA zero handling, and fidelity metrics."""
import json
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from backend.app.config import get_settings
from backend.app.ml.privacy import (
    calibrate_noise_multiplier,
    compute_dcr_mia_auc,
    compute_discriminator_mia_auc,
    compute_privacy_verdict,
    epsilon_from_single_step_rdp,
    max_steps_within_budget,
)
from backend.app.ml.splits import split_imaging_train_val_test, split_tabular_train_val_test
from backend.app.ml.xray_gan import compute_intraclass_ms_ssim, compute_ssim
from backend.app.schemas.dataset import PreprocessingRequest
from backend.app.services.dataset_repository import dataset_repository
from backend.app.services.evaluation_service import EvaluationService
from backend.app.services.inspection_service import inspection_service
from backend.app.services.preprocessing_service import preprocessing_service


def test_strict_dp_budget_never_exceeds_target():
    target_eps = 1.5
    delta = 1e-5
    sample_rate = 0.2
    total_steps = 40
    sigma = calibrate_noise_multiplier(target_eps, sample_rate, total_steps, delta)
    max_steps, rdp = max_steps_within_budget(
        sample_rate=sample_rate,
        noise_multiplier=sigma,
        target_epsilon=target_eps,
        base_stat_epsilon=0.0,
        delta=delta,
        upper_bound=total_steps + 20,
    )
    achieved = epsilon_from_single_step_rdp(rdp, max_steps, 0.0, delta)
    assert achieved <= target_eps
    verdict_ok = compute_privacy_verdict(True, achieved, target_eps, 0, 0.0)
    assert verdict_ok == "DP-Verified & Safe"

    verdict_exceeded = compute_privacy_verdict(True, target_eps + 0.0001, target_eps, 0, 0.0)
    assert "Exceeded" in verdict_exceeded or "Review" in verdict_exceeded


def test_mia_auc_bounds():
    rng = np.random.default_rng(42)
    train_mat = rng.normal(0.0, 1.0, size=(60, 6))
    test_mat = rng.normal(0.0, 1.0, size=(60, 6))
    syn_mat = rng.normal(0.0, 1.0, size=(60, 6))
    dcr_auc = compute_dcr_mia_auc(train_mat, test_mat, syn_mat)
    assert 0.0 <= dcr_auc <= 1.0
    disc_auc = compute_discriminator_mia_auc(rng.uniform(0.3, 0.7, 40), rng.uniform(0.3, 0.7, 40))
    assert 0.0 <= disc_auc <= 1.0


def test_zero_leakage_splits_have_disjoint_records():
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "patient_row": range(120),
            "glucose": rng.uniform(80, 160, size=120),
            "bmi": rng.uniform(20, 38, size=120),
            "diabetes": [i % 2 for i in range(120)],
        }
    )
    tr, va, te, target = split_tabular_train_val_test(df, target_column="diabetes", seed=42)
    assert target == "diabetes"
    assert len(tr) + len(va) + len(te) == len(df)
    assert set(tr["patient_row"]).isdisjoint(set(te["patient_row"]))
    assert set(tr["patient_row"]).isdisjoint(set(va["patient_row"]))
    assert set(va["patient_row"]).isdisjoint(set(te["patient_row"]))

    items = [{"path": f"img_{i}.png", "label": ["Normal", "Pneumonia", "Effusion"][i % 3]} for i in range(90)]
    itr, iva, ite = split_imaging_train_val_test(items, seed=42)
    assert len(itr) + len(iva) + len(ite) == 90
    assert {x["path"] for x in itr}.isdisjoint({x["path"] for x in ite})


def test_pima_biological_zero_audit_and_handlers():
    settings = get_settings()
    settings.datasets_dir.mkdir(parents=True, exist_ok=True)
    csv_path = settings.datasets_dir / "pima_zero_unit_test.csv"
    df = pd.DataFrame(
        {
            "Glucose": [120, 0, 140, 110, 0, 95],
            "BMI": [28.0, 0.0, 31.2, 24.5, 29.0, 33.1],
            "Outcome": [1, 0, 1, 0, 0, 1],
        }
    )
    df.to_csv(csv_path, index=False)

    profile = inspection_service.profile_csv(csv_path)
    assert profile.total_missing_cells == 3
    warning_codes = [w.code for w in profile.warnings]
    assert "BIOLOGICAL_ZERO_MISSING" in warning_codes

    ds_id = f"ds_z_{uuid.uuid4().hex[:8]}"
    now_iso = datetime.now(timezone.utc).isoformat()
    dataset_repository.create(
        {
            "id": ds_id,
            "name": "PIMA Zero Test",
            "filename": "pima_zero_unit_test.csv",
            "storage_path": str(csv_path),
            "file_size_bytes": csv_path.stat().st_size,
            "row_count": len(df),
            "column_count": 3,
            "columns_json": json.dumps([]),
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

    res_imp = preprocessing_service.preprocess_dataset(
        ds_id,
        PreprocessingRequest(
            missing_value_strategy="impute_median",
            treat_zero_as_missing=True,
            normalize_numeric=False,
            encode_categoricals=False,
        ),
    )
    imp_df = pd.read_csv(dataset_repository.get_by_id(res_imp.derived_dataset_id)["storage_path"])
    assert (imp_df["Glucose"] == 0).sum() == 0
    assert (imp_df["BMI"] == 0).sum() == 0

    res_ind = preprocessing_service.preprocess_dataset(
        ds_id,
        PreprocessingRequest(
            missing_value_strategy="keep_with_indicator",
            treat_zero_as_missing=True,
            normalize_numeric=False,
            encode_categoricals=False,
        ),
    )
    ind_df = pd.read_csv(dataset_repository.get_by_id(res_ind.derived_dataset_id)["storage_path"])
    assert "Glucose_was_zero" in ind_df.columns
    assert int(ind_df["Glucose_was_zero"].sum()) == 2

    res_drop = preprocessing_service.preprocess_dataset(
        ds_id,
        PreprocessingRequest(
            missing_value_strategy="drop_rows",
            treat_zero_as_missing=True,
            normalize_numeric=False,
            encode_categoricals=False,
        ),
    )
    drop_df = pd.read_csv(dataset_repository.get_by_id(res_drop.derived_dataset_id)["storage_path"])
    assert len(drop_df) == 4


def test_bh_fdr_jsd_and_imaging_metrics():
    raw_p = [0.001, 0.04, 0.50]
    adj = EvaluationService._benjamini_hochberg(raw_p)
    assert adj[0] <= adj[1] <= adj[2]
    assert adj[0] == 0.003

    r_df = pd.DataFrame({"outcome": ["0", "0", "1", "1", "0", "1"]})
    s_df = pd.DataFrame({"outcome": ["0", "0", "1", "1", "0", "1"]})
    js_rows, mean_jsd = EvaluationService._categorical_jsd(r_df, s_df, ["outcome"])
    assert len(js_rows) == 1
    assert mean_jsd == 0.0

    img = np.linspace(0.0, 1.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    assert abs(compute_ssim(img, img) - 1.0) < 1e-4

    imgs = np.stack([img, np.flip(img, axis=1), np.roll(img, 5, axis=0)])
    labels = np.array([0, 0, 0])
    div = compute_intraclass_ms_ssim(imgs, labels, ["Normal"])
    assert 0.0 <= div["mean_intraclass_ms_ssim"] <= 1.0
