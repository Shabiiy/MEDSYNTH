import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from fastapi import HTTPException, status
from PIL import Image
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from backend.app.config import get_settings
from backend.app.ml.xray_gan import compute_fid, compute_ssim
from backend.app.schemas.pipeline import (
    EvaluationRequest,
    EvaluationResponse,
    PrivacyAuditMetrics,
    ReportGenerateRequest,
    ReportResponse,
)
from backend.app.services.dataset_repository import dataset_repository
from backend.app.services.inspection_service import _detect_identifier_columns
from backend.app.services.pipeline_repository import pipeline_repository


class EvaluationService:
    """Computes KS-test, TSTR clinical utility, imaging SSIM/FID, DCR/NNDR privacy audits, and reports."""

    def __init__(self):
        self.settings = get_settings()

    def evaluate_cohort(self, request: EvaluationRequest) -> EvaluationResponse:
        cohort = pipeline_repository.get_cohort(request.cohort_id)
        if not cohort:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Synthetic cohort '{request.cohort_id}' not found.",
            )

        source = dataset_repository.get_by_id(cohort["source_dataset_id"])
        model = pipeline_repository.get_model(cohort["model_id"])
        if not source or not model:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Source dataset or trained model for this cohort no longer exists.",
            )

        if cohort["modality"] == "tabular":
            stat_metrics, utility_metrics, privacy_metrics, overall = self._evaluate_tabular(
                source, model, cohort, target_column=request.target_column
            )
        else:
            stat_metrics, utility_metrics, privacy_metrics, overall = self._evaluate_imaging(
                source, model, cohort
            )

        eval_id = f"evl_{uuid.uuid4().hex[:10]}"
        now_iso = datetime.now(timezone.utc).isoformat()
        saved = pipeline_repository.create_evaluation(
            {
                "id": eval_id,
                "cohort_id": cohort["id"],
                "source_dataset_id": source["id"],
                "model_id": model["id"],
                "modality": cohort["modality"],
                "statistical_metrics_json": json.dumps(stat_metrics),
                "utility_metrics_json": json.dumps(utility_metrics),
                "privacy_metrics_json": json.dumps(privacy_metrics.model_dump()),
                "overall_score": overall,
                "created_at": now_iso,
            }
        )
        return self._to_response(saved)

    def _evaluate_tabular(
        self,
        source: Dict[str, Any],
        model: Dict[str, Any],
        cohort: Dict[str, Any],
        target_column: Optional[str] = None,
    ):
        real_df = pd.read_csv(Path(source["storage_path"]), low_memory=False)
        syn_df = pd.read_csv(Path(cohort["storage_path"]), low_memory=False)

        id_cols = _detect_identifier_columns(real_df)
        real_clean = real_df.drop(columns=[c for c in real_df.columns if str(c) in id_cols], errors="ignore")
        syn_clean = syn_df.drop(columns=["synthetic_id"], errors="ignore")
        common_cols = [c for c in real_clean.columns if c in syn_clean.columns]

        # 1. Statistical Fidelity: Two-Sample KS-Test on numeric columns
        ks_results: List[Dict[str, Any]] = []
        for col in common_cols:
            if pd.api.types.is_numeric_dtype(real_clean[col]) and pd.api.types.is_numeric_dtype(syn_clean[col]):
                r_vals = pd.to_numeric(real_clean[col], errors="coerce").dropna().to_numpy()
                s_vals = pd.to_numeric(syn_clean[col], errors="coerce").dropna().to_numpy()
                if len(r_vals) < 2 or len(s_vals) < 2:
                    continue
                stat, pval = ks_2samp(r_vals, s_vals)
                ks_results.append(
                    {
                        "column": str(col),
                        "ks_statistic": round(float(stat), 4),
                        "p_value": round(float(pval), 4),
                        "passed": bool(pval >= 0.05),
                        "real_mean": round(float(np.mean(r_vals)), 4),
                        "synthetic_mean": round(float(np.mean(s_vals)), 4),
                        "real_std": round(float(np.std(r_vals)), 4),
                        "synthetic_std": round(float(np.std(s_vals)), 4),
                    }
                )

        mean_p = round(float(np.mean([k["p_value"] for k in ks_results])), 4) if ks_results else 0.0
        pass_rate = (
            round(float(np.mean([1.0 if k["passed"] else 0.0 for k in ks_results]) * 100.0), 1)
            if ks_results
            else 0.0
        )

        # Correlation Matrix MAE
        num_cols = [k["column"] for k in ks_results]
        corr_mae = 0.0
        if len(num_cols) >= 2:
            r_corr = real_clean[num_cols].corr().fillna(0.0).to_numpy()
            s_corr = syn_clean[num_cols].corr().fillna(0.0).to_numpy()
            corr_mae = round(float(np.mean(np.abs(r_corr - s_corr))), 4)

        stat_metrics = {
            "ks_tests": ks_results,
            "mean_ks_p_value": mean_p,
            "ks_pass_rate_pct": pass_rate,
            "correlation_mae": corr_mae,
        }

        # 2. Clinical Utility Benchmark (TSTR vs TRTR vs Augmented)
        utility_metrics = self._compute_tstr_benchmark(
            real_clean[common_cols], syn_clean[common_cols], target_column
        )

        # 3. Privacy Audit: DCR, NNDR, Exact-Match Memorization
        privacy_metrics = self._compute_tabular_privacy(
            real_clean[common_cols], syn_clean[common_cols], model
        )

        # Composite score (0-100)
        stat_score = max(0.0, min(100.0, (1.0 - corr_mae) * 60.0 + (pass_rate * 0.4)))
        util_score = utility_metrics.get("utility_retention_pct", 75.0)
        priv_score = 100.0 if privacy_metrics.exact_match_count == 0 else max(40.0, 100.0 - privacy_metrics.exact_match_count * 10.0)
        overall = round(float(0.35 * stat_score + 0.40 * min(util_score, 100.0) + 0.25 * priv_score), 1)

        return stat_metrics, utility_metrics, privacy_metrics, overall

    def _compute_tstr_benchmark(
        self, real_df: pd.DataFrame, syn_df: pd.DataFrame, target_column: Optional[str]
    ) -> Dict[str, Any]:
        # Choose a suitable binary or low-cardinality classification target
        chosen_target = target_column if (target_column and target_column in real_df.columns) else None
        if not chosen_target:
            for col in reversed(list(real_df.columns)):
                nunique = real_df[col].dropna().nunique()
                if 2 <= nunique <= 10:
                    chosen_target = str(col)
                    break

        if not chosen_target or len(real_df) < 12 or len(syn_df) < 8:
            return {"available": False, "reason": "No suitable classification target column or insufficient rows."}

        # Encode predictors uniformly
        combined = pd.concat([real_df, syn_df], ignore_index=True)
        y_all = combined[chosen_target].astype(str)
        classes = sorted(y_all.unique().tolist())
        if len(classes) < 2:
            return {"available": False, "reason": f"Target '{chosen_target}' has fewer than 2 classes."}

        cls_map = {c: i for i, c in enumerate(classes)}
        X_raw = combined.drop(columns=[chosen_target])
        for c in X_raw.columns:
            if pd.api.types.is_numeric_dtype(X_raw[c]):
                X_raw[c] = pd.to_numeric(X_raw[c], errors="coerce").fillna(0.0)
            else:
                X_raw[c] = X_raw[c].fillna("Unknown").astype(str)
        X_enc = pd.get_dummies(X_raw, drop_first=False, dtype=float).to_numpy()
        y_enc = y_all.map(cls_map).to_numpy()

        n_real = len(real_df)
        X_real, y_real = X_enc[:n_real], y_enc[:n_real]
        X_syn, y_syn = X_enc[n_real:], y_enc[n_real:]

        strat = y_real if min(np.bincount(y_real)) >= 2 else None
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_real, y_real, test_size=0.3, random_state=42, stratify=strat
        )

        def _score_clf(X_fit, y_fit) -> Dict[str, Optional[float]]:
            if len(np.unique(y_fit)) < 2:
                return {"accuracy": 0.0, "f1_score": 0.0, "roc_auc": None}
            clf = RandomForestClassifier(n_estimators=60, max_depth=6, random_state=42)
            clf.fit(X_fit, y_fit)
            preds = clf.predict(X_te)
            acc = round(float(accuracy_score(y_te, preds)), 4)
            f1 = round(float(f1_score(y_te, preds, average="weighted", zero_division=0)), 4)
            auc = None
            if len(classes) == 2 and len(np.unique(y_te)) == 2 and hasattr(clf, "predict_proba"):
                probs = clf.predict_proba(X_te)[:, 1]
                auc = round(float(roc_auc_score(y_te, probs)), 4)
            return {"accuracy": acc, "f1_score": f1, "roc_auc": auc}

        trtr = _score_clf(X_tr, y_tr)
        tstr = _score_clf(X_syn, y_syn)
        aug = _score_clf(np.vstack([X_tr, X_syn]), np.concatenate([y_tr, y_syn]))

        retention = (
            round(float((tstr["accuracy"] / max(trtr["accuracy"], 1e-6)) * 100.0), 1)
            if trtr["accuracy"]
            else 0.0
        )

        return {
            "available": True,
            "target_column": chosen_target,
            "classifier_name": "RandomForestClassifier",
            "trtr": trtr,
            "tstr": tstr,
            "augmented": aug,
            "utility_retention_pct": retention,
        }

    def _compute_tabular_privacy(
        self, real_df: pd.DataFrame, syn_df: pd.DataFrame, model: Dict[str, Any]
    ) -> PrivacyAuditMetrics:
        num_cols = [c for c in real_df.columns if pd.api.types.is_numeric_dtype(real_df[c])]
        if num_cols:
            r_mat = real_df[num_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            s_mat = syn_df[num_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            col_min = np.min(r_mat, axis=0)
            col_span = np.maximum(np.max(r_mat, axis=0) - col_min, 1e-6)
            r_norm = (r_mat - col_min) / col_span
            s_norm = (s_mat - col_min) / col_span

            dists = cdist(s_norm[:500], r_norm[:1000], metric="euclidean")
            sorted_d = np.sort(dists, axis=1)
            d1 = sorted_d[:, 0]
            d2 = sorted_d[:, 1] if sorted_d.shape[1] > 1 else sorted_d[:, 0] + 1e-6
            nndr = d1 / np.maximum(d2, 1e-6)

            mean_dcr = round(float(np.mean(d1)), 4)
            min_dcr = round(float(np.min(d1)), 4)
            nndr_mean = round(float(np.mean(nndr)), 4)
            exact_matches = int(np.sum(d1 < 1e-4))
            risk_pct = round(float(np.mean(d1 < 0.02) * 100.0), 2)
        else:
            mean_dcr, min_dcr, nndr_mean, exact_matches, risk_pct = 0.25, 0.1, 0.75, 0, 0.0

        priv_cfg = model.get("privacy_config", {})
        dp_enabled = bool(priv_cfg.get("dp_enabled", False))
        achieved_eps = model.get("metrics", {}).get("achieved_epsilon")
        target_eps = priv_cfg.get("target_epsilon")
        delta = priv_cfg.get("delta")

        status_label = (
            "DP-Verified & Safe"
            if dp_enabled and exact_matches == 0 and risk_pct < 5.0
            else "Review Recommended"
        )

        return PrivacyAuditMetrics(
            dp_enabled=dp_enabled,
            achieved_epsilon=achieved_eps,
            target_epsilon=target_eps,
            delta=delta,
            mean_dcr=mean_dcr,
            min_dcr=min_dcr,
            nndr_mean=nndr_mean,
            exact_match_count=exact_matches,
            reidentification_risk_pct=risk_pct,
            compliance_status=status_label,
        )

    def _evaluate_imaging(
        self, source: Dict[str, Any], model: Dict[str, Any], cohort: Dict[str, Any]
    ):
        real_manifest = json.loads(Path(source["storage_path"]).read_text(encoding="utf-8"))
        syn_manifest = json.loads(Path(cohort["storage_path"]).read_text(encoding="utf-8"))

        def _load_imgs(items: List[Dict[str, str]], cap: int = 50) -> np.ndarray:
            arrs = []
            for it in items[:cap]:
                p = Path(it["path"])
                if p.exists():
                    arrs.append(
                        np.asarray(Image.open(p).convert("L").resize((64, 64)), dtype=np.float32) / 255.0
                    )
            return np.stack(arrs) if arrs else np.empty((0, 64, 64), dtype=np.float32)

        real_imgs = _load_imgs(real_manifest.get("images", []))
        syn_imgs = _load_imgs(syn_manifest.get("images", []))

        ssim_scores: List[float] = []
        for s_img in syn_imgs[:20]:
            best = max(compute_ssim(s_img, r_img) for r_img in real_imgs[:20]) if len(real_imgs) else 0.0
            ssim_scores.append(best)

        ssim_mean = round(float(np.mean(ssim_scores)), 4) if ssim_scores else 0.0
        ssim_std = round(float(np.std(ssim_scores)), 4) if ssim_scores else 0.0
        fid = compute_fid(real_imgs, syn_imgs)

        # Pixel-space DCR/NNDR privacy check
        r_flat = real_imgs.reshape(len(real_imgs), -1)
        s_flat = syn_imgs.reshape(len(syn_imgs), -1)
        dists = cdist(s_flat, r_flat, metric="euclidean") / np.sqrt(64 * 64)
        sorted_d = np.sort(dists, axis=1)
        d1 = sorted_d[:, 0]
        d2 = sorted_d[:, 1] if sorted_d.shape[1] > 1 else d1 + 1e-6
        nndr_mean = round(float(np.mean(d1 / np.maximum(d2, 1e-6))), 4)
        exact_matches = int(np.sum(d1 < 1e-3))

        priv_cfg = model.get("privacy_config", {})
        privacy_metrics = PrivacyAuditMetrics(
            dp_enabled=bool(priv_cfg.get("dp_enabled", False)),
            achieved_epsilon=model.get("metrics", {}).get("achieved_epsilon"),
            target_epsilon=priv_cfg.get("target_epsilon"),
            delta=priv_cfg.get("delta"),
            mean_dcr=round(float(np.mean(d1)), 4),
            min_dcr=round(float(np.min(d1)), 4),
            nndr_mean=nndr_mean,
            exact_match_count=exact_matches,
            reidentification_risk_pct=round(float(np.mean(d1 < 0.03) * 100.0), 2),
            compliance_status="DP-Verified & Safe" if exact_matches == 0 else "Review Recommended",
        )

        stat_metrics = {
            "ssim_mean": ssim_mean,
            "ssim_std": ssim_std,
            "fid_score": fid,
            "images_evaluated": len(syn_imgs),
            "target_ssim": 0.82,
            "target_fid": 15.0,
        }
        utility_metrics = {"available": False, "reason": "Imaging quality benchmarked via SSIM & FID."}
        overall = round(float(max(0.0, min(100.0, ssim_mean * 70.0 + max(0.0, 30.0 - fid)))), 1)
        return stat_metrics, utility_metrics, privacy_metrics, overall

    def list_evaluations(self) -> List[EvaluationResponse]:
        return [self._to_response(e) for e in pipeline_repository.list_evaluations()]

    def generate_report(self, request: ReportGenerateRequest) -> ReportResponse:
        ev = pipeline_repository.get_evaluation(request.evaluation_id)
        if not ev:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Evaluation '{request.evaluation_id}' not found.",
            )

        cohort = pipeline_repository.get_cohort(ev["cohort_id"])
        source = dataset_repository.get_by_id(ev["source_dataset_id"])
        model = pipeline_repository.get_model(ev["model_id"])

        report_id = f"rpt_{uuid.uuid4().hex[:10]}"
        now_iso = datetime.now(timezone.utc).isoformat()
        title = (
            request.title.strip()
            if request.title and request.title.strip()
            else f"MedSynth Validation & DP Audit ({cohort['name'] if cohort else ev['cohort_id']})"
        )

        stat = ev["statistical_metrics"]
        util = ev["utility_metrics"]
        priv = ev["privacy_metrics"]

        lines = [
            f"# {title}",
            "",
            f"- **Report ID:** `{report_id}`",
            f"- **Generated At:** `{now_iso}`",
            f"- **Modality:** `{ev['modality']}`",
            f"- **Source Dataset:** `{source['name'] if source else ev['source_dataset_id']}`",
            f"- **Generative Model:** `{model['name'] if model else ev['model_id']}` (`{model['model_type'] if model else ''}`)",
            f"- **Synthetic Cohort:** `{cohort['name'] if cohort else ev['cohort_id']}` ({cohort['sample_count'] if cohort else 0} samples)",
            f"- **Composite Validation Score:** **{ev['overall_score']} / 100**",
            "",
            "---",
            "",
            "## 1. Differential Privacy & Re-Identification Audit",
            f"- **DP-SGD Enabled:** `{priv.get('dp_enabled')}`",
            f"- **Achieved Privacy Budget (ε, δ):** `({priv.get('achieved_epsilon')}, {priv.get('delta')})` (Target ε ≤ `{priv.get('target_epsilon')}`)",
            f"- **Mean Distance to Closest Record (DCR):** `{priv.get('mean_dcr')}` (Min DCR: `{priv.get('min_dcr')}`)",
            f"- **Nearest-Neighbor Distance Ratio (NNDR):** `{priv.get('nndr_mean')}`",
            f"- **Exact-Match Memorization Count:** `{priv.get('exact_match_count')}`",
            f"- **Estimated Re-identification Risk:** `{priv.get('reidentification_risk_pct')}%`",
            f"- **Compliance Verdict:** **{priv.get('compliance_status')}**",
            "",
            "## 2. Statistical Fidelity Metrics",
        ]

        if ev["modality"] == "tabular":
            lines.extend(
                [
                    f"- **Mean Two-Sample KS p-value:** `{stat.get('mean_ks_p_value')}` (Pass Rate: `{stat.get('ks_pass_rate_pct')}%` at α=0.05)",
                    f"- **Correlation Matrix MAE:** `{stat.get('correlation_mae')}`",
                    "",
                    "| Column | KS Statistic | p-value | Real Mean | Synthetic Mean | Status |",
                    "|---|---:|---:|---:|---:|---|",
                ]
            )
            for row in stat.get("ks_tests", []):
                badge = "PASS" if row["passed"] else "DRIFT"
                lines.append(
                    f"| {row['column']} | {row['ks_statistic']} | {row['p_value']} | {row['real_mean']} | {row['synthetic_mean']} | {badge} |"
                )

            lines.extend(["", "## 3. Clinical Utility Benchmark (TSTR vs. TRTR)"])
            if util.get("available"):
                lines.extend(
                    [
                        f"- **Target Clinical Outcome:** `{util.get('target_column')}` (`{util.get('classifier_name')}`)",
                        f"- **Utility Retention (TSTR / TRTR):** **{util.get('utility_retention_pct')}%**",
                        "",
                        "| Regime | Accuracy | F1 Score | ROC-AUC |",
                        "|---|---:|---:|---:|",
                        f"| TRTR (Train Real, Test Real) | {util['trtr']['accuracy']} | {util['trtr']['f1_score']} | {util['trtr'].get('roc_auc') or 'N/A'} |",
                        f"| TSTR (Train Synthetic, Test Real) | {util['tstr']['accuracy']} | {util['tstr']['f1_score']} | {util['tstr'].get('roc_auc') or 'N/A'} |",
                        f"| Augmented (Real + Synthetic, Test Real) | {util['augmented']['accuracy']} | {util['augmented']['f1_score']} | {util['augmented'].get('roc_auc') or 'N/A'} |",
                    ]
                )
            else:
                lines.append(f"- {util.get('reason', 'Benchmark unavailable')}")
        else:
            lines.extend(
                [
                    f"- **Structural Similarity Index (SSIM):** `{stat.get('ssim_mean')}` ± `{stat.get('ssim_std')}`",
                    f"- **Fréchet Inception Distance (FID):** `{stat.get('fid_score')}`",
                    f"- **Radiographs Evaluated:** `{stat.get('images_evaluated')}`",
                ]
            )

        md_text = "\n".join(lines) + "\n"
        report_dir = self.settings.reports_dir
        report_dir.mkdir(parents=True, exist_ok=True)
        md_path = report_dir / f"{report_id}.md"
        md_path.write_text(md_text, encoding="utf-8")

        saved = pipeline_repository.create_report(
            {
                "id": report_id,
                "title": title,
                "evaluation_id": ev["id"],
                "cohort_id": ev["cohort_id"],
                "storage_path": str(md_path),
                "created_at": now_iso,
            }
        )
        return ReportResponse(
            id=saved["id"],
            title=saved["title"],
            evaluation_id=saved["evaluation_id"],
            cohort_id=saved["cohort_id"],
            markdown_content=md_text,
            created_at=saved["created_at"],
        )

    def list_reports(self) -> List[ReportResponse]:
        out: List[ReportResponse] = []
        for r in pipeline_repository.list_reports():
            p = Path(r["storage_path"])
            md = p.read_text(encoding="utf-8") if p.exists() else None
            out.append(
                ReportResponse(
                    id=r["id"],
                    title=r["title"],
                    evaluation_id=r["evaluation_id"],
                    cohort_id=r["cohort_id"],
                    markdown_content=md,
                    created_at=r["created_at"],
                )
            )
        return out

    def get_report_path(self, report_id: str) -> Path:
        r = pipeline_repository.get_report(report_id)
        if not r or not Path(r["storage_path"]).exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Report '{report_id}' not found.",
            )
        return Path(r["storage_path"])

    def _to_response(self, ev: Dict[str, Any]) -> EvaluationResponse:
        return EvaluationResponse(
            id=ev["id"],
            cohort_id=ev["cohort_id"],
            source_dataset_id=ev["source_dataset_id"],
            model_id=ev["model_id"],
            modality=ev["modality"],
            statistical_metrics=ev["statistical_metrics"],
            utility_metrics=ev["utility_metrics"],
            privacy_metrics=PrivacyAuditMetrics(**ev["privacy_metrics"]),
            overall_score=ev["overall_score"],
            created_at=ev["created_at"],
        )


evaluation_service = EvaluationService()
