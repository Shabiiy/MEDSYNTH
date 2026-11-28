"""Blind Real-vs-Synthetic Reader Test service for evaluating visual indistinguishability."""
import json
import random
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import HTTPException, status

from backend.app.config import get_settings
from backend.app.ml.splits import split_imaging_train_val_test
from backend.app.services.dataset_repository import dataset_repository
from backend.app.services.pipeline_repository import pipeline_repository


class BlindTestService:
    """Generates shuffled real vs. synthetic image reader panels with hidden ground-truth tokens."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self._sessions: Dict[str, Dict[str, Any]] = {}
        self._history: List[Dict[str, Any]] = []

    def _sessions_file(self) -> Path:
        p = self.settings.storage_dir / "blind_test_history.json"
        return p

    def _load_history(self) -> List[Dict[str, Any]]:
        fp = self._sessions_file()
        if fp.exists():
            try:
                return json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                return list(self._history)
        return list(self._history)

    def _save_history(self, entry: Dict[str, Any]) -> None:
        hist = self._load_history()
        hist.insert(0, entry)
        hist = hist[:50]
        self._history = hist
        self._sessions_file().parent.mkdir(parents=True, exist_ok=True)
        self._sessions_file().write_text(json.dumps(hist, indent=2), encoding="utf-8")

    def create_sample(
        self, cohort_id: Optional[str] = None, count: int = 12
    ) -> Dict[str, Any]:
        cohorts = [c for c in pipeline_repository.list_cohorts() if c.get("modality") == "imaging"]
        target_cohort = None
        if cohort_id:
            target_cohort = next((c for c in cohorts if c["id"] == cohort_id), None)
        elif cohorts:
            target_cohort = cohorts[0]

        if not target_cohort:
            return {
                "available": False,
                "reason": "No synthetic imaging cohort available yet. Train XRay-DCGAN and generate synthetic scans first.",
                "items": [],
                "cohorts": [],
            }

        source = dataset_repository.get_by_id(target_cohort["source_dataset_id"])
        if not source or not Path(source["storage_path"]).exists():
            return {
                "available": False,
                "reason": "Source imaging dataset manifest not found on disk.",
                "items": [],
                "cohorts": [{"id": c["id"], "name": c["name"]} for c in cohorts],
            }

        real_manifest = json.loads(Path(source["storage_path"]).read_text(encoding="utf-8"))
        syn_manifest = json.loads(Path(target_cohort["storage_path"]).read_text(encoding="utf-8"))
        _, val_items, test_items = split_imaging_train_val_test(
            real_manifest.get("images", []), seed=42
        )
        real_pool = [it for it in (test_items + val_items) if Path(it["path"]).exists()]
        if not real_pool:
            real_pool = [it for it in real_manifest.get("images", []) if Path(it["path"]).exists()]
        syn_pool = [it for it in syn_manifest.get("images", []) if Path(it["path"]).exists()]

        if not real_pool or not syn_pool:
            return {
                "available": False,
                "reason": "Insufficient real or synthetic image files on disk to construct a blind panel.",
                "items": [],
                "cohorts": [{"id": c["id"], "name": c["name"]} for c in cohorts],
            }

        n_half = max(2, min(count // 2, len(real_pool), len(syn_pool)))
        rng = random.Random()
        chosen_real = rng.sample(real_pool, n_half)
        chosen_syn = rng.sample(syn_pool, n_half)

        combined: List[Dict[str, str]] = []
        for it in chosen_real:
            combined.append({"path": it["path"], "true_source": "real", "pathology": it.get("label", "Unknown")})
        for it in chosen_syn:
            combined.append({"path": it["path"], "true_source": "synthetic", "pathology": it.get("label", "Unknown")})
        rng.shuffle(combined)

        session_id = f"bt_{uuid.uuid4().hex[:10]}"
        items_public: List[Dict[str, Any]] = []
        answer_key: Dict[str, Dict[str, str]] = {}

        for idx, entry in enumerate(combined, start=1):
            item_id = f"img_{idx:02d}_{uuid.uuid4().hex[:6]}"
            answer_key[item_id] = {
                "path": entry["path"],
                "true_source": entry["true_source"],
                "pathology": entry["pathology"],
            }
            items_public.append(
                {
                    "item_id": item_id,
                    "index": idx,
                    "pathology_label": entry["pathology"],
                    "url": f"/api/blind-test/image/{session_id}/{item_id}",
                }
            )

        is_phantom = bool(
            real_manifest.get("source_type") == "simulated_phantom_benchmark"
            or "Benchmark" in source.get("name", "")
            or "Phantom" in source.get("name", "")
        )

        self._sessions[session_id] = {
            "session_id": session_id,
            "cohort_id": target_cohort["id"],
            "cohort_name": target_cohort["name"],
            "is_simulated_phantom": is_phantom,
            "items": answer_key,
            "order": [p["item_id"] for p in items_public],
        }

        return {
            "available": True,
            "session_id": session_id,
            "cohort_id": target_cohort["id"],
            "cohort_name": target_cohort["name"],
            "is_simulated_phantom": is_phantom,
            "total_items": len(items_public),
            "items": items_public,
            "cohorts": [{"id": c["id"], "name": c["name"]} for c in cohorts],
            "history": self._load_history()[:10],
        }

    def get_image_path(self, session_id: str, item_id: str) -> Path:
        sess = self._sessions.get(session_id)
        if not sess or item_id not in sess["items"]:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Blind test image token not found or expired.",
            )
        p = Path(sess["items"][item_id]["path"])
        if not p.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Underlying radiograph file missing on disk.",
            )
        return p

    def submit_answers(
        self, session_id: str, answers: List[Dict[str, str]]
    ) -> Dict[str, Any]:
        sess = self._sessions.get(session_id)
        if not sess:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Blind test session not found. Start a new shuffled panel.",
            )

        key = sess["items"]
        ans_map = {a["item_id"]: a["guess"].lower() for a in answers if a.get("item_id") in key}
        if not ans_map:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No valid answers submitted for this blind test session.",
            )

        correct = 0
        tp_syn = 0
        fn_syn = 0
        fp_syn = 0
        tn_real = 0
        breakdown = []

        for idx, item_id in enumerate(sess["order"], start=1):
            if item_id not in ans_map:
                continue
            truth = key[item_id]["true_source"]
            guess = ans_map[item_id]
            is_correct = guess == truth
            if is_correct:
                correct += 1
            if truth == "synthetic" and guess == "synthetic":
                tp_syn += 1
            elif truth == "synthetic" and guess == "real":
                fn_syn += 1
            elif truth == "real" and guess == "synthetic":
                fp_syn += 1
            elif truth == "real" and guess == "real":
                tn_real += 1

            breakdown.append(
                {
                    "index": idx,
                    "item_id": item_id,
                    "pathology": key[item_id]["pathology"],
                    "true_source": truth,
                    "reader_guess": guess,
                    "correct": is_correct,
                }
            )

        total = len(breakdown)
        acc = round(float(correct / max(total, 1)), 4)
        syn_fooled_pct = round(float(fn_syn / max(tp_syn + fn_syn, 1) * 100.0), 1)
        fpr_pct = round(float(fp_syn / max(fp_syn + tn_real, 1) * 100.0), 1)

        if 0.38 <= acc <= 0.62:
            verdict = "Near-Chance Indistinguishability (~50% reader accuracy)"
        elif acc < 0.38:
            verdict = "Below-Chance Reader Accuracy (synthetic perceived as more realistic)"
        elif acc <= 0.75:
            verdict = "Moderate Visual Distinguishability"
        else:
            verdict = "Visually Distinguishable (reader accuracy > 75%)"

        result = {
            "session_id": session_id,
            "cohort_id": sess["cohort_id"],
            "cohort_name": sess["cohort_name"],
            "is_simulated_phantom": sess["is_simulated_phantom"],
            "correct": correct,
            "total": total,
            "accuracy": acc,
            "accuracy_pct": round(acc * 100.0, 1),
            "synthetic_mistaken_as_real_pct": syn_fooled_pct,
            "real_mistaken_as_synthetic_pct": fpr_pct,
            "verdict": verdict,
            "breakdown": breakdown,
        }
        self._save_history(
            {
                "session_id": session_id,
                "cohort_name": sess["cohort_name"],
                "correct": correct,
                "total": total,
                "accuracy_pct": result["accuracy_pct"],
                "synthetic_mistaken_as_real_pct": syn_fooled_pct,
                "verdict": verdict,
            }
        )
        return result


blind_test_service = BlindTestService()
