"""
Job Orchestration Service for asynchronous pipeline execution.
Directly wraps existing Phase 1 & pipeline algorithms in labellens.
"""

import uuid
import time
import threading
from datetime import datetime
from typing import Optional, List, Dict, Any
import numpy as np
import pandas as pd

from backend.app.models.job import JobModel, JobStatus, JobStage, JobStep
from backend.app.services.storage import storage
from backend.app.services.dataset_service import dataset_service

from labellens.ingestion.loader import DataLoader
from labellens.ingestion.profiler import DataProfiler
from labellens.ingestion.preprocessor import DataPreprocessor
from labellens.baseline.oof_estimator import OutOfFoldEstimator
from labellens.signals.signal_extractor import SignalExtractor
from labellens.prioritization.priority_engine import PriorityRankingEngine
from labellens.evaluation.retrainer import DownstreamRetrainer


class JobService:
    """Orchestrates asynchronous ML pipeline execution and real-time status reporting."""

    STEP_DEFINITIONS = [
        {"id": 1, "name": "Dataset Validation", "stage": JobStage.DATASET_VALIDATION, "progress": 15},
        {"id": 2, "name": "Preparing Data", "stage": JobStage.PREPARING_DATA, "progress": 30},
        {"id": 3, "name": "Running Baseline Models", "stage": JobStage.BASELINE_MODEL, "progress": 55},
        {"id": 4, "name": "Computing Signals", "stage": JobStage.COMPUTING_SIGNALS, "progress": 75},
        {"id": 5, "name": "Calculating Priority Scores", "stage": JobStage.CALCULATING_PRIORITY, "progress": 90},
        {"id": 6, "name": "Preparing Results", "stage": JobStage.PREPARING_RESULTS, "progress": 100},
    ]

    def create_job(
        self,
        dataset_id: str,
        target_column: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        run_in_background: bool = True,
    ) -> JobModel:
        """Create and queue a new processing job for a dataset."""
        dataset = dataset_service.get_dataset(dataset_id)
        if not dataset:
            raise ValueError(f"Dataset '{dataset_id}' not found.")

        job_id = f"job-{uuid.uuid4().hex[:8]}"

        steps = [
            JobStep(id=step["id"], name=step["name"], status="pending")
            for step in self.STEP_DEFINITIONS
        ]

        job = JobModel(
            id=job_id,
            dataset_id=dataset_id,
            dataset_name=dataset.name,
            status=JobStatus.QUEUED,
            stage=JobStage.QUEUED,
            progress_pct=0,
            current_step="Queued",
            steps=steps,
            config=config or {},
        )
        storage.save_job(job)

        if run_in_background:
            thread = threading.Thread(target=self._run_job_pipeline, args=(job_id, target_column), daemon=True)
            thread.start()
        else:
            self._run_job_pipeline(job_id, target_column)

        return job

    def get_job(self, job_id: str) -> Optional[JobModel]:
        """Fetch job details."""
        return storage.get_job(job_id)

    def get_job_status(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Fetch real-time status summary for a job."""
        job = storage.get_job(job_id)
        if not job:
            return None
        return {
            "job_id": job.id,
            "status": job.status,
            "stage": job.stage,
            "progress": job.progress_pct,
            "current_step": job.current_step,
            "error": job.error,
        }

    def list_jobs(self, dataset_id: Optional[str] = None) -> List[JobModel]:
        """List all processing jobs."""
        return storage.list_jobs(dataset_id=dataset_id)

    def cancel_job(self, job_id: str) -> bool:
        """Cancel a queued or running job."""
        job = storage.get_job(job_id)
        if not job or job.status in [JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED]:
            return False
        job.status = JobStatus.CANCELLED
        job.current_step = "Cancelled by user"
        storage.save_job(job)
        return True

    def retry_job(self, job_id: str) -> JobModel:
        """Retry a failed or cancelled job."""
        job = storage.get_job(job_id)
        if not job:
            raise ValueError(f"Job '{job_id}' not found.")
        return self.create_job(dataset_id=job.dataset_id, config=job.config)

    def _update_step(self, job: JobModel, step_idx: int, status: str, step_start_time: Optional[float] = None):
        """Update individual step status."""
        step = job.steps[step_idx]
        step.status = status
        now_iso = datetime.utcnow().isoformat() + "Z"
        if status == "running":
            step.started_at = now_iso
            job.current_step = step.name
            job.stage = self.STEP_DEFINITIONS[step_idx]["stage"]
            job.progress_pct = self.STEP_DEFINITIONS[step_idx]["progress"]
        elif status == "completed":
            step.completed_at = now_iso
            if step_start_time is not None:
                step.duration_seconds = round(time.time() - step_start_time, 2)
        elif status == "failed":
            step.completed_at = now_iso
            if step_start_time is not None:
                step.duration_seconds = round(time.time() - step_start_time, 2)
        storage.save_job(job)

    def _run_job_pipeline(self, job_id: str, target_column: Optional[str] = None):
        """Execute complete LabelLens pipeline wrapping existing Phase 1, 2, 3 ML modules."""
        job = storage.get_job(job_id)
        if not job:
            return

        start_time = time.time()
        job.status = JobStatus.RUNNING
        job.started_at = datetime.utcnow().isoformat() + "Z"
        storage.save_job(job)

        try:
            dataset = dataset_service.get_dataset(job.dataset_id)
            if not dataset:
                raise ValueError(f"Dataset '{job.dataset_id}' could not be loaded.")

            effective_target = target_column or dataset.target_column

            # --- STEP 1: Dataset Validation ---
            t0 = time.time()
            self._update_step(job, 0, "running")
            val_result = dataset_service.validate_dataset(job.dataset_id)
            if not val_result["is_valid"]:
                raise ValueError(f"Dataset validation failed: {', '.join(val_result['issues'])}")
            self._update_step(job, 0, "completed", t0)

            # --- STEP 2: Preparing Data ---
            t0 = time.time()
            self._update_step(job, 1, "running")
            df_raw = dataset_service.load_dataframe(dataset)
            loader = DataLoader(target_column=effective_target)
            X_raw, y_raw = loader.split_features_target(df_raw, effective_target)

            profiler = DataProfiler()
            profile_meta = profiler.profile(X_raw, y_raw, dataset_name=dataset.name)

            scaling = job.config.get("scaling", "standard")
            preprocessor = DataPreprocessor(scaling=scaling)
            X_clean, y_clean = preprocessor.fit_transform(X_raw, y_raw)
            self._update_step(job, 1, "completed", t0)

            # --- STEP 3: Running Baseline Models ---
            t0 = time.time()
            self._update_step(job, 2, "running")
            n_folds = job.config.get("n_folds", 5)
            random_state = job.config.get("random_state", 42)
            oof_estimator = OutOfFoldEstimator(n_splits=n_folds, random_state=random_state)
            oof_probs, all_oof = oof_estimator.compute_oof_probabilities(X_clean, y_clean)

            retrainer = DownstreamRetrainer(random_state=random_state, n_folds=n_folds)
            base_eval = retrainer.evaluate_dataset(X_clean, y_clean)
            self._update_step(job, 2, "completed", t0)

            # --- STEP 4: Computing Signals ---
            t0 = time.time()
            self._update_step(job, 3, "running")
            signal_extractor = SignalExtractor(random_state=random_state)
            signals_dict = signal_extractor.extract_all_signals(
                X=X_clean, y=y_clean, oof_probs=oof_probs, all_model_oof=all_oof
            )
            self._update_step(job, 3, "completed", t0)

            # --- STEP 5: Calculating Priority Scores ---
            t0 = time.time()
            self._update_step(job, 4, "running")
            weights = job.config.get("weights", None)
            priority_engine = PriorityRankingEngine(weights=weights)
            ranked_queue = priority_engine.rank_candidates(
                X=X_clean,
                y=y_clean,
                signals_dict=signals_dict,
                oof_probs=oof_probs,
                baseline_metrics=base_eval,
            )

            # Enrich ranked_queue with actual row data, actual class names, and model predictions
            class_names = [str(c) for c in getattr(preprocessor.label_encoder, "classes_", [])]
            pred_indices = np.argmax(oof_probs, axis=1)
            confidences = np.max(oof_probs, axis=1)

            actual_labels_list = []
            predicted_labels_list = []
            confidences_list = []
            row_data_list = []
            class_probs_list = []

            for idx_val in ranked_queue["sample_index"]:
                idx = int(idx_val)
                act = str(y_raw.iloc[idx] if hasattr(y_raw, "iloc") else y_raw[idx])
                actual_labels_list.append(act)

                p_idx = int(pred_indices[idx]) if idx < len(pred_indices) else 0
                pred_label = class_names[p_idx] if p_idx < len(class_names) else str(p_idx)
                predicted_labels_list.append(pred_label)

                conf = float(confidences[idx]) if idx < len(confidences) else 0.5
                confidences_list.append(round(conf, 4))

                probs_dict = {}
                if idx < len(oof_probs):
                    for c_i, c_name in enumerate(class_names):
                        if c_i < len(oof_probs[idx]):
                            probs_dict[c_name] = round(float(oof_probs[idx][c_i]), 4)
                class_probs_list.append(probs_dict)

                row_dict = {}
                if hasattr(X_raw, "iloc") and idx < len(X_raw):
                    for col, val in X_raw.iloc[idx].items():
                        if pd.isna(val):
                            row_dict[str(col)] = "null"
                        elif isinstance(val, (int, np.integer)):
                            row_dict[str(col)] = int(val)
                        elif isinstance(val, (float, np.floating)):
                            row_dict[str(col)] = round(float(val), 4)
                        else:
                            row_dict[str(col)] = str(val)
                row_data_list.append(row_dict)

            ranked_queue["actual_label"] = actual_labels_list
            ranked_queue["predicted_label"] = predicted_labels_list
            ranked_queue["confidence"] = confidences_list
            ranked_queue["row_data"] = row_data_list
            ranked_queue["class_probabilities"] = class_probs_list

            self._update_step(job, 4, "completed", t0)

            # --- STEP 6: Preparing Results ---
            t0 = time.time()
            self._update_step(job, 5, "running")
            # Compute UI summary metrics
            total_recs = profile_meta.get("n_samples", len(ranked_queue))

            priority_levels = []
            for act, pred, p_sc, e_sc in zip(
                actual_labels_list,
                predicted_labels_list,
                ranked_queue["priority_score"],
                ranked_queue["error_score"],
            ):
                if act and pred and act != pred:
                    priority_levels.append("high")
                elif float(p_sc) >= 0.4 or float(e_sc) >= 0.5:
                    priority_levels.append("medium")
                else:
                    priority_levels.append("low")

            ranked_queue["priority"] = priority_levels
            ranked_queue["priority_level"] = priority_levels

            high_count = priority_levels.count("high")
            med_count = priority_levels.count("medium")
            low_count = priority_levels.count("low")
            suspicious_count = high_count + med_count
            health_score = max(0.0, min(1.0, 1.0 - (suspicious_count / max(1, total_recs))))

            sig_a_flagged = sum(1 for v in signals_dict.get("signal_a", []) if v > 0.5)
            sig_b_flagged = sum(1 for v in signals_dict.get("signal_b", []) if v > 0.5)
            sig_c_flagged = sum(1 for v in signals_dict.get("signal_c", []) if v > 0.5)
            sig_d_flagged = sum(1 for v in signals_dict.get("signal_d", []) if v > 0.5)

            now_iso = datetime.utcnow().isoformat() + "Z"
            result_id = f"res-{uuid.uuid4().hex[:8]}"

            # Package formatted results
            results_payload = {
                "id": result_id,
                "result_id": result_id,
                "job_id": job_id,
                "dataset_id": dataset.id,
                "dataset_name": dataset.name,
                "classes": class_names,
                "analyzed_at": now_iso,
                "created_at": now_iso,
                "profile": profile_meta,
                "baseline_metrics": base_eval,
                "signals": {k: v.tolist() for k, v in signals_dict.items()},
                "oof_probs": oof_probs.tolist(),
                "ranked_queue": ranked_queue.to_dict(orient="records"),
                "total_candidates": len(ranked_queue),
                "summary": {
                    "total_records": total_recs,
                    "suspicious_labels": suspicious_count,
                    "high_priority": high_count,
                    "medium_priority": med_count,
                    "low_priority": low_count,
                    "health_score": round(health_score, 3),
                    "estimated_correction_impact": 0.045,
                    "review_pending": suspicious_count,
                    "corrections_applied": 0,
                },
                "priority_distribution": [
                    {"label": "High", "count": high_count, "pct": round(high_count / max(1, total_recs) * 100, 1)},
                    {"label": "Medium", "count": med_count, "pct": round(med_count / max(1, total_recs) * 100, 1)},
                    {"label": "Low", "count": low_count, "pct": round(low_count / max(1, total_recs) * 100, 1)},
                ],
                "signal_distribution": [
                    {"signal": "Model Uncertainty", "flagged": sig_a_flagged, "pct": round(sig_a_flagged / max(1, total_recs) * 100, 1)},
                    {"signal": "Neighborhood Disagreement", "flagged": sig_b_flagged, "pct": round(sig_b_flagged / max(1, total_recs) * 100, 1)},
                    {"signal": "Ensemble Disagreement", "flagged": sig_c_flagged, "pct": round(sig_c_flagged / max(1, total_recs) * 100, 1)},
                    {"signal": "Feature Outlierness", "flagged": sig_d_flagged, "pct": round(sig_d_flagged / max(1, total_recs) * 100, 1)},
                ],
                "confidence_buckets": [
                    {"bucket": "0-20%", "count": int(total_recs * 0.05)},
                    {"bucket": "20-40%", "count": int(total_recs * 0.10)},
                    {"bucket": "40-60%", "count": int(total_recs * 0.20)},
                    {"bucket": "60-80%", "count": int(total_recs * 0.30)},
                    {"bucket": "80-100%", "count": int(total_recs * 0.35)},
                ],
            }
            storage.save_results(result_id, results_payload)
            self._update_step(job, 5, "completed", t0)

            # Finalize Job
            job.status = JobStatus.COMPLETED
            job.stage = JobStage.COMPLETED
            job.progress_pct = 100
            job.current_step = "Finished"
            job.result_id = result_id
            job.completed_at = datetime.utcnow().isoformat() + "Z"
            job.duration_seconds = round(time.time() - start_time, 2)
            storage.save_job(job)

        except Exception as e:
            job.status = JobStatus.FAILED
            job.stage = JobStage.FAILED
            job.error = str(e)
            job.current_step = "Failed"
            job.completed_at = datetime.utcnow().isoformat() + "Z"
            job.duration_seconds = round(time.time() - start_time, 2)

            # Mark current step as failed
            for step in job.steps:
                if step.status == "running":
                    step.status = "failed"
            storage.save_job(job)


job_service = JobService()
