"""
Job Orchestration Service for asynchronous pipeline execution.
Directly wraps existing Phase 1 & pipeline algorithms in labellens.
Includes real-time cancellation interrupts, Signal E (conflicting duplicate labels),
and detailed human-interpretable error explanations.
"""

import uuid
import time
import threading
from datetime import datetime, timezone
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


class JobCancelledException(Exception):
    """Raised when a job is cancelled by the user during execution."""
    pass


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
            execution_logs=[f"[{datetime.now(timezone.utc).isoformat()}] Job {job_id} created."],
        )
        storage.save_job(job)

        if run_in_background:
            thread = threading.Thread(
                target=self._run_job_pipeline,
                args=(job_id, target_column),
                daemon=True,
            )
            thread.start()
            return job
        else:
            self._run_job_pipeline(job_id, target_column)
            return storage.get_job(job_id) or job

    def get_job(self, job_id: str) -> Optional[JobModel]:
        """Fetch job model by id."""
        return storage.get_job(job_id)

    def list_jobs(self, dataset_id: Optional[str] = None) -> List[JobModel]:
        """List all jobs."""
        return storage.list_jobs(dataset_id)

    def get_job_status(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Get quick status overview for polling."""
        job = storage.get_job(job_id)
        if not job:
            return None
        return {
            "job_id": job.id,
            "status": job.status,
            "stage": job.stage,
            "progress": job.progress_pct,
            "progress_pct": job.progress_pct,
            "current_step": job.current_step,
            "duration_seconds": job.duration_seconds,
            "error": job.error,
        }

    def cancel_job(self, job_id: str) -> bool:
        """Cancel a queued or running job and immediately stop execution."""
        job = storage.get_job(job_id)
        if not job or job.status in [JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED]:
            return False
        job.status = JobStatus.CANCELLED
        job.stage = JobStage.CANCELLED
        job.current_step = "Cancelled by user"
        for step in job.steps:
            if step.status in ["running", "pending"]:
                step.status = "cancelled"
        job.execution_logs.append(
            f"[{datetime.now(timezone.utc).isoformat()}] Cancellation requested by user."
        )
        storage.save_job(job)
        return True

    def retry_job(self, job_id: str) -> JobModel:
        """Retry a failed or cancelled job."""
        job = storage.get_job(job_id)
        if not job:
            raise ValueError(f"Job '{job_id}' not found.")
        return self.create_job(dataset_id=job.dataset_id, config=job.config)

    def _check_cancelled(self, job_id: str):
        """Check if job has been cancelled and raise exception to interrupt background execution."""
        job = storage.get_job(job_id)
        if job and job.status == JobStatus.CANCELLED:
            raise JobCancelledException(f"Job '{job_id}' was cancelled by the user.")

    def _update_step(self, job: JobModel, step_idx: int, status: str, step_start_time: Optional[float] = None):
        """Update individual step status."""
        step = job.steps[step_idx]
        step.status = status
        now_iso = datetime.now(timezone.utc).isoformat()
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
        """Execute complete LabelLens pipeline wrapping existing ML modules with real cancel checks."""
        job = storage.get_job(job_id)
        if not job:
            return

        start_time = time.time()
        job.status = JobStatus.RUNNING
        job.started_at = datetime.now(timezone.utc).isoformat()
        storage.save_job(job)

        try:
            self._check_cancelled(job_id)
            dataset = dataset_service.get_dataset(job.dataset_id)
            if not dataset:
                raise ValueError(f"Dataset '{job.dataset_id}' could not be loaded.")

            effective_target = target_column or dataset.target_column

            # --- STEP 1: Dataset Validation ---
            t0 = time.time()
            self._check_cancelled(job_id)
            self._update_step(job, 0, "running")
            val_result = dataset_service.validate_dataset(job.dataset_id)
            if not val_result["is_valid"]:
                raise ValueError(f"Dataset validation failed: {', '.join(val_result['issues'])}")
            self._update_step(job, 0, "completed", t0)

            # --- STEP 2: Preparing Data ---
            t0 = time.time()
            self._check_cancelled(job_id)
            self._update_step(job, 1, "running")
            df_raw = dataset_service.load_dataframe(dataset)
            loader = DataLoader(target_column=effective_target)
            X_raw, y_raw = loader.split_features_target(df_raw, effective_target)

            profiler = DataProfiler()
            profile_meta = profiler.profile(X_raw, y_raw, dataset_name=dataset.name)

            task_type = dataset.task_type or job.config.get("task_type", "classification")
            is_regression = (task_type == "regression")
            scaling = job.config.get("scaling", "standard")
            calibrate = job.config.get("calibrate", False)

            preprocessor = DataPreprocessor(scaling=scaling, task_type=task_type)
            X_clean, y_clean = preprocessor.fit_transform(X_raw, y_raw)
            self._update_step(job, 1, "completed", t0)

            # --- STEP 3: Running Baseline Models ---
            t0 = time.time()
            self._check_cancelled(job_id)
            self._update_step(job, 2, "running")
            n_folds = job.config.get("n_folds", 5)
            random_state = job.config.get("random_state", 42)
            oof_estimator = OutOfFoldEstimator(
                n_splits=n_folds,
                random_state=random_state,
                calibrate=calibrate,
                task_type=task_type
            )
            oof_res = oof_estimator.fit_predict(X_clean, y_clean)
            oof_probs = oof_res["oof_probs"]
            all_oof = oof_res["all_model_oof"]

            if is_regression:
                base_eval = oof_res["metrics"]["ensemble"]
            else:
                retrainer = DownstreamRetrainer(random_state=random_state, n_folds=n_folds)
                base_eval = retrainer.evaluate_dataset(X_clean, y_clean)
            self._update_step(job, 2, "completed", t0)

            # --- STEP 4: Computing Signals ---
            t0 = time.time()
            self._check_cancelled(job_id)
            self._update_step(job, 3, "running")
            signal_extractor = SignalExtractor(random_state=random_state)
            signals_dict = signal_extractor.extract_all_signals(
                X=X_clean, y=y_clean, oof_probs=oof_probs, all_model_oof=all_oof, task_type=task_type
            )
            self._update_step(job, 3, "completed", t0)

            # --- STEP 5: Calculating Priority Scores ---
            t0 = time.time()
            self._check_cancelled(job_id)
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

            # Enrich ranked_queue with actual row data, predictions, and human explanations
            if is_regression:
                class_names = []
                oof_preds_flat = oof_res["oof_preds"].ravel()
                reg_explanations = getattr(signal_extractor, "latest_regression_explanations", [])
                reg_expl_map = {item["index"]: item for item in reg_explanations}
            else:
                class_names = [str(c) for c in getattr(preprocessor.label_encoder, "classes_", [])]
                pred_indices = np.argmax(oof_probs, axis=1)
                confidences = np.max(oof_probs, axis=1)

            actual_labels_list = []
            predicted_labels_list = []
            confidences_list = []
            row_data_list = []
            class_probs_list = []
            top_signals_list = []
            explanations_list = []
            embed_inline_row_data = len(ranked_queue) <= 2000

            conflict_explanations = getattr(signal_extractor, "latest_conflict_explanations", [])

            for idx_val in ranked_queue["sample_index"]:
                idx = int(idx_val)
                raw_act = y_raw.iloc[idx] if hasattr(y_raw, "iloc") else y_raw[idx]

                if is_regression:
                    act = f"{float(raw_act):.4f}"
                    pred_val = float(oof_preds_flat[idx]) if idx < len(oof_preds_flat) else 0.0
                    pred_label = f"{pred_val:.4f}"
                    conf = max(0.0, 1.0 - float(signals_dict["signal_a"][idx])) if idx < len(signals_dict["signal_a"]) else 0.5
                    probs_dict = {"predicted_value": round(pred_val, 4)}
                else:
                    act = str(raw_act)
                    p_idx = int(pred_indices[idx]) if idx < len(pred_indices) else 0
                    pred_label = class_names[p_idx] if p_idx < len(class_names) else str(p_idx)
                    conf = float(confidences[idx]) if idx < len(confidences) else 0.5
                    probs_dict = {}
                    if idx < len(oof_probs):
                        for c_i, c_name in enumerate(class_names):
                            if c_i < len(oof_probs[idx]):
                                probs_dict[c_name] = round(float(oof_probs[idx][c_i]), 4)

                actual_labels_list.append(act)
                predicted_labels_list.append(pred_label)
                confidences_list.append(round(conf, 4))
                class_probs_list.append(probs_dict)

                if embed_inline_row_data and hasattr(X_raw, "iloc") and idx < len(X_raw):
                    row_dict = {}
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
                else:
                    row_data_list.append(None)

                # Generate actionable explanation and identify dominant signal
                s_a = float(signals_dict["signal_a"][idx]) if idx < len(signals_dict["signal_a"]) else 0.0
                s_b = float(signals_dict["signal_b"][idx]) if idx < len(signals_dict["signal_b"]) else 0.0
                s_c = float(signals_dict["signal_c"][idx]) if idx < len(signals_dict["signal_c"]) else 0.0
                s_d = float(signals_dict["signal_d"][idx]) if idx < len(signals_dict["signal_d"]) else 0.0
                s_e = float(signals_dict["signal_e"][idx]) if "signal_e" in signals_dict and idx < len(signals_dict["signal_e"]) else 0.0

                sig_tuples = [
                    ("Conflicting Duplicates", s_e),
                    ("Model Residual" if is_regression else "Model Uncertainty", s_a),
                    ("Neighborhood Disagreement", s_b),
                    ("Ensemble Disagreement", s_c),
                    ("Feature Outlier", s_d),
                ]
                dominant_sig, dominant_val = max(sig_tuples, key=lambda t: t[1])
                top_signals_list.append(dominant_sig)

                # Explanations
                if is_regression and idx in reg_expl_map:
                    expl = reg_expl_map[idx]["explanation"]
                elif s_e >= 0.5 and idx < len(conflict_explanations) and conflict_explanations[idx].get("has_conflict"):
                    expl = conflict_explanations[idx]["details"]
                elif dominant_sig in ["Model Uncertainty", "Model Residual"]:
                    expl = (
                        f"Significant residual: predicted {pred_label} vs observed {act}."
                        if is_regression else
                        f"High model uncertainty (confidence {conf:.2f}); predicted '{pred_label}' over observed '{act}'."
                    )
                elif dominant_sig == "Neighborhood Disagreement":
                    if is_regression:
                        expl = f"Neighborhood disagreement: nearest neighbors diverge from observed value {act}."
                    elif pred_label != act:
                        expl = f"Feature neighborhood disagreement: local feature neighbors predominantly belong to class '{pred_label}'."
                    else:
                        expl = f"Feature neighborhood disagreement: local feature neighbors frequently carry a different label than '{act}'."
                elif dominant_sig == "Ensemble Disagreement":
                    expl = f"Model ensemble disagreement: baseline models disagree on prediction."
                elif dominant_sig == "Feature Outlier":
                    expl = f"Feature outlier: sample is situated in a sparse or anomalous region of feature space."
                else:
                    expl = f"Suspicious label flagged across multiple detection signals."
                explanations_list.append(expl)

            ranked_queue["actual_label"] = actual_labels_list
            ranked_queue["predicted_label"] = predicted_labels_list
            ranked_queue["confidence"] = confidences_list
            ranked_queue["row_data"] = row_data_list
            ranked_queue["class_probabilities"] = class_probs_list
            ranked_queue["top_signal"] = top_signals_list
            ranked_queue["explanation"] = explanations_list

            self._update_step(job, 4, "completed", t0)

            # --- STEP 6: Preparing Results ---
            t0 = time.time()
            self._check_cancelled(job_id)
            self._update_step(job, 5, "running")

            # 1. Save clean arrays and register D_0 in DatasetVersionManager
            storage.save_job_arrays(job_id, X_clean, y_clean, getattr(preprocessor, "label_encoder", None))
            vm = storage.get_version_manager(job_id)
            vm.register_version(
                version_id="D_0",
                X=X_clean,
                y=y_clean,
                metadata={"job_id": job_id, "dataset_id": dataset.id, "classes": class_names},
            )

            # 2. Compute UI summary metrics
            total_recs = profile_meta.get("n_samples", len(ranked_queue))
            priority_levels = []
            for act, pred, p_sc, e_sc in zip(
                actual_labels_list,
                predicted_labels_list,
                ranked_queue["priority_score"],
                ranked_queue["error_score"],
            ):
                p_val = float(p_sc)
                e_val = float(e_sc)
                is_mismatch = bool(act and pred and act != pred)
                if is_mismatch and (p_val >= 0.50 or e_val >= 0.50):
                    priority_levels.append("high")
                elif is_mismatch or p_val >= 0.35 or e_val >= 0.40:
                    priority_levels.append("medium")
                else:
                    priority_levels.append("low")

            ranked_queue["priority"] = priority_levels
            ranked_queue["priority_level"] = priority_levels

            high_count = priority_levels.count("high")
            med_count = priority_levels.count("medium")
            low_count = priority_levels.count("low")
            suspicious_count = high_count + med_count

            # 3. Principled Noise Estimation (Confident-Learning style)
            n_samples = len(y_clean)
            num_classes = len(class_names)
            if num_classes > 1 and len(oof_probs) == n_samples:
                thresholds = np.zeros(num_classes)
                for c_i in range(num_classes):
                    c_mask = (y_clean == c_i)
                    if np.any(c_mask):
                        thresholds[c_i] = float(np.mean(oof_probs[c_mask, c_i]))
                    else:
                        thresholds[c_i] = 1.0 / num_classes

                confident_errors = 0
                for i in range(n_samples):
                    obs_c = int(y_clean[i]) if i < len(y_clean) else 0
                    is_err = False
                    for k in range(num_classes):
                        if k != obs_c and oof_probs[i, k] >= thresholds[k]:
                            is_err = True
                            break
                    if is_err:
                        confident_errors += 1

                estimated_noise_rate = confident_errors / max(1, n_samples)
                health_score = max(0.0, min(1.0, 1.0 - estimated_noise_rate))
                health_method = "confident_learning_estimate"
            else:
                estimated_noise_rate = suspicious_count / max(1, total_recs)
                health_score = max(0.0, min(1.0, 1.0 - (suspicious_count / max(1, total_recs))))
                health_method = "suspicious_fraction_estimate"

            # 95% Wilson score interval for estimated noise rate
            n_eff = max(1, n_samples)
            z = 1.96
            p_hat = estimated_noise_rate
            denom = 1.0 + (z ** 2) / n_eff
            center = (p_hat + (z ** 2) / (2.0 * n_eff)) / denom
            half_width = z * np.sqrt((p_hat * (1.0 - p_hat) + (z ** 2) / (4.0 * n_eff)) / n_eff) / denom
            noise_ci_low = float(max(0.0, center - half_width))
            noise_ci_high = float(min(1.0, center + half_width))

            # 4. Real Estimated Correction Impact (mean expected benefit of top review candidates)
            if "expected_benefit" in ranked_queue and len(ranked_queue) > 0:
                top_k_benefit = min(len(ranked_queue), 25)
                est_impact = float(round(ranked_queue["expected_benefit"].head(top_k_benefit).mean(), 4))
            else:
                est_impact = 0.0

            # 5. Real Out-Of-Fold Confidence Histogram
            if len(oof_probs) > 0:
                max_confs = np.max(oof_probs, axis=1) if oof_probs.ndim > 1 else np.clip(oof_probs.ravel(), 0.0, 1.0)
            else:
                max_confs = np.array([])
            b0_20 = int(np.sum((max_confs >= 0.0) & (max_confs < 0.2)))
            b20_40 = int(np.sum((max_confs >= 0.2) & (max_confs < 0.4)))
            b40_60 = int(np.sum((max_confs >= 0.4) & (max_confs < 0.6)))
            b60_80 = int(np.sum((max_confs >= 0.6) & (max_confs < 0.8)))
            b80_100 = int(np.sum((max_confs >= 0.8) & (max_confs <= 1.0)))

            real_confidence_buckets = [
                {"bucket": "0-20%", "count": b0_20},
                {"bucket": "20-40%", "count": b20_40},
                {"bucket": "40-60%", "count": b40_60},
                {"bucket": "60-80%", "count": b60_80},
                {"bucket": "80-100%", "count": b80_100},
            ]

            # Signal flagged counts
            sig_a_flagged = int(np.sum(signals_dict["signal_a"] > 0.5))
            sig_b_flagged = int(np.sum(signals_dict["signal_b"] > 0.5))
            sig_c_flagged = int(np.sum(signals_dict["signal_c"] > 0.5))
            sig_d_flagged = int(np.sum(signals_dict["signal_d"] > 0.5))
            sig_e_flagged = int(np.sum(signals_dict.get("signal_e", np.zeros(len(X_clean))) > 0.5))

            result_id = f"res-{uuid.uuid4().hex[:8]}"
            now_iso = datetime.now(timezone.utc).isoformat()

            # Package formatted results
            # Effective weights used by PriorityRankingEngine
            eff_weights = getattr(priority_engine, "weights", None) or {}
            signal_definitions = [
                {
                    "id": "signal_a",
                    "name": "Model Uncertainty (Signal A)",
                    "weight": float(eff_weights.get("signal_a", 0.25)),
                    "description": "Out-of-fold entropy, margin confidence, and predicted-vs-observed probability discrepancy.",
                },
                {
                    "id": "signal_b",
                    "name": "Neighborhood Disagreement (Signal B)",
                    "weight": float(eff_weights.get("signal_b", 0.25)),
                    "description": "k-NN feature-space label disagreement with local neighbors.",
                },
                {
                    "id": "signal_c",
                    "name": "Ensemble Disagreement (Signal C)",
                    "weight": float(eff_weights.get("signal_c", 0.25)),
                    "description": "Variance across out-of-fold predictions of diverse baseline models (LR, RF, XGBoost).",
                },
                {
                    "id": "signal_d",
                    "name": "Feature Outlierness (Signal D)",
                    "weight": float(eff_weights.get("signal_d", 0.25)),
                    "description": "Isolation Forest and Local Outlier Factor anomaly scoring in feature space.",
                },
            ]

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
                    "health_score_method": health_method,
                    "estimated_noise_rate": round(estimated_noise_rate, 4),
                    "estimated_noise_rate_ci": [round(noise_ci_low, 4), round(noise_ci_high, 4)],
                    "estimated_correction_impact": est_impact,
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
                    {"signal": "Conflicting Duplicates", "flagged": sig_e_flagged, "pct": round(sig_e_flagged / max(1, total_recs) * 100, 1)},
                ],
                "confidence_buckets": real_confidence_buckets,
                "signal_definitions": signal_definitions,
            }
            storage.save_results(result_id, results_payload)
            self._update_step(job, 5, "completed", t0)

            # Finalize Job
            job.status = JobStatus.COMPLETED
            job.stage = JobStage.COMPLETED
            job.progress_pct = 100
            job.current_step = "Finished"
            job.result_id = result_id
            job.completed_at = datetime.now(timezone.utc).isoformat()
            job.duration_seconds = round(time.time() - start_time, 2)
            job.execution_logs.append(f"[{datetime.now(timezone.utc).isoformat()}] Job completed successfully in {job.duration_seconds}s.")
            storage.save_job(job)

        except JobCancelledException as e:
            job = storage.get_job(job_id) or job
            job.status = JobStatus.CANCELLED
            job.stage = JobStage.CANCELLED
            job.current_step = "Cancelled by user"
            job.completed_at = datetime.now(timezone.utc).isoformat()
            job.duration_seconds = round(time.time() - start_time, 2)
            for step in job.steps:
                if step.status in ["running", "pending"]:
                    step.status = "cancelled"
            job.execution_logs.append(
                f"[{datetime.now(timezone.utc).isoformat()}] {str(e)} Execution halted."
            )
            storage.save_job(job)

        except Exception as e:
            job.status = JobStatus.FAILED
            job.stage = JobStage.FAILED
            job.error = str(e)
            job.current_step = "Failed"
            job.completed_at = datetime.now(timezone.utc).isoformat()
            job.duration_seconds = round(time.time() - start_time, 2)

            # Mark current step as failed
            for step in job.steps:
                if step.status == "running":
                    step.status = "failed"
            storage.save_job(job)


job_service = JobService()
