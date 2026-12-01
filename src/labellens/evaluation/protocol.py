"""
Leakage-Free Evaluation Protocol for LabelLens.

Implements the corrected evaluation pipeline:
1. Stratified train/test split (default 70/30) of CLEAN data per seed.
2. Feature standardization fitted strictly on training features.
3. Label noise injected ONLY into training labels; test labels stay 100% clean.
4. Ranker observes ONLY (X_train, y_train_noisy) — never clean labels, error_mask, or test set.
5. Simulated oracle human review fixes errors among top-K training rows under budgets (5%, 10%, 20%).
6. Downstream model is retrained on corrected training data and scored ONLY on clean held-out test data.
7. Multi-seed aggregation with random review averaged over multiple draws and 95% t-intervals.
"""

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from labellens.baseline.oof_estimator import OutOfFoldEstimator
from labellens.evaluation.retrainer import DownstreamRetrainer
from labellens.prioritization.benefit_model import ExpectedBenefitModel
from labellens.prioritization.cost_estimator import ReviewCostEstimator
from labellens.prioritization.priority_engine import PriorityRankingEngine
from labellens.signals.signal_extractor import SignalExtractor
from labellens.synthetic.noise_generator import generate_corrupted_dataset


DEFAULT_FUSION_WEIGHTS: Dict[str, float] = {
    "signal_a": 0.25,
    "signal_b": 0.25,
    "signal_c": 0.25,
    "signal_d": 0.25,
}

CONFIG_SPEC_WEIGHTS: Dict[str, float] = {
    "signal_a": 0.30,
    "signal_b": 0.30,
    "signal_c": 0.25,
    "signal_d": 0.15,
}


def compute_cleanlab_ranking(
    y_train_noisy: np.ndarray,
    oof_probs: np.ndarray,
) -> Tuple[np.ndarray, bool]:
    """Rank training indices most-likely-mislabeled first using cleanlab.

    Returns:
        (ranked_indices, used_cleanlab_pkg)
    """
    try:
        from cleanlab.rank import get_label_quality_scores

        quality_scores = get_label_quality_scores(
            labels=np.asarray(y_train_noisy, dtype=np.int64),
            pred_probs=np.asarray(oof_probs, dtype=np.float64),
        )
        return np.argsort(quality_scores, kind="mergesort"), True
    except Exception:
        y_idx = np.asarray(y_train_noisy, dtype=np.int64)
        clipped = np.clip(y_idx, 0, oof_probs.shape[1] - 1)
        self_conf = oof_probs[np.arange(len(y_idx)), clipped]
        return np.argsort(self_conf, kind="mergesort"), False


def extract_train_artifacts(
    X_train: np.ndarray,
    y_train_noisy: np.ndarray,
    seed: int,
    n_oof_splits: int = 3,
    calibrate_oof: bool = False,
) -> Dict[str, Any]:
    """Compute OOF probabilities and detection signals strictly on noisy training data."""
    n_classes = len(np.unique(y_train_noisy))
    min_class_count = int(np.min(np.bincount(y_train_noisy))) if len(y_train_noisy) else 0
    effective_splits = max(2, min(n_oof_splits, min_class_count))

    oof_est = OutOfFoldEstimator(
        n_splits=effective_splits,
        random_state=int(seed),
        calibrate=calibrate_oof,
    )
    oof_probs, all_oof = oof_est.compute_oof_probabilities(X_train, y_train_noisy)
    sig_ext = SignalExtractor(random_state=int(seed))
    signals = sig_ext.extract_all_signals(X_train, y_train_noisy, oof_probs, all_oof)
    costs = ReviewCostEstimator().compute_cost(X_train, y_train_noisy)

    return {
        "oof_probs": oof_probs,
        "all_oof": all_oof,
        "signals": signals,
        "costs": costs,
        "n_classes": n_classes,
    }


def rank_train_candidates(
    X_train: np.ndarray,
    y_train_noisy: np.ndarray,
    strategy: str = "labellens",
    seed: int = 42,
    weights: Optional[Dict[str, float]] = None,
    precomputed: Optional[Dict[str, Any]] = None,
    calibrate_p_wrong: bool = False,
) -> np.ndarray:
    """Rank training sample indices (0..N_train-1) from most suspect to cleanest.

    Strict contract: This function accepts ONLY noisy training inputs (X_train, y_train_noisy).
    Clean labels, error masks, and test data cannot be passed or accessed.
    """
    n_train = len(y_train_noisy)
    strat = strategy.lower().strip()

    if strat == "random":
        rng = np.random.default_rng(int(seed))
        return rng.permutation(n_train)

    artifacts = precomputed or extract_train_artifacts(X_train, y_train_noisy, seed=seed)
    signals = artifacts["signals"]
    oof_probs = artifacts["oof_probs"]
    costs = artifacts["costs"]

    if strat in ("uncertainty_only", "signal_a"):
        return np.argsort(-signals["signal_a"], kind="mergesort")
    if strat in ("neighborhood_only", "signal_b"):
        return np.argsort(-signals["signal_b"], kind="mergesort")
    if strat in ("ensemble_only", "signal_c"):
        return np.argsort(-signals["signal_c"], kind="mergesort")
    if strat in ("outlier_only", "signal_d"):
        return np.argsort(-signals["signal_d"], kind="mergesort")
    if strat == "conflict_only":
        return np.argsort(-signals.get("signal_e", np.zeros(n_train)), kind="mergesort")
    if strat == "cleanlab":
        ranked, _ = compute_cleanlab_ranking(y_train_noisy, oof_probs)
        return ranked

    if strat == "labellens":
        used_weights = weights if weights is not None else DEFAULT_FUSION_WEIGHTS
        bm = ExpectedBenefitModel(weights=used_weights)
        benefits = bm.compute_expected_benefit(
            X=X_train,
            y=y_train_noisy,
            oof_probs=oof_probs,
            signals_dict=signals,
            weights=used_weights,
            calibrate_p_wrong=calibrate_p_wrong,
        )
        engine = PriorityRankingEngine(weights=used_weights)
        ranked_df = engine.rank(
            signal_a=signals["signal_a"],
            signal_b=signals["signal_b"],
            signal_c=signals["signal_c"],
            signal_d=signals["signal_d"],
            signal_e=signals.get("signal_e"),
            expected_benefit=benefits,
            review_cost=costs,
            sample_index=np.arange(n_train),
            observed_label=y_train_noisy,
        )
        return ranked_df["sample_index"].to_numpy(dtype=np.int64)

    raise ValueError(
        f"Unknown ranking strategy '{strategy}'. Expected one of: random, uncertainty_only, "
        "neighborhood_only, ensemble_only, outlier_only, cleanlab, labellens."
    )


def evaluate_oracle_review_at_budgets(
    X_train: np.ndarray,
    y_train_noisy: np.ndarray,
    y_train_clean: np.ndarray,
    X_test: np.ndarray,
    y_test_clean: np.ndarray,
    strategy_rankings: Dict[str, np.ndarray],
    budgets: Sequence[float] = (0.05, 0.10, 0.20),
    model_name: str = "logistic_regression",
    n_random_draws: int = 20,
    seed: int = 42,
    include_oracle_strategy: bool = True,
) -> pd.DataFrame:
    """Evaluate all ranking strategies strictly on clean held-out test data."""
    n_train = len(y_train_noisy)
    error_mask = y_train_noisy != y_train_clean
    total_true_errors = int(np.sum(error_mask))

    retrainer = DownstreamRetrainer(random_state=int(seed), n_folds=3, model_names=[model_name], n_jobs=1)

    base_res = retrainer.evaluate_single_model(model_name, X_train, y_train_noisy, X_test, y_test_clean)
    clean_train_res = retrainer.evaluate_single_model(model_name, X_train, y_train_clean, X_test, y_test_clean)

    rows: List[Dict[str, Any]] = [
        {
            "strategy": "no_review",
            "budget": 0.0,
            "k": 0,
            "precision_at_k": 0.0,
            "recall_at_k": 0.0,
            "errors_found": 0,
            "total_errors": total_true_errors,
            "accuracy": float(base_res["accuracy"]),
            "f1_macro": float(base_res["f1_macro"]),
            "balanced_acc": float(base_res["balanced_acc"]),
        },
        {
            "strategy": "clean_train_ceiling",
            "budget": 1.0,
            "k": n_train,
            "precision_at_k": 1.0,
            "recall_at_k": 1.0,
            "errors_found": total_true_errors,
            "total_errors": total_true_errors,
            "accuracy": float(clean_train_res["accuracy"]),
            "f1_macro": float(clean_train_res["f1_macro"]),
            "balanced_acc": float(clean_train_res["balanced_acc"]),
        },
    ]

    all_rankings = dict(strategy_rankings)
    if include_oracle_strategy:
        err_idx = np.where(error_mask)[0]
        clean_idx = np.where(~error_mask)[0]
        all_rankings["oracle"] = np.concatenate([err_idx, clean_idx])

    rng = np.random.default_rng(int(seed) + 10007)

    for b in budgets:
        k = max(1, min(n_train, int(round(n_train * float(b)))))

        for strat_name, ranked_idx in all_rankings.items():
            if strat_name == "random":
                continue
            top_k = np.asarray(ranked_idx, dtype=np.int64)[:k]
            tp = int(np.sum(error_mask[top_k]))
            y_fixed = y_train_noisy.copy()
            y_fixed[top_k] = y_train_clean[top_k]
            res = retrainer.evaluate_single_model(model_name, X_train, y_fixed, X_test, y_test_clean)

            rows.append({
                "strategy": strat_name,
                "budget": float(b),
                "k": k,
                "precision_at_k": tp / k if k > 0 else 0.0,
                "recall_at_k": tp / total_true_errors if total_true_errors > 0 else 0.0,
                "errors_found": tp,
                "total_errors": total_true_errors,
                "accuracy": float(res["accuracy"]),
                "f1_macro": float(res["f1_macro"]),
                "balanced_acc": float(res["balanced_acc"]),
            })

        # Random review averaged across `n_random_draws` independent draws for this seed
        if "random" in all_rankings or True:
            r_precs, r_recs, r_tps, r_accs, r_f1s, r_bas = [], [], [], [], [], []
            for _ in range(max(1, int(n_random_draws))):
                draw_idx = rng.choice(n_train, size=k, replace=False)
                tp = int(np.sum(error_mask[draw_idx]))
                y_fixed = y_train_noisy.copy()
                y_fixed[draw_idx] = y_train_clean[draw_idx]
                res = retrainer.evaluate_single_model(model_name, X_train, y_fixed, X_test, y_test_clean)
                r_precs.append(tp / k if k > 0 else 0.0)
                r_recs.append(tp / total_true_errors if total_true_errors > 0 else 0.0)
                r_tps.append(tp)
                r_accs.append(res["accuracy"])
                r_f1s.append(res["f1_macro"])
                r_bas.append(res["balanced_acc"])

            rows.append({
                "strategy": "random",
                "budget": float(b),
                "k": k,
                "precision_at_k": float(np.mean(r_precs)),
                "recall_at_k": float(np.mean(r_recs)),
                "errors_found": float(np.mean(r_tps)),
                "total_errors": total_true_errors,
                "accuracy": float(np.mean(r_accs)),
                "f1_macro": float(np.mean(r_f1s)),
                "balanced_acc": float(np.mean(r_bas)),
            })

    return pd.DataFrame(rows)


def run_single_seed_protocol(
    X_raw: np.ndarray,
    y_clean: np.ndarray,
    seed: int = 42,
    test_size: float = 0.30,
    noise_type: str = "uniform",
    noise_rate: float = 0.10,
    budgets: Sequence[float] = (0.05, 0.10, 0.20),
    strategies: Sequence[str] = (
        "random",
        "uncertainty_only",
        "neighborhood_only",
        "ensemble_only",
        "outlier_only",
        "labellens",
        "cleanlab",
    ),
    model_name: str = "logistic_regression",
    n_random_draws: int = 20,
    weights: Optional[Dict[str, float]] = None,
    calibrate_oof: bool = False,
    custom_ranker_wrapper: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run one complete leakage-free evaluation seed on (X_raw, y_clean).

    Clean labels in test split remain untouched ground truth throughout.
    Noise is injected exclusively into training labels after splitting.
    """
    X_tr_raw, X_te_raw, y_tr_clean, y_te_clean = train_test_split(
        X_raw,
        y_clean,
        test_size=test_size,
        stratify=y_clean,
        random_state=int(seed),
    )

    # Fit feature scaling strictly on train features to prevent test leakage
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_tr_raw)
    X_test = scaler.transform(X_te_raw)

    _, _, y_train_noisy, error_mask, noise_meta = generate_corrupted_dataset(
        X=X_train,
        y=y_tr_clean,
        metadata={"dataset_name": "protocol"},
        noise_rate=float(noise_rate),
        seed=int(seed),
        noise_type=noise_type,
    )

    precomputed = extract_train_artifacts(
        X_train=X_train,
        y_train_noisy=y_train_noisy,
        seed=int(seed),
        calibrate_oof=calibrate_oof,
    )

    strategy_rankings: Dict[str, np.ndarray] = {}
    for strat in strategies:
        if strat in ("random", "oracle"):
            continue
        if strat == "labellens" and custom_ranker_wrapper is not None:
            strategy_rankings[strat] = custom_ranker_wrapper(X_train, y_train_noisy)
        else:
            strategy_rankings[strat] = rank_train_candidates(
                X_train=X_train,
                y_train_noisy=y_train_noisy,
                strategy=strat,
                seed=int(seed),
                weights=weights,
                precomputed=precomputed,
            )

    eval_df = evaluate_oracle_review_at_budgets(
        X_train=X_train,
        y_train_noisy=y_train_noisy,
        y_train_clean=y_tr_clean,
        X_test=X_test,
        y_test_clean=y_te_clean,
        strategy_rankings=strategy_rankings,
        budgets=budgets,
        model_name=model_name,
        n_random_draws=n_random_draws,
        seed=int(seed),
        include_oracle_strategy=True,
    )
    eval_df["seed"] = int(seed)
    eval_df["noise_type"] = noise_type
    eval_df["noise_rate"] = float(noise_rate)

    artifacts_meta = {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "true_train_errors": int(np.sum(error_mask)),
        "noise_meta": noise_meta,
        "y_test_clean": y_te_clean.copy(),
    }
    return eval_df, artifacts_meta


def aggregate_seed_results_with_ci(per_seed_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-seed metrics into Mean ± 95% Student t-interval."""
    metrics = ["precision_at_k", "recall_at_k", "accuracy", "f1_macro", "balanced_acc"]
    group_cols = [c for c in ["dataset", "noise_type", "noise_rate", "strategy", "budget"] if c in per_seed_df.columns]

    rows = []
    for key_vals, grp in per_seed_df.groupby(group_cols, sort=False):
        key_dict = dict(zip(group_cols, key_vals if isinstance(key_vals, tuple) else (key_vals,)))
        n_seeds = len(grp)
        t_crit = float(stats.t.ppf(0.975, df=n_seeds - 1)) if n_seeds > 1 else 0.0

        row: Dict[str, Any] = {**key_dict, "n_seeds": n_seeds, "ci_method": "t_interval_95"}
        for m in metrics:
            vals = grp[m].to_numpy(dtype=np.float64)
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals, ddof=1)) if n_seeds > 1 else 0.0
            ci_v = float(t_crit * std_v / np.sqrt(n_seeds)) if n_seeds > 1 else 0.0
            row[f"{m}_mean"] = round(mean_v, 4)
            row[f"{m}_std"] = round(std_v, 4)
            row[f"{m}_ci95"] = round(ci_v, 4)
        rows.append(row)

    return pd.DataFrame(rows)


def run_multi_seed_protocol(
    X_raw: np.ndarray,
    y_clean: np.ndarray,
    dataset_name: str,
    seeds: Sequence[int] = tuple(range(20)),
    test_size: float = 0.30,
    noise_type: str = "uniform",
    noise_rate: float = 0.10,
    budgets: Sequence[float] = (0.05, 0.10, 0.20),
    model_name: str = "logistic_regression",
    n_random_draws: int = 20,
    weights: Optional[Dict[str, float]] = None,
    calibrate_oof: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run corrected protocol across N seeds and aggregate mean ± 95% t-interval."""
    seed_dfs = []
    for seed in seeds:
        df_s, _ = run_single_seed_protocol(
            X_raw=X_raw,
            y_clean=y_clean,
            seed=int(seed),
            test_size=test_size,
            noise_type=noise_type,
            noise_rate=noise_rate,
            budgets=budgets,
            model_name=model_name,
            n_random_draws=n_random_draws,
            weights=weights,
            calibrate_oof=calibrate_oof,
        )
        df_s["dataset"] = dataset_name
        seed_dfs.append(df_s)

    per_seed_df = pd.concat(seed_dfs, ignore_index=True)
    summary_df = aggregate_seed_results_with_ci(per_seed_df)
    return per_seed_df, summary_df


def tune_weights_on_dev_seeds(
    X_raw: np.ndarray,
    y_clean: np.ndarray,
    dev_seeds: Sequence[int] = (100, 101, 102),
    noise_type: str = "instance_dependent",
    noise_rate: float = 0.10,
    budget: float = 0.10,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Tune signal fusion weights strictly on disjoint dev seeds (never on final reporting seeds or test data).

    Evaluates a coarse simplex grid over (w_A, w_B, w_C, w_D) maximizing dev recall@10%.
    """
    candidates = [
        {"signal_a": 0.25, "signal_b": 0.25, "signal_c": 0.25, "signal_d": 0.25},  # Equal
        {"signal_a": 0.30, "signal_b": 0.30, "signal_c": 0.25, "signal_d": 0.15},  # Config spec
        {"signal_a": 0.40, "signal_b": 0.35, "signal_c": 0.20, "signal_d": 0.05},  # Boundary-weighted, low D
        {"signal_a": 0.45, "signal_b": 0.35, "signal_c": 0.20, "signal_d": 0.00},  # Drop D
        {"signal_a": 0.50, "signal_b": 0.25, "signal_c": 0.20, "signal_d": 0.05},  # Model-heavy
        {"signal_a": 0.30, "signal_b": 0.45, "signal_c": 0.20, "signal_d": 0.05},  # Neighbor-heavy
    ]

    dev_splits = []
    for s in dev_seeds:
        X_tr_raw, _, y_tr_clean, _ = train_test_split(
            X_raw, y_clean, test_size=0.30, stratify=y_clean, random_state=int(s)
        )
        X_tr = StandardScaler().fit_transform(X_tr_raw)
        _, _, y_tr_noisy, err_mask, _ = generate_corrupted_dataset(
            X=X_tr, y=y_tr_clean, metadata={"dataset_name": "dev"}, noise_rate=noise_rate, seed=int(s), noise_type=noise_type
        )
        arts = extract_train_artifacts(X_tr, y_tr_noisy, seed=int(s))
        dev_splits.append((X_tr, y_tr_noisy, err_mask, arts))

    records = []
    best_score = -1.0
    best_weights = dict(DEFAULT_FUSION_WEIGHTS)

    for w_dict in candidates:
        recalls = []
        for X_tr, y_tr_noisy, err_mask, arts in dev_splits:
            ranked = rank_train_candidates(
                X_tr, y_tr_noisy, strategy="labellens", seed=100, weights=w_dict, precomputed=arts
            )
            k = max(1, int(round(len(y_tr_noisy) * budget)))
            tp = int(np.sum(err_mask[ranked[:k]]))
            total_e = max(1, int(np.sum(err_mask)))
            recalls.append(tp / total_e)
        mean_rec = float(np.mean(recalls))
        records.append({**w_dict, "dev_mean_recall_at_k": round(mean_rec, 4)})
        if mean_rec > best_score:
            best_score = mean_rec
            best_weights = dict(w_dict)

    return best_weights, pd.DataFrame(records)


def run_ablation_and_weight_study(
    X_raw: np.ndarray,
    y_clean: np.ndarray,
    dataset_name: str,
    seeds: Sequence[int] = tuple(range(20)),
    noise_type: str = "instance_dependent",
    noise_rate: float = 0.10,
    budget: float = 0.10,
    test_size: float = 0.30,
    model_name: str = "logistic_regression",
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
    """Run Leave-One-Signal-Out ablation + Equal vs Config vs Dev-Tuned weights across N seeds."""
    tuned_weights, dev_tuning_df = tune_weights_on_dev_seeds(
        X_raw=X_raw,
        y_clean=y_clean,
        dev_seeds=(100, 101, 102),
        noise_type=noise_type,
        noise_rate=noise_rate,
        budget=budget,
    )

    variants: Dict[str, Dict[str, float]] = {
        "equal_weights_0.25": dict(DEFAULT_FUSION_WEIGHTS),
        "config_spec_0.30_0.30_0.25_0.15": dict(CONFIG_SPEC_WEIGHTS),
        "tuned_weights_dev_split": dict(tuned_weights),
        "drop_signal_a": {"signal_a": 0.0, "signal_b": 1 / 3, "signal_c": 1 / 3, "signal_d": 1 / 3},
        "drop_signal_b": {"signal_a": 1 / 3, "signal_b": 0.0, "signal_c": 1 / 3, "signal_d": 1 / 3},
        "drop_signal_c": {"signal_a": 1 / 3, "signal_b": 1 / 3, "signal_c": 0.0, "signal_d": 1 / 3},
        "drop_signal_d": {"signal_a": 1 / 3, "signal_b": 1 / 3, "signal_c": 1 / 3, "signal_d": 0.0},
    }

    rows = []
    for seed in seeds:
        X_tr_raw, X_te_raw, y_tr_clean, y_te_clean = train_test_split(
            X_raw, y_clean, test_size=test_size, stratify=y_clean, random_state=int(seed)
        )
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_tr_raw)
        X_te = sc.transform(X_te_raw)

        _, _, y_tr_noisy, err_mask, _ = generate_corrupted_dataset(
            X=X_tr, y=y_tr_clean, metadata={"dataset_name": dataset_name}, noise_rate=noise_rate, seed=int(seed), noise_type=noise_type
        )
        arts = extract_train_artifacts(X_tr, y_tr_noisy, seed=int(seed))
        total_err = max(1, int(np.sum(err_mask)))
        k = max(1, int(round(len(y_tr_noisy) * budget)))

        retrainer = DownstreamRetrainer(random_state=int(seed), n_folds=3, model_names=[model_name], n_jobs=1)
        base_f1 = float(retrainer.evaluate_single_model(model_name, X_tr, y_tr_noisy, X_te, y_te_clean)["f1_macro"])

        for v_name, w_dict in variants.items():
            ranked = rank_train_candidates(X_tr, y_tr_noisy, strategy="labellens", seed=int(seed), weights=w_dict, precomputed=arts)
            top_k = ranked[:k]
            tp = int(np.sum(err_mask[top_k]))
            y_fixed = y_tr_noisy.copy()
            y_fixed[top_k] = y_tr_clean[top_k]
            res = retrainer.evaluate_single_model(model_name, X_tr, y_fixed, X_te, y_te_clean)

            rows.append({
                "dataset": dataset_name,
                "noise_type": noise_type,
                "noise_rate": float(noise_rate),
                "budget": float(budget),
                "seed": int(seed),
                "variant": v_name,
                "precision_at_k": tp / k,
                "recall_at_k": tp / total_err,
                "accuracy": float(res["accuracy"]),
                "f1_macro": float(res["f1_macro"]),
                "balanced_acc": float(res["balanced_acc"]),
                "f1_recovery": float(res["f1_macro"]) - base_f1,
            })

    per_seed_df = pd.DataFrame(rows)
    # Aggregate per variant
    agg_rows = []
    for v_name, grp in per_seed_df.groupby("variant", sort=False):
        n_s = len(grp)
        t_crit = float(stats.t.ppf(0.975, df=n_s - 1)) if n_s > 1 else 0.0
        entry: Dict[str, Any] = {
            "dataset": dataset_name,
            "noise_type": noise_type,
            "noise_rate": float(noise_rate),
            "budget": float(budget),
            "variant": v_name,
            "n_seeds": n_s,
        }
        for m in ["precision_at_k", "recall_at_k", "f1_macro", "f1_recovery"]:
            vals = grp[m].to_numpy(dtype=np.float64)
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals, ddof=1)) if n_s > 1 else 0.0
            ci_v = float(t_crit * std_v / np.sqrt(n_s)) if n_s > 1 else 0.0
            entry[f"{m}_mean"] = round(mean_v, 4)
            entry[f"{m}_ci95"] = round(ci_v, 4)
        agg_rows.append(entry)

    return per_seed_df, pd.DataFrame(agg_rows), tuned_weights
