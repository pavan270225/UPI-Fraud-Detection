"""
End-to-end pipeline runner for the UPI Fraud Detection system.

Ties together all modules (data_prep, models, evaluation, drift_detection,
shap_explainer, retraining) into a single reproducible CLI workflow.

Usage:
    python -m src.pipeline --dataset ieee-cis --run-all
    python -m src.pipeline --dataset paysim --stage train --model lightgbm
    python -m src.pipeline --dataset ieee-cis --stage evaluate --model ieee_lightgbm
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# Ensure `src` is importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data_prep import (
    DataQualityError,
    handle_class_imbalance,
    load_ieee_cis,
    load_paysim,
    prepare_features_target,
    time_ordered_split,
)
from src.drift_detection import (
    DriftMonitor,
)
from src.drift_river import (
    StreamingDriftMonitor,
)
from src.ensemble import (
    train_and_evaluate_ensemble,
)
from src.evaluation import (
    find_optimal_threshold,
    generate_evaluation_report,
)
from src.online_learning import (
    create_online_retrainer,
)
from src.shap_explainer import (
    SHAPExplainer,
)
from src.models import (
    MODEL_CONFIGS,
    ModelTrainingError,
    evaluate_model,
    get_model,
    load_model,
    save_model,
    train_all_baselines,
    train_model,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

DATASET_SPECS = {
    "ieee-cis": {
        "loader": load_ieee_cis,
        "data_dir": DATA_ROOT / "ieee-cis",
        "time_col": "TransactionDT",
        "target_col": "isFraud",
    },
    "ieee-fraud-detection": {
        "loader": load_ieee_cis,
        "data_dir": DATA_ROOT / "ieee-fraud-detection",
        "time_col": "TransactionDT",
        "target_col": "isFraud",
    },
    "paysim": {
        "loader": load_paysim,
        "data_dir": DATA_ROOT / "paysim",
        "time_col": "step",
        "target_col": "isFraud",
    },
}


class PipelineError(Exception):
    """Raised when the pipeline fails."""


def ensure_dirs() -> None:
    """Create output directories if missing."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def validate_model_availability(model_name: str, config: dict, stage: str) -> str:
    """Validate model availability, fall back if not installed."""
    from src.models import MODEL_CONFIGS
    if model_name in MODEL_CONFIGS:
        return model_name
    # Fallback order
    for fallback in ['random_forest', 'xgboost', 'lightgbm', 'logistic_regression']:
        if fallback in MODEL_CONFIGS:
            import warnings
            warnings.warn(
                f"Model '{model_name}' not available for {stage} (not installed). "
                f"Falling back to '{fallback}'.",
                UserWarning,
            )
            return fallback
    raise PipelineError("No models available")


def load_config(config_path: Path | None = None) -> dict:
    """Load pipeline configuration from a YAML file.

    Returns an empty dict if the file does not exist.
    """
    if config_path is None:
        config_path = PROJECT_ROOT / "config.yaml"
    if config_path.exists():
        with open(config_path) as f:
            return yaml.safe_load(f) or {}
    return {}


def load_dataset(dataset: str) -> tuple[pd.DataFrame, str, str]:
    """Load a dataset by name. Returns (df, time_col, target_col)."""
    if dataset not in DATASET_SPECS:
        raise PipelineError(
            f"Unknown dataset '{dataset}'. Choose from {list(DATASET_SPECS.keys())}"
        )
    spec = DATASET_SPECS[dataset]
    try:
        df = spec["loader"](spec["data_dir"])
    except FileNotFoundError as exc:
        raise PipelineError(str(exc)) from exc
    except DataQualityError as exc:
        raise PipelineError(f"Data quality check failed: {exc}") from exc
    return df, spec["time_col"], spec["target_col"]


def split_data(
    df: pd.DataFrame,
    time_col: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Time-ordered train/val/test split."""
    return time_ordered_split(
        df, time_col, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio
    )


def stage_train(
    dataset: str,
    model_name: str | None = None,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    class_weight_method: str = "class_weight",
    save: bool = True,
    quiet: bool = False,
    create_ensemble: bool = False,
    top_k: int = 3,
    advanced_features: bool = False,
) -> dict:
    """Train model(s) on a dataset. If model_name is None, trains all baselines."""
    log = print if not quiet else lambda *a, **k: None
    df, time_col, target_col = load_dataset(dataset)
    train_df, val_df, test_df = split_data(df, time_col, train_ratio, val_ratio, test_ratio)

    # Fit target encoders on training data only
    X_train, y_train, target_encoders = prepare_features_target(
        train_df, target_col=target_col, add_advanced_features=advanced_features, fit_encoders=True, return_encoders=True
    )
    # Transform val/test using fitted encoders
    X_val, y_val, _ = prepare_features_target(
        val_df, target_col=target_col, add_advanced_features=advanced_features,
        target_encoders=target_encoders, fit_encoders=False, return_encoders=True
    )
    X_test, y_test, _ = prepare_features_target(
        test_df, target_col=target_col, add_advanced_features=advanced_features,
        target_encoders=target_encoders, fit_encoders=False, return_encoders=True
    )

    class_weight_params = handle_class_imbalance(
        X_train, y_train, method=class_weight_method
    )

    results: dict = {
        "dataset": dataset,
        "train_shape": X_train.shape,
        "val_shape": X_val.shape,
        "test_shape": X_test.shape,
        "fraud_rate_train": float(y_train.mean()),
        "fraud_rate_test": float(y_test.mean()),
        "models": {},
    }

    models_to_train = [model_name] if model_name else list(MODEL_CONFIGS.keys())

    for name in models_to_train:
        log(f"\n=== Training {name} on {dataset} ===")
        try:
            model = get_model(name, class_weight_params)
            model = train_model(model, X_train, y_train, X_val, y_val)
            val_metrics = evaluate_model(model, X_val, y_val)
            test_metrics = evaluate_model(model, X_test, y_test)

            results["models"][name] = {
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
            }
            log(f"  Val   PR-AUC: {val_metrics['pr_auc']:.4f}  P@100: {val_metrics.get('precision_at_100', 0):.4f}")
            log(f"  Test  PR-AUC: {test_metrics['pr_auc']:.4f}  P@100: {test_metrics.get('precision_at_100', 0):.4f}")

            if save:
                model_path = MODELS_DIR / f"{dataset}_{name}.joblib"
                meta = {
                    "dataset": dataset,
                    "model": name,
                    "val_metrics": val_metrics,
                    "test_metrics": test_metrics,
                    "train_shape": list(X_train.shape),
                    "test_shape": list(X_test.shape),
                    "feature_names": X_train.columns.tolist(),
                    "advanced_features": advanced_features,
                }
                save_model(model, model_path, metadata=meta)
                log(f"  Saved model -> {model_path}")

        except (ModelTrainingError, Exception) as exc:  # noqa: BLE001
            log(f"  ERROR training {name}: {exc}")
            results["models"][name] = {"error": str(exc)}

    # Create ensemble of top-k models after training all baselines
    if create_ensemble and model_name is None:
        log(f"\n=== Creating ensemble from top {top_k} models ===")
        try:
            ensemble_results = stage_ensemble(
                dataset=dataset,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                top_k=top_k,
                class_weight_method=class_weight_method,
                save=save,
                quiet=quiet,
                advanced_features=advanced_features,
            )
            results["ensemble"] = ensemble_results
        except (ValueError, RuntimeError, KeyError, TypeError, AttributeError) as exc:
            log(f"  ERROR creating ensemble: {exc}")
            results["ensemble"] = {"error": str(exc)}

    return results


def stage_evaluate(
    dataset: str,
    model_name: str,
    model_path: Path | None = None,
) -> dict:
    """Evaluate a saved model on the test split."""
    # Load metadata first to check if advanced features were used
    if model_path is None:
        model_path = MODELS_DIR / f"{dataset}_{model_name}.joblib"
    if not model_path.exists():
        raise PipelineError(f"Model not found: {model_path}")

    metadata = None
    meta_path = model_path.with_suffix(".json")
    if meta_path.exists():
        with open(meta_path) as f:
            metadata = json.load(f)

    # Use advanced features if model was trained with them
    use_advanced = metadata.get("advanced_features", False) if metadata else False

    df, time_col, target_col = load_dataset(dataset)
    _, _, test_df = split_data(df, time_col)
    X_test, y_test, _ = prepare_features_target(test_df, target_col=target_col, add_advanced_features=use_advanced)

    model, _ = load_model(model_path, verify_checksum=True)

    test_metrics = evaluate_model(model, X_test, y_test)
    best_threshold, threshold_metrics = find_optimal_threshold(
        y_test.values, model.predict_proba(X_test)[:, 1], metric="f1"
    )

    report = generate_evaluation_report(
        model_name=model_name,
        dataset=dataset,
        operational_metrics=test_metrics,
        retraining_metrics={},
        cv_metrics=None,
    )

    result = {
        "dataset": dataset,
        "model": model_name,
        "test_metrics": test_metrics,
        "optimal_threshold": best_threshold,
        "threshold_metrics": threshold_metrics,
        "report": report,
    }

    report_path = REPORTS_DIR / f"{dataset}_{model_name}_evaluation.json"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"Evaluation report -> {report_path}")
    print(report)
    return result


def stage_drift(
    dataset: str,
    reference_window_days: int = 7,
    current_window_days: int = 7,
    score_col: str | None = None,
) -> dict:
    """Run PSI/KS drift detection between two time windows."""
    df, time_col, target_col = load_dataset(dataset)
    time_days = (df[time_col] // 86400).astype(int) if df[time_col].max() > 1000 else df[time_col]
    min_day, max_day = int(time_days.min()), int(time_days.max())

    ref_end = min_day + reference_window_days
    cur_start = max_day - current_window_days

    ref_mask = (time_days >= min_day) & (time_days < ref_end)
    cur_mask = (time_days >= cur_start) & (time_days <= max_day)

    ref_data = df[ref_mask].copy()
    cur_data = df[cur_mask].copy()

    feature_cols = ref_data.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in feature_cols if c != target_col]

    monitor = DriftMonitor()
    monitor.fit(ref_data, feature_cols, score_col=score_col)
    drift_result = monitor.check(cur_data, timestamp=f"day_{ref_end}_to_{max_day}")

    result = {
        "dataset": dataset,
        "reference_window": f"{min_day}-{ref_end}",
        "current_window": f"{cur_start}-{max_day}",
        "ref_size": len(ref_data),
        "cur_size": len(cur_data),
        "drift": drift_result,
        "alerts": drift_result.get("alerts", []),
    }

    alerts_path = REPORTS_DIR / f"{dataset}_drift_alerts.json"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(alerts_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"Drift report -> {alerts_path}")
    print(f"  Alerts: {len(result['alerts'])}")
    for alert in result["alerts"]:
        print(f"    - {alert['type']}: {alert['column']} ({alert['metric']}={alert['value']:.4f})")
    return result


def stage_shap(
    dataset: str,
    model_name: str,
    model_path: Path | None = None,
    max_background: int = 500,
    max_samples: int = 1000,
) -> dict:
    """Compute SHAP global importance for a model on the test split."""
    try:
        import shap  # noqa: F401
    except ImportError as exc:
        raise PipelineError("shap is required for this stage. `pip install shap`") from exc

    # Load metadata first to check if advanced features were used
    if model_path is None:
        model_path = MODELS_DIR / f"{dataset}_{model_name}.joblib"
    if not model_path.exists():
        raise PipelineError(f"Model not found: {model_path}")

    metadata = None
    meta_path = model_path.with_suffix(".json")
    if meta_path.exists():
        with open(meta_path) as f:
            metadata = json.load(f)

    # Use advanced features if model was trained with them
    use_advanced = metadata.get("advanced_features", False) if metadata else False

    df, time_col, target_col = load_dataset(dataset)
    _, _, test_df = split_data(df, time_col)
    train_df, _, _ = split_data(df, time_col, train_ratio=0.8, val_ratio=0.0, test_ratio=0.2)

    X_train, _, _ = prepare_features_target(train_df, target_col=target_col, add_advanced_features=use_advanced)
    X_test, _y_test, _ = prepare_features_target(test_df, target_col=target_col, add_advanced_features=use_advanced)

    model, _ = load_model(model_path, verify_checksum=True)

    explainer = SHAPExplainer(
        model,
        X_train.sample(n=min(max_background, len(X_train)), random_state=42),
        feature_names=X_train.columns.tolist(),
        max_background=max_background,
    )

    importance_df = explainer.global_importance(X_test, max_samples=max_samples)

    scores = model.predict_proba(X_test)[:, 1]
    top_idx = int(np.argsort(scores)[-1])
    instance_exp = explainer.explain_instance(X_test.loc[top_idx].to_frame().T)

    result = {
        "dataset": dataset,
        "model": model_name,
        "global_importance": importance_df.to_dict("records"),
        "instance_index": top_idx,
        "instance_prediction": instance_exp["prediction"],
        "instance_base_value": instance_exp["base_value"],
        "top_contributions": instance_exp["feature_contributions"][:10],
    }

    shap_path = REPORTS_DIR / f"{dataset}_{model_name}_shap_importance.json"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(shap_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"SHAP report -> {shap_path}")
    print("\nTop 10 global features by mean |SHAP|:")
    print(importance_df.head(10).to_string(index=False))
    return result


def stage_retrain(
    dataset: str,
    model_name: str = "lightgbm",
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    psi_threshold: float = 0.2,
    ks_threshold: float = 0.05,
    force: bool = False,
    quiet: bool = False,
) -> dict:
    """Drift-triggered retraining: train baseline, check drift, retrain if triggered.

    Trains an initial model on the train split, runs PSI/KS drift detection
    between train (reference) and test (current), and retrains if drift exceeds
    thresholds or --force is passed. Saves the resulting model.
    """
    log = print if not quiet else lambda *a, **k: None

    df, time_col, target_col = load_dataset(dataset)
    train_df, val_df, test_df = split_data(df, time_col, train_ratio, val_ratio, test_ratio)

    X_train, y_train, _ = prepare_features_target(train_df, target_col=target_col)
    X_val, y_val, _ = prepare_features_target(val_df, target_col=target_col)
    X_test, y_test, _ = prepare_features_target(test_df, target_col=target_col)

    class_weight_params = handle_class_imbalance(X_train, y_train, method="class_weight")

    log(f"\n=== Retraining {model_name} on {dataset} ===")
    model = get_model(model_name, class_weight_params)
    model = train_model(model, X_train, y_train, X_val, y_val)
    val_metrics = evaluate_model(model, X_val, y_val)
    test_metrics = evaluate_model(model, X_test, y_test)

    # Drift detection: train (reference) vs test (current)
    # Use processed features (X_train, X_test) which have engineered features like amount_log, amount_round
    feature_cols = X_train.columns.tolist()
    monitor = DriftMonitor(psi_threshold=psi_threshold, ks_threshold=ks_threshold)
    monitor.fit(X_train, feature_cols, score_col=None)
    drift_result = monitor.check(X_test, timestamp="retrain_check")

    alerts = drift_result.get("alerts", [])
    drift_detected = len(alerts) > 0

    retrained = False
    trigger: str | None = None
    if force or drift_detected:
        trigger = "force" if force else "drift_detected"
        log(f"  Retraining triggered by: {trigger}")
        # Retrain on expanded data (train + val) to incorporate more data
        X_train_expanded = pd.concat([X_train, X_val], ignore_index=True)
        y_train_expanded = pd.concat([y_train, y_val], ignore_index=True)
        model = train_model(model, X_train_expanded, y_train_expanded, X_test, y_test)
        val_metrics = evaluate_model(model, X_train_expanded, y_train_expanded)
        test_metrics = evaluate_model(model, X_test, y_test)
        retrained = True
    else:
        log("  No drift detected — skipping retrain.")

    suffix = "_retrained" if retrained else ""
    model_path = MODELS_DIR / f"{dataset}_{model_name}{suffix}.joblib"
    meta = {
        "dataset": dataset,
        "model": model_name,
        "retrained": retrained,
        "trigger": trigger,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "drift_alerts": alerts,
    }
    save_model(model, model_path, metadata=meta)

    log(f"  Retrained: {retrained}")
    log(f"  Val PR-AUC: {val_metrics['pr_auc']:.4f}")
    log(f"  Test PR-AUC: {test_metrics['pr_auc']:.4f}")
    log(f"  Saved model -> {model_path}")

    return {
        "dataset": dataset,
        "model": model_name,
        "retrained": retrained,
        "trigger": trigger,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "drift_alerts": alerts,
    }


def stage_ensemble(
    dataset: str,
    model_name: str | None = None,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    top_k: int = 3,
    class_weight_method: str = "class_weight",
    save: bool = True,
    quiet: bool = False,
    advanced_features: bool = False,
) -> dict:
    """Create ensemble from top-k models weighted by validation PR-AUC."""
    log = print if not quiet else lambda *a, **k: None
    df, time_col, target_col = load_dataset(dataset)
    train_df, val_df, test_df = split_data(df, time_col, train_ratio, val_ratio, test_ratio)

    X_train, y_train, _ = prepare_features_target(train_df, target_col=target_col, add_advanced_features=advanced_features)
    X_val, y_val, _ = prepare_features_target(val_df, target_col=target_col, add_advanced_features=advanced_features)
    X_test, y_test, _ = prepare_features_target(test_df, target_col=target_col, add_advanced_features=advanced_features)

    class_weight_params = handle_class_imbalance(
        X_train, y_train, method=class_weight_method
    )

    log(f"\n=== Training baselines for ensemble on {dataset} ===")
    baseline_results = train_all_baselines(
        X_train, y_train, X_val, y_val, class_weight_params, time_col
    )

    ensemble, test_metrics = train_and_evaluate_ensemble(
        X_train, y_train, X_val, y_val, X_test, y_test,
        baseline_results, top_k=top_k, class_weight_params=class_weight_params
    )

    results = {
        "dataset": dataset,
        "train_shape": X_train.shape,
        "val_shape": X_val.shape,
        "test_shape": X_test.shape,
        "top_k": top_k,
        "test_metrics": test_metrics,
        "ensemble_weights": ensemble.weights,
        "ensemble_models": list(ensemble.models.keys()),
    }

    if save:
        model_path = MODELS_DIR / f"{dataset}_ensemble.joblib"
        meta = {
            "dataset": dataset,
            "model": "ensemble",
            "test_metrics": test_metrics,
            "weights": ensemble.weights,
            "model_names": list(ensemble.models.keys()),
            "feature_names": X_train.columns.tolist(),
        }
        ensemble.save(model_path, metadata=meta)
        log(f"  Saved ensemble -> {model_path}")

    return results


def stage_river_drift(
    dataset: str,
    reference_window_size: int = 1000,
    psi_threshold: float = 0.2,
    ks_threshold: float = 0.05,
    score_threshold: float = 0.5,
    river_detectors: list[str] | None = None,
    quiet: bool = False,
    model=None,  # Pre-trained model to use for scoring
) -> dict:
    """Run River-based streaming concept drift detection.

    Requires a pre-trained model. If model is None, trains LightGBM on the training split.
    """
    log = print if not quiet else lambda *a, **k: None
    df, time_col, target_col = load_dataset(dataset)

    # Split data first
    train_df, _, test_df = split_data(df, time_col, 0.7, 0.15, 0.15)
    X_train, y_train = prepare_features_target(train_df, target_col=target_col)
    X_test, y_test = prepare_features_target(test_df, target_col=target_col)

    # Get or train model
    if model is None:
        from src.data_prep import handle_class_imbalance
        from src.models import get_model, train_model
        class_weight_params = handle_class_imbalance(X_train, y_train, method="class_weight")
        model = get_model("lightgbm", class_weight_params)
        model = train_model(model, X_train, y_train)

    scores = model.predict_proba(X_test)[:, 1]
    predictions = (scores >= score_threshold).astype(int)

    # Split scores into reference and current windows
    ref_scores = scores[:reference_window_size]
    cur_scores = scores[reference_window_size:]
    # Align predictions and y_test with current window
    cur_predictions = predictions[reference_window_size:]
    cur_y_test = y_test.iloc[reference_window_size:]

    # Create streaming monitor
    monitor = StreamingDriftMonitor(
        river_detectors=river_detectors or ['adwin', 'ddm', 'eddm', 'hddm_a', 'hddm_w', 'kswin'],
        psi_threshold=psi_threshold,
        ks_threshold=ks_threshold,
        score_threshold=score_threshold,
        reference_window_size=reference_window_size,
    )
    monitor.fit_reference(ref_scores.tolist())

    # Stream through current window
    alerts = []
    for i, (score, pred, true_label) in enumerate(zip(cur_scores, cur_predictions, cur_y_test.values)):
        alert = monitor.update(
            score=float(score),
            prediction=int(pred),
            true_label=int(true_label),
        )
        if alert:
            alerts.extend([{'index': i, **v} for v in alert.values()])

    # Get comprehensive results
    results = monitor.check_all()
    results['alerts'] = alerts
    results['dataset'] = dataset
    results['reference_size'] = len(ref_scores)
    results['current_size'] = len(cur_scores)

    # Save alerts
    alerts_path = REPORTS_DIR / f"{dataset}_river_drift_alerts.json"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(alerts_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    log(f"River drift report -> {alerts_path}")
    log(f"  Total alerts: {len(alerts)}")
    log(f"  River detectors: {list(results.get('river_detectors', {}).keys())}")

    return results


def stage_online_learning(
    dataset: str,
    model_type: str = 'adaptive_random_forest',
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    buffer_size: int = 1000,
    eval_interval: int = 500,
    class_weight_method: str = "class_weight",
    save: bool = True,
    quiet: bool = False,
) -> dict:
    """Run online/incremental learning on streaming data."""
    log = print if not quiet else lambda *a, **k: None
    df, time_col, target_col = load_dataset(dataset)
    train_df, val_df, test_df = split_data(df, time_col, train_ratio, val_ratio, test_ratio)

    X_train, y_train, _ = prepare_features_target(train_df, target_col=target_col)
    X_val, y_val, _ = prepare_features_target(val_df, target_col=target_col)
    X_test, y_test, _ = prepare_features_target(test_df, target_col=target_col)

    class_weight_params = handle_class_imbalance(
        X_train, y_train, method=class_weight_method
    )
    class_weight = class_weight_params.get('class_weight', {0: 1.0, 1: 1.0})

    # Create online retrainer
    retrainer = create_online_retrainer(
        model_type=model_type,
        class_weight=class_weight,
    )
    retrainer.initialize()

    # Train on initial training data (batch)
    log(f"\n=== Online learning {model_type} on {dataset} ===")
    log(f"  Initial training on {len(X_train)} samples...")
    retrainer.model.learn_batch(X_train, y_train)

    # Evaluate on validation set
    val_metrics = retrainer.evaluate_on_test(X_val, y_val)
    log(f"  Initial Val PR-AUC: {val_metrics.get('pr_auc', 0):.4f}")

    # Stream test data
    log(f"  Streaming {len(X_test)} test samples...")
    test_alerts = []
    for i, (_, row) in enumerate(X_test.iterrows()):
        x = row.to_dict()
        y = int(y_test.iloc[i])
        score = retrainer.model.predict_proba_one(x).get(1, 0.0)
        result = retrainer.partial_fit(x, y, score=score)
        if result.get('drift_detected'):
            test_alerts.append({'index': i, 'drift': result['drift_check']})
        if result.get('metrics'):
            log(f"  Sample {result['samples_processed']}: PR-AUC={result['metrics'].get('pr_auc', 0):.4f}")

    # Final evaluation
    test_metrics = retrainer.evaluate_on_test(X_test, y_test)
    log(f"  Final Test PR-AUC: {test_metrics.get('pr_auc', 0):.4f}")

    results = {
        "dataset": dataset,
        "model_type": model_type,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "performance_history": retrainer.get_performance_history().to_dict("records"),
        "drift_alerts": test_alerts,
    }

    if save:
        model_path = MODELS_DIR / f"{dataset}_online_{model_type}.joblib"
        retrainer.model.save(model_path)
        log(f"  Saved online model -> {model_path}")

    return results


def build_arg_parser(config: dict | None = None) -> argparse.ArgumentParser:
    config = config or {}
    train_cfg = config.get("train", {})
    drift_cfg = config.get("drift", {})
    retrain_cfg = config.get("retrain", {})
    shap_cfg = config.get("shap", {})
    run_all_cfg = config.get("run_all", {})

    parser = argparse.ArgumentParser(
        description="UPI Fraud Detection end-to-end pipeline",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=config.get("config_file", None),
        help="Path to YAML config file (default: config.yaml)",
    )
    parser.add_argument(
        "--dataset",
        choices=list(DATASET_SPECS.keys()),
        default=config.get("dataset", "ieee-cis"),
        help="Dataset to run against",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        default=config.get("quiet", False),
        help="Suppress non-essential output (CI-friendly)",
    )

    sub = parser.add_subparsers(dest="stage", required=True)

    p_train = sub.add_parser("train", help="Train baseline model(s)")
    p_train.add_argument("--model", choices=list(MODEL_CONFIGS.keys()), default=train_cfg.get("model", None),
                         help="Single model to train (default: all)")
    p_train.add_argument("--no-save", action="store_true", help="Do not persist models")
    p_train.add_argument("--train-ratio", type=float, default=train_cfg.get("train_ratio", 0.7), help="Train split ratio")
    p_train.add_argument("--val-ratio", type=float, default=train_cfg.get("val_ratio", 0.15), help="Validation split ratio")
    p_train.add_argument("--test-ratio", type=float, default=train_cfg.get("test_ratio", 0.15), help="Test split ratio")
    p_train.add_argument("--create-ensemble", action="store_true", default=train_cfg.get("create_ensemble", False),
                         help="Create ensemble from top-k models after training")
    p_train.add_argument("--top-k", type=int, default=train_cfg.get("top_k", 3),
                         help="Number of top models for ensemble")
    p_train.add_argument("--advanced-features", action="store_true", default=train_cfg.get("advanced_features", False),
                         help="Enable advanced feature engineering (target encoding, V-column features, etc.)")

    p_eval = sub.add_parser("evaluate", help="Evaluate a saved model on test split")
    p_eval.add_argument("--model", required=True, help="Model name (e.g. lightgbm)")
    p_eval.add_argument("--model-path", type=Path, default=None, help="Path to .joblib model")

    p_drift = sub.add_parser("drift", help="Run PSI/KS drift detection")
    p_drift.add_argument("--ref-days", type=int, default=drift_cfg.get("ref_days", 7), help="Reference window days")
    p_drift.add_argument("--cur-days", type=int, default=drift_cfg.get("cur_days", 7), help="Current window days")
    p_drift.add_argument("--score-col", default=drift_cfg.get("score_col", None), help="Optional score column name")

    p_shap = sub.add_parser("shap", help="SHAP global importance + instance explanation")
    p_shap.add_argument("--model", required=True, help="Model name")
    p_shap.add_argument("--model-path", type=Path, default=None)
    p_shap.add_argument("--max-background", type=int, default=shap_cfg.get("max_background", 500))
    p_shap.add_argument("--max-samples", type=int, default=shap_cfg.get("max_samples", 1000))

    p_retrain = sub.add_parser("retrain", help="Drift-triggered retraining")
    p_retrain.add_argument("--model", choices=list(MODEL_CONFIGS.keys()), default=retrain_cfg.get("model", "lightgbm"),
                           help="Model to retrain")
    p_retrain.add_argument("--train-ratio", type=float, default=retrain_cfg.get("train_ratio", 0.7), help="Train split ratio")
    p_retrain.add_argument("--val-ratio", type=float, default=retrain_cfg.get("val_ratio", 0.15), help="Validation split ratio")
    p_retrain.add_argument("--test-ratio", type=float, default=retrain_cfg.get("test_ratio", 0.15), help="Test split ratio")
    p_retrain.add_argument("--psi-threshold", type=float, default=retrain_cfg.get("psi_threshold", 0.2), help="PSI drift threshold")
    p_retrain.add_argument("--ks-threshold", type=float, default=retrain_cfg.get("ks_threshold", 0.05), help="KS drift threshold")
    p_retrain.add_argument("--force", action="store_true", default=retrain_cfg.get("force", False), help="Force retrain even without drift")

    p_ensemble = sub.add_parser("ensemble", help="Create weighted ensemble from top-k models")
    p_ensemble.add_argument("--top-k", type=int, default=3, help="Number of top models to ensemble")
    p_ensemble.add_argument("--train-ratio", type=float, default=train_cfg.get("train_ratio", 0.7), help="Train split ratio")
    p_ensemble.add_argument("--val-ratio", type=float, default=train_cfg.get("val_ratio", 0.15), help="Validation split ratio")
    p_ensemble.add_argument("--test-ratio", type=float, default=train_cfg.get("test_ratio", 0.15), help="Test split ratio")
    p_ensemble.add_argument("--no-save", action="store_true", help="Do not persist ensemble")
    p_ensemble.add_argument("--advanced-features", action="store_true", default=train_cfg.get("advanced_features", False),
                           help="Enable advanced feature engineering (target encoding, V-column features, etc.)")

    p_river_drift = sub.add_parser("river-drift", help="Run River-based streaming concept drift detection")
    river_detectors_cfg = config.get("river_drift", {}).get("detectors", ['adwin', 'ddm', 'eddm', 'hddm_a', 'hddm_w', 'kswin'])
    p_river_drift.add_argument("--detectors", nargs="+", default=river_detectors_cfg,
                                help="River detectors to use (adwin, ddm, eddm, hddm_a, hddm_w, kswin)")
    p_river_drift.add_argument("--ref-size", type=int, default=config.get("river_drift", {}).get("ref_size", 1000),
                                help="Reference window size")
    p_river_drift.add_argument("--psi-threshold", type=float, default=config.get("river_drift", {}).get("psi_threshold", 0.2),
                                help="PSI threshold")
    p_river_drift.add_argument("--ks-threshold", type=float, default=config.get("river_drift", {}).get("ks_threshold", 0.05),
                                help="KS threshold")
    p_river_drift.add_argument("--score-threshold", type=float, default=config.get("river_drift", {}).get("score_threshold", 0.5),
                                help="Classification threshold for error-based detectors")

    p_online = sub.add_parser("online-learning", help="Run online/incremental learning")
    p_online.add_argument("--model-type", choices=['logistic_regression', 'adaptive_random_forest', 'hoeffding_tree'],
                           default=config.get("online_learning", {}).get("model_type", "adaptive_random_forest"),
                           help="Online model type")
    p_online.add_argument("--train-ratio", type=float, default=train_cfg.get("train_ratio", 0.7), help="Train split ratio")
    p_online.add_argument("--val-ratio", type=float, default=train_cfg.get("val_ratio", 0.15), help="Validation split ratio")
    p_online.add_argument("--test-ratio", type=float, default=train_cfg.get("test_ratio", 0.15), help="Test split ratio")
    p_online.add_argument("--buffer-size", type=int, default=config.get("online_learning", {}).get("buffer_size", 1000),
                           help="Buffer size for batch updates")
    p_online.add_argument("--eval-interval", type=int, default=config.get("online_learning", {}).get("eval_interval", 500),
                           help="Evaluation interval")
    p_online.add_argument("--class-weight-method", choices=['class_weight', 'smote', 'none'],
                           default=config.get("online_learning", {}).get("class_weight_method", "class_weight"),
                           help="Class imbalance handling method")
    p_online.add_argument("--no-save", action="store_true", help="Do not persist model")

    p_all = sub.add_parser("run-all", help="Run full pipeline: train -> evaluate -> drift -> shap")
    p_all.add_argument("--model", choices=list(MODEL_CONFIGS.keys()), default=run_all_cfg.get("model", "lightgbm"),
                       help="Primary model for evaluate/shap stages")
    p_all.add_argument("--train-ratio", type=float, default=run_all_cfg.get("train_ratio", 0.7), help="Train split ratio")
    p_all.add_argument("--val-ratio", type=float, default=run_all_cfg.get("val_ratio", 0.15), help="Validation split ratio")
    p_all.add_argument("--test-ratio", type=float, default=run_all_cfg.get("test_ratio", 0.15), help="Test split ratio")
    p_all.add_argument("--psi-threshold", type=float, default=run_all_cfg.get("psi_threshold", 0.2), help="PSI drift threshold")
    p_all.add_argument("--ks-threshold", type=float, default=run_all_cfg.get("ks_threshold", 0.05), help="KS drift threshold")
    p_all.add_argument("--force-retrain", action="store_true", default=run_all_cfg.get("force_retrain", False), help="Force retrain even without drift")
    p_all.add_argument("--create-ensemble", action="store_true", default=run_all_cfg.get("create_ensemble", False),
                       help="Create ensemble from top-k models after training")
    p_all.add_argument("--top-k", type=int, default=run_all_cfg.get("top_k", 3),
                       help="Number of top models for ensemble")
    p_all.add_argument("--advanced-features", action="store_true", default=run_all_cfg.get("advanced_features", False),
                       help="Enable advanced feature engineering (target encoding, V-column features, etc.)")

    return parser


def main(argv: list | None = None) -> int:
    # First pass: load config file (--config flag)
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=Path, default=None)
    pre_args, _ = pre_parser.parse_known_args(argv)
    config = load_config(pre_args.config)

    parser = build_arg_parser(config)
    args = parser.parse_args(argv)

    ensure_dirs()

    # Validate model availability from config if not overridden by CLI
    def get_model_name(stage: str, cli_model: str | None, config_key: str) -> str | None:
        if cli_model:
            return cli_model
        cfg_model = config.get(config_key, {}).get("model")
        if cfg_model:
            return validate_model_availability(cfg_model, config, stage)
        return None

    try:
        if args.stage == "train":
            model_name = get_model_name("train", args.model, "train")
            stage_train(
                dataset=args.dataset,
                model_name=model_name,
                train_ratio=args.train_ratio,
                val_ratio=args.val_ratio,
                test_ratio=args.test_ratio,
                save=not args.no_save,
                quiet=args.quiet,
                create_ensemble=getattr(args, 'create_ensemble', False),
                top_k=getattr(args, 'top_k', 3),
                advanced_features=getattr(args, 'advanced_features', False),
            )
        elif args.stage == "retrain":
            model_name = get_model_name("retrain", args.model, "retrain")
            stage_retrain(
                dataset=args.dataset,
                model_name=model_name,
                train_ratio=args.train_ratio,
                val_ratio=args.val_ratio,
                test_ratio=args.test_ratio,
                psi_threshold=args.psi_threshold,
                ks_threshold=args.ks_threshold,
                force=args.force,
                quiet=args.quiet,
            )
        elif args.stage == "evaluate":
            model_name = get_model_name("evaluate", args.model, "evaluate")
            stage_evaluate(
                dataset=args.dataset,
                model_name=model_name,
                model_path=args.model_path,
            )
        elif args.stage == "drift":
            stage_drift(
                dataset=args.dataset,
                reference_window_days=args.ref_days,
                current_window_days=args.cur_days,
                score_col=args.score_col,
            )
        elif args.stage == "shap":
            model_name = get_model_name("shap", args.model, "shap")
            stage_shap(
                dataset=args.dataset,
                model_name=model_name,
                model_path=args.model_path,
                max_background=args.max_background,
                max_samples=args.max_samples,
            )
        elif args.stage == "ensemble":
            stage_ensemble(
                dataset=args.dataset,
                train_ratio=args.train_ratio,
                val_ratio=args.val_ratio,
                test_ratio=args.test_ratio,
                top_k=args.top_k,
                save=not args.no_save,
                quiet=args.quiet,
                advanced_features=getattr(args, 'advanced_features', False),
            )
        elif args.stage == "run-all":
            adv = getattr(args, 'advanced_features', False)
            model_name = get_model_name("run-all", args.model, "run_all")
            stage_train(
                dataset=args.dataset,
                model_name=model_name,
                train_ratio=args.train_ratio,
                val_ratio=args.val_ratio,
                test_ratio=args.test_ratio,
                save=True,
                quiet=args.quiet,
                create_ensemble=getattr(args, 'create_ensemble', False),
                top_k=getattr(args, 'top_k', 3),
                advanced_features=adv,
            )
            stage_evaluate(dataset=args.dataset, model_name=args.model)
            stage_drift(dataset=args.dataset)
            stage_retrain(
                dataset=args.dataset,
                model_name=args.model,
                train_ratio=args.train_ratio,
                val_ratio=args.val_ratio,
                test_ratio=args.test_ratio,
                psi_threshold=args.psi_threshold,
                ks_threshold=args.ks_threshold,
                force=args.force_retrain,
                quiet=args.quiet,
            )
            stage_shap(dataset=args.dataset, model_name=args.model)
        elif args.stage == "river-drift":
            stage_river_drift(
                dataset=args.dataset,
                reference_window_size=args.ref_size,
                psi_threshold=args.psi_threshold,
                ks_threshold=args.ks_threshold,
                score_threshold=args.score_threshold,
                river_detectors=args.detectors,
                quiet=args.quiet,
            )
        elif args.stage == "online-learning":
            stage_online_learning(
                dataset=args.dataset,
                model_type=args.model_type,
                train_ratio=args.train_ratio,
                val_ratio=args.val_ratio,
                test_ratio=args.test_ratio,
                buffer_size=args.buffer_size,
                eval_interval=args.eval_interval,
                class_weight_method=args.class_weight_method,
                save=not args.no_save,
                quiet=args.quiet,
            )
        else:
            parser.print_help()
            return 2
    except PipelineError as exc:
        print(f"Pipeline error: {exc}", file=sys.stderr)
        return 1
    except (ValueError, RuntimeError, KeyError, TypeError, AttributeError) as exc:
        print(f"Unexpected error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
