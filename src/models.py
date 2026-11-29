"""
Model training module for UPI Fraud Detection pipeline.

Provides model factory, training loop, and persistence for baseline models.
"""

from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List
import inspect
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import xgboost as xgb
import lightgbm as lgb
try:
    from catboost import CatBoostClassifier
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    CatBoostClassifier = None




class ModelTrainingError(Exception):
    """Raised when model training fails."""
    pass


MODEL_CONFIGS: Dict[str, Dict[str, Any]] = {
    'logistic_regression': {
        'class': LogisticRegression,
        'params': {
            'max_iter': 1000,
            'solver': 'lbfgs',
            'random_state': 42,
        },
    },
    'random_forest': {
        'class': RandomForestClassifier,
        'params': {
            'n_estimators': 200,
            'max_depth': 15,
            'min_samples_split': 10,
            'min_samples_leaf': 5,
            'n_jobs': -1,
            'random_state': 42,
        },
    },
    'xgboost': {
        'class': xgb.XGBClassifier,
        'params': {
            'n_estimators': 300,
            'max_depth': 6,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'eval_metric': 'aucpr',
            'n_jobs': -1,
            'random_state': 42,
            'verbosity': 0,
        },
    },
    'lightgbm': {
        'class': lgb.LGBMClassifier,
        'params': {
            'n_estimators': 300,
            'max_depth': 6,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'objective': 'binary',
            'metric': 'aucpr',
            'n_jobs': -1,
            'random_state': 42,
            'verbosity': -1,
        },
    },
}
if CATBOOST_AVAILABLE:
    MODEL_CONFIGS['catboost'] = {
        'class': CatBoostClassifier,
        'params': {
            'iterations': 300,
            'depth': 6,
            'learning_rate': 0.05,
            'loss_function': 'Logloss',
            'eval_metric': 'AUC',
            'random_seed': 42,
            'verbose': False,
            'thread_count': -1,
            'allow_writing_files': False,
        },
    }


# Hyperparameter search grids for each model type.
# Keys must match MODEL_CONFIGS model names.
MODEL_PARAM_GRIDS: Dict[str, Dict[str, list]] = {
    'logistic_regression': {
        'C': [0.01, 0.1, 1.0, 10.0, 100.0],
        'solver': ['lbfgs', 'liblinear'],
        'class_weight': [None, 'balanced'],
    },
    'random_forest': {
        'n_estimators': [100, 200, 300],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'class_weight': [None, 'balanced', 'balanced_subsample'],
    },
    'xgboost': {
        'n_estimators': [100, 300, 500],
        'max_depth': [3, 6, 10],
        'learning_rate': [0.01, 0.05, 0.1],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0],
    },
    'lightgbm': {
        'n_estimators': [100, 300, 500],
        'max_depth': [3, 6, 10],
        'learning_rate': [0.01, 0.05, 0.1],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0],
    },
    }
if CATBOOST_AVAILABLE:
    MODEL_PARAM_GRIDS['catboost'] = {
        'iterations': [100, 300, 500],
        'depth': [4, 6, 8, 10],
        'learning_rate': [0.01, 0.05, 0.1],
        'l2_leaf_reg': [1, 3, 5, 10],
        'border_count': [32, 64, 128, 254],
    }
# Remove None entries if CatBoost not available
MODEL_PARAM_GRIDS = {k: v for k, v in MODEL_PARAM_GRIDS.items() if v is not None}


def get_model(model_name: str, class_weight_params: Optional[Dict[str, Any]] = None) -> Any:
    """Factory function to get model instance with configured params."""
    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(MODEL_CONFIGS.keys())}")
    config = MODEL_CONFIGS[model_name]
    params: Dict[str, Any] = config['params'].copy()

    # For LogisticRegression, we wrap in Pipeline, so param names need 'classifier__' prefix
    is_logistic = config['class'] is LogisticRegression

    if class_weight_params:
        if is_logistic:
            # LogisticRegression only accepts 'class_weight', not 'scale_pos_weight'
            # Apply directly to LogisticRegression constructor before Pipeline wrap
            if 'class_weight' in class_weight_params:
                params['class_weight'] = class_weight_params['class_weight']
        else:
            # Tree models (XGB, LGB, CatBoost, RF) accept scale_pos_weight via **kwargs
            init_sig = inspect.signature(config['class'].__init__)
            valid_keys = set(init_sig.parameters.keys())
            has_kwargs = any(
                p.kind == p.VAR_KEYWORD for p in init_sig.parameters.values()
            )
            if has_kwargs:
                params.update(class_weight_params)
            else:
                filtered_params = {
                    k: v for k, v in class_weight_params.items() if k in valid_keys
                }
                params.update(filtered_params)

    model = config['class'](**params)
    if is_logistic:
        # lbfgs needs scaled features to converge (raw amounts, -999 fills)
        model = Pipeline([('scaler', StandardScaler()), ('classifier', model)])
    return model


def train_model(
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[pd.Series] = None,
    early_stopping_rounds: int = 50,
) -> Any:
    """Train model with optional validation for early stopping."""
    model_name = type(model).__name__
    try:
        if model_name in ['XGBClassifier', 'LGBMClassifier', 'CatBoostClassifier'] and X_val is not None:
            eval_set = [(X_val, y_val)]
            if model_name == 'XGBClassifier':
                # XGBoost 3.x: early_stopping_rounds/callbacks removed from sklearn fit()
                model.fit(X_train, y_train, eval_set=eval_set, verbose=False)
            elif model_name == 'LGBMClassifier':
                model.fit(X_train, y_train, eval_X=X_val, eval_y=y_val,
                          eval_metric='auc',
                          callbacks=[lgb.early_stopping(early_stopping_rounds), lgb.log_evaluation(0)])
            elif model_name == 'CatBoostClassifier':
                model.fit(X_train, y_train, eval_set=eval_set, early_stopping_rounds=early_stopping_rounds, verbose=False)
        else:
            model.fit(X_train, y_train)
        return model
    except Exception as e:
        raise ModelTrainingError(f"Training failed for {model_name}: {e}")


def tune_hyperparameters(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    search_type: str = 'random',
    n_iter: int = 30,
    cv: int = 3,
    scoring=None,
    class_weight_params: Optional[Dict] = None,
    random_state: int = 42,
    n_jobs: int = -1,
) -> Tuple[Any, Dict[str, Any]]:
    """Tune hyperparameters for a model using cross-validated search.

    Args:
        model_name: Model key from MODEL_CONFIGS/MODEL_PARAM_GRIDS.
        X_train: Training features.
        y_train: Training labels.
        search_type: 'grid' for exhaustive grid search, 'random' for randomized search.
        n_iter: Number of parameter settings sampled (random search only).
        cv: Number of cross-validation folds.
        scoring: Scorer callable; defaults to PR-AUC.
        class_weight_params: Class imbalance params passed to get_model.
        random_state: Random seed for reproducibility.
        n_jobs: Parallel jobs for cross-validation.

    Returns:
        (best_model, best_params) where best_model is the fitted estimator
        with the best found hyperparameters and best_params is the param dict.
    """
    if model_name not in MODEL_PARAM_GRIDS:
        raise ValueError(
            f"No param grid defined for model: {model_name}. "
            f"Available: {list(MODEL_PARAM_GRIDS.keys())}"
        )

    if scoring is None:
        scoring = 'average_precision'

    base_model = get_model(model_name, class_weight_params)
    param_grid = MODEL_PARAM_GRIDS[model_name]
    if isinstance(base_model, Pipeline):
        param_grid = {f'classifier__{k}': v for k, v in param_grid.items()}

    if search_type == 'grid':
        search = GridSearchCV(
            base_model,
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            verbose=0,
        )
    elif search_type == 'random':
        search = RandomizedSearchCV(
            base_model,
            param_grid,
            n_iter=n_iter,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            verbose=0,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unknown search_type: {search_type}. Use 'grid' or 'random'.")

    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    best_params = search.best_params_

    print(f"  Best {model_name} params: {best_params}")
    print(f"  Best CV PR-AUC: {search.best_score_:.4f}")

    return best_model, best_params


def evaluate_model(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    k_values: List[int] = [50, 100, 200, 500],
) -> Dict[str, Any]:
    """Evaluate model with multiple metrics."""
    y_pred_proba = model.predict_proba(X)[:, 1]
    y_pred = (y_pred_proba >= 0.5).astype(int)
    metrics: Dict[str, Any] = {
        'pr_auc': average_precision_score(y, y_pred_proba),
        'roc_auc': roc_auc_score(y, y_pred_proba),
        'precision': precision_score(y, y_pred, zero_division=0),
        'recall': recall_score(y, y_pred, zero_division=0),
    }
    n_samples = len(y)
    for k in k_values:
        if k <= n_samples:
            top_k_idx = np.argsort(y_pred_proba)[-k:]
            metrics[f'precision_at_{k}'] = precision_score(y.iloc[top_k_idx], np.ones(k), zero_division=0)
            metrics[f'recall_at_{k}'] = recall_score(y.iloc[top_k_idx], np.ones(k), zero_division=0)
    return metrics


def rolling_time_cv(
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str,
    n_splits: int = 5,
    train_window: int = 30,
    test_window: int = 7,
    time_col: str = 'TransactionDT',
    class_weight_params: Optional[Dict] = None,
    target_encoders: Optional[Dict] = None,
    add_advanced_features: bool = False,
) -> List[Dict[str, Any]]:
    """Rolling time-window cross-validation.

    Warning: If X contains target-encoded features (columns ending in '_te') fitted
    on the full dataset before CV, this leaks information across folds. To avoid
    leakage, either:
    1. Pass raw features (before target encoding) and set add_advanced_features=True
       with target_encoders=None (encoders will be fit per-fold on train data only), or
    2. Pass pre-fit target_encoders dict and set add_advanced_features=False.
    """
    if time_col not in X.columns:
        raise ValueError(f"Time column '{time_col}' not in features")

    # Detect potential leakage from pre-fit target encoding
    te_cols = [c for c in X.columns if c.endswith('_te')]
    if te_cols and target_encoders is None and not add_advanced_features:
        raise ValueError(
            f"Detected {len(te_cols)} target-encoded columns (_te suffix) without "
            "target_encoders or add_advanced_features=True. "
            "This causes data leakage across folds. "
            "Either pass pre-fit target_encoders or set add_advanced_features=True "
            "to fit encoders per-fold on training data only."
        )
    # If add_advanced_features=True, drop any pre-existing _te columns to avoid leakage
    if add_advanced_features and te_cols:
        X = X.drop(columns=te_cols)
    if time_col == 'step':
        time_days = (X[time_col] // 24).astype(int)
    else:
        time_days = (X[time_col] // 86400).astype(int)
    min_day, max_day = time_days.min(), time_days.max()
    total_days = max_day - min_day
    if total_days <= train_window + test_window:
        raise ValueError(
            f"Data span ({total_days} days) is too small for "
            f"train_window ({train_window}) + test_window ({test_window}). "
            "Need more data or smaller windows."
        )
    step = max(1, (total_days - train_window - test_window) // (n_splits - 1) if n_splits > 1 else 1)
    results = []

    # Import here to avoid circular dependency
    from src.data_prep import prepare_features_target, _add_advanced_features_ieee

    for fold in range(n_splits):
        train_start = min_day + fold * step
        train_end = train_start + train_window
        test_start = train_end
        test_end = test_start + test_window
        train_mask = (time_days >= train_start) & (time_days < train_end)
        test_mask = (time_days >= test_start) & (time_days < test_end)
        if train_mask.sum() == 0 or test_mask.sum() == 0:
            continue

        # Get raw train/test data (with time_col for feature engineering)
        train_df = X[train_mask].copy()
        test_df = X[test_mask].copy()

        # Add target column to dataframes for prepare_features_target
        target_col_name = 'isFraud'
        train_df[target_col_name] = y[train_mask]
        test_df[target_col_name] = y[test_mask]

        # Prepare features per-fold to avoid leakage
        if add_advanced_features:
            # Fit target encoders on train fold only
            X_train, y_train, fold_encoders = prepare_features_target(
                train_df, target_col=target_col_name, add_features=True,
                add_advanced_features=True, target_encoders=None,
                fit_encoders=True, return_encoders=True,
            )
            # Transform test using train fold's encoders
            X_test, y_test, _ = prepare_features_target(
                test_df, target_col=target_col_name, add_features=True,
                add_advanced_features=True, target_encoders=fold_encoders,
                fit_encoders=False, return_encoders=True,
            )
        elif target_encoders is not None:
            # Use provided pre-fit encoders
            X_train, y_train, _ = prepare_features_target(
                train_df, target_col=target_col_name, add_features=True,
                add_advanced_features=True, target_encoders=target_encoders,
                fit_encoders=False, return_encoders=True,
            )
            X_test, y_test, _ = prepare_features_target(
                test_df, target_col=target_col_name, add_features=True,
                add_advanced_features=True, target_encoders=target_encoders,
                fit_encoders=False, return_encoders=True,
            )
        else:
            # No advanced features - just basic prep, drop time_col
            X_train = train_df.drop(columns=[time_col, target_col_name])
            X_test = test_df.drop(columns=[time_col, target_col_name])
            y_train = y[train_mask]
            y_test = y[test_mask]

        model = get_model(model_name, class_weight_params)
        model = train_model(model, X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test)
        metrics['fold'] = fold
        metrics['train_days'] = f"{train_start}-{train_end}"
        metrics['test_days'] = f"{test_start}-{test_end}"
        results.append(metrics)
        print(f"  Fold {fold}: PR-AUC={metrics['pr_auc']:.4f}, P@100={metrics.get('precision_at_100', 0):.4f}")
    return results


def save_model(model, path: Path, metadata: Optional[Dict] = None) -> None:
    """Save model and metadata with integrity checksum."""
    import hashlib
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)

    # Compute checksum of model file
    with open(path, 'rb') as f:
        model_hash = hashlib.sha256(f.read()).hexdigest()

    if metadata:
        metadata['model_checksum'] = model_hash
        meta_path = path.with_suffix('.json')
        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)


def load_model(path: Path, verify_checksum: bool = True) -> Tuple[Any, Optional[Dict]]:
    """Load model and metadata with optional checksum verification."""
    import hashlib
    if verify_checksum:
        meta_path = path.with_suffix('.json')
        if meta_path.exists():
            with open(meta_path) as f:
                metadata = json.load(f)
            expected_hash = metadata.get('model_checksum')
            if expected_hash:
                with open(path, 'rb') as f:
                    actual_hash = hashlib.sha256(f.read()).hexdigest()
                if actual_hash != expected_hash:
                    raise ValueError(f"Model checksum mismatch: expected {expected_hash[:16]}..., got {actual_hash[:16]}...")

    model = joblib.load(path)
    meta_path = path.with_suffix('.json')
    metadata = None
    if meta_path.exists():
        with open(meta_path) as f:
            metadata = json.load(f)
    return model, metadata


def train_all_baselines(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    class_weight_params: Optional[Dict] = None,
    time_col: str = 'TransactionDT',
) -> Dict[str, Dict]:
    """Train all baseline models and return results."""
    results = {}
    for model_name in MODEL_CONFIGS.keys():
        print(f"\nTraining {model_name}...")
        model = get_model(model_name, class_weight_params)
        model = train_model(model, X_train, y_train, X_val, y_val)
        val_metrics = evaluate_model(model, X_val, y_val)
        results[model_name] = {'model': model, 'val_metrics': val_metrics}
        print(f"  Val PR-AUC: {val_metrics['pr_auc']:.4f}")
        p100 = val_metrics.get('precision_at_100')
        r100 = val_metrics.get('recall_at_100')
        print(f"  Val P@100: {p100:.4f}" if isinstance(p100, float) else f"  Val P@100: {p100}")
        print(f"  Val R@100: {r100:.4f}" if isinstance(r100, float) else f"  Val R@100: {r100}")
    return results


if __name__ == '__main__':
    print("Model configs available:", list(MODEL_CONFIGS.keys()))
    for name in MODEL_CONFIGS:
        m = get_model(name)
        print(f"  {name}: {type(m).__name__}")