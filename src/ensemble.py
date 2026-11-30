"""
Ensemble module for UPI Fraud Detection pipeline.

Provides weighted VotingClassifier ensemble of top models based on validation PR-AUC.
"""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import VotingClassifier

from src.models import (
    evaluate_model,
)


class ModelEnsemble:
    """Weighted ensemble of multiple models using soft voting."""

    def __init__(
        self,
        models: dict[str, Any],
        weights: dict[str, float] | None = None,
        voting: str = 'soft',
    ):
        """
        Initialize ensemble.

        Args:
            models: Dict of model_name -> trained model
            weights: Optional dict of model_name -> weight (default: equal weights)
            voting: 'soft' for probability averaging, 'hard' for majority vote
        """
        self.models = models
        self.weights = weights or {name: 1.0 for name in models}
        self.voting = voting
        self.ensemble_model = None
        self.feature_names = None
        self._is_fitted = False
        self._build_ensemble()

    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'ModelEnsemble':
        """
        Fit the ensemble models on training data.

        Args:
            X: Training features
            y: Training labels

        Returns:
            self for method chaining
        """
        self._build_ensemble()
        self.ensemble_model.fit(X, y)
        self._is_fitted = True
        return self

    def _build_ensemble(self) -> None:
        """Build the VotingClassifier from individual models."""
        estimators = [(name, model) for name, model in self.models.items()]
        estimator_weights = [self.weights.get(name, 1.0) for name, _ in estimators]

        self.ensemble_model = VotingClassifier(
            estimators=estimators,
            voting=self.voting,
            weights=estimator_weights if self.voting == 'soft' else None,
            n_jobs=-1,
        )

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities using VotingClassifier's soft voting."""
        if self.voting != 'soft':
            raise ValueError("predict_proba requires soft voting")

        if self.ensemble_model is None:
            raise ValueError("Ensemble not fitted. Call fit() first.")

        return self.ensemble_model.predict_proba(X)

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Predict class labels."""
        proba = self.predict_proba(X)[:, 1]
        return (proba >= threshold).astype(int)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
        """Evaluate ensemble on test data."""
        return evaluate_model(self, X, y)

    def get_feature_importance(self) -> pd.DataFrame | None:
        """Get weighted average feature importance across models.

        Uses the fitted estimators from VotingClassifier if available,
        otherwise falls back to the original models.
        """
        importances = []
        weights = []

        # Use fitted estimators from VotingClassifier if available
        if self.ensemble_model is not None and hasattr(self.ensemble_model, 'estimators_'):
            # VotingClassifier.estimators_ is a list of fitted estimators (no names)
            # Match by position with original model names
            model_names = list(self.models.keys())
            for idx, model in enumerate(self.ensemble_model.estimators_):
                if idx < len(model_names):
                    name = model_names[idx]
                else:
                    name = f'estimator_{idx}'
                weight = self.weights.get(name, 1.0)
                try:
                    if hasattr(model, 'feature_importances_'):
                        imp = model.feature_importances_
                    elif hasattr(model, 'get_feature_importance'):
                        imp = model.get_feature_importance()
                    else:
                        continue
                    importances.append(imp)
                    weights.append(weight)
                except (ValueError, AttributeError):
                    continue
        else:
            # Fallback to original models
            for name, model in self.models.items():
                weight = self.weights.get(name, 1.0)
                try:
                    if hasattr(model, 'feature_importances_'):
                        imp = model.feature_importances_
                    elif hasattr(model, 'get_feature_importance'):
                        imp = model.get_feature_importance()
                    else:
                        continue
                    importances.append(imp)
                    weights.append(weight)
                except (ValueError, AttributeError):
                    continue

        if not importances:
            return None

        importances = np.array(importances)
        weights = np.array(weights)
        weights = weights / weights.sum()

        weighted_importance = np.average(importances, axis=0, weights=weights)

        if self.feature_names is not None:
            return pd.DataFrame({
                'feature': self.feature_names,
                'importance': weighted_importance,
            }).sort_values('importance', ascending=False).reset_index(drop=True)

        return pd.DataFrame({'importance': weighted_importance}).sort_values('importance', ascending=False).reset_index(drop=True)

    def set_feature_names(self, feature_names: list[str]) -> None:
        """Set feature names for importance tracking."""
        self.feature_names = feature_names

    def save(self, path: Path, metadata: dict | None = None) -> None:
        """Save ensemble and metadata."""
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            'model_names': list(self.models.keys()),
            'weights': self.weights,
            'voting': self.voting,
            'feature_names': self.feature_names,
        }
        if metadata:
            meta.update(metadata)
        joblib.dump(self, path)
        meta_path = path.with_suffix('.json')
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2, default=str)

    @classmethod
    def load(cls, path: Path) -> 'ModelEnsemble':
        """Load ensemble from disk."""
        ensemble = joblib.load(path)
        return ensemble


def create_ensemble_from_results(
    results: dict[str, dict],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    top_k: int = 3,
    class_weight_params: dict | None = None,
) -> ModelEnsemble:
    """
    Create ensemble from training results.

    Args:
        results: Dict from train_all_baselines()
        X_train, y_train: Training data
        X_val, y_val: Validation data
        top_k: Number of top models to include
        class_weight_params: Class imbalance parameters

    Returns:
        ModelEnsemble with top_k models weighted by validation PR-AUC
    """
    model_scores = []
    for name, result in results.items():
        if 'error' in result:
            continue
        pr_auc = result['val_metrics'].get('pr_auc', 0)
        model_scores.append((name, pr_auc, result['model']))

    model_scores.sort(key=lambda x: x[1], reverse=True)
    top_models = model_scores[:top_k]

    print(f"\nCreating ensemble from top {len(top_models)} models:")
    for name, score, _ in top_models:
        print(f"  {name}: PR-AUC = {score:.4f}")

    models = {name: model for name, _, model in top_models}
    weights = {name: score for name, score, _ in top_models}

    ensemble = ModelEnsemble(models=models, weights=weights, voting='soft')
    ensemble.set_feature_names(X_train.columns.tolist())
    ensemble.fit(X_train, y_train)

    return ensemble


def train_and_evaluate_ensemble(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    baseline_results: dict[str, dict],
    top_k: int = 3,
    class_weight_params: dict | None = None,
) -> tuple[ModelEnsemble, dict[str, float]]:
    """
    Create ensemble from baseline results and evaluate on test set.

    Returns:
        (ensemble, test_metrics)
    """
    if isinstance(y_val, pd.DataFrame):
        y_val = y_val.iloc[:, 0] if len(y_val.columns) > 0 else y_val.squeeze()
    if isinstance(y_test, pd.DataFrame):
        y_test = y_test.iloc[:, 0] if len(y_test.columns) > 0 else y_test.squeeze()

    ensemble = create_ensemble_from_results(
        baseline_results, X_train, y_train, X_val, y_val,
        top_k=top_k, class_weight_params=class_weight_params
    )

    test_metrics = ensemble.evaluate(X_test, y_test)
    print("\nEnsemble Test Metrics:")
    print(f"  PR-AUC: {test_metrics['pr_auc']:.4f}")
    print(f"  P@100: {test_metrics.get('precision_at_100', 'N/A')}")
    print(f"  R@100: {test_metrics.get('recall_at_100', 'N/A')}")

    return ensemble, test_metrics


if __name__ == '__main__':
    print("Ensemble module ready")
    print("Usage:")
    print("  from ensemble import create_ensemble_from_results, train_and_evaluate_ensemble")