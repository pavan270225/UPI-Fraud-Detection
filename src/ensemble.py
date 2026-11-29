"""
Ensemble module for UPI Fraud Detection pipeline.

Provides weighted VotingClassifier ensemble of top models based on validation PR-AUC.
"""

from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import VotingClassifier
from sklearn.base import clone

from src.models import get_model, train_model, evaluate_model, save_model, load_model, train_all_baselines
from src.data_prep import handle_class_imbalance


class ModelEnsemble:
    """Weighted ensemble of multiple models using soft voting."""

    def __init__(
        self,
        models: Dict[str, Any],
        weights: Optional[Dict[str, float]] = None,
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
        self.weights = weights or {name: 1.0 for name in models.keys()}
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
        for name, model in self.models.items():
            model.fit(X, y)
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
        """Predict class probabilities using weighted soft voting."""
        if self.voting != 'soft':
            raise ValueError("predict_proba requires soft voting")

        probas = []
        weights = []
        for name, model in self.models.items():
            try:
                proba = model.predict_proba(X)[:, 1]
                probas.append(proba)
                weights.append(self.weights.get(name, 1.0))
            except Exception as e:
                print(f"Warning: Model {name} failed prediction: {e}")

        if not probas:
            raise ValueError("All models failed to predict")

        probas = np.array(probas)
        weights = np.array(weights)
        weights = weights / weights.sum()

        weighted_proba = np.average(probas, axis=0, weights=weights)
        return np.column_stack([1 - weighted_proba, weighted_proba])

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Predict class labels."""
        proba = self.predict_proba(X)[:, 1]
        return (proba >= threshold).astype(int)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Evaluate ensemble on test data."""
        return evaluate_model(self, X, y)

    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """Get weighted average feature importance across models."""
        importances = []
        weights = []

        for name, model in self.models.items():
            weight = self.weights.get(name, 1.0)
            try:
                if hasattr(model, 'feature_importances_'):
                    imp = model.feature_importances_
                elif hasattr(model, 'get_feature_importance'):
                    imp = model.get_feature_importance()
                elif isinstance(model, VotingClassifier):
                    continue
                else:
                    continue
                importances.append(imp)
                weights.append(weight)
            except Exception:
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

    def set_feature_names(self, feature_names: List[str]) -> None:
        """Set feature names for importance tracking."""
        self.feature_names = feature_names

    def save(self, path: Path, metadata: Optional[Dict] = None) -> None:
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
    results: Dict[str, Dict],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    top_k: int = 3,
    class_weight_params: Optional[Dict] = None,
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

    return ensemble


def train_and_evaluate_ensemble(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    baseline_results: Dict[str, Dict],
    top_k: int = 3,
    class_weight_params: Optional[Dict] = None,
) -> Tuple[ModelEnsemble, Dict[str, float]]:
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
    print(f"\nEnsemble Test Metrics:")
    print(f"  PR-AUC: {test_metrics['pr_auc']:.4f}")
    print(f"  P@100: {test_metrics.get('precision_at_100', 'N/A')}")
    print(f"  R@100: {test_metrics.get('recall_at_100', 'N/A')}")

    return ensemble, test_metrics


if __name__ == '__main__':
    print("Ensemble module ready")
    print("Usage:")
    print("  from ensemble import create_ensemble_from_results, train_and_evaluate_ensemble")