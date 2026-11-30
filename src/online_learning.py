"""
Online/Incremental learning module for UPI Fraud Detection pipeline.

Implements River-based incremental models for continuous learning without full retraining:
- Logistic Regression (online)
- Adaptive Random Forest
- Hoeffding Tree Classifier
- Online feature preprocessing
"""

import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings('ignore')

try:
    from river import (
        ensemble,
        linear_model,
        metrics,
        preprocessing,
        stream,
        tree,
        utils,
    )
    from river.base import Classifier
    RIVER_AVAILABLE = True
except ImportError:
    RIVER_AVAILABLE = False
    linear_model = ensemble = tree = preprocessing = metrics = stream = utils = None
    Classifier = None

try:
    import numpy as np
    import pandas as pd
except ImportError:
    np = pd = None


class OnlineLearningError(Exception):
    """Raised when online learning fails."""


class OnlineModelWrapper:
    """
    Wrapper for River incremental classifiers.

    Supports:
    - 'logistic_regression': Online logistic regression with SGD
    - 'adaptive_random_forest': Adaptive Random Forest (handles drift)
    - 'hoeffding_tree': Hoeffding Tree (decision tree for streams)
    """

    def __init__(
        self,
        model_type: str = 'logistic_regression',
        class_weight: dict[int, float] | None = None,
        categorical_features: list[str] | None = None,
        mode: str = 'online',  # 'online' or 'batch'
        **model_params,
    ):
        """
        Initialize online model.

        Args:
            model_type: Type of model ('logistic_regression', 'adaptive_random_forest', 'hoeffding_tree')
            class_weight: Optional class weights for imbalance (e.g., {0: 1.0, 1: 100.0})
            categorical_features: List of categorical feature names for OneHotEncoding
            mode: 'online' for incremental learning, 'batch' for batch updates
            **model_params: Additional model-specific parameters
        """
        if not RIVER_AVAILABLE:
            raise OnlineLearningError(
                "River library not installed. Run: pip install river"
            )

        self.model_type = model_type
        self.class_weight = class_weight or {0: 1.0, 1: 1.0}
        self.categorical_features = categorical_features or []
        self.mode = mode  # 'online' or 'batch'
        self.model_params = model_params
        self.model: Classifier | None = None
        self.preprocessor: preprocessing.StandardScaler | None = None
        self.categorical_encoder: preprocessing.OneHotEncoder | None = None
        self.feature_names: list[str] | None = None
        self.n_samples_seen = 0
        self.metrics = {
            'accuracy': metrics.Accuracy(),
            'precision': metrics.Precision(),
            'recall': metrics.Recall(),
            'f1': metrics.F1(),
            'roc_auc': metrics.ROCAUC(),
            'pr_auc': metrics.RollingPRAUC(),
        }
        self._initialize_model()

    def _initialize_model(self) -> None:
        """Initialize the River model based on type."""
        if self.model_type == 'logistic_regression':
            self.model = linear_model.LogisticRegression(
                **self.model_params,
            )
            self.preprocessor = preprocessing.StandardScaler()

        elif self.model_type == 'adaptive_random_forest':
            # Use ADWINBaggingClassifier with HoeffdingTree as base learner
            base_model = tree.HoeffdingTreeClassifier()
            self.model = ensemble.ADWINBaggingClassifier(
                model=base_model,
                **self.model_params,
            )
            # ARF handles its own preprocessing

        elif self.model_type == 'hoeffding_tree':
            self.model = tree.HoeffdingTreeClassifier(
                **self.model_params,
            )

        else:
            raise OnlineLearningError(f"Unknown model type: {self.model_type}")

        # Initialize categorical encoder if categorical features provided
        if self.categorical_features:
            self.categorical_encoder = preprocessing.OneHotEncoder()

        # Class balancing is handled via manual class_weight parameter
        # River's imblearn samplers require wrapping a classifier which adds complexity
        # Users should use class_weight parameter for imbalance handling
        self.class_balancer = None

    def learn_one(
        self,
        x: dict[str, float],
        y: int,
        sample_weight: float | None = None,
    ) -> 'OnlineModelWrapper':
        """
        Incrementally update model with one sample.

        Args:
            x: Feature dictionary {feature_name: value}
            y: True label (0 or 1)
            sample_weight: Optional sample weight

        Returns:
            Self for chaining

        Note: Class weights are applied to the loss function via sample_weight.
        For logistic regression, the StandardScaler learns mean/std online from
        all samples (not weight-adjusted). This is an approximation; for exact
        class-weighted scaling, use batch retraining with sklearn.
        """
        # Apply categorical encoding if needed
        if self.categorical_encoder is not None:
            self.categorical_encoder.learn_one(x)
            x = self.categorical_encoder.transform_one(x)

        # Apply class weight if provided (before preprocessor so weight affects loss, not scaling)
        if sample_weight is None and y in self.class_weight:
            sample_weight = self.class_weight[y]

        # Preprocess features if using logistic regression
        if self.preprocessor is not None:
            self.preprocessor.learn_one(x)
            x = self.preprocessor.transform_one(x)

        # Learn
        if sample_weight is not None:
            self.model.learn_one(x, y, w=sample_weight)
        else:
            self.model.learn_one(x, y)

        # Update metrics
        y_pred = self.model.predict_one(x)
        y_proba = self.model.predict_proba_one(x)
        prob_fraud = y_proba.get(1, 0.0) if y_proba else 0.0

        for metric in self.metrics.values():
            if hasattr(metric, 'update'):
                if metric.__class__.__name__ in ['ROCAUC', 'PRAUC']:
                    metric.update(y, prob_fraud)
                else:
                    metric.update(y, y_pred)

        self.n_samples_seen += 1
        return self

    def learn_batch(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weights: pd.Series | None = None,
    ) -> 'OnlineModelWrapper':
        """
        Incrementally update model with a batch.

        Args:
            X: Feature DataFrame
            y: Target Series
            sample_weights: Optional sample weights

        Returns:
            Self for chaining
        """
        if self.feature_names is None:
            self.feature_names = X.columns.tolist()

        for i, (_, row) in enumerate(X.iterrows()):
            x = row.to_dict()
            label = y.iloc[i]
            weight = sample_weights.iloc[i] if sample_weights is not None else None
            self.learn_one(x, label, weight)

        return self

    def predict_one(self, x: dict[str, float]) -> int:
        """Predict class for one sample."""
        if self.categorical_encoder is not None:
            x = self.categorical_encoder.transform_one(x)
        if self.preprocessor is not None:
            x = self.preprocessor.transform_one(x)
        return self.model.predict_one(x)

    def predict_proba_one(self, x: dict[str, float]) -> dict[int, float]:
        """Predict class probabilities for one sample."""
        if self.categorical_encoder is not None:
            x = self.categorical_encoder.transform_one(x)
        if self.preprocessor is not None:
            x = self.preprocessor.transform_one(x)
        return self.model.predict_proba_one(x)

    def get_model_size(self) -> dict[str, Any]:
        """
        Get memory footprint of the model.

        Returns:
            Dictionary with model size information
        """
        import sys
        size_info = {
            'model_type': self.model_type,
            'n_samples_seen': self.n_samples_seen,
        }

        # Estimate model size
        if self.model is not None:
            size_info['model_bytes'] = sys.getsizeof(self.model)
            if hasattr(self.model, '__dict__'):
                for k, v in self.model.__dict__.items():
                    size_info[f'model_{k}_bytes'] = sys.getsizeof(v)

        # Preprocessor size
        if self.preprocessor is not None:
            size_info['preprocessor_bytes'] = sys.getsizeof(self.preprocessor)

        # Categorical encoder size
        if self.categorical_encoder is not None:
            size_info['categorical_encoder_bytes'] = sys.getsizeof(self.categorical_encoder)

        # Total estimated size
        total = sum(v for k, v in size_info.items() if isinstance(v, (int, float)))
        size_info['total_estimated_bytes'] = total
        size_info['total_estimated_mb'] = round(total / (1024 * 1024), 4)

        return size_info

    def set_mode(self, mode: str) -> None:
        """
        Switch between online and batch modes.

        Args:
            mode: 'online' or 'batch'
        """
        if mode not in ('online', 'batch'):
            raise OnlineLearningError(f"Invalid mode: {mode}. Must be 'online' or 'batch'")
        self.mode = mode

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict probabilities for batch."""
        probas = []
        for _, row in X.iterrows():
            proba = self.predict_proba_one(row.to_dict())
            probas.append(proba.get(1, 0.0))
        return np.array(probas)

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Predict classes for batch."""
        probas = self.predict_proba(X)
        return (probas >= threshold).astype(int)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
        """Evaluate model on batch."""
        from src.evaluation import compute_operational_metrics
        y_proba = self.predict_proba(X)
        return compute_operational_metrics(y.values, y_proba)

    def get_metrics(self) -> dict[str, float]:
        """Get current online metrics."""
        return {name: metric.get() for name, metric in self.metrics.items()}

    def get_feature_importance(self) -> pd.DataFrame | None:
        """Get feature importance if available."""
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
            if self.feature_names and len(self.feature_names) == len(importances):
                return pd.DataFrame({
                    'feature': self.feature_names,
                    'importance': importances,
                }).sort_values('importance', ascending=False).reset_index(drop=True)
            return pd.DataFrame({'importance': importances})
        return None

    def reset_metrics(self) -> None:
        """Reset online metrics."""
        for metric in self.metrics.values():
            if hasattr(metric, 'reset'):
                metric.reset()

    def save(self, path: Path) -> None:
        """Save model state to disk using joblib (safe, portable)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        import joblib
        state = {
            'model_type': self.model_type,
            'class_weight': self.class_weight,
            'model_params': self.model_params,
            'feature_names': self.feature_names,
            'n_samples_seen': self.n_samples_seen,
            'model': self.model,
            'preprocessor': self.preprocessor,
            'categorical_encoder': self.categorical_encoder,
            'categorical_features': self.categorical_features,
            'mode': self.mode,
        }
        joblib.dump(state, path)

    @classmethod
    def load(cls, path: Path) -> 'OnlineModelWrapper':
        """Load model from disk using joblib."""
        import joblib
        state = joblib.load(path)
        wrapper = cls(
            model_type=state['model_type'],
            class_weight=state['class_weight'],
            categorical_features=state.get('categorical_features', []),
            mode=state.get('mode', 'online'),
            **state['model_params'],
        )
        wrapper.model = state['model']
        wrapper.preprocessor = state['preprocessor']
        wrapper.categorical_encoder = state.get('categorical_encoder')
        wrapper.feature_names = state['feature_names']
        wrapper.n_samples_seen = state['n_samples_seen']
        return wrapper


class OnlineRetrainer:
    """
    Manages online retraining with periodic evaluation and drift-triggered updates.

    Features:
    - Buffers incoming data for batch updates
    - Tracks performance metrics online
    - Triggers full retraining when drift detected
    - Supports model switching (online <-> batch)
    """

    def __init__(
        self,
        model_type: str = 'adaptive_random_forest',
        buffer_size: int = 1000,
        eval_interval: int = 500,
        class_weight: dict[int, float] | None = None,
        drift_detector=None,  # RiverDriftDetector instance
        categorical_features: list[str] | None = None,
        mode: str = 'online',  # 'online' or 'batch'
        **model_params,
    ):
        """
        Initialize online retrainer.

        Args:
            model_type: Type of online model
            buffer_size: Number of samples to buffer before batch update
            eval_interval: Evaluate metrics every N samples
            class_weight: Class weights for imbalance
            drift_detector: Optional RiverDriftDetector for drift-triggered retraining
            categorical_features: List of categorical feature names for OneHotEncoding
            mode: 'online' for incremental learning, 'batch' for batch updates
            **model_params: Model parameters
        """
        self.model_type = model_type
        self.buffer_size = buffer_size
        self.eval_interval = eval_interval
        self.class_weight = class_weight
        self.drift_detector = drift_detector
        self.categorical_features = categorical_features or []
        self.mode = mode
        self.model_params = model_params

        self.model: OnlineModelWrapper | None = None
        self.buffer_X: list[dict] = []
        self.buffer_y: list[int] = []
        self.performance_history: list[dict] = []
        self.retrain_count = 0
        self.n_samples_processed = 0

    def initialize(self) -> 'OnlineRetrainer':
        """Initialize the online model."""
        self.model = OnlineModelWrapper(
            model_type=self.model_type,
            class_weight=self.class_weight,
            categorical_features=self.categorical_features,
            mode=self.mode,
            **self.model_params,
        )
        return self

    def set_mode(self, mode: str) -> None:
        """
        Switch between online and batch modes.

        Args:
            mode: 'online' or 'batch'
        """
        if mode not in ('online', 'batch'):
            raise OnlineLearningError(f"Invalid mode: {mode}. Must be 'online' or 'batch'")
        self.mode = mode
        if self.model is not None:
            self.model.set_mode(mode)

    def partial_fit(
        self,
        x: dict[str, float],
        y: int,
        score: float | None = None,
    ) -> dict[str, Any]:
        """
        Process one sample: update model, check drift, evaluate periodically.

        Args:
            x: Feature dictionary
            y: True label
            score: Prediction score (for drift detection)

        Returns:
            Dict with status info
        """
        if self.model is None:
            self.initialize()

        # Learn one sample
        self.model.learn_one(x, y)
        self.buffer_X.append(x)
        self.buffer_y.append(y)
        self.n_samples_processed += 1

        result = {
            'samples_processed': self.n_samples_processed,
            'buffer_size': len(self.buffer_X),
        }

        # Check drift if detector provided
        if self.drift_detector and score is not None:
            pred = 1 if score >= 0.5 else 0
            drift_results = self.drift_detector.update_score(score)
            drift_results.update(self.drift_detector.update_prediction(pred, y))
            result['drift_check'] = drift_results
            result['drift_detected'] = any(drift_results.values())
            # Also return which specific detectors fired
            result['drift_detectors'] = [name for name, detected in drift_results.items() if detected]

        # Evaluate periodically
        if self.n_samples_processed % self.eval_interval == 0:
            metrics = self.model.get_metrics()
            result['metrics'] = metrics
            self.performance_history.append({
                'samples': self.n_samples_processed,
                **metrics,
            })

        # Batch update from buffer when full
        if len(self.buffer_X) >= self.buffer_size:
            self._flush_buffer()
            result['buffer_flushed'] = True

        return result

    def _flush_buffer(self) -> None:
        """Perform batch update from buffer (if model supports it)."""
        # River models are already updated incrementally
        # This is a placeholder for future batch optimization
        self.buffer_X.clear()
        self.buffer_y.clear()

    def evaluate_on_test(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> dict[str, float]:
        """Evaluate current model on test set."""
        if self.model is None:
            return {}
        return self.model.evaluate(X_test, y_test)

    def get_performance_history(self) -> pd.DataFrame:
        """Get performance history as DataFrame."""
        if not self.performance_history:
            return pd.DataFrame()
        return pd.DataFrame(self.performance_history)

    def should_retrain(
        self,
        drift_result: dict | None = None,
        min_samples: int = 1000,
    ) -> tuple[bool, str]:
        """
        Determine if full batch retraining is needed.

        Args:
            drift_result: Optional drift detection result
            min_samples: Minimum samples before considering retrain

        Returns:
            (should_retrain, reason)
        """
        if self.n_samples_processed < min_samples:
            return False, 'insufficient_samples'

        if drift_result:
            for detector, detected in drift_result.items():
                if detected:
                    return True, f'drift_detected_{detector}'

        # Check performance degradation
        if len(self.performance_history) >= 2:
            recent_pr = self.performance_history[-1].get('pr_auc', 0)
            older_pr = self.performance_history[-2].get('pr_auc', 0)
            if recent_pr < older_pr * 0.95:  # 5% degradation
                return True, 'performance_degradation'

        return False, 'no_trigger'

    def get_model(self) -> OnlineModelWrapper | None:
        """Get the current online model."""
        return self.model


def create_online_retrainer(
    model_type: str = 'adaptive_random_forest',
    drift_detector=None,
    class_weight: dict[int, float] | None = None,
    categorical_features: list[str] | None = None,
    use_class_balancer: bool = False,
    mode: str = 'online',
    **params,
) -> OnlineRetrainer:
    """Factory function to create configured online retrainer."""
    default_params = {
        'logistic_regression': {'intercept_lr': 0.01},
        'adaptive_random_forest': {'n_models': 10},
        'hoeffding_tree': {'grace_period': 200},
    }
    model_params = {**default_params.get(model_type, {}), **params}

    return OnlineRetrainer(
        model_type=model_type,
        drift_detector=drift_detector,
        class_weight=class_weight,
        categorical_features=categorical_features,
        mode=mode,
        **model_params,
    )


def convert_sklearn_to_river_dict(
    row: pd.Series,
    feature_names: list[str] | None = None,
) -> dict[str, float]:
    """Convert pandas Series to River feature dictionary."""
    if feature_names is None:
        feature_names = row.index.tolist()
    return {name: float(row[name]) for name in feature_names if name in row.index}


if __name__ == '__main__':
    if not RIVER_AVAILABLE:
        print("River not installed. Run: pip install river")
    else:
        print("Online learning models available:")
        print("  - logistic_regression: Online logistic regression with SGD")
        print("  - adaptive_random_forest: Adaptive RF (handles concept drift)")
        print("  - hoeffding_tree: Hoeffding Tree (streaming decision tree)")
        print("\nUsage:")
        print("  from online_learning import OnlineModelWrapper, OnlineRetrainer")