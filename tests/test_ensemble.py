"""Unit tests for ensemble module."""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from src.ensemble import ModelEnsemble, create_ensemble_from_results, train_and_evaluate_ensemble
from src.models import get_model, train_model, evaluate_model, train_all_baselines
from src.data_prep import handle_class_imbalance


class TestModelEnsemble:
    """Tests for ModelEnsemble class."""

    def test_ensemble_initialization(self):
        """Test ensemble initialization with models and weights."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier

        models = {
            'lr': LogisticRegression(random_state=42),
            'rf': RandomForestClassifier(n_estimators=10, random_state=42),
        }
        weights = {'lr': 0.6, 'rf': 0.4}

        ensemble = ModelEnsemble(models=models, weights=weights)
        assert ensemble.models == models
        assert ensemble.weights == weights
        assert ensemble.voting == 'soft'

    def test_ensemble_equal_weights_default(self):
        """Test ensemble uses equal weights by default."""
        from sklearn.linear_model import LogisticRegression

        models = {'lr': LogisticRegression(random_state=42)}
        ensemble = ModelEnsemble(models=models)
        assert ensemble.weights == {'lr': 1.0}

    def test_ensemble_fit(self):
        """Test ensemble fit method."""
        from sklearn.linear_model import LogisticRegression

        models = {'lr': LogisticRegression(random_state=42)}
        ensemble = ModelEnsemble(models=models)

        X = pd.DataFrame({'f1': [1, 2, 3, 4], 'f2': [5, 6, 7, 8]})
        y = pd.Series([0, 0, 1, 1])

        ensemble.fit(X, y)
        assert ensemble._is_fitted

    def test_ensemble_predict_proba(self):
        """Test ensemble predict_proba with soft voting."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier

        np.random.seed(42)
        X_train = pd.DataFrame({'f1': np.random.randn(100), 'f2': np.random.randn(100)})
        y_train = pd.Series(np.random.binomial(1, 0.5, 100))
        X_test = pd.DataFrame({'f1': np.random.randn(20), 'f2': np.random.randn(20)})

        models = {
            'lr': LogisticRegression(random_state=42),
            'rf': RandomForestClassifier(n_estimators=10, random_state=42),
        }
        weights = {'lr': 0.5, 'rf': 0.5}

        ensemble = ModelEnsemble(models=models, weights=weights)
        ensemble.fit(X_train, y_train)

        proba = ensemble.predict_proba(X_test)
        assert proba.shape == (20, 2)
        assert (proba >= 0).all() and (proba <= 1).all()
        assert np.allclose(proba.sum(axis=1), 1.0)

    def test_ensemble_predict(self):
        """Test ensemble predict with threshold."""
        from sklearn.linear_model import LogisticRegression

        np.random.seed(42)
        X_train = pd.DataFrame({'f1': np.random.randn(100), 'f2': np.random.randn(100)})
        y_train = pd.Series(np.random.binomial(1, 0.5, 100))
        X_test = pd.DataFrame({'f1': np.random.randn(20), 'f2': np.random.randn(20)})

        models = {'lr': LogisticRegression(random_state=42)}
        ensemble = ModelEnsemble(models=models)
        ensemble.fit(X_train, y_train)

        preds = ensemble.predict(X_test, threshold=0.5)
        assert len(preds) == 20
        assert set(preds).issubset({0, 1})

    def test_ensemble_evaluate(self):
        """Test ensemble evaluate method."""
        from sklearn.linear_model import LogisticRegression

        np.random.seed(42)
        X_train = pd.DataFrame({'f1': np.random.randn(100), 'f2': np.random.randn(100)})
        y_train = pd.Series(np.random.binomial(1, 0.5, 100))
        X_test = pd.DataFrame({'f1': np.random.randn(50), 'f2': np.random.randn(50)})
        y_test = pd.Series(np.random.binomial(1, 0.5, 50))

        models = {'lr': LogisticRegression(random_state=42)}
        ensemble = ModelEnsemble(models=models)
        ensemble.fit(X_train, y_train)

        metrics = ensemble.evaluate(X_test, y_test)
        assert 'pr_auc' in metrics
        assert 'roc_auc' in metrics

    def test_ensemble_feature_importance(self):
        """Test ensemble feature importance."""
        from sklearn.ensemble import RandomForestClassifier

        np.random.seed(42)
        X_train = pd.DataFrame({'f1': np.random.randn(100), 'f2': np.random.randn(100), 'f3': np.random.randn(100)})
        y_train = pd.Series(np.random.binomial(1, 0.5, 100))

        models = {'rf': RandomForestClassifier(n_estimators=10, random_state=42)}
        ensemble = ModelEnsemble(models=models)
        ensemble.set_feature_names(['f1', 'f2', 'f3'])
        ensemble.fit(X_train, y_train)

        importance = ensemble.get_feature_importance()
        assert importance is not None
        assert 'feature' in importance.columns
        assert 'importance' in importance.columns
        assert len(importance) == 3

    def test_ensemble_save_load(self, tmp_path):
        """Test ensemble save and load."""
        from sklearn.linear_model import LogisticRegression

        np.random.seed(42)
        X_train = pd.DataFrame({'f1': np.random.randn(100), 'f2': np.random.randn(100)})
        y_train = pd.Series(np.random.binomial(1, 0.5, 100))

        models = {'lr': LogisticRegression(random_state=42)}
        ensemble = ModelEnsemble(models=models, weights={'lr': 1.0})
        ensemble.set_feature_names(['f1', 'f2'])
        ensemble.fit(X_train, y_train)

        model_path = tmp_path / 'ensemble.joblib'
        ensemble.save(model_path, metadata={'test': 'metadata'})

        assert model_path.exists()
        assert model_path.with_suffix('.json').exists()

        loaded = ModelEnsemble.load(model_path)
        assert loaded.models.keys() == ensemble.models.keys()
        assert loaded.weights == ensemble.weights
        assert loaded.feature_names == ensemble.feature_names


class TestCreateEnsembleFromResults:
    """Tests for create_ensemble_from_results function."""

    def test_create_ensemble_from_results(self):
        """Test creating ensemble from training results."""
        np.random.seed(42)
        n = 200
        X_train = pd.DataFrame({'f1': np.random.randn(n), 'f2': np.random.randn(n)})
        y_train = pd.Series(np.random.binomial(1, 0.3, n))
        X_val = pd.DataFrame({'f1': np.random.randn(50), 'f2': np.random.randn(50)})
        y_val = pd.Series(np.random.binomial(1, 0.3, 50))

        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        from xgboost import XGBClassifier
        from lightgbm import LGBMClassifier

        lr = LogisticRegression(random_state=42, max_iter=100)
        rf = RandomForestClassifier(n_estimators=10, random_state=42)
        xgb = XGBClassifier(n_estimators=10, random_state=42, verbosity=0)
        lgb = LGBMClassifier(n_estimators=10, random_state=42, verbosity=-1)

        lr.fit(X_train, y_train)
        rf.fit(X_train, y_train)
        xgb.fit(X_train, y_train)
        lgb.fit(X_train, y_train)

        baseline_results = {
            'logistic_regression': {'model': lr, 'val_metrics': evaluate_model(lr, X_val, y_val)},
            'random_forest': {'model': rf, 'val_metrics': evaluate_model(rf, X_val, y_val)},
            'xgboost': {'model': xgb, 'val_metrics': evaluate_model(xgb, X_val, y_val)},
            'lightgbm': {'model': lgb, 'val_metrics': evaluate_model(lgb, X_val, y_val)},
        }

        class_weight_params = handle_class_imbalance(X_train, y_train, method='class_weight')
        ensemble = create_ensemble_from_results(
            baseline_results, X_train, y_train, X_val, y_val,
            top_k=3, class_weight_params=class_weight_params
        )

        assert isinstance(ensemble, ModelEnsemble)
        assert len(ensemble.models) == 3
        assert set(ensemble.models.keys()).issubset(set(baseline_results.keys()))
        assert ensemble.weights is not None
        assert len(ensemble.weights) == 3


class TestTrainAndEvaluateEnsemble:
    """Tests for train_and_evaluate_ensemble function."""

    def test_train_and_evaluate_ensemble(self):
        """Test full ensemble training and evaluation."""
        np.random.seed(42)
        n = 200
        X_train = pd.DataFrame({'f1': np.random.randn(n), 'f2': np.random.randn(n)})
        y_train = pd.Series(np.random.binomial(1, 0.3, n))
        X_val = pd.DataFrame({'f1': np.random.randn(50), 'f2': np.random.randn(50)})
        y_val = pd.Series(np.random.binomial(1, 0.3, 50))
        X_test = pd.DataFrame({'f1': np.random.randn(50), 'f2': np.random.randn(50)})
        y_test = pd.Series(np.random.binomial(1, 0.3, 50))

        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        from xgboost import XGBClassifier
        from lightgbm import LGBMClassifier

        lr = LogisticRegression(random_state=42, max_iter=100)
        rf = RandomForestClassifier(n_estimators=10, random_state=42)
        xgb = XGBClassifier(n_estimators=10, random_state=42, verbosity=0)
        lgb = LGBMClassifier(n_estimators=10, random_state=42, verbosity=-1)

        lr.fit(X_train, y_train)
        rf.fit(X_train, y_train)
        xgb.fit(X_train, y_train)
        lgb.fit(X_train, y_train)

        baseline_results = {
            'logistic_regression': {'model': lr, 'val_metrics': evaluate_model(lr, X_val, y_val)},
            'random_forest': {'model': rf, 'val_metrics': evaluate_model(rf, X_val, y_val)},
            'xgboost': {'model': xgb, 'val_metrics': evaluate_model(xgb, X_val, y_val)},
            'lightgbm': {'model': lgb, 'val_metrics': evaluate_model(lgb, X_val, y_val)},
        }

        class_weight_params = handle_class_imbalance(X_train, y_train, method='class_weight')
        ensemble, test_metrics = train_and_evaluate_ensemble(
            X_train, y_train, X_val, y_val, X_test, y_test,
            baseline_results, top_k=3, class_weight_params=class_weight_params
        )

        assert isinstance(ensemble, ModelEnsemble)
        assert 'pr_auc' in test_metrics
        assert 0 <= test_metrics['pr_auc'] <= 1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])