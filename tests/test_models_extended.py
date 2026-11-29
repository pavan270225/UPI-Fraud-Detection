"""Extended unit tests for models module covering uncovered lines."""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from src.models import (
    get_model,
    train_model,
    tune_hyperparameters,
    evaluate_model,
    rolling_time_cv,
    save_model,
    load_model,
    train_all_baselines,
    ModelTrainingError,
    MODEL_CONFIGS,
    MODEL_PARAM_GRIDS,
)


class TestGetModel:
    """Tests for get_model factory function."""

    def test_get_model_logistic_regression(self):
        model = get_model('logistic_regression')
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression

        assert isinstance(model, Pipeline)
        assert isinstance(model.named_steps['classifier'], LogisticRegression)

    def test_get_model_random_forest(self):
        model = get_model('random_forest')
        from sklearn.ensemble import RandomForestClassifier

        assert isinstance(model, RandomForestClassifier)

    def test_get_model_xgboost(self):
        model = get_model('xgboost')
        import xgboost as xgb

        assert isinstance(model, xgb.XGBClassifier)

    def test_get_model_lightgbm(self):
        model = get_model('lightgbm')
        import lightgbm as lgb

        assert isinstance(model, lgb.LGBMClassifier)

    def test_get_model_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown model"):
            get_model('unknown_model')

    def test_get_model_with_class_weight_params(self):
        model = get_model('lightgbm', class_weight_params={'scale_pos_weight': 10})
        assert model.get_params()['scale_pos_weight'] == 10

    def test_get_model_logistic_regression_class_weight(self):
        model = get_model('logistic_regression', class_weight_params={'class_weight': 'balanced'})
        from sklearn.pipeline import Pipeline
        assert model.named_steps['classifier'].get_params()['class_weight'] == 'balanced'


class TestTrainModel:
    """Tests for train_model function."""

    def test_train_model_basic(self):
        from lightgbm import LGBMClassifier
        model = LGBMClassifier(n_estimators=10, random_state=42, verbosity=-1)
        X_train = pd.DataFrame({'f1': np.random.rand(100), 'f2': np.random.rand(100)})
        y_train = pd.Series(np.random.binomial(1, 0.1, 100))

        trained = train_model(model, X_train, y_train)

        assert trained is model

    def test_train_model_with_validation(self):
        from lightgbm import LGBMClassifier
        model = LGBMClassifier(n_estimators=10, random_state=42, verbosity=-1)
        X_train = pd.DataFrame({'f1': np.random.rand(100), 'f2': np.random.rand(100)})
        y_train = pd.Series(np.random.binomial(1, 0.1, 100))
        X_val = pd.DataFrame({'f1': np.random.rand(20), 'f2': np.random.rand(20)})
        y_val = pd.Series(np.random.binomial(1, 0.1, 20))

        trained = train_model(model, X_train, y_train, X_val, y_val)

        assert trained is model

    def test_train_model_xgboost_with_validation(self):
        import xgboost as xgb
        model = xgb.XGBClassifier(n_estimators=10, random_state=42, verbosity=0)
        X_train = pd.DataFrame({'f1': np.random.rand(100), 'f2': np.random.rand(100)})
        y_train = pd.Series(np.random.binomial(1, 0.1, 100))
        X_val = pd.DataFrame({'f1': np.random.rand(20), 'f2': np.random.rand(20)})
        y_val = pd.Series(np.random.binomial(1, 0.1, 20))

        trained = train_model(model, X_train, y_train, X_val, y_val)

        assert trained is model

    def test_train_model_raises_on_error(self):
        model = MagicMock()
        model.fit.side_effect = Exception("Training failed")
        X_train = pd.DataFrame({'f1': [1, 2, 3]})
        y_train = pd.Series([0, 1, 0])

        with pytest.raises(ModelTrainingError, match="Training failed"):
            train_model(model, X_train, y_train)


class TestTuneHyperparameters:
    """Tests for tune_hyperparameters function."""

    def test_tune_random_search(self):
        X_train = pd.DataFrame({'f1': np.random.rand(100), 'f2': np.random.rand(100)})
        y_train = pd.Series(np.random.binomial(1, 0.1, 100))

        model, params = tune_hyperparameters(
            'random_forest', X_train, y_train, search_type='random', n_iter=5, cv=2
        )

        assert model is not None
        assert isinstance(params, dict)
        assert 'n_estimators' in params or 'classifier__n_estimators' in params

    def test_tune_grid_search(self):
        X_train = pd.DataFrame({'f1': np.random.rand(50), 'f2': np.random.rand(50)})
        y_train = pd.Series(np.random.binomial(1, 0.1, 50))

        model, params = tune_hyperparameters(
            'logistic_regression', X_train, y_train, search_type='grid', cv=2
        )

        assert model is not None
        assert isinstance(params, dict)

    def test_tune_unknown_model_raises(self):
        X_train = pd.DataFrame({'f1': [1, 2, 3]})
        y_train = pd.Series([0, 1, 0])

        with pytest.raises(ValueError, match="No param grid defined"):
            tune_hyperparameters('unknown', X_train, y_train)

    def test_tune_unknown_search_type_raises(self):
        X_train = pd.DataFrame({'f1': [1, 2, 3]})
        y_train = pd.Series([0, 1, 0])

        with pytest.raises(ValueError, match="Unknown search_type"):
            tune_hyperparameters('random_forest', X_train, y_train, search_type='unknown')


class TestEvaluateModel:
    """Tests for evaluate_model function."""

    def test_evaluate_model_basic(self):
        from lightgbm import LGBMClassifier
        model = LGBMClassifier(n_estimators=10, random_state=42, verbosity=-1)
        X_train = pd.DataFrame({'f1': np.random.rand(100), 'f2': np.random.rand(100)})
        y_train = pd.Series(np.random.binomial(1, 0.1, 100))
        model.fit(X_train, y_train)

        X_test = pd.DataFrame({'f1': np.random.rand(200), 'f2': np.random.rand(200)})
        y_test = pd.Series(np.random.binomial(1, 0.1, 200))

        metrics = evaluate_model(model, X_test, y_test)

        assert 'pr_auc' in metrics
        assert 'roc_auc' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'precision_at_50' in metrics or 'precision_at_100' in metrics


class TestRollingTimeCV:
    """Tests for rolling_time_cv function."""

    def test_rolling_time_cv_basic(self):
        from lightgbm import LGBMClassifier
        np.random.seed(42)
        n = 200
        X = pd.DataFrame({
            'f1': np.random.rand(n),
            'f2': np.random.rand(n),
            'TransactionDT': np.arange(n) * 86400,
        })
        y = pd.Series(np.random.binomial(1, 0.1, n))

        results = rolling_time_cv(X, y, 'lightgbm', n_splits=3, train_window=50, test_window=20)

        assert len(results) <= 3
        for r in results:
            assert 'pr_auc' in r
            assert 'fold' in r
            assert 'train_days' in r
            assert 'test_days' in r

    def test_rolling_time_cv_missing_time_col(self):
        X = pd.DataFrame({'f1': [1, 2, 3], 'f2': [4, 5, 6]})
        y = pd.Series([0, 1, 0])

        with pytest.raises(ValueError, match="Time column 'TransactionDT' not in features"):
            rolling_time_cv(X, y, 'lightgbm')

    def test_rolling_time_cv_with_step_time_col(self):
        from lightgbm import LGBMClassifier
        np.random.seed(42)
        n = 500  # 500 hours = ~21 days of data
        X = pd.DataFrame({
            'f1': np.random.rand(n),
            'f2': np.random.rand(n),
            'step': np.arange(n),  # step is in hours, code converts to days
        })
        y = pd.Series(np.random.binomial(1, 0.1, n))

        # Use smaller windows that fit in ~21 days of data
        results = rolling_time_cv(X, y, 'lightgbm', n_splits=2, train_window=8, test_window=3, time_col='step')

        assert len(results) <= 2

    def test_rolling_time_cv_target_encoding_leakage_raises(self):
        """Test that pre-fit target encoding columns raise ValueError without add_advanced_features."""
        np.random.seed(42)
        n = 300
        X = pd.DataFrame({
            'f1': np.random.rand(n),
            'f2_te': np.random.rand(n),  # target encoded column (leakage risk)
            'TransactionDT': np.arange(n) * 86400,
        })
        y = pd.Series(np.random.binomial(1, 0.1, n))

        # Should raise ValueError when _te columns present without add_advanced_features
        with pytest.raises(ValueError, match="target-encoded columns.*_te suffix"):
            rolling_time_cv(X, y, 'lightgbm', n_splits=3, train_window=80, test_window=30)

    def test_rolling_time_cv_add_advanced_features_works_with_te_cols(self):
        """Test that add_advanced_features=True allows _te columns (refits per-fold)."""
        np.random.seed(42)
        n = 300
        X = pd.DataFrame({
            'f1': np.random.rand(n),
            'f2_te': np.random.rand(n),  # target encoded column
            'TransactionDT': np.arange(n) * 86400,
            'isFraud': np.random.binomial(1, 0.1, n),
        })
        y = X['isFraud'].copy()
        X = X.drop(columns=['isFraud'])

        # Should work with add_advanced_features=True (refits encoders per-fold)
        results = rolling_time_cv(X, y, 'lightgbm', n_splits=2, train_window=80, test_window=30, add_advanced_features=True)

        assert len(results) == 2
        for r in results:
            assert 'pr_auc' in r


class TestSaveLoadModel:
    """Tests for save_model and load_model functions."""

    def test_save_and_load_model(self, tmp_path):
        from lightgbm import LGBMClassifier
        model = LGBMClassifier(n_estimators=10, random_state=42, verbosity=-1)
        X_train = pd.DataFrame({'f1': np.random.rand(100), 'f2': np.random.rand(100)})
        y_train = pd.Series(np.random.binomial(1, 0.1, 100))
        model.fit(X_train, y_train)

        model_path = tmp_path / 'model.joblib'
        metadata = {'dataset': 'test', 'version': '1.0'}
        save_model(model, model_path, metadata)

        loaded_model, loaded_meta = load_model(model_path)

        assert loaded_model is not None
        assert loaded_meta['dataset'] == 'test'
        assert loaded_meta['version'] == '1.0'

        # Test predictions match
        X_test = pd.DataFrame({'f1': np.random.rand(10), 'f2': np.random.rand(10)})
        pred1 = model.predict_proba(X_test)[:, 1]
        pred2 = loaded_model.predict_proba(X_test)[:, 1]
        np.testing.assert_array_almost_equal(pred1, pred2)

    def test_load_model_without_metadata(self, tmp_path):
        from lightgbm import LGBMClassifier
        model = LGBMClassifier(n_estimators=10, random_state=42, verbosity=-1)
        X_train = pd.DataFrame({'f1': np.random.rand(100), 'f2': np.random.rand(100)})
        y_train = pd.Series(np.random.binomial(1, 0.1, 100))
        model.fit(X_train, y_train)

        model_path = tmp_path / 'model_no_meta.joblib'
        save_model(model, model_path)

        loaded_model, loaded_meta = load_model(model_path)

        assert loaded_model is not None
        assert loaded_meta is None


class TestTrainAllBaselines:
    """Tests for train_all_baselines function."""

    def test_train_all_baselines(self):
        np.random.seed(42)
        X_train = pd.DataFrame({'f1': np.random.rand(200), 'f2': np.random.rand(200), 'TransactionDT': np.arange(200) * 86400})
        y_train = pd.Series(np.random.binomial(1, 0.1, 200))
        X_val = pd.DataFrame({'f1': np.random.rand(50), 'f2': np.random.rand(50), 'TransactionDT': np.arange(50) * 86400})
        y_val = pd.Series(np.random.binomial(1, 0.1, 50))

        results = train_all_baselines(X_train, y_train, X_val, y_val)

        assert isinstance(results, dict)
        for model_name in MODEL_CONFIGS.keys():
            assert model_name in results
            assert 'model' in results[model_name]
            assert 'val_metrics' in results[model_name]
            assert 'pr_auc' in results[model_name]['val_metrics']


class TestModelConfigs:
    """Tests for MODEL_CONFIGS and MODEL_PARAM_GRIDS."""

    def test_all_models_have_configs(self):
        expected_models = ['logistic_regression', 'random_forest', 'xgboost', 'lightgbm']
        for model in expected_models:
            assert model in MODEL_CONFIGS
            assert model in MODEL_PARAM_GRIDS
            assert 'class' in MODEL_CONFIGS[model]
            assert 'params' in MODEL_CONFIGS[model]

    def test_param_grids_not_empty(self):
        for model, grid in MODEL_PARAM_GRIDS.items():
            assert len(grid) > 0
            for param, values in grid.items():
                assert len(values) > 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])