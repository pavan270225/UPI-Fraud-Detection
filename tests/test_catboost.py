"""Unit tests for CatBoost model integration."""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

try:
    from catboost import CatBoostClassifier
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False


@pytest.mark.skipif(not CATBOOST_AVAILABLE, reason="CatBoost not installed")
class TestCatBoostModel:
    """Tests for CatBoost model in MODEL_CONFIGS."""

    def test_catboost_in_model_configs(self):
        """Test CatBoost is available in MODEL_CONFIGS."""
        from src.models import MODEL_CONFIGS
        assert 'catboost' in MODEL_CONFIGS
        assert MODEL_CONFIGS['catboost']['class'] == CatBoostClassifier

    def test_catboost_params(self):
        """Test CatBoost has expected default parameters."""
        from src.models import MODEL_CONFIGS
        params = MODEL_CONFIGS['catboost']['params']
        assert params['iterations'] == 300
        assert params['depth'] == 6
        assert params['learning_rate'] == 0.05
        assert params['loss_function'] == 'Logloss'
        assert params['eval_metric'] == 'AUC'
        assert params['random_seed'] == 42
        assert params['verbose'] is False
        assert params['thread_count'] == -1
        assert params['allow_writing_files'] is False

    def test_catboost_param_grid(self):
        """Test CatBoost hyperparameter grid exists."""
        from src.models import MODEL_PARAM_GRIDS
        assert 'catboost' in MODEL_PARAM_GRIDS
        grid = MODEL_PARAM_GRIDS['catboost']
        assert 'iterations' in grid
        assert 'depth' in grid
        assert 'learning_rate' in grid
        assert 'l2_leaf_reg' in grid
        assert 'border_count' in grid

    def test_get_model_catboost(self):
        """Test get_model returns CatBoost instance."""
        from src.models import get_model
        model = get_model('catboost', {})
        assert isinstance(model, CatBoostClassifier)

    def test_train_catboost(self):
        """Test CatBoost training on synthetic data."""
        from src.models import get_model, train_model
        from src.data_prep import handle_class_imbalance

        np.random.seed(42)
        n_samples = 200
        X_train = pd.DataFrame({
            'f1': np.random.randn(n_samples),
            'f2': np.random.randn(n_samples),
            'f3': np.random.randn(n_samples),
        })
        y_train = pd.Series(np.random.binomial(1, 0.1, n_samples))
        X_val = pd.DataFrame({
            'f1': np.random.randn(50),
            'f2': np.random.randn(50),
            'f3': np.random.randn(50),
        })
        y_val = pd.Series(np.random.binomial(1, 0.1, 50))

        class_weight_params = handle_class_imbalance(X_train, y_train, method='class_weight')
        model = get_model('catboost', class_weight_params)
        model = train_model(model, X_train, y_train, X_val, y_val)

        # Test prediction
        proba = model.predict_proba(X_val)[:, 1]
        assert len(proba) == 50
        assert (proba >= 0).all() and (proba <= 1).all()

    def test_evaluate_catboost(self):
        """Test CatBoost evaluation."""
        from src.models import get_model, train_model, evaluate_model
        from src.data_prep import handle_class_imbalance

        np.random.seed(42)
        n_samples = 200
        X_train = pd.DataFrame({
            'f1': np.random.randn(n_samples),
            'f2': np.random.randn(n_samples),
        })
        y_train = pd.Series(np.random.binomial(1, 0.1, n_samples))
        X_val = pd.DataFrame({
            'f1': np.random.randn(50),
            'f2': np.random.randn(50),
        })
        y_val = pd.Series(np.random.binomial(1, 0.1, 50))

        class_weight_params = handle_class_imbalance(X_train, y_train, method='class_weight')
        model = get_model('catboost', class_weight_params)
        model = train_model(model, X_train, y_train, X_val, y_val)

        metrics = evaluate_model(model, X_val, y_val)
        assert 'pr_auc' in metrics
        assert 'roc_auc' in metrics
        assert 0 <= metrics['pr_auc'] <= 1
        assert 0 <= metrics['roc_auc'] <= 1


@pytest.mark.skipif(not CATBOOST_AVAILABLE, reason="CatBoost not installed")
class TestCatBoostIntegration:
    """Integration tests for CatBoost in pipeline."""

    @pytest.fixture
    def synthetic_data(self):
        """Create synthetic data for testing."""
        np.random.seed(42)
        n = 500
        df = pd.DataFrame({
            'TransactionDT': np.arange(n) * 86400,
            'isFraud': np.random.binomial(1, 0.05, n),
            'TransactionAmt': np.random.lognormal(4, 1, n),
            'card1': np.random.randint(1000, 10000, n),
            'card2': np.random.randint(100, 1000, n),
        })
        return df

    def test_pipeline_train_catboost(self, synthetic_data, tmp_path):
        """Test pipeline train stage with CatBoost."""
        from src.pipeline import stage_train
        from src.data_prep import time_ordered_split, prepare_features_target, handle_class_imbalance

        # Mock the data loading
        from src import pipeline as pipeline_module
        original_load = pipeline_module.load_dataset

        def mock_load_dataset(dataset):
            return synthetic_data, 'TransactionDT', 'isFraud'

        pipeline_module.load_dataset = mock_load_dataset
        try:
            with patch('src.pipeline.MODELS_DIR', tmp_path / 'models'), \
                 patch('src.pipeline.REPORTS_DIR', tmp_path / 'reports'):
                result = stage_train('ieee-cis', model_name='catboost', quiet=True)

            assert 'catboost' in result['models']
            assert 'val_metrics' in result['models']['catboost']
            assert 'test_metrics' in result['models']['catboost']
        finally:
            pipeline_module.load_dataset = original_load


if __name__ == '__main__':
    pytest.main([__file__, '-v'])