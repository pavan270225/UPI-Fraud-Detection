"""Unit tests for online_learning module."""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

try:
    from src.online_learning import (
        OnlineModelWrapper,
        OnlineRetrainer,
        create_online_retrainer,
        convert_sklearn_to_river_dict,
        RIVER_AVAILABLE,
        OnlineLearningError,
    )
except ImportError:
    RIVER_AVAILABLE = False


@pytest.mark.skipif(not RIVER_AVAILABLE, reason="River library not installed")
class TestOnlineModelWrapper:
    """Tests for OnlineModelWrapper class."""

    def test_init_logistic_regression(self):
        """Test initialization with logistic regression."""
        wrapper = OnlineModelWrapper(model_type='logistic_regression')
        assert wrapper.model_type == 'logistic_regression'
        assert wrapper.model is not None
        assert wrapper.preprocessor is not None

    def test_init_adaptive_random_forest(self):
        """Test initialization with adaptive random forest."""
        wrapper = OnlineModelWrapper(model_type='adaptive_random_forest')
        assert wrapper.model_type == 'adaptive_random_forest'
        assert wrapper.model is not None

    def test_init_hoeffding_tree(self):
        """Test initialization with hoeffding tree."""
        wrapper = OnlineModelWrapper(model_type='hoeffding_tree')
        assert wrapper.model_type == 'hoeffding_tree'
        assert wrapper.model is not None

    def test_init_invalid_model(self):
        """Test initialization with invalid model type."""
        with pytest.raises(OnlineLearningError, match="Unknown model type"):
            OnlineModelWrapper(model_type='invalid_model')

    def test_learn_one(self):
        """Test incremental learning with one sample."""
        wrapper = OnlineModelWrapper(model_type='logistic_regression')
        x = {'f1': 1.0, 'f2': 2.0}
        y = 1

        wrapper.learn_one(x, y)
        assert wrapper.n_samples_seen == 1

    def test_learn_batch(self):
        """Test incremental learning with batch."""
        wrapper = OnlineModelWrapper(model_type='logistic_regression')

        X = pd.DataFrame({'f1': [1.0, 2.0, 3.0], 'f2': [4.0, 5.0, 6.0]})
        y = pd.Series([0, 1, 0])

        wrapper.learn_batch(X, y)
        assert wrapper.n_samples_seen == 3
        assert wrapper.feature_names == ['f1', 'f2']

    def test_predict_one(self):
        """Test prediction for one sample."""
        wrapper = OnlineModelWrapper(model_type='logistic_regression')

        # Train a bit first
        np.random.seed(42)
        for _ in range(50):
            x = {'f1': np.random.randn(), 'f2': np.random.randn()}
            y = np.random.binomial(1, 0.5)
            wrapper.learn_one(x, y)

        # Predict
        x_test = {'f1': 1.0, 'f2': 2.0}
        pred = wrapper.predict_one(x_test)
        assert pred in [0, 1]

    def test_predict_proba_one(self):
        """Test probability prediction for one sample."""
        wrapper = OnlineModelWrapper(model_type='logistic_regression')

        np.random.seed(42)
        for _ in range(50):
            x = {'f1': np.random.randn(), 'f2': np.random.randn()}
            y = np.random.binomial(1, 0.5)
            wrapper.learn_one(x, y)

        x_test = {'f1': 1.0, 'f2': 2.0}
        proba = wrapper.predict_proba_one(x_test)
        assert isinstance(proba, dict)
        assert 0 in proba
        assert 1 in proba
        assert abs(proba[0] + proba[1] - 1.0) < 1e-6

    def test_predict_proba_batch(self):
        """Test batch probability prediction."""
        wrapper = OnlineModelWrapper(model_type='logistic_regression')

        np.random.seed(42)
        X_train = pd.DataFrame({'f1': np.random.randn(50), 'f2': np.random.randn(50)})
        y_train = pd.Series(np.random.binomial(1, 0.5, 50))
        wrapper.learn_batch(X_train, y_train)

        X_test = pd.DataFrame({'f1': np.random.randn(10), 'f2': np.random.randn(10)})
        probas = wrapper.predict_proba(X_test)
        assert probas.shape == (10,)
        assert (probas >= 0).all() and (probas <= 1).all()

    def test_predict_batch(self):
        """Test batch class prediction."""
        wrapper = OnlineModelWrapper(model_type='logistic_regression')

        np.random.seed(42)
        X_train = pd.DataFrame({'f1': np.random.randn(50), 'f2': np.random.randn(50)})
        y_train = pd.Series(np.random.binomial(1, 0.5, 50))
        wrapper.learn_batch(X_train, y_train)

        X_test = pd.DataFrame({'f1': np.random.randn(10), 'f2': np.random.randn(10)})
        preds = wrapper.predict(X_test, threshold=0.5)
        assert preds.shape == (10,)
        assert set(preds).issubset({0, 1})

    def test_evaluate(self):
        """Test model evaluation."""
        wrapper = OnlineModelWrapper(model_type='logistic_regression')

        np.random.seed(42)
        X_train = pd.DataFrame({'f1': np.random.randn(50), 'f2': np.random.randn(50)})
        y_train = pd.Series(np.random.binomial(1, 0.5, 50))
        wrapper.learn_batch(X_train, y_train)

        X_test = pd.DataFrame({'f1': np.random.randn(30), 'f2': np.random.randn(30)})
        y_test = pd.Series(np.random.binomial(1, 0.5, 30))
        metrics = wrapper.evaluate(X_test, y_test)

        assert 'pr_auc' in metrics
        assert 'roc_auc' in metrics
        assert 0 <= metrics['pr_auc'] <= 1

    def test_get_metrics(self):
        """Test getting online metrics."""
        wrapper = OnlineModelWrapper(model_type='logistic_regression')

        np.random.seed(42)
        for _ in range(50):
            x = {'f1': np.random.randn(), 'f2': np.random.randn()}
            y = np.random.binomial(1, 0.5)
            wrapper.learn_one(x, y)

        metrics = wrapper.get_metrics()
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1' in metrics
        assert 'roc_auc' in metrics
        assert 'pr_auc' in metrics

    def test_class_weight(self):
        """Test class weight handling."""
        wrapper = OnlineModelWrapper(
            model_type='logistic_regression',
            class_weight={0: 1.0, 1: 10.0}
        )
        assert wrapper.class_weight == {0: 1.0, 1: 10.0}

    def test_categorical_features(self):
        """Test categorical feature handling."""
        wrapper = OnlineModelWrapper(
            model_type='logistic_regression',
            categorical_features=['cat1', 'cat2']
        )
        assert wrapper.categorical_features == ['cat1', 'cat2']
        assert wrapper.categorical_encoder is not None

    def test_model_size(self):
        """Test model size estimation."""
        wrapper = OnlineModelWrapper(model_type='logistic_regression')

        np.random.seed(42)
        for _ in range(50):
            x = {'f1': np.random.randn(), 'f2': np.random.randn()}
            y = np.random.binomial(1, 0.5)
            wrapper.learn_one(x, y)

        size_info = wrapper.get_model_size()
        assert 'model_type' in size_info
        assert 'n_samples_seen' in size_info
        assert 'total_estimated_bytes' in size_info
        assert 'total_estimated_mb' in size_info

    def test_set_mode(self):
        """Test switching between online and batch modes."""
        wrapper = OnlineModelWrapper(model_type='logistic_regression')
        assert wrapper.mode == 'online'

        wrapper.set_mode('batch')
        assert wrapper.mode == 'batch'

        wrapper.set_mode('online')
        assert wrapper.mode == 'online'

    def test_invalid_mode(self):
        """Test invalid mode raises error."""
        wrapper = OnlineModelWrapper(model_type='logistic_regression')
        with pytest.raises(OnlineLearningError, match="Invalid mode"):
            wrapper.set_mode('invalid')

    def test_save_load(self, tmp_path):
        """Test model save and load."""
        wrapper = OnlineModelWrapper(model_type='logistic_regression')

        np.random.seed(42)
        for _ in range(50):
            x = {'f1': np.random.randn(), 'f2': np.random.randn()}
            y = np.random.binomial(1, 0.5)
            wrapper.learn_one(x, y)

        model_path = tmp_path / 'online_model.joblib'
        wrapper.save(model_path)

        assert model_path.exists()

        loaded = OnlineModelWrapper.load(model_path)
        assert loaded.model_type == wrapper.model_type
        assert loaded.n_samples_seen == wrapper.n_samples_seen


@pytest.mark.skipif(not RIVER_AVAILABLE, reason="River library not installed")
class TestOnlineRetrainer:
    """Tests for OnlineRetrainer class."""

    def test_init(self):
        """Test online retrainer initialization."""
        from src.drift_river import RiverDriftDetector

        drift_detector = RiverDriftDetector(detectors=['adwin'])
        retrainer = OnlineRetrainer(
            model_type='adaptive_random_forest',
            buffer_size=100,
            eval_interval=50,
            drift_detector=drift_detector,
        )

        assert retrainer.model_type == 'adaptive_random_forest'
        assert retrainer.buffer_size == 100
        assert retrainer.eval_interval == 50
        assert retrainer.drift_detector == drift_detector

    def test_initialize(self):
        """Test retrainer initialization."""
        retrainer = OnlineRetrainer(model_type='logistic_regression')
        retrainer.initialize()
        assert retrainer.model is not None
        assert isinstance(retrainer.model, OnlineModelWrapper)

    def test_partial_fit(self):
        """Test partial fit with one sample."""
        from src.drift_river import RiverDriftDetector
        drift_detector = RiverDriftDetector(detectors=['adwin'])
        retrainer = OnlineRetrainer(
            model_type='logistic_regression',
            drift_detector=drift_detector,
        )
        retrainer.initialize()

        x = {'f1': 1.0, 'f2': 2.0}
        y = 1
        score = 0.8

        result = retrainer.partial_fit(x, y, score=score)

        assert result['samples_processed'] == 1
        assert result['buffer_size'] == 1
        assert 'drift_check' in result

    def test_partial_fit_no_drift_detector(self):
        """Test partial fit without drift detector."""
        retrainer = OnlineRetrainer(model_type='logistic_regression')
        retrainer.initialize()

        x = {'f1': 1.0, 'f2': 2.0}
        y = 1

        result = retrainer.partial_fit(x, y)
        assert 'drift_check' not in result

    def test_evaluate_on_test(self):
        """Test evaluation on test set."""
        retrainer = OnlineRetrainer(model_type='logistic_regression')
        retrainer.initialize()

        np.random.seed(42)
        X_train = pd.DataFrame({'f1': np.random.randn(50), 'f2': np.random.randn(50)})
        y_train = pd.Series(np.random.binomial(1, 0.5, 50))
        retrainer.model.learn_batch(X_train, y_train)

        X_test = pd.DataFrame({'f1': np.random.randn(30), 'f2': np.random.randn(30)})
        y_test = pd.Series(np.random.binomial(1, 0.5, 30))

        metrics = retrainer.evaluate_on_test(X_test, y_test)
        assert 'pr_auc' in metrics
        assert 0 <= metrics['pr_auc'] <= 1

    def test_performance_history(self):
        """Test performance history tracking."""
        retrainer = OnlineRetrainer(model_type='logistic_regression', eval_interval=10)
        retrainer.initialize()

        np.random.seed(42)
        for i in range(25):
            x = {'f1': np.random.randn(), 'f2': np.random.randn()}
            y = np.random.binomial(1, 0.5)
            score = np.random.random()
            retrainer.partial_fit(x, y, score=score)

        history = retrainer.get_performance_history()
        assert len(history) >= 2  # Should have at least 2 evaluations (at 10 and 20)
        assert 'samples' in history.columns
        assert 'pr_auc' in history.columns

    def test_should_retrain_insufficient_samples(self):
        """Test should_retrain with insufficient samples."""
        retrainer = OnlineRetrainer(model_type='logistic_regression')
        retrainer.initialize()

        # Only 10 samples, min_samples=1000
        for _ in range(10):
            x = {'f1': np.random.randn(), 'f2': np.random.randn()}
            y = np.random.binomial(1, 0.5)
            retrainer.partial_fit(x, y)

        should_retrain, reason = retrainer.should_retrain(min_samples=1000)
        assert should_retrain is False
        assert reason == 'insufficient_samples'

    def test_should_retrain_drift_detected(self):
        """Test should_retrain when drift detected."""
        retrainer = OnlineRetrainer(model_type='logistic_regression')
        retrainer.initialize()
        retrainer.n_samples_processed = 2000  # Simulate enough samples

        drift_result = {'adwin': True, 'ddm': False}
        should_retrain, reason = retrainer.should_retrain(drift_result=drift_result, min_samples=1000)
        assert should_retrain is True
        assert reason == 'drift_detected_adwin'

    def test_should_retrain_performance_degradation(self):
        """Test should_retrain when performance degrades."""
        retrainer = OnlineRetrainer(model_type='logistic_regression')
        retrainer.initialize()
        retrainer.n_samples_processed = 2000

        # Simulate performance history with degradation
        retrainer.performance_history = [
            {'samples': 1000, 'pr_auc': 0.8},
            {'samples': 2000, 'pr_auc': 0.7},  # 12.5% degradation
        ]

        should_retrain, reason = retrainer.should_retrain(min_samples=1000)
        assert should_retrain is True
        assert reason == 'performance_degradation'

    def test_get_model(self):
        """Test getting the current model."""
        retrainer = OnlineRetrainer(model_type='logistic_regression')
        retrainer.initialize()

        model = retrainer.get_model()
        assert model is not None
        assert isinstance(model, OnlineModelWrapper)

    def test_set_mode(self):
        """Test switching retrainer mode."""
        retrainer = OnlineRetrainer(model_type='logistic_regression')
        retrainer.initialize()

        assert retrainer.mode == 'online'
        retrainer.set_mode('batch')
        assert retrainer.mode == 'batch'
        assert retrainer.model.mode == 'batch'


@pytest.mark.skipif(not RIVER_AVAILABLE, reason="River library not installed")
class TestCreateOnlineRetrainer:
    """Tests for create_online_retrainer factory function."""

    def test_create_logistic_regression(self):
        """Test creating logistic regression retrainer."""
        retrainer = create_online_retrainer(model_type='logistic_regression')
        assert retrainer.model_type == 'logistic_regression'
        assert retrainer.model_params.get('intercept_lr') == 0.01

    def test_create_adaptive_random_forest(self):
        """Test creating adaptive random forest retrainer."""
        retrainer = create_online_retrainer(model_type='adaptive_random_forest')
        assert retrainer.model_type == 'adaptive_random_forest'
        assert retrainer.model_params.get('n_models') == 10

    def test_create_hoeffding_tree(self):
        """Test creating hoeffding tree retrainer."""
        retrainer = create_online_retrainer(model_type='hoeffding_tree')
        assert retrainer.model_type == 'hoeffding_tree'
        assert retrainer.model_params.get('grace_period') == 200

    def test_create_with_custom_params(self):
        """Test creating retrainer with custom parameters."""
        retrainer = create_online_retrainer(
            model_type='logistic_regression',
            buffer_size=500,
            eval_interval=100,
            custom_param=42,
        )
        assert retrainer.buffer_size == 500
        assert retrainer.eval_interval == 100
        assert retrainer.model_params.get('custom_param') == 42


@pytest.mark.skipif(not RIVER_AVAILABLE, reason="River library not installed")
class TestConvertSklearnToRiverDict:
    """Tests for convert_sklearn_to_river_dict function."""

    def test_convert_series(self):
        """Test converting pandas Series to River dict."""
        row = pd.Series({'f1': 1.0, 'f2': 2.0, 'f3': 3.0})
        result = convert_sklearn_to_river_dict(row)
        assert result == {'f1': 1.0, 'f2': 2.0, 'f3': 3.0}

    def test_convert_with_feature_names(self):
        """Test converting with specific feature names."""
        row = pd.Series({'f1': 1.0, 'f2': 2.0, 'f3': 3.0})
        result = convert_sklearn_to_river_dict(row, feature_names=['f1', 'f2'])
        assert result == {'f1': 1.0, 'f2': 2.0}


if __name__ == '__main__':
    pytest.main([__file__, '-v'])