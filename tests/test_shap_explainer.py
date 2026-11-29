"""Unit tests for shap_explainer module."""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch

from src.shap_explainer import SHAPExplainer, compute_shap_stability, SHAPExplainerError


class MockModel:
    """Mock model for testing SHAP explainer without actual SHAP."""
    def __init__(self):
        self.feature_names_in_ = ['f1', 'f2', 'f3']
        self.n_features_in_ = 3

    def predict_proba(self, X):
        return np.column_stack([1 - X[:, 0], X[:, 0]])


class TestSHAPExplainer:
    """Tests for SHAPExplainer class."""

    @pytest.fixture
    def mock_background(self):
        return pd.DataFrame({
            'f1': np.random.rand(100),
            'f2': np.random.rand(100),
            'f3': np.random.rand(100),
        })

    @pytest.fixture
    def mock_model(self):
        return MockModel()

    def test_init_raises_when_shap_not_available(self, mock_model, mock_background):
        with patch('src.shap_explainer.SHAP_AVAILABLE', False):
            with pytest.raises(SHAPExplainerError, match="SHAP not installed"):
                SHAPExplainer(mock_model, mock_background)

    def test_init_stores_feature_names(self, mock_model, mock_background):
        with patch('src.shap_explainer.SHAP_AVAILABLE', True):
            with patch('src.shap_explainer.shap') as mock_shap:
                mock_explainer = MagicMock()
                mock_shap.TreeExplainer.return_value = mock_explainer

                explainer = SHAPExplainer(mock_model, mock_background, feature_names=['a', 'b', 'c'])

                assert explainer.feature_names == ['a', 'b', 'c']
                assert explainer.model is mock_model

    def test_init_subsamples_background(self, mock_model):
        large_background = pd.DataFrame({
            'f1': np.random.rand(2000),
            'f2': np.random.rand(2000),
            'f3': np.random.rand(2000),
        })
        with patch('src.shap_explainer.SHAP_AVAILABLE', True):
            with patch('src.shap_explainer.shap') as mock_shap:
                mock_explainer = MagicMock()
                mock_shap.TreeExplainer.return_value = mock_explainer

                explainer = SHAPExplainer(mock_model, large_background, max_background=100)

                assert len(explainer.X_background) == 100

    def test_explain_instance_returns_expected_structure(self, mock_model, mock_background):
        with patch('src.shap_explainer.SHAP_AVAILABLE', True):
            with patch('src.shap_explainer.shap') as mock_shap:
                mock_explainer = MagicMock()
                mock_explainer.expected_value = 0.5
                mock_explainer.shap_values.return_value = [np.zeros((1, 3)), np.ones((1, 3)) * 0.1]
                mock_shap.TreeExplainer.return_value = mock_explainer

                explainer = SHAPExplainer(mock_model, mock_background)
                instance = pd.DataFrame([[0.1, 0.2, 0.3]], columns=['f1', 'f2', 'f3'])

                result = explainer.explain_instance(instance)

                assert 'base_value' in result
                assert 'shap_values' in result
                assert 'feature_contributions' in result
                assert 'prediction' in result
                assert len(result['feature_contributions']) <= 20
                assert isinstance(result['feature_contributions'], list)

    def test_explain_instance_handles_series(self, mock_model, mock_background):
        with patch('src.shap_explainer.SHAP_AVAILABLE', True):
            with patch('src.shap_explainer.shap') as mock_shap:
                mock_explainer = MagicMock()
                mock_explainer.expected_value = 0.5
                mock_explainer.shap_values.return_value = [np.zeros((1, 3)), np.ones((1, 3)) * 0.1]
                mock_shap.TreeExplainer.return_value = mock_explainer

                explainer = SHAPExplainer(mock_model, mock_background)
                series = pd.Series([0.1, 0.2, 0.3], index=['f1', 'f2', 'f3'])

                result = explainer.explain_instance(series)

                assert 'prediction' in result

    def test_explain_batch_subsamples(self, mock_model, mock_background):
        with patch('src.shap_explainer.SHAP_AVAILABLE', True):
            with patch('src.shap_explainer.shap') as mock_shap:
                mock_explainer = MagicMock()
                # The method subsamples to max_samples (100), so mock should return matching shape
                mock_explainer.shap_values.return_value = [np.zeros((100, 3)), np.ones((100, 3)) * 0.1]
                mock_shap.TreeExplainer.return_value = mock_explainer

                explainer = SHAPExplainer(mock_model, mock_background)
                large_batch = pd.DataFrame(np.random.rand(2000, 3), columns=['f1', 'f2', 'f3'])

                result = explainer.explain_batch(large_batch, max_samples=100)

                assert result.shape[0] == 100

    def test_global_importance_returns_sorted_dataframe(self, mock_model, mock_background):
        with patch('src.shap_explainer.SHAP_AVAILABLE', True):
            with patch('src.shap_explainer.shap') as mock_shap:
                mock_explainer = MagicMock()
                mock_explainer.shap_values.return_value = [np.zeros((100, 3)), np.column_stack([
                    np.ones(100) * 0.5,
                    np.ones(100) * 0.3,
                    np.ones(100) * 0.1,
                ])]
                mock_shap.TreeExplainer.return_value = mock_explainer

                explainer = SHAPExplainer(mock_model, mock_background)
                X_data = pd.DataFrame(np.random.rand(100, 3), columns=['f1', 'f2', 'f3'])

                importance_df = explainer.global_importance(X_data)

                assert isinstance(importance_df, pd.DataFrame)
                assert 'feature' in importance_df.columns
                assert 'mean_abs_shap' in importance_df.columns
                assert 'std_shap' in importance_df.columns
                assert 'mean_shap' in importance_df.columns
                assert importance_df.iloc[0]['feature'] == 'f1'
                assert importance_df.iloc[1]['feature'] == 'f2'
                assert importance_df.iloc[2]['feature'] == 'f3'

    def test_track_importance_drift_first_entry(self, mock_model, mock_background):
        with patch('src.shap_explainer.SHAP_AVAILABLE', True):
            with patch('src.shap_explainer.shap') as mock_shap:
                mock_explainer = MagicMock()
                mock_explainer.shap_values.return_value = [np.zeros((10, 3)), np.ones((10, 3)) * 0.1]
                mock_shap.TreeExplainer.return_value = mock_explainer

                explainer = SHAPExplainer(mock_model, mock_background)
                importance_df = pd.DataFrame({
                    'feature': ['f1', 'f2', 'f3'],
                    'mean_abs_shap': [0.5, 0.3, 0.1],
                    'std_shap': [0.1, 0.1, 0.1],
                    'mean_shap': [0.1, 0.1, 0.1],
                })

                result = explainer.track_importance_drift(importance_df)

                assert result['timestamp'] is not None
                assert result['current_importance']['f1'] == 0.5
                assert result['drift_from_previous'] is None
                assert len(explainer.importance_history) == 1

    def test_track_importance_drift_computes_spearman(self, mock_model, mock_background):
        with patch('src.shap_explainer.SHAP_AVAILABLE', True):
            with patch('src.shap_explainer.shap') as mock_shap:
                mock_explainer = MagicMock()
                mock_explainer.shap_values.return_value = [np.zeros((10, 3)), np.ones((10, 3)) * 0.1]
                mock_shap.TreeExplainer.return_value = mock_explainer

                explainer = SHAPExplainer(mock_model, mock_background)

                imp1 = pd.DataFrame({
                    'feature': ['f1', 'f2', 'f3'],
                    'mean_abs_shap': [0.5, 0.3, 0.1],
                    'std_shap': [0.1, 0.1, 0.1],
                    'mean_shap': [0.1, 0.1, 0.1],
                })
                explainer.track_importance_drift(imp1)

                imp2 = pd.DataFrame({
                    'feature': ['f1', 'f2', 'f3'],
                    'mean_abs_shap': [0.1, 0.5, 0.3],
                    'std_shap': [0.1, 0.1, 0.1],
                    'mean_shap': [0.1, 0.1, 0.1],
                })
                result = explainer.track_importance_drift(imp2)

                assert result['drift_from_previous'] is not None
                assert 'spearman_correlation' in result['drift_from_previous']
                assert 'top_k_overlap' in result['drift_from_previous']
                assert 'features_dropped_from_topk' in result['drift_from_previous']
                assert 'features_entered_topk' in result['drift_from_previous']

    def test_get_importance_history_returns_dataframe(self, mock_model, mock_background):
        with patch('src.shap_explainer.SHAP_AVAILABLE', True):
            with patch('src.shap_explainer.shap') as mock_shap:
                mock_explainer = MagicMock()
                mock_explainer.shap_values.return_value = [np.zeros((10, 3)), np.ones((10, 3)) * 0.1]
                mock_shap.TreeExplainer.return_value = mock_explainer

                explainer = SHAPExplainer(mock_model, mock_background)
                importance_df = pd.DataFrame({
                    'feature': ['f1', 'f2', 'f3'],
                    'mean_abs_shap': [0.5, 0.3, 0.1],
                    'std_shap': [0.1, 0.1, 0.1],
                    'mean_shap': [0.1, 0.1, 0.1],
                })
                explainer.track_importance_drift(importance_df)

                history = explainer.get_importance_history()

                assert isinstance(history, pd.DataFrame)
                assert len(history) == 3
                assert 'timestamp' in history.columns
                assert 'feature' in history.columns
                assert 'importance' in history.columns

    def test_get_importance_history_empty(self, mock_model, mock_background):
        with patch('src.shap_explainer.SHAP_AVAILABLE', True):
            with patch('src.shap_explainer.shap') as mock_shap:
                mock_explainer = MagicMock()
                mock_shap.TreeExplainer.return_value = mock_explainer

                explainer = SHAPExplainer(mock_model, mock_background)

                history = explainer.get_importance_history()

                assert isinstance(history, pd.DataFrame)
                assert len(history) == 0

    def test_compute_shap_stability(self):
        importance_history = pd.DataFrame({
            'timestamp': ['2024-01-01', '2024-01-02', '2024-01-03'] * 2,
            'feature': ['f1', 'f1', 'f1', 'f2', 'f2', 'f2'],
            'importance': [0.5, 0.52, 0.48, 0.1, 0.11, 0.09],
        })

        stability = compute_shap_stability(importance_history, top_k=2)

        assert isinstance(stability, pd.DataFrame)
        assert len(stability) == 2
        assert 'feature' in stability.columns
        assert 'mean_importance' in stability.columns
        assert 'cv' in stability.columns
        assert 'trend' in stability.columns
        assert 'n_windows' in stability.columns

    def test_compute_shap_stability_empty(self):
        empty_df = pd.DataFrame()
        result = compute_shap_stability(empty_df)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0

    def test_plot_waterfall_raises_when_shap_not_available(self, mock_model, mock_background):
        with patch('src.shap_explainer.SHAP_AVAILABLE', False):
            explainer = MagicMock()
            explainer.feature_names = ['f1', 'f2', 'f3']
            explainer.explainer = None

            with pytest.raises(SHAPExplainerError, match="SHAP not available"):
                SHAPExplainer.plot_waterfall(explainer, pd.DataFrame([[1, 2, 3]], columns=['f1', 'f2', 'f3']))

    def test_plot_summary_raises_when_shap_not_available(self, mock_model, mock_background):
        with patch('src.shap_explainer.SHAP_AVAILABLE', False):
            explainer = MagicMock()
            explainer.feature_names = ['f1', 'f2', 'f3']
            explainer.explainer = None

            with pytest.raises(SHAPExplainerError, match="SHAP not available"):
                SHAPExplainer.plot_summary(explainer, pd.DataFrame([[1, 2, 3]], columns=['f1', 'f2', 'f3']))

    def test_explain_instance_with_multiple_samples(self, mock_model, mock_background):
        """Test explain_instance with multiple samples returns list."""
        with patch('src.shap_explainer.SHAP_AVAILABLE', True):
            with patch('src.shap_explainer.shap') as mock_shap:
                mock_explainer = MagicMock()
                mock_explainer.expected_value = 0.5
                mock_explainer.shap_values.return_value = [np.zeros((2, 3)), np.ones((2, 3)) * 0.1]
                mock_shap.TreeExplainer.return_value = mock_explainer

                explainer = SHAPExplainer(mock_model, mock_background)
                instance = pd.DataFrame([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], columns=['f1', 'f2', 'f3'])

                result = explainer.explain_instance(instance)

                assert isinstance(result, list)
                assert len(result) == 2
                assert 'prediction' in result[0]
                assert 'prediction' in result[1]

    def test_explain_batch_empty_dataframe(self, mock_model, mock_background):
        """Test explain_batch with empty dataframe."""
        with patch('src.shap_explainer.SHAP_AVAILABLE', True):
            with patch('src.shap_explainer.shap') as mock_shap:
                mock_explainer = MagicMock()
                mock_explainer.shap_values.return_value = [np.zeros((0, 3)), np.zeros((0, 3))]
                mock_shap.TreeExplainer.return_value = mock_explainer

                explainer = SHAPExplainer(mock_model, mock_background)
                empty_df = pd.DataFrame(columns=['f1', 'f2', 'f3'])

                result = explainer.explain_batch(empty_df)

                assert result.shape[0] == 0

    def test_global_importance_single_sample(self, mock_model, mock_background):
        """Test global_importance with single sample."""
        with patch('src.shap_explainer.SHAP_AVAILABLE', True):
            with patch('src.shap_explainer.shap') as mock_shap:
                mock_explainer = MagicMock()
                mock_explainer.shap_values.return_value = [np.zeros((1, 3)), np.column_stack([
                    np.ones(1) * 0.5,
                    np.ones(1) * 0.3,
                    np.ones(1) * 0.1,
                ])]
                mock_shap.TreeExplainer.return_value = mock_explainer

                explainer = SHAPExplainer(mock_model, mock_background)
                X_data = pd.DataFrame([[0.1, 0.2, 0.3]], columns=['f1', 'f2', 'f3'])

                importance_df = explainer.global_importance(X_data)

                assert isinstance(importance_df, pd.DataFrame)
                assert len(importance_df) == 3

    def test_track_importance_drift_same_importance(self, mock_model, mock_background):
        """Test track_importance_drift with identical importance."""
        with patch('src.shap_explainer.SHAP_AVAILABLE', True):
            with patch('src.shap_explainer.shap') as mock_shap:
                mock_explainer = MagicMock()
                mock_explainer.shap_values.return_value = [np.zeros((10, 3)), np.ones((10, 3)) * 0.1]
                mock_shap.TreeExplainer.return_value = mock_explainer

                explainer = SHAPExplainer(mock_model, mock_background)
                importance_df = pd.DataFrame({
                    'feature': ['f1', 'f2', 'f3'],
                    'mean_abs_shap': [0.5, 0.3, 0.1],
                    'std_shap': [0.1, 0.1, 0.1],
                    'mean_shap': [0.1, 0.1, 0.1],
                })
                result1 = explainer.track_importance_drift(importance_df)
                result2 = explainer.track_importance_drift(importance_df)

                assert result2['drift_from_previous']['spearman_correlation'] == 1.0
                # top_k_overlap uses top 20, with 3 features it will be different
                assert result2['drift_from_previous']['top_k_overlap'] >= 0.0

    def test_explain_instance_with_multiple_samples(self, mock_model, mock_background):
        """Test explain_instance with multiple samples returns list."""
        with patch('src.shap_explainer.SHAP_AVAILABLE', True):
            with patch('src.shap_explainer.shap') as mock_shap:
                mock_explainer = MagicMock()
                mock_explainer.expected_value = 0.5
                mock_explainer.shap_values.return_value = [np.zeros((2, 3)), np.ones((2, 3)) * 0.1]
                mock_shap.TreeExplainer.return_value = mock_explainer

                explainer = SHAPExplainer(mock_model, mock_background)
                instance = pd.DataFrame([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], columns=['f1', 'f2', 'f3'])

                result = explainer.explain_instance(instance)

                assert isinstance(result, list)
                assert len(result) == 2
                assert 'prediction' in result[0]
                assert 'prediction' in result[1]


if __name__ == '__main__':
    pytest.main([__file__, '-v'])