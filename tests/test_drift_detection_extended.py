"""Extended unit tests for drift_detection module covering uncovered lines."""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from src.drift_detection import (
    DriftDetectionError,
    population_stability_index,
    kolmogorov_smirnov_test,
    psi_on_dataframe,
    DriftMonitor,
    detect_drift_rolling,
    alert_key,
    summarize_drift_alerts,
    generate_drift_report,
    should_retrain_from_drift,
)


class TestPopulationStabilityIndex:
    """Tests for population_stability_index function."""

    def test_basic_psi(self):
        ref = np.random.normal(0, 1, 1000)
        cur = np.random.normal(0.3, 1.2, 1000)

        psi, details = population_stability_index(ref, cur)

        assert isinstance(psi, float)
        assert not np.isnan(psi)
        assert 'bins' in details
        assert 'bin_edges' in details
        assert 'ref_props' in details
        assert 'cur_props' in details
        assert 'psi_per_bin' in details

    def test_psi_identical_distributions(self):
        np.random.seed(42)
        ref = np.random.normal(0, 1, 1000)
        cur = ref.copy()

        psi, details = population_stability_index(ref, cur)

        assert psi < 0.1  # Should be very small for identical distributions

    def test_psi_empty_arrays(self):
        ref = np.array([])
        cur = np.array([1, 2, 3])

        psi, details = population_stability_index(ref, cur)

        assert np.isnan(psi)
        assert 'error' in details

    def test_psi_with_nan_inf(self):
        ref = np.array([1, 2, 3, np.nan, np.inf, -np.inf, 4, 5])
        cur = np.array([1, 2, 3, 4, 5, 6, 7, 8])

        psi, details = population_stability_index(ref, cur)

        assert not np.isnan(psi)
        assert isinstance(psi, float)

    def test_psi_quantile_binning(self):
        ref = np.random.exponential(1, 1000)
        cur = np.random.exponential(1.5, 1000)

        psi, details = population_stability_index(ref, cur, bins=10, bin_method='quantile')

        assert not np.isnan(psi)
        assert details['bins'] <= 10

    def test_psi_uniform_binning(self):
        ref = np.random.uniform(0, 10, 1000)
        cur = np.random.uniform(2, 12, 1000)

        psi, details = population_stability_index(ref, cur, bins=10, bin_method='uniform')

        assert not np.isnan(psi)

    def test_psi_insufficient_unique_values(self):
        ref = np.array([1.0] * 1000)
        cur = np.array([1.0] * 1000)

        psi, details = population_stability_index(ref, cur, bin_method='quantile')

        assert np.isnan(psi)
        assert 'error' in details


class TestKolmogorovSmirnovTest:
    """Tests for kolmogorov_smirnov_test function."""

    def test_basic_ks(self):
        ref = np.random.normal(0, 1, 1000)
        cur = np.random.normal(0.3, 1.2, 1000)

        ks_stat, p_value, details = kolmogorov_smirnov_test(ref, cur)

        assert isinstance(ks_stat, float)
        assert isinstance(p_value, float)
        assert 0 <= ks_stat <= 1
        assert 0 <= p_value <= 1
        assert 'ref_size' in details
        assert 'cur_size' in details
        assert 'ref_mean' in details
        assert 'cur_mean' in details

    def test_ks_identical_distributions(self):
        np.random.seed(42)
        ref = np.random.normal(0, 1, 1000)
        cur = ref.copy()

        ks_stat, p_value, details = kolmogorov_smirnov_test(ref, cur)

        assert ks_stat < 0.05  # Should be small
        assert p_value > 0.05  # Should not reject null

    def test_ks_empty_arrays(self):
        ks_stat, p_value, details = kolmogorov_smirnov_test(np.array([]), np.array([1, 2, 3]))

        assert np.isnan(ks_stat)
        assert np.isnan(p_value)
        assert 'error' in details

    def test_ks_with_nan_inf(self):
        ref = np.array([1, 2, 3, np.nan, np.inf, 4, 5])
        cur = np.array([1, 2, 3, 4, 5, 6, 7])

        ks_stat, p_value, details = kolmogorov_smirnov_test(ref, cur)

        assert not np.isnan(ks_stat)
        assert not np.isnan(p_value)


class TestPsiOnDataframe:
    """Tests for psi_on_dataframe function."""

    def test_basic_psi_dataframe(self):
        ref_df = pd.DataFrame({
            'f1': np.random.normal(0, 1, 100),
            'f2': np.random.exponential(1, 100),
            'f3': np.random.uniform(0, 10, 100),
        })
        cur_df = pd.DataFrame({
            'f1': np.random.normal(0.2, 1.1, 100),
            'f2': np.random.exponential(1.2, 100),
            'f3': np.random.uniform(1, 11, 100),
        })

        results = psi_on_dataframe(ref_df, cur_df, columns=['f1', 'f2'])

        assert 'f1' in results
        assert 'f2' in results
        assert 'f3' not in results
        for col in ['f1', 'f2']:
            assert 'psi' in results[col]
            assert 'details' in results[col]
            assert 'alert' in results[col]

    def test_psi_dataframe_auto_columns(self):
        ref_df = pd.DataFrame({
            'f1': np.random.normal(0, 1, 100),
            'f2': np.random.exponential(1, 100),
            'cat': ['a', 'b'] * 50,
        })
        cur_df = pd.DataFrame({
            'f1': np.random.normal(0.2, 1.1, 100),
            'f2': np.random.exponential(1.2, 100),
            'cat': ['a', 'b'] * 50,
        })

        results = psi_on_dataframe(ref_df, cur_df)

        assert 'f1' in results
        assert 'f2' in results
        assert 'cat' not in results  # Non-numeric excluded

    def test_psi_dataframe_missing_column(self):
        ref_df = pd.DataFrame({'f1': [1, 2, 3]})
        cur_df = pd.DataFrame({'f2': [1, 2, 3]})

        results = psi_on_dataframe(ref_df, cur_df, columns=['f1'])

        assert 'error' in results['f1']

    def test_psi_dataframe_exception_handling(self):
        ref_df = pd.DataFrame({'f1': [1, 2, 3]})
        cur_df = pd.DataFrame({'f1': [1, 2, 3]})

        with patch('src.drift_detection.population_stability_index', side_effect=Exception("Test error")):
            results = psi_on_dataframe(ref_df, cur_df, columns=['f1'])

        assert 'error' in results['f1']


class TestDriftMonitor:
    """Tests for DriftMonitor class."""

    def test_init(self):
        monitor = DriftMonitor(psi_threshold=0.1, ks_threshold=0.01, bins=5, bin_method='uniform')
        assert monitor.psi_threshold == 0.1
        assert monitor.ks_threshold == 0.01
        assert monitor.bins == 5
        assert monitor.bin_method == 'uniform'
        assert monitor.fitted is False

    def test_fit(self):
        monitor = DriftMonitor()
        ref_data = pd.DataFrame({'f1': [1, 2, 3], 'f2': [4, 5, 6]})

        result = monitor.fit(ref_data, ['f1', 'f2'], score_col='score')

        assert result is monitor
        assert monitor.fitted is True
        assert monitor.feature_cols == ['f1', 'f2']
        assert monitor.score_col == 'score'
        assert len(monitor.reference_data) == 3

    def test_check_not_fitted(self):
        monitor = DriftMonitor()
        cur_data = pd.DataFrame({'f1': [1, 2, 3]})

        with pytest.raises(DriftDetectionError, match="not fitted"):
            monitor.check(cur_data)

    def test_check_feature_drift(self):
        monitor = DriftMonitor(psi_threshold=0.1)
        ref_data = pd.DataFrame({'f1': np.random.normal(0, 1, 100), 'f2': np.random.normal(0, 1, 100)})
        monitor.fit(ref_data, ['f1', 'f2'])

        cur_data = pd.DataFrame({'f1': np.random.normal(0.5, 1.5, 100), 'f2': np.random.normal(0, 1, 100)})
        result = monitor.check(cur_data, timestamp='2024-01-01')

        assert 'timestamp' in result
        assert 'features' in result
        assert 'f1' in result['features']
        assert 'f2' in result['features']
        assert 'alerts' in result
        for col in ['f1', 'f2']:
            assert 'psi' in result['features'][col]
            assert 'threshold' in result['features'][col]
            assert 'alert' in result['features'][col]

    def test_check_score_drift(self):
        monitor = DriftMonitor(psi_threshold=0.2, ks_threshold=0.05)
        ref_data = pd.DataFrame({'f1': np.random.normal(0, 1, 100), 'score': np.random.rand(100)})
        monitor.fit(ref_data, ['f1'], score_col='score')

        cur_data = pd.DataFrame({'f1': np.random.normal(0, 1, 100), 'score': np.random.rand(100) + 0.3})
        result = monitor.check(cur_data, timestamp='2024-01-01')

        assert 'score' in result
        assert 'psi' in result['score']
        assert 'ks' in result['score']
        assert 'alert' in result['score']

    def test_check_score_drift_no_score_col(self):
        monitor = DriftMonitor()
        ref_data = pd.DataFrame({'f1': [1, 2, 3]})
        monitor.fit(ref_data, ['f1'])

        cur_data = pd.DataFrame({'f1': [1, 2, 3]})
        result = monitor.check(cur_data)

        assert result['score'] == {}

    def test_get_alerts_log_empty(self):
        monitor = DriftMonitor()
        df = monitor.get_alerts_log()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0
        assert list(df.columns) == ['type', 'column', 'metric', 'value', 'threshold', 'timestamp']

    def test_get_alerts_log_with_data(self):
        monitor = DriftMonitor()
        # Use append since alerts_log is now a deque
        monitor.alerts_log.append({
            'type': 'feature_drift', 'column': 'f1', 'metric': 'PSI', 'value': 0.3, 'threshold': 0.2, 'timestamp': '2024-01-01'
        })
        df = monitor.get_alerts_log()
        assert len(df) == 1
        assert df.iloc[0]['column'] == 'f1'

    def test_save_alerts(self, tmp_path):
        monitor = DriftMonitor()
        monitor.alerts_log.append({
            'type': 'feature_drift', 'column': 'f1', 'metric': 'PSI', 'value': 0.3, 'threshold': 0.2, 'timestamp': '2024-01-01'
        })
        monitor.save_alerts(tmp_path / 'alerts.csv')
        assert (tmp_path / 'alerts.csv').exists()

    def test_save_config(self, tmp_path):
        monitor = DriftMonitor(psi_threshold=0.15, ks_threshold=0.03)
        monitor.fit(pd.DataFrame({'f1': [1, 2, 3]}), ['f1'], score_col='score')
        monitor.save_config(tmp_path / 'config.json')
        assert (tmp_path / 'config.json').exists()


class TestDetectDriftRolling:
    """Tests for detect_drift_rolling function."""

    def test_basic_rolling(self):
        data = pd.DataFrame({
            'time': np.arange(30) * 86400,
            'f1': np.random.rand(30),
            'f2': np.random.rand(30),
        })

        result = detect_drift_rolling(data, ['f1', 'f2'], 'time', window_size=7, step_size=1, psi_threshold=0.2)

        assert isinstance(result, pd.DataFrame)
        # With 30 days and window_size=7, step=1, should have some windows
        if len(result) > 0:
            assert 'window_start' in result.columns
            assert 'window_end' in result.columns

    def test_rolling_with_score_col(self):
        data = pd.DataFrame({
            'time': np.arange(30) * 86400,
            'f1': np.random.rand(30),
            'score': np.random.rand(30),
        })

        result = detect_drift_rolling(data, ['f1'], 'time', window_size=7, step_size=1, score_col='score')

        assert isinstance(result, pd.DataFrame)

    def test_rolling_short_data(self):
        data = pd.DataFrame({
            'time': [1, 2, 3],
            'f1': [0.1, 0.2, 0.3],
        })

        result = detect_drift_rolling(data, ['f1'], 'time', window_size=7, step_size=1)

        assert isinstance(result, pd.DataFrame)


class TestAlertKey:
    """Tests for alert_key function."""

    def test_basic_alert_key(self):
        alert = {'type': 'feature_drift', 'column': 'f1', 'metric': 'PSI', 'value': 0.23456}
        key = alert_key(alert)
        assert key == 'feature_drift|f1|PSI|0.2346'

    def test_alert_key_missing_fields(self):
        alert = {}
        key = alert_key(alert)
        assert key == '|||0.0000'

    def test_alert_key_invalid_value(self):
        alert = {'type': 'test', 'column': 'col', 'metric': 'MET', 'value': 'invalid'}
        key = alert_key(alert)
        assert key == 'test|col|MET|0.0000'


class TestSummarizeDriftAlerts:
    """Tests for summarize_drift_alerts function."""

    def test_empty_results(self):
        summary = summarize_drift_alerts([])
        assert summary['total_alerts'] == 0
        assert summary['feature_drift_alerts'] == 0
        assert summary['score_drift_alerts'] == 0
        assert summary['most_alerted_features'] == {}
        assert summary['alert_types'] == {}

    def test_with_alerts(self):
        drift_results = [
            {'alerts': [
                {'type': 'feature_drift', 'column': 'f1', 'metric': 'PSI', 'value': 0.3},
                {'type': 'feature_drift', 'column': 'f1', 'metric': 'PSI', 'value': 0.4},
                {'type': 'score_drift_psi', 'column': 'score', 'metric': 'PSI', 'value': 0.25},
            ]},
            {'alerts': [
                {'type': 'feature_drift', 'column': 'f2', 'metric': 'PSI', 'value': 0.25},
            ]},
        ]

        summary = summarize_drift_alerts(drift_results)

        assert summary['total_alerts'] == 4
        assert summary['feature_drift_alerts'] == 3
        assert summary['score_drift_alerts'] == 1
        assert summary['most_alerted_features']['f1'] == 2
        assert summary['most_alerted_features']['f2'] == 1
        assert summary['alert_types']['feature_drift'] == 3
        assert summary['alert_types']['score_drift_psi'] == 1

    def test_non_dict_results(self):
        drift_results = ['not a dict', {'alerts': [{'type': 'feature_drift', 'column': 'f1'}]}]
        summary = summarize_drift_alerts(drift_results)
        assert summary['total_alerts'] == 1


class TestGenerateDriftReport:
    """Tests for generate_drift_report function."""

    def test_basic_report(self):
        drift_results = [
            {'alerts': [
                {'type': 'feature_drift', 'column': 'f1', 'metric': 'PSI', 'value': 0.3},
            ]},
        ]
        report = generate_drift_report(drift_results, 'test_dataset')

        assert 'DRIFT MONITORING REPORT: test_dataset' in report
        assert 'Total alerts: 1' in report
        assert 'Feature drift alerts: 1' in report
        assert 'f1: 1 alert(s)' in report

    def test_empty_report(self):
        report = generate_drift_report([], 'test_dataset')
        assert 'Total alerts: 0' in report


class TestShouldRetrainFromDrift:
    """Tests for should_retrain_from_drift function."""

    def test_no_drift_result(self):
        should, reason = should_retrain_from_drift(None)
        assert should is False
        assert reason == 'no_drift_result'

    def test_empty_drift_result(self):
        should, reason = should_retrain_from_drift({})
        assert should is False
        assert reason == 'no_drift_result'

    def test_no_alerts(self):
        should, reason = should_retrain_from_drift({'alerts': []})
        assert should is False
        assert reason == 'no_drift_trigger'

    def test_psi_trigger(self):
        drift_result = {'alerts': [{'metric': 'PSI', 'value': 0.3, 'threshold': 0.2}]}
        should, reason = should_retrain_from_drift(drift_result, psi_threshold=0.2)
        assert should is True
        assert 'drift_psi' in reason

    def test_ks_trigger(self):
        drift_result = {'alerts': [{'metric': 'KS', 'value': 0.1, 'threshold': 0.05}]}
        should, reason = should_retrain_from_drift(drift_result, ks_threshold=0.05)
        assert should is True
        assert 'drift_ks' in reason

    def test_below_threshold(self):
        drift_result = {'alerts': [{'metric': 'PSI', 'value': 0.1, 'threshold': 0.2}]}
        should, reason = should_retrain_from_drift(drift_result, psi_threshold=0.2)
        assert should is False
        assert reason == 'no_drift_trigger'


if __name__ == '__main__':
    pytest.main([__file__, '-v'])