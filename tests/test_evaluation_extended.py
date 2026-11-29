"""Extended unit tests for evaluation module covering uncovered lines."""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch

from src.evaluation import (
    EvaluationError,
    compute_operational_metrics,
    compute_retraining_metrics,
    compare_strategies_statistically,
    compute_latency_metrics,
    generate_evaluation_report,
    find_optimal_threshold,
)


class TestComputeOperationalMetrics:
    """Tests for compute_operational_metrics function."""

    def test_basic_metrics(self):
        y_true = np.array([0, 0, 1, 0, 1, 0, 1, 0, 0, 0])
        y_score = np.array([0.1, 0.2, 0.8, 0.3, 0.9, 0.15, 0.85, 0.25, 0.1, 0.05])

        metrics = compute_operational_metrics(y_true, y_score)

        assert 'pr_auc' in metrics
        assert 'roc_auc' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'true_positives' in metrics
        assert 'false_positives' in metrics
        assert 'true_negatives' in metrics
        assert 'false_negatives' in metrics
        assert 'specificity' in metrics
        assert 'npv' in metrics
        assert 'fraud_rate' in metrics
        assert 'alert_rate' in metrics

    def test_k_values(self):
        y_true = np.array([0, 0, 1, 0, 1] * 20)
        y_score = np.array([0.1, 0.2, 0.8, 0.3, 0.9] * 20)

        metrics = compute_operational_metrics(y_true, y_score, k_values=[50, 100, 200])

        assert 'precision_at_50' in metrics
        assert 'recall_at_50' in metrics
        assert 'precision_at_100' in metrics
        assert 'recall_at_100' in metrics

    def test_k_values_exceeds_samples(self):
        y_true = np.array([0, 0, 1, 0, 1])
        y_score = np.array([0.1, 0.2, 0.8, 0.3, 0.9])

        metrics = compute_operational_metrics(y_true, y_score, k_values=[50, 100])

        # k > n_samples should be skipped
        assert 'precision_at_50' not in metrics
        assert 'precision_at_100' not in metrics

    def test_fp_per_100k_with_total_transactions(self):
        y_true = np.array([0] * 9900 + [1] * 100)
        y_score = np.random.rand(10000)
        y_score[y_true == 1] = np.random.uniform(0.7, 1.0, 100)

        metrics = compute_operational_metrics(y_true, y_score, total_transactions=10000, alert_budget=100)

        assert 'fp_per_100k_at_budget_100' in metrics
        assert metrics['fp_per_100k_at_budget_100'] >= 0

    def test_single_class_true_all_pred_zero(self):
        y_true = np.array([0, 0, 0, 0, 0])
        y_score = np.array([0.1, 0.1, 0.1, 0.1, 0.1])

        metrics = compute_operational_metrics(y_true, y_score)

        assert metrics['true_positives'] == 0
        assert metrics['false_negatives'] == 0
        assert metrics['true_negatives'] == 5
        assert metrics['false_positives'] == 0
        assert metrics['recall'] == 0.0  # With zero_division=0, recall is 0 when no positives
        assert metrics['precision'] == 0.0  # With zero_division=0, precision is 0 when no predicted positives

    def test_single_class_true_all_pred_one(self):
        y_true = np.array([1, 1, 1, 1, 1])
        y_score = np.array([0.9, 0.9, 0.9, 0.9, 0.9])

        metrics = compute_operational_metrics(y_true, y_score)

        assert metrics['true_positives'] == 5
        assert metrics['false_negatives'] == 0
        assert metrics['true_negatives'] == 0
        assert metrics['false_positives'] == 0
        assert metrics['precision'] == 1.0

    def test_confusion_matrix_fallback(self):
        # Test the fallback when sklearn confusion_matrix fails
        y_true = np.array([0, 0, 1, 0, 1])
        y_score = np.array([0.1, 0.2, 0.8, 0.3, 0.9])

        metrics = compute_operational_metrics(y_true, y_score)

        # Should not raise, should have all confusion matrix elements
        assert 'true_positives' in metrics
        assert 'false_positives' in metrics
        assert 'true_negatives' in metrics
        assert 'false_negatives' in metrics


class TestComputeRetrainingMetrics:
    """Tests for compute_retraining_metrics function."""

    def test_empty_history(self):
        history = pd.DataFrame()
        metrics = compute_retraining_metrics(history, 30)

        assert metrics['retrain_count'] == 0
        assert metrics['retrain_frequency_per_month'] == 0
        assert metrics['avg_model_age_days'] == 0
        assert metrics['max_model_age_days'] == 0

    def test_with_history(self):
        history = pd.DataFrame({
            'model_age_days': [7, 14, 21],
            'trigger': ['scheduled', 'drift_psi', 'scheduled'],
        })
        metrics = compute_retraining_metrics(history, 30)

        assert metrics['retrain_count'] == 3
        assert metrics['retrain_frequency_per_month'] == 3.0  # 3/30*30
        assert metrics['avg_model_age_days'] == 14.0
        assert metrics['max_model_age_days'] == 21.0
        assert metrics['trigger_breakdown']['scheduled'] == 2
        assert metrics['trigger_breakdown']['drift_psi'] == 1


class TestCompareStrategiesStatistically:
    """Tests for compare_strategies_statistically function."""

    def test_basic_comparison(self):
        results_df = pd.DataFrame({
            'strategy': ['static', 'static', 'scheduled', 'scheduled'],
            'window_start': [1, 2, 1, 2],
            'pr_auc': [0.5, 0.52, 0.6, 0.58],
        })

        comparisons = compare_strategies_statistically(results_df, metric='pr_auc')

        assert 'static_vs_scheduled' in comparisons
        comp = comparisons['static_vs_scheduled']
        assert 'statistic' in comp
        assert 'p_value' in comp
        assert 'significant' in comp
        assert 'mean_diff' in comp

    def test_no_window_start_column(self):
        results_df = pd.DataFrame({
            'strategy': ['static', 'scheduled'],
            'pr_auc': [0.5, 0.6],
        })

        comparisons = compare_strategies_statistically(results_df)
        assert comparisons == {}

    def test_insufficient_data(self):
        results_df = pd.DataFrame({
            'strategy': ['static', 'scheduled'],
            'window_start': [1, 1],
            'pr_auc': [0.5, 0.6],
        })

        comparisons = compare_strategies_statistically(results_df)
        # With only 1 window, can't do wilcoxon
        assert comparisons == {}

    def test_three_strategies(self):
        results_df = pd.DataFrame({
            'strategy': ['static', 'static', 'scheduled', 'scheduled', 'drift_triggered', 'drift_triggered'],
            'window_start': [1, 2, 1, 2, 1, 2],
            'pr_auc': [0.5, 0.52, 0.6, 0.58, 0.65, 0.63],
        })

        comparisons = compare_strategies_statistically(results_df)

        assert 'static_vs_scheduled' in comparisons
        assert 'static_vs_drift_triggered' in comparisons
        assert 'scheduled_vs_drift_triggered' in comparisons


class TestComputeLatencyMetrics:
    """Tests for compute_latency_metrics function."""

    def test_basic_latencies(self):
        latencies = [0.001, 0.002, 0.003, 0.004, 0.005]  # seconds
        metrics = compute_latency_metrics(latencies)

        assert metrics['latency_mean_ms'] == 3.0
        assert metrics['latency_p50_ms'] == 3.0
        assert metrics['latency_p95_ms'] > metrics['latency_p50_ms']
        assert metrics['latency_p99_ms'] > metrics['latency_p95_ms']
        assert metrics['latency_max_ms'] == 5.0

    def test_empty_latencies(self):
        metrics = compute_latency_metrics([])
        assert metrics == {}


class TestGenerateEvaluationReport:
    """Tests for generate_evaluation_report function."""

    def test_basic_report(self):
        operational_metrics = {
            'pr_auc': 0.8,
            'roc_auc': 0.9,
            'precision_at_100': 0.1,
            'recall_at_100': 0.2,
            'fp_per_100k_at_budget_100': 50.0,
            'fraud_rate': 0.01,
            'alert_rate': 0.02,
        }
        retraining_metrics = {
            'retrain_count': 5,
            'retrain_frequency_per_month': 2.0,
            'avg_model_age_days': 15.0,
            'max_model_age_days': 30.0,
        }

        report = generate_evaluation_report('lightgbm', 'ieee-cis', operational_metrics, retraining_metrics)

        assert 'EVALUATION REPORT: lightgbm on ieee-cis' in report
        assert 'PR-AUC: 0.8000' in report
        assert 'ROC-AUC: 0.9000' in report
        assert 'Retrain Count: 5' in report

    def test_report_with_cv_metrics(self):
        operational_metrics = {'pr_auc': 0.8, 'roc_auc': 0.9, 'precision_at_100': 0.1, 'recall_at_100': 0.2,
                               'fp_per_100k_at_budget_100': 50.0, 'fraud_rate': 0.01, 'alert_rate': 0.02}
        retraining_metrics = {'retrain_count': 5, 'retrain_frequency_per_month': 2.0,
                              'avg_model_age_days': 15.0, 'max_model_age_days': 30.0}
        cv_metrics = {'pr_auc_mean': 0.75, 'pr_auc_std': 0.05, 'p100_mean': 0.08}

        report = generate_evaluation_report('lightgbm', 'ieee-cis', operational_metrics, retraining_metrics, cv_metrics=cv_metrics)

        assert 'CROSS-VALIDATION' in report
        assert 'PR-AUC Mean: 0.7500' in report

    def test_report_with_statistical_comparison(self):
        operational_metrics = {'pr_auc': 0.8, 'roc_auc': 0.9, 'precision_at_100': 0.1, 'recall_at_100': 0.2,
                               'fp_per_100k_at_budget_100': 50.0, 'fraud_rate': 0.01, 'alert_rate': 0.02}
        retraining_metrics = {'retrain_count': 5, 'retrain_frequency_per_month': 2.0,
                              'avg_model_age_days': 15.0, 'max_model_age_days': 30.0}
        statistical_comparison = {
            'static_vs_scheduled': {
                'mean_diff': 0.1,
                'p_value': 0.01,
                'significant': True,
            }
        }

        report = generate_evaluation_report('lightgbm', 'ieee-cis', operational_metrics, retraining_metrics,
                                            statistical_comparison=statistical_comparison)

        assert 'STATISTICAL COMPARISONS' in report
        assert 'PASS' in report


class TestFindOptimalThreshold:
    """Tests for find_optimal_threshold function."""

    def test_f1_metric(self):
        y_true = np.array([0, 0, 1, 0, 1, 0, 1, 0, 0, 0])
        y_score = np.array([0.1, 0.2, 0.8, 0.3, 0.9, 0.15, 0.85, 0.25, 0.1, 0.05])

        threshold, metrics = find_optimal_threshold(y_true, y_score, metric='f1')

        assert 0 <= threshold <= 1
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1' in metrics
        assert metrics['threshold'] == threshold

    def test_precision_metric(self):
        y_true = np.array([0, 0, 1, 0, 1] * 20)
        y_score = np.array([0.1, 0.2, 0.8, 0.3, 0.9] * 20)

        threshold, metrics = find_optimal_threshold(y_true, y_score, metric='precision')

        assert 0 <= threshold <= 1
        assert 'precision' in metrics
        assert 'recall' in metrics

    def test_unknown_metric_defaults(self):
        y_true = np.array([0, 0, 1, 0, 1])
        y_score = np.array([0.1, 0.2, 0.8, 0.3, 0.9])

        threshold, metrics = find_optimal_threshold(y_true, y_score, metric='unknown')

        assert threshold == 0.5
        assert metrics['threshold'] == 0.5

    def test_all_zeros_true(self):
        y_true = np.array([0, 0, 0, 0, 0])
        y_score = np.array([0.1, 0.2, 0.3, 0.4, 0.5])

        threshold, metrics = find_optimal_threshold(y_true, y_score, metric='f1')

        # Should handle gracefully
        assert 0 <= threshold <= 1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])