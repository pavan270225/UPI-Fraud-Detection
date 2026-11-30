"""Extended unit tests for pipeline module covering uncovered lines."""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock, mock_open
import tempfile
import json

from src.pipeline import (
    PipelineError,
    ensure_dirs,
    load_config,
    load_dataset,
    split_data,
    stage_train,
    stage_evaluate,
    stage_drift,
    stage_shap,
    stage_retrain,
    build_arg_parser,
    main,
    DATASET_SPECS,
    PROJECT_ROOT,
    MODELS_DIR,
    REPORTS_DIR,
)
from src.data_prep import DataQualityError


class TestEnsureDirs:
    """Tests for ensure_dirs function."""

    def test_ensure_dirs_creates_directories(self, tmp_path):
        # We'll test by mocking the actual paths
        with patch('src.pipeline.MODELS_DIR', tmp_path / 'models'), \
             patch('src.pipeline.REPORTS_DIR', tmp_path / 'reports'):
            ensure_dirs()
            assert (tmp_path / 'models').exists()
            assert (tmp_path / 'reports').exists()


class TestLoadConfig:
    """Tests for load_config function."""

    def test_load_config_no_file(self, tmp_path):
        config = load_config(tmp_path / 'nonexistent.yaml')
        assert config == {}

    def test_load_config_existing_file(self, tmp_path):
        config_path = tmp_path / 'config.yaml'
        config_path.write_text("dataset: ieee-cis\nquiet: true\n")
        config = load_config(config_path)
        assert config['dataset'] == 'ieee-cis'
        assert config['quiet'] is True


class TestLoadDataset:
    """Tests for load_dataset function."""

    def test_load_dataset_unknown(self):
        with pytest.raises(PipelineError, match="Unknown dataset"):
            load_dataset('unknown_dataset')

    @patch('src.pipeline.DATASET_SPECS', {
        'test-dataset': {
            'loader': lambda x: pd.DataFrame({'TransactionDT': [1, 2], 'isFraud': [0, 1]}),
            'data_dir': '/tmp/test',
            'time_col': 'TransactionDT',
            'target_col': 'isFraud',
        }
    })
    def test_load_dataset_ieee_cis(self):
        df, time_col, target_col = load_dataset('test-dataset')
        assert time_col == 'TransactionDT'
        assert target_col == 'isFraud'
        assert len(df) == 2

    @patch('src.pipeline.DATASET_SPECS', {
        'test-dataset': {
            'loader': lambda x: (_ for _ in ()).throw(FileNotFoundError("Data not found")),
            'data_dir': '/tmp/test',
            'time_col': 'TransactionDT',
            'target_col': 'isFraud',
        }
    })
    def test_load_dataset_ieee_cis_file_not_found(self):
        with pytest.raises(PipelineError, match="Data not found"):
            load_dataset('test-dataset')


class TestSplitData:
    """Tests for split_data function."""

    def test_split_data(self):
        df = pd.DataFrame({
            'time': range(100),
            'isFraud': [0] * 90 + [1] * 10,
        })
        train, val, test = split_data(df, 'time', 0.7, 0.15, 0.15)
        assert len(train) == 70
        assert len(val) == 15
        assert len(test) == 15


class TestStageTrain:
    """Tests for stage_train function."""

    @patch('src.pipeline.load_dataset')
    @patch('src.pipeline.split_data')
    @patch('src.pipeline.prepare_features_target')
    @patch('src.pipeline.handle_class_imbalance')
    @patch('src.pipeline.get_model')
    @patch('src.pipeline.train_model')
    @patch('src.pipeline.evaluate_model')
    @patch('src.pipeline.save_model')
    def test_stage_train_single_model(self, mock_save, mock_eval, mock_train,
                                       mock_get_model, mock_handle, mock_prep,
                                       mock_split, mock_load):
        # Setup mocks
        mock_load.return_value = (pd.DataFrame({'TransactionDT': range(100), 'isFraud': [0]*95 + [1]*5}), 'TransactionDT', 'isFraud')
        mock_split.return_value = (
            pd.DataFrame({'TransactionDT': range(70), 'isFraud': [0]*65 + [1]*5}),
            pd.DataFrame({'TransactionDT': range(15), 'isFraud': [0]*15}),
            pd.DataFrame({'TransactionDT': range(15), 'isFraud': [0]*15}),
        )
        # First call has return_encoders=True, returns (X, y, encoders)
        # Second and third calls also have return_encoders=True but use provided encoders
        mock_prep.side_effect = [
            (pd.DataFrame({'f1': np.random.rand(70), 'f2': np.random.rand(70)}), pd.Series([0]*65 + [1]*5), {}),
            (pd.DataFrame({'f1': np.random.rand(15), 'f2': np.random.rand(15)}), pd.Series([0]*14 + [1]), {}),
            (pd.DataFrame({'f1': np.random.rand(15), 'f2': np.random.rand(15)}), pd.Series([0]*14 + [1]), {}),
        ]
        mock_handle.return_value = {'scale_pos_weight': 10, 'class_weight': 'balanced'}
        mock_model = MagicMock()
        mock_get_model.return_value = mock_model
        mock_train.return_value = mock_model
        mock_eval.side_effect = [
            {'pr_auc': 0.8, 'precision_at_100': 0.1},
            {'pr_auc': 0.75, 'precision_at_100': 0.08},
        ]

        results = stage_train('ieee-cis', model_name='lightgbm', quiet=True)

        assert results['dataset'] == 'ieee-cis'
        assert 'lightgbm' in results['models']
        assert results['models']['lightgbm']['val_metrics']['pr_auc'] == 0.8

    @patch('src.pipeline.load_dataset')
    @patch('src.pipeline.split_data')
    @patch('src.pipeline.prepare_features_target')
    @patch('src.pipeline.handle_class_imbalance')
    @patch('src.pipeline.get_model')
    @patch('src.pipeline.train_model')
    @patch('src.pipeline.evaluate_model')
    @patch('src.pipeline.save_model')
    def test_stage_train_all_models(self, mock_save, mock_eval, mock_train,
                                     mock_get_model, mock_handle, mock_prep,
                                     mock_split, mock_load):
        mock_load.return_value = (pd.DataFrame({'TransactionDT': range(100), 'isFraud': [0]*95 + [1]*5}), 'TransactionDT', 'isFraud')
        mock_split.return_value = (
            pd.DataFrame({'TransactionDT': range(70), 'isFraud': [0]*65 + [1]*5}),
            pd.DataFrame({'TransactionDT': range(15), 'isFraud': [0]*15}),
            pd.DataFrame({'TransactionDT': range(15), 'isFraud': [0]*15}),
        )
        # stage_train calls prepare_features_target with return_encoders=True for first call, returns 3 values
        mock_prep.side_effect = [
            (pd.DataFrame({'f1': np.random.rand(70)}), pd.Series([0]*65 + [1]*5), {}),
            (pd.DataFrame({'f1': np.random.rand(15)}), pd.Series([0]*14 + [1]), {}),
            (pd.DataFrame({'f1': np.random.rand(15)}), pd.Series([0]*14 + [1]), {}),
        ]
        mock_handle.return_value = {'scale_pos_weight': 10}
        mock_model = MagicMock()
        mock_get_model.return_value = mock_model
        mock_train.return_value = mock_model
        mock_eval.return_value = {'pr_auc': 0.8, 'precision_at_100': 0.1}

        results = stage_train('ieee-cis', model_name=None, quiet=True)

        # Check available models from MODEL_CONFIGS (catboost may not be installed)
        from models import MODEL_CONFIGS
        expected_models = list(MODEL_CONFIGS.keys())
        assert len(results['models']) == len(expected_models)
        for name in expected_models:
            assert name in results['models']

    @patch('src.pipeline.load_dataset')
    @patch('src.pipeline.split_data')
    @patch('src.pipeline.prepare_features_target')
    @patch('src.pipeline.handle_class_imbalance')
    @patch('src.pipeline.get_model')
    def test_stage_train_error_handling(self, mock_get_model, mock_handle,
                                         mock_prep, mock_split, mock_load):
        mock_load.return_value = (pd.DataFrame({'TransactionDT': range(100)}), 'TransactionDT', 'isFraud')
        mock_split.return_value = (
            pd.DataFrame({'TransactionDT': range(70)}),
            pd.DataFrame({'TransactionDT': range(15)}),
            pd.DataFrame({'TransactionDT': range(15)}),
        )
        # Uses return_encoders=True, returns (X, y, encoders)
        mock_prep.return_value = (pd.DataFrame({'f1': [1, 2]}), pd.Series([0, 1]), {})
        mock_handle.return_value = {}
        mock_get_model.side_effect = Exception("Model error")

        results = stage_train('ieee-cis', model_name='lightgbm', quiet=True)

        assert 'lightgbm' in results['models']
        assert 'error' in results['models']['lightgbm']


class TestStageEvaluate:
    """Tests for stage_evaluate function."""

    def test_stage_evaluate(self, mocker, tmp_path):
        mock_load_ds = mocker.patch('src.pipeline.load_dataset')
        mock_split = mocker.patch('src.pipeline.split_data')
        mock_prep = mocker.patch('src.pipeline.prepare_features_target')
        mock_load_model = mocker.patch('src.pipeline.load_model')
        mock_threshold = mocker.patch('src.pipeline.find_optimal_threshold')
        mock_report = mocker.patch('src.pipeline.generate_evaluation_report')
        mock_eval = mocker.patch('src.pipeline.evaluate_model')

        # Create a dummy model file
        models_dir = tmp_path / 'models'
        models_dir.mkdir(parents=True, exist_ok=True)
        model_path = models_dir / 'ieee-cis_lightgbm.joblib'
        model_path.write_text('dummy')

        reports_dir = tmp_path / 'reports'
        reports_dir.mkdir(parents=True, exist_ok=True)

        mocker.patch('src.pipeline.MODELS_DIR', models_dir)
        mocker.patch('src.pipeline.REPORTS_DIR', reports_dir)

        mock_load_ds.return_value = (pd.DataFrame({'TransactionDT': range(100), 'isFraud': [0]*95 + [1]*5}), 'TransactionDT', 'isFraud')
        mock_split.return_value = (
            pd.DataFrame({'TransactionDT': range(70)}),
            pd.DataFrame({'TransactionDT': range(15)}),
            pd.DataFrame({'TransactionDT': range(15), 'isFraud': [0]*14 + [1]}),
        )
        mock_prep.return_value = (pd.DataFrame({'f1': np.random.rand(15)}), pd.Series([0]*14 + [1]), None)
        mock_model = MagicMock()
        mock_model.predict_proba.return_value = np.column_stack([np.random.rand(15), np.random.rand(15)])
        mock_load_model.return_value = (mock_model, None)
        mock_eval.return_value = {'pr_auc': 0.8}
        mock_threshold.return_value = (0.5, {'threshold': 0.5, 'f1': 0.6})
        mock_report.return_value = "Report text"

        result = stage_evaluate('ieee-cis', 'lightgbm')

        assert result['dataset'] == 'ieee-cis'
        assert result['model'] == 'lightgbm'
        assert 'test_metrics' in result


class TestStageDrift:
    """Tests for stage_drift function."""

    @patch('src.pipeline.load_dataset')
    @patch('src.pipeline.DriftMonitor')
    def test_stage_drift(self, mock_monitor_class, mock_load):
        mock_load.return_value = (pd.DataFrame({
            'TransactionDT': np.arange(100) * 86400,
            'isFraud': [0]*95 + [1]*5,
            'f1': np.random.rand(100),
            'f2': np.random.rand(100),
        }), 'TransactionDT', 'isFraud')

        mock_monitor = MagicMock()
        mock_monitor_class.return_value = mock_monitor
        mock_monitor.check.return_value = {
            'timestamp': '2024-01-01',
            'features': {'f1': {'psi': 0.1, 'alert': False}},
            'alerts': []
        }

        with patch('src.pipeline.REPORTS_DIR', Path('/tmp/reports')), \
             patch('builtins.open', mock_open()), \
             patch('pathlib.Path.mkdir'):
            result = stage_drift('ieee-cis')

        assert result['dataset'] == 'ieee-cis'
        assert 'drift' in result
        mock_monitor.fit.assert_called_once()


class TestStageShap:
    """Tests for stage_shap function."""

    @patch('src.pipeline.load_dataset')
    @patch('src.pipeline.split_data')
    @patch('src.pipeline.prepare_features_target')
    @patch('src.pipeline.load_model')
    @patch('src.pipeline.SHAPExplainer')
    def test_stage_shap(self, mock_shap_class, mock_load_model, mock_prep,
                         mock_split, mock_load_ds):
        mock_load_ds.return_value = (pd.DataFrame({'TransactionDT': range(100), 'isFraud': [0]*95 + [1]*5}), 'TransactionDT', 'isFraud')
        mock_split.return_value = (
            pd.DataFrame({'TransactionDT': range(80), 'isFraud': [0]*76 + [1]*4}),
            pd.DataFrame(),
            pd.DataFrame({'TransactionDT': range(20), 'isFraud': [0]*19 + [1]}),
        )
        # stage_shap calls prepare_features_target without return_encoders=True, so returns 3 values (X, y, None)
        mock_prep.side_effect = [
            (pd.DataFrame({'f1': np.random.rand(80), 'f2': np.random.rand(80)}), pd.Series([0]*76 + [1]*4), None),
            (pd.DataFrame({'f1': np.random.rand(20), 'f2': np.random.rand(20)}), pd.Series([0]*19 + [1]), None),
        ]
        mock_model = MagicMock()
        mock_model.predict_proba.return_value = np.column_stack([np.random.rand(20), np.random.rand(20)])
        mock_load_model.return_value = (mock_model, None)

        mock_explainer = MagicMock()
        mock_shap_class.return_value = mock_explainer
        mock_explainer.global_importance.return_value = pd.DataFrame({
            'feature': ['f1', 'f2'],
            'mean_abs_shap': [0.5, 0.3],
            'std_shap': [0.1, 0.1],
            'mean_shap': [0.1, 0.1],
        })
        mock_explainer.explain_instance.return_value = {
            'prediction': 0.8,
            'base_value': 0.1,
            'feature_contributions': [('f1', 0.4), ('f2', 0.2)],
        }

        # Mock the model metadata file to return valid JSON
        mock_metadata = {
            'dataset': 'ieee-cis',
            'model': 'lightgbm',
            'feature_names': ['f1', 'f2'],
            'advanced_features': False,
        }
        mock_open_obj = mock_open(read_data=json.dumps(mock_metadata))

        with patch('src.pipeline.MODELS_DIR', Path('/tmp/models')), \
             patch('src.pipeline.REPORTS_DIR', Path('/tmp/reports')), \
             patch('builtins.open', mock_open_obj), \
             patch('pathlib.Path.exists', return_value=True), \
             patch('pathlib.Path.mkdir'):
            result = stage_shap('ieee-cis', 'lightgbm')

        assert result['dataset'] == 'ieee-cis'
        assert result['model'] == 'lightgbm'
        assert 'global_importance' in result


class TestStageRetrain:
    """Tests for stage_retrain function."""

    @patch('src.pipeline.load_dataset')
    @patch('src.pipeline.split_data')
    @patch('src.pipeline.prepare_features_target')
    @patch('src.pipeline.handle_class_imbalance')
    @patch('src.pipeline.get_model')
    @patch('src.pipeline.train_model')
    @patch('src.pipeline.evaluate_model')
    @patch('src.pipeline.DriftMonitor')
    @patch('src.pipeline.save_model')
    def test_stage_retrain_no_drift(self, mock_save, mock_monitor_class,
                                     mock_eval, mock_train, mock_get_model,
                                     mock_handle, mock_prep, mock_split, mock_load):
        mock_load.return_value = (pd.DataFrame({
            'TransactionDT': np.arange(100) * 86400,
            'isFraud': [0]*95 + [1]*5,
            'f1': np.random.rand(100),
        }), 'TransactionDT', 'isFraud')
        mock_split.return_value = (
            pd.DataFrame({'TransactionDT': np.arange(70)*86400, 'isFraud': [0]*65 + [1]*5, 'f1': np.random.rand(70)}),
            pd.DataFrame({'TransactionDT': np.arange(15)*86400, 'isFraud': [0]*14 + [1], 'f1': np.random.rand(15)}),
            pd.DataFrame({'TransactionDT': np.arange(15)*86400, 'isFraud': [0]*14 + [1], 'f1': np.random.rand(15)}),
        )
        # stage_retrain calls prepare_features_target without return_encoders=True, returns 3 values (X, y, None)
        mock_prep.side_effect = [
            (pd.DataFrame({'f1': np.random.rand(70)}), pd.Series([0]*65 + [1]*5), None),
            (pd.DataFrame({'f1': np.random.rand(15)}), pd.Series([0]*14 + [1]), None),
            (pd.DataFrame({'f1': np.random.rand(15)}), pd.Series([0]*14 + [1]), None),
        ]
        mock_handle.return_value = {'scale_pos_weight': 10}
        mock_model = MagicMock()
        mock_get_model.return_value = mock_model
        mock_train.return_value = mock_model
        mock_eval.side_effect = [
            {'pr_auc': 0.8, 'precision_at_100': 0.1},
            {'pr_auc': 0.75, 'precision_at_100': 0.08},
            {'pr_auc': 0.8, 'precision_at_100': 0.1},
            {'pr_auc': 0.75, 'precision_at_100': 0.08},
        ]
        mock_monitor = MagicMock()
        mock_monitor_class.return_value = mock_monitor
        mock_monitor.check.return_value = {'alerts': []}

        with patch('src.pipeline.MODELS_DIR', Path('/tmp/models')), \
             patch('builtins.open', mock_open()), \
             patch('pathlib.Path.mkdir'):
            result = stage_retrain('ieee-cis', quiet=True)

        assert result['retrained'] is False
        assert result['trigger'] is None

    @patch('src.pipeline.load_dataset')
    @patch('src.pipeline.split_data')
    @patch('src.pipeline.prepare_features_target')
    @patch('src.pipeline.handle_class_imbalance')
    @patch('src.pipeline.get_model')
    @patch('src.pipeline.train_model')
    @patch('src.pipeline.evaluate_model')
    @patch('src.pipeline.DriftMonitor')
    @patch('src.pipeline.save_model')
    def test_stage_retrain_with_drift(self, mock_save, mock_monitor_class,
                                       mock_eval, mock_train, mock_get_model,
                                       mock_handle, mock_prep, mock_split, mock_load):
        mock_load.return_value = (pd.DataFrame({
            'TransactionDT': np.arange(100) * 86400,
            'isFraud': [0]*95 + [1]*5,
            'f1': np.random.rand(100),
        }), 'TransactionDT', 'isFraud')
        mock_split.return_value = (
            pd.DataFrame({'TransactionDT': np.arange(70)*86400, 'isFraud': [0]*65 + [1]*5, 'f1': np.random.rand(70)}),
            pd.DataFrame({'TransactionDT': np.arange(15)*86400, 'isFraud': [0]*14 + [1], 'f1': np.random.rand(15)}),
            pd.DataFrame({'TransactionDT': np.arange(15)*86400, 'isFraud': [0]*14 + [1], 'f1': np.random.rand(15)}),
        )
        # stage_retrain calls prepare_features_target without return_encoders=True, returns 3 values (X, y, None)
        mock_prep.side_effect = [
            (pd.DataFrame({'f1': np.random.rand(70)}), pd.Series([0]*65 + [1]*5), None),
            (pd.DataFrame({'f1': np.random.rand(15)}), pd.Series([0]*14 + [1]), None),
            (pd.DataFrame({'f1': np.random.rand(15)}), pd.Series([0]*14 + [1]), None),
        ]
        mock_handle.return_value = {'scale_pos_weight': 10}
        mock_model = MagicMock()
        mock_get_model.return_value = mock_model
        mock_train.return_value = mock_model
        mock_eval.side_effect = [
            {'pr_auc': 0.8, 'precision_at_100': 0.1},
            {'pr_auc': 0.75, 'precision_at_100': 0.08},
            {'pr_auc': 0.8, 'precision_at_100': 0.1},
            {'pr_auc': 0.75, 'precision_at_100': 0.08},
        ]
        mock_monitor = MagicMock()
        mock_monitor_class.return_value = mock_monitor
        mock_monitor.check.return_value = {
            'alerts': [{'type': 'feature_drift', 'column': 'f1', 'metric': 'PSI', 'value': 0.3, 'threshold': 0.2, 'timestamp': '2024-01-01'}]
        }

        with patch('src.pipeline.MODELS_DIR', Path('/tmp/models')), \
             patch('builtins.open', mock_open()), \
             patch('pathlib.Path.mkdir'):
            result = stage_retrain('ieee-cis', quiet=True)

        assert result['retrained'] is True
        assert result['trigger'] == 'drift_detected'

    @patch('src.pipeline.load_dataset')
    @patch('src.pipeline.split_data')
    @patch('src.pipeline.prepare_features_target')
    @patch('src.pipeline.handle_class_imbalance')
    @patch('src.pipeline.get_model')
    @patch('src.pipeline.train_model')
    @patch('src.pipeline.evaluate_model')
    @patch('src.pipeline.DriftMonitor')
    @patch('src.pipeline.save_model')
    def test_stage_retrain_force(self, mock_save, mock_monitor_class,
                                  mock_eval, mock_train, mock_get_model,
                                  mock_handle, mock_prep, mock_split, mock_load):
        mock_load.return_value = (pd.DataFrame({
            'TransactionDT': np.arange(100) * 86400,
            'isFraud': [0]*95 + [1]*5,
            'f1': np.random.rand(100),
        }), 'TransactionDT', 'isFraud')
        mock_split.return_value = (
            pd.DataFrame({'TransactionDT': np.arange(70)*86400, 'isFraud': [0]*65 + [1]*5, 'f1': np.random.rand(70)}),
            pd.DataFrame({'TransactionDT': np.arange(15)*86400, 'isFraud': [0]*14 + [1], 'f1': np.random.rand(15)}),
            pd.DataFrame({'TransactionDT': np.arange(15)*86400, 'isFraud': [0]*14 + [1], 'f1': np.random.rand(15)}),
        )
        # stage_retrain calls prepare_features_target without return_encoders=True, returns 3 values (X, y, None)
        mock_prep.side_effect = [
            (pd.DataFrame({'f1': np.random.rand(70)}), pd.Series([0]*65 + [1]*5), None),
            (pd.DataFrame({'f1': np.random.rand(15)}), pd.Series([0]*14 + [1]), None),
            (pd.DataFrame({'f1': np.random.rand(15)}), pd.Series([0]*14 + [1]), None),
        ]
        mock_handle.return_value = {'scale_pos_weight': 10}
        mock_model = MagicMock()
        mock_get_model.return_value = mock_model
        mock_train.return_value = mock_model
        mock_eval.side_effect = [
            {'pr_auc': 0.8, 'precision_at_100': 0.1},
            {'pr_auc': 0.75, 'precision_at_100': 0.08},
            {'pr_auc': 0.8, 'precision_at_100': 0.1},
            {'pr_auc': 0.75, 'precision_at_100': 0.08},
        ]
        mock_monitor = MagicMock()
        mock_monitor_class.return_value = mock_monitor
        mock_monitor.check.return_value = {'alerts': []}

        with patch('src.pipeline.MODELS_DIR', Path('/tmp/models')), \
             patch('builtins.open', mock_open()), \
             patch('pathlib.Path.mkdir'):
            result = stage_retrain('ieee-cis', force=True, quiet=True)

        assert result['retrained'] is True
        assert result['trigger'] == 'force'


class TestBuildArgParser:
    """Tests for build_arg_parser function."""

    def test_build_arg_parser(self):
        parser = build_arg_parser()
        assert parser is not None

    def test_build_arg_parser_with_config(self):
        config = {
            'train': {'model': 'xgboost', 'train_ratio': 0.8},
            'drift': {'ref_days': 14, 'cur_days': 14},
            'retrain': {'model': 'lightgbm', 'force': True},
            'shap': {'max_background': 1000},
            'run_all': {'model': 'random_forest'},
        }
        parser = build_arg_parser(config)
        assert parser is not None


class TestMain:
    """Tests for main function."""

    @patch('src.pipeline.ensure_dirs')
    @patch('src.pipeline.stage_train')
    @patch('src.pipeline.load_config', return_value={})
    def test_main_train_stage(self, mock_load_config, mock_stage_train, mock_ensure_dirs):
        with patch('sys.argv', ['pipeline', '--dataset', 'ieee-cis', 'train', '--model', 'lightgbm']):
            result = main()
        assert result == 0
        mock_stage_train.assert_called_once()

    @patch('src.pipeline.ensure_dirs')
    @patch('src.pipeline.load_config', return_value={})
    def test_main_invalid_stage(self, mock_load_config, mock_ensure_dirs):
        with patch('sys.argv', ['pipeline', '--dataset', 'ieee-cis', 'invalid_stage']):
            try:
                result = main()
            except SystemExit as e:
                result = e.code
        assert result == 2

    @patch('src.pipeline.ensure_dirs')
    @patch('src.pipeline.load_config', return_value={})
    @patch('src.pipeline.stage_train', side_effect=PipelineError("Test error"))
    def test_main_pipeline_error(self, mock_stage_train, mock_load_config, mock_ensure_dirs):
        with patch('sys.argv', ['pipeline', '--dataset', 'ieee-cis', 'train']):
            result = main()
        assert result == 1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])