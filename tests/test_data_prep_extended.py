"""Extended unit tests for data_prep module covering uncovered lines."""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from src.data_prep import (
    load_ieee_cis,
    load_paysim,
    _validate_ieee_cis,
    _validate_paysim,
    time_ordered_split,
    prepare_features_target,
    handle_class_imbalance,
    DataQualityError,
)


class TestLoadIeeeCis:
    """Tests for load_ieee_cis function."""

    def _make_ieee_df(self, n=100, fraud_rate=0.05):
        np.random.seed(42)
        n_fraud = int(n * fraud_rate)
        return pd.DataFrame({
            'TransactionID': range(n),
            'isFraud': [1] * n_fraud + [0] * (n - n_fraud),
            'TransactionDT': np.sort(np.random.randint(1, 10000, n)).astype(np.int64),
            'TransactionAmt': np.random.exponential(100, n).astype(np.float32),
            'ProductCD': pd.Categorical(np.random.choice(['W', 'C', 'R', 'S'], n)),
            'card1': np.random.randint(1000, 9999, n).astype(np.int32),
            'card2': (np.random.rand(n) * 500).astype(np.float32),
            'card3': (np.random.rand(n) * 200).astype(np.float32),
            'card4': pd.Categorical(np.random.choice(['visa', 'mastercard', 'amex', 'discover'], n)),
            'card5': (np.random.rand(n) * 300).astype(np.float32),
            'card6': pd.Categorical(np.random.choice(['debit', 'credit', 'charge card'], n)),
            'addr1': (np.random.rand(n) * 500).astype(np.float32),
            'addr2': (np.random.rand(n) * 100).astype(np.float32),
            'dist1': (np.random.rand(n) * 100).astype(np.float32),
            'dist2': (np.random.rand(n) * 100).astype(np.float32),
            'P_emaildomain': pd.Categorical(np.random.choice(['gmail.com', 'yahoo.com', 'outlook.com'], n)),
            'R_emaildomain': pd.Categorical(np.random.choice(['gmail.com', 'yahoo.com', 'outlook.com'], n)),
        })

    def test_load_ieee_cis_parquet(self, tmp_path):
        df = self._make_ieee_df(100)
        parquet_path = tmp_path / 'train_transaction.parquet'
        df.to_parquet(parquet_path, index=False)

        result = load_ieee_cis(tmp_path, use_parquet=True)

        assert len(result) == 100
        assert 'isFraud' in result.columns

    def test_load_ieee_cis_csv_fallback(self, tmp_path):
        df = self._make_ieee_df(100)
        csv_path = tmp_path / 'train_transaction.csv'
        df.to_csv(csv_path, index=False)

        result = load_ieee_cis(tmp_path, use_parquet=True)

        assert len(result) == 100
        parquet_path = tmp_path / 'train_transaction.parquet'
        assert parquet_path.exists()

    def test_load_ieee_cis_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="IEEE-CIS data not found"):
            load_ieee_cis(tmp_path, use_parquet=True)

    def test_load_ieee_cis_sorts_by_time(self, tmp_path):
        # Use enough rows to keep fraud rate within valid range (0.001 < rate < 0.1)
        df = pd.DataFrame({
            'TransactionID': list(range(100)),
            'isFraud': [0, 1, 0] + [0] * 97,
            'TransactionDT': [300, 100, 200] + list(range(400, 497)),
            'TransactionAmt': [10.0, 20.0, 30.0] + [float(i) for i in range(400, 497)],
            'ProductCD': pd.Categorical(['W', 'C', 'W'] + ['W'] * 97),
            'card1': [100, 200, 300] + list(range(400, 497)),
            'card2': [100.0, 200.0, 300.0] + [float(i) for i in range(400, 497)],
            'card3': [100.0, 200.0, 300.0] + [float(i) for i in range(400, 497)],
            'card4': pd.Categorical(['visa', 'mastercard', 'amex'] + ['visa'] * 97),
            'card5': [100.0, 200.0, 300.0] + [float(i) for i in range(400, 497)],
            'card6': pd.Categorical(['debit', 'credit', 'debit'] + ['debit'] * 97),
            'addr1': [100.0, 200.0, 300.0] + [float(i) for i in range(400, 497)],
            'addr2': [10.0, 20.0, 30.0] + [float(i/10) for i in range(400, 497)],
            'dist1': [10.0, 20.0, 30.0] + [float(i/10) for i in range(400, 497)],
            'dist2': [10.0, 20.0, 30.0] + [float(i/10) for i in range(400, 497)],
            'P_emaildomain': pd.Categorical(['a@b.com', 'c@d.com', 'e@f.com'] + [f'x{i}@y.com' for i in range(97)]),
            'R_emaildomain': pd.Categorical(['a@b.com', 'c@d.com', 'e@f.com'] + [f'x{i}@y.com' for i in range(97)]),
        })
        parquet_path = tmp_path / 'train_transaction.parquet'
        df.to_parquet(parquet_path, index=False)

        result = load_ieee_cis(tmp_path, use_parquet=True)

        assert result['TransactionDT'].is_monotonic_increasing


class TestLoadPaysim:
    """Tests for load_paysim function."""

    def test_load_paysim_parquet(self, tmp_path):
        df = pd.DataFrame({
            'step': [1, 2, 3],
            'type': ['PAYMENT', 'TRANSFER', 'CASH_OUT'],
            'amount': [100.0, 200.0, 300.0],
            'nameOrig': ['C1', 'C2', 'C3'],
            'oldbalanceOrg': [1000.0, 2000.0, 3000.0],
            'newbalanceOrig': [900.0, 1800.0, 2700.0],
            'nameDest': ['M1', 'M2', 'M3'],
            'oldbalanceDest': [0.0, 0.0, 0.0],
            'newbalanceDest': [100.0, 200.0, 300.0],
            'isFraud': [0, 1, 0],
            'isFlaggedFraud': [0, 0, 0],
        })
        parquet_path = tmp_path / 'paysim.parquet'
        df.to_parquet(parquet_path, index=False)

        result = load_paysim(tmp_path, use_parquet=True)

        assert len(result) == 3

    def test_load_paysim_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="PaySim data not found"):
            load_paysim(tmp_path, use_parquet=True)


class TestValidateIeeeCis:
    """Tests for _validate_ieee_cis function."""

    def test_valid_dataframe(self):
        # Need enough rows to keep fraud rate within valid range (0.001 < rate < 0.1)
        df = pd.DataFrame({
            'TransactionID': list(range(100)),
            'isFraud': [1] * 5 + [0] * 95,  # 5% fraud rate
            'TransactionDT': list(range(100)),
            'TransactionAmt': [10.0] * 100,
        })
        _validate_ieee_cis(df)  # Should not raise

    def test_missing_columns(self):
        df = pd.DataFrame({'TransactionID': [1, 2, 3]})
        with pytest.raises(DataQualityError, match="Missing required columns"):
            _validate_ieee_cis(df)

    def test_non_monotonic_time(self):
        df = pd.DataFrame({
            'TransactionID': [1, 2, 3],
            'isFraud': [0, 1, 0],
            'TransactionDT': [300, 100, 200],
            'TransactionAmt': [10.0, 20.0, 30.0],
        })
        with pytest.raises(DataQualityError, match="TransactionDT not monotonically increasing"):
            _validate_ieee_cis(df)

    def test_fraud_rate_too_low(self):
        df = pd.DataFrame({
            'TransactionID': list(range(1000)),
            'isFraud': [0] * 1000,
            'TransactionDT': list(range(1000)),
            'TransactionAmt': [10.0] * 1000,
        })
        with pytest.raises(DataQualityError, match="Unexpected fraud rate"):
            _validate_ieee_cis(df)

    def test_fraud_rate_too_high(self):
        df = pd.DataFrame({
            'TransactionID': list(range(1000)),
            'isFraud': [1] * 1000,
            'TransactionDT': list(range(1000)),
            'TransactionAmt': [10.0] * 1000,
        })
        with pytest.raises(DataQualityError, match="Unexpected fraud rate"):
            _validate_ieee_cis(df)


class TestValidatePaysim:
    """Tests for _validate_paysim function."""

    def test_valid_dataframe(self):
        df = pd.DataFrame({
            'step': [1, 2, 3],
            'type': ['PAYMENT', 'TRANSFER', 'CASH_OUT'],
            'amount': [100.0, 200.0, 300.0],
            'isFraud': [0, 1, 0],
        })
        _validate_paysim(df)  # Should not raise

    def test_missing_columns(self):
        df = pd.DataFrame({'step': [1, 2, 3]})
        with pytest.raises(DataQualityError, match="Missing required columns"):
            _validate_paysim(df)

    def test_non_monotonic_step(self):
        df = pd.DataFrame({
            'step': [3, 1, 2],
            'type': ['PAYMENT', 'TRANSFER', 'CASH_OUT'],
            'amount': [100.0, 200.0, 300.0],
            'isFraud': [0, 1, 0],
        })
        with pytest.raises(DataQualityError, match="step not monotonically increasing"):
            _validate_paysim(df)


class TestTimeOrderedSplit:
    """Tests for time_ordered_split function."""

    def test_basic_split(self):
        df = pd.DataFrame({
            'time': list(range(100)),
            'isFraud': [0] * 90 + [1] * 10,
            'value': list(range(100)),
        })
        train, val, test = time_ordered_split(df, 'time', 0.7, 0.15, 0.15)

        assert len(train) == 70
        assert len(val) == 15
        assert len(test) == 15
        assert train['time'].max() < val['time'].min()
        assert val['time'].max() < test['time'].min()

    def test_ratios_must_sum_to_one(self):
        df = pd.DataFrame({'time': [1, 2], 'isFraud': [0, 1]})
        with pytest.raises(AssertionError):
            time_ordered_split(df, 'time', 0.5, 0.5, 0.5)

    def test_prints_fraud_rates(self, capsys):
        df = pd.DataFrame({
            'time': list(range(100)),
            'isFraud': [0] * 90 + [1] * 10,
            'value': list(range(100)),
        })
        time_ordered_split(df, 'time', 0.7, 0.15, 0.15)
        captured = capsys.readouterr()
        assert 'train:' in captured.out
        assert 'val:' in captured.out
        assert 'test:' in captured.out
        assert 'fraud_rate' in captured.out


class TestPrepareFeaturesTarget:
    """Tests for prepare_features_target function."""

    def test_basic_split(self):
        df = pd.DataFrame({
            'TransactionID': [1, 2, 3],
            'TransactionDT': [100, 200, 300],
            'isFraud': [0, 1, 0],
            'feature1': [1.0, 2.0, 3.0],
            'feature2': ['A', 'B', 'A'],
        })
        X, y, _ = prepare_features_target(df, target_col='isFraud', add_features=False)

        assert 'TransactionID' not in X.columns
        assert 'TransactionDT' not in X.columns
        assert 'isFraud' not in X.columns
        assert list(X.columns) == ['feature1', 'feature2']
        assert list(y) == [0, 1, 0]

    def test_categorical_encoding(self):
        df = pd.DataFrame({
            'TransactionID': [1, 2, 3],
            'isFraud': [0, 1, 0],
            'cat_col': ['A', 'B', 'A'],
        })
        X, y, _ = prepare_features_target(df)

        assert X['cat_col'].dtype in ['int8', 'int32', 'int64']
        assert set(X['cat_col'].unique()) == {0, 1}

    def test_nan_fill(self):
        df = pd.DataFrame({
            'TransactionID': [1, 2, 3],
            'isFraud': [0, 1, 0],
            'num_col': [1.0, np.nan, 3.0],
        })
        X, y, _ = prepare_features_target(df)

        assert not X['num_col'].isna().any()
        assert (X['num_col'] == -999).any()

    def test_require_target_false(self):
        df = pd.DataFrame({
            'TransactionID': [1, 2, 3],
            'feature1': [1.0, 2.0, 3.0],
        })
        X, y, _ = prepare_features_target(df, require_target=False)

        assert y is None
        assert 'feature1' in X.columns

    def test_require_target_true_missing(self):
        df = pd.DataFrame({
            'TransactionID': [1, 2, 3],
            'feature1': [1.0, 2.0, 3.0],
        })
        with pytest.raises(ValueError, match="Target column 'isFraud' not found"):
            prepare_features_target(df, require_target=True)

    def test_drop_cols_parameter(self):
        df = pd.DataFrame({
            'TransactionID': [1, 2, 3],
            'isFraud': [0, 1, 0],
            'extra_col': [1, 2, 3],
            'feature1': [1.0, 2.0, 3.0],
        })
        X, y, _ = prepare_features_target(df, drop_cols=['extra_col'])

        assert 'extra_col' not in X.columns
        assert 'feature1' in X.columns


class TestHandleClassImbalance:
    """Tests for handle_class_imbalance function."""

    def test_class_weight_method(self):
        X_train = pd.DataFrame({'f1': [1, 2, 3]})
        y_train = pd.Series([0, 0, 1])

        params = handle_class_imbalance(X_train, y_train, method='class_weight')

        assert 'scale_pos_weight' in params
        assert 'class_weight' in params
        assert isinstance(params['class_weight'], dict)
        assert params['class_weight'][0] == 1.0
        assert params['class_weight'][1] > 1
        assert params['scale_pos_weight'] > 1

    def test_smote_method(self):
        X_train = pd.DataFrame({'f1': [1, 2, 3]})
        y_train = pd.Series([0, 0, 1])

        params = handle_class_imbalance(X_train, y_train, method='smote')

        assert params['scale_pos_weight'] == 1.0

    def test_unknown_method_defaults(self):
        X_train = pd.DataFrame({'f1': [1, 2, 3]})
        y_train = pd.Series([0, 0, 1])

        params = handle_class_imbalance(X_train, y_train, method='unknown')

        assert params['scale_pos_weight'] == 1.0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])