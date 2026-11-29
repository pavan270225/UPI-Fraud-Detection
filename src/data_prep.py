"""
Data preparation module for UPI Fraud Detection pipeline.

Handles loading, preprocessing, and time-ordered splitting of IEEE-CIS and PaySim datasets.
"""

from pathlib import Path
from typing import Tuple, Dict, Optional, Union, List, Any
import pandas as pd
import numpy as np
from sklearn.preprocessing import TargetEncoder
from sklearn.model_selection import KFold
import warnings
warnings.filterwarnings('ignore', category=FutureWarning)


class DataQualityError(Exception):
    """Raised when data validation fails."""
    pass


# Column dtype specifications for memory efficiency and consistency
IEEE_CIS_DTYPES: Dict[str, Any] = {  # type: ignore[assignment]
    'TransactionID': 'int64',
    'isFraud': 'int8',
    'TransactionDT': 'int64',
    'TransactionAmt': 'float32',
    'ProductCD': 'category',
    'card1': 'int32',
    'card2': 'float32',
    'card3': 'float32',
    'card4': 'category',
    'card5': 'float32',
    'card6': 'category',
    'addr1': 'float32',
    'addr2': 'float32',
    'dist1': 'float32',
    'dist2': 'float32',
    'P_emaildomain': 'category',
    'R_emaildomain': 'category',
}

PAYSIM_DTYPES: Dict[str, Any] = {  # type: ignore[assignment]
    'step': 'int32',
    'type': 'category',
    'amount': 'float32',
    'nameOrig': 'category',
    'oldbalanceOrg': 'float32',
    'newbalanceOrig': 'float32',
    'nameDest': 'category',
    'oldbalanceDest': 'float32',
    'newbalanceDest': 'float32',
    'isFraud': 'int8',
    'isFlaggedFraud': 'int8',
}


def load_ieee_cis(data_dir: Path, use_parquet: bool = True, merge_identity: bool = True) -> pd.DataFrame:
    """
    Load IEEE-CIS Fraud Detection dataset.

    Args:
        data_dir: Directory containing train_transaction.csv or .parquet
        use_parquet: If True, try to load parquet first (faster)
        merge_identity: If True, merge with train_identity.csv for device features

    Returns:
        DataFrame with dtype enforcement
    """
    parquet_path = data_dir / 'train_transaction.parquet'
    csv_path = data_dir / 'train_transaction.csv'

    if use_parquet and parquet_path.exists():
        df = pd.read_parquet(parquet_path)
    elif csv_path.exists():
        df = pd.read_csv(csv_path, dtype=IEEE_CIS_DTYPES, low_memory=False)  # type: ignore[arg-type]
        df.to_parquet(parquet_path, index=False)
    else:
        raise FileNotFoundError(
            f"IEEE-CIS data not found in {data_dir}. "
            "Download from Kaggle: https://www.kaggle.com/c/ieee-fraud-detection/data"
        )

    # Merge with identity data for device features
    if merge_identity:
        identity_path = data_dir / 'train_identity.csv'
        if identity_path.exists():
            identity_df = pd.read_csv(identity_path)
            df = df.merge(identity_df, on='TransactionID', how='left')

    df = df.sort_values('TransactionDT').reset_index(drop=True)
    _validate_ieee_cis(df)
    return df


def load_paysim(data_dir: Path, use_parquet: bool = True) -> pd.DataFrame:
    """
    Load PaySim synthetic financial dataset.

    Args:
        data_dir: Directory containing paysim.csv or .parquet
        use_parquet: If True, try to load parquet first

    Returns:
        DataFrame with dtype enforcement
    """
    parquet_path = data_dir / 'paysim.parquet'
    csv_path = data_dir / 'paysim.csv'

    if use_parquet and parquet_path.exists():
        df = pd.read_parquet(parquet_path)
    elif csv_path.exists():
        df = pd.read_csv(csv_path, dtype=PAYSIM_DTYPES, low_memory=False)  # type: ignore[arg-type]
        df.to_parquet(parquet_path, index=False)
    else:
        raise FileNotFoundError(
            f"PaySim data not found in {data_dir}. "
            "Download from: https://github.com/albertogonzalez/paysim"
        )

    df = df.sort_values('step').reset_index(drop=True)
    _validate_paysim(df)
    return df


def _validate_ieee_cis(df: pd.DataFrame) -> None:
    """Validate IEEE-CIS dataframe integrity."""
    required_cols = ['TransactionID', 'isFraud', 'TransactionDT', 'TransactionAmt']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise DataQualityError(f"Missing required columns: {missing}")
    if not df['TransactionDT'].is_monotonic_increasing:
        raise DataQualityError("TransactionDT not monotonically increasing")
    fraud_rate = df['isFraud'].mean()
    if not 0.001 < fraud_rate < 0.1:
        raise DataQualityError(f"Unexpected fraud rate: {fraud_rate:.4f}")


def _validate_paysim(df: pd.DataFrame) -> None:
    """Validate PaySim dataframe integrity."""
    required_cols = ['step', 'type', 'amount', 'isFraud']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise DataQualityError(f"Missing required columns: {missing}")
    if not df['step'].is_monotonic_increasing:
        raise DataQualityError("step not monotonically increasing")


def time_ordered_split(
    df: pd.DataFrame,
    time_col: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataframe by time order (no shuffling)."""
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1"
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()
    for name, split_df in [('train', train_df), ('val', val_df), ('test', test_df)]:
        fraud_rate = split_df['isFraud'].mean() if 'isFraud' in split_df.columns else 'N/A'
        print(f"  {name}: {len(split_df):,} rows ({len(split_df)/n*100:.1f}%), fraud_rate={fraud_rate}")
    return train_df, val_df, test_df


def prepare_features_target(
    df: pd.DataFrame,
    target_col: str = 'isFraud',
    drop_cols: Optional[list] = None,
    require_target: bool = True,
    add_features: bool = True,
    add_advanced_features: bool = False,
    target_encoders: Optional[Dict] = None,
    fit_encoders: bool = True,
    return_encoders: bool = False,
) -> Tuple[pd.DataFrame, Optional[pd.Series], Optional[Dict]]:
    """Separate features and target, drop non-feature columns, and optionally add engineered features.

    Args:
        df: Input dataframe
        target_col: Target column name
        drop_cols: Additional columns to drop
        require_target: Whether target is required
        add_features: Add basic engineered features
        add_advanced_features: Add advanced features (target encoding, V-column features, etc.)
        target_encoders: Pre-fitted target encoders for transform
        fit_encoders: Whether to fit new target encoders
        return_encoders: If True, return encoders (always returns 3-tuple)

    Returns:
        (X, y, encoders) where encoders may be None if not requested/fitted
    """
    X = df.copy()

    if target_col in X.columns:
        y: Optional[pd.Series] = X[target_col].astype('int8')
    elif require_target:
        raise ValueError(f"Target column '{target_col}' not found in dataframe")
    else:
        y = None

    # Add basic engineered features BEFORE dropping TransactionDT (needed for time features)
    if add_features:
        X = _add_engineered_features(X)

    # Add advanced engineered features if requested
    if add_advanced_features:
        X, encoders = _add_advanced_features(X, y, target_encoders, fit_encoders)  # type: ignore[arg-type]
    else:
        encoders = target_encoders

    # Now drop non-feature columns
    default_drop = ['TransactionID', 'TransactionDT'] if 'TransactionID' in X.columns else []
    if drop_cols:
        default_drop.extend(drop_cols)
    drop_cols_final = [c for c in default_drop if c in X.columns]
    if target_col in X.columns:
        drop_cols_final.append(target_col)
    X = X.drop(columns=drop_cols_final)

    # Encode categorical/object/string columns to integer codes so sklearn models can consume them.
    # Mirrors prepare_xy behavior.
    for col in X.select_dtypes(include=['category', 'object', 'string']).columns:
        X[col] = X[col].astype('category').cat.codes
    X = X.fillna(MISSING_VALUE)

    # Always return 3-tuple for consistent type
    if not return_encoders:
        encoders = None
    return X, y, encoders


def _add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features for fraud detection.

    Creates time-based, amount-based, and balance-based features.
    Works for both IEEE-CIS (TransactionDT in seconds) and PaySim (step in hours).
    """
    df = df.copy()

    # Time features
    if 'TransactionDT' in df.columns:
        # IEEE-CIS: TransactionDT is in seconds
        df['hour'] = (df['TransactionDT'] // 3600) % 24
        df['day'] = (df['TransactionDT'] // 86400).astype(int)
        df['day_of_week'] = (df['day'] % 7).astype(int)
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    elif 'step' in df.columns:
        # PaySim: step is in hours
        df['hour'] = df['step'] % 24
        df['day'] = (df['step'] // 24).astype(int)
        df['day_of_week'] = (df['day'] % 7).astype(int)
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

    # Amount features
    amount_col = 'TransactionAmt' if 'TransactionAmt' in df.columns else 'amount'
    if amount_col in df.columns:
        df['amount_log'] = np.log1p(df[amount_col])
        df['amount_round'] = (df[amount_col] % 1 == 0).astype('int')
        # Amount percentile within hour (captures unusual amounts for time of day)
        if 'hour' in df.columns:
            df['amount_hour_rank'] = df.groupby('hour')[amount_col].rank(pct=True)
        else:
            df['amount_hour_rank'] = df[amount_col].rank(pct=True)

    # Balance-based features (PaySim specific)
    if 'oldbalanceOrg' in df.columns and 'newbalanceOrig' in df.columns:
        df['orig_balance_diff'] = df['oldbalanceOrg'] - df['newbalanceOrig']
        df['zero_balance_orig'] = (df['oldbalanceOrg'] == 0).astype('int')
    if 'oldbalanceDest' in df.columns and 'newbalanceDest' in df.columns:
        df['dest_balance_diff'] = df['newbalanceDest'] - df['oldbalanceDest']
        df['zero_balance_dest'] = (df['oldbalanceDest'] == 0).astype('int')

    return df


def _add_advanced_features_ieee(df: pd.DataFrame, y: Optional[pd.Series] = None,
                                 target_encoders: Optional[Dict] = None,
                                 fit_encoders: bool = True) -> Tuple[pd.DataFrame, Dict]:
    """
    Add advanced engineered features for IEEE-CIS dataset.

    Includes:
    - Target encoding for high-cardinality categoricals
    - V-column indicator features (missingness is informative)
    - V-column statistical features
    - Aggregation features (transaction frequency per card/addr)
    - Time-since-last-transaction per card

    Args:
        df: Input dataframe
        y: Target series (required for fitting target encoders)
        target_encoders: Pre-fitted encoders for transform
        fit_encoders: Whether to fit new encoders

    Returns:
        (df_with_features, target_encoders_dict)
    """
    df = df.copy()
    encoders = {} if target_encoders is None else target_encoders.copy()

    # High-cardinality categorical columns for target encoding
    cat_cols = [
        'card1', 'card2', 'card3', 'card4', 'card5', 'card6',
        'addr1', 'addr2', 'P_emaildomain', 'R_emaildomain',
        'DeviceType', 'DeviceInfo'
    ]
    cat_cols = [c for c in cat_cols if c in df.columns]

    # M columns (binary) - can also use target encoding
    m_cols = [f'M{i}' for i in range(1, 10) if f'M{i}' in df.columns]

    # Target encoding for categoricals
    if y is not None and fit_encoders:
        for col in cat_cols + m_cols:
            if col in df.columns:
                # Use KFold target encoding to prevent leakage
                encoder = TargetEncoder(smooth='auto', cv=5, random_state=42)
                df[f'{col}_te'] = encoder.fit_transform(df[[col]].astype(str), y).ravel()
                encoders[col] = encoder
    elif target_encoders is not None:
        for col, encoder in target_encoders.items():
            if col in df.columns:
                df[f'{col}_te'] = encoder.transform(df[[col]].astype(str)).ravel()

    # V-column indicator features (missingness is highly predictive)
    v_cols = [c for c in df.columns if c.startswith('V')]
    if v_cols:
        df['v_missing_count'] = df[v_cols].isna().sum(axis=1)
        df['v_missing_ratio'] = df['v_missing_count'] / len(v_cols)
        df['v_nonmissing_count'] = len(v_cols) - df['v_missing_count']
        # Individual has_V indicators for top predictive V columns
        for v_col in v_cols[:50]:  # Limit to first 50 to avoid explosion
            df[f'has_{v_col}'] = df[v_col].notna().astype(int)

    # V-column statistical features (on non-null values)
    if v_cols:
        v_data = df[v_cols].fillna(0)
        df['v_mean'] = v_data.mean(axis=1)
        df['v_std'] = v_data.std(axis=1)
        df['v_max'] = v_data.max(axis=1)
        df['v_min'] = v_data.min(axis=1)
        df['v_sum'] = v_data.sum(axis=1)

    # Transaction frequency features
    if 'card1' in df.columns:
        card1_counts = df.groupby('card1').size()
        df['card1_freq'] = df['card1'].map(card1_counts)
        df['card1_freq_log'] = np.log1p(df['card1_freq'])

    if 'addr1' in df.columns:
        addr1_counts = df.groupby('addr1').size()
        df['addr1_freq'] = df['addr1'].map(addr1_counts)
        df['addr1_freq_log'] = np.log1p(df['addr1_freq'])

    if 'card1' in df.columns and 'addr1' in df.columns:
        card_addr = df.groupby(['card1', 'addr1']).size().reset_index(name='card_addr_freq')
        df = df.merge(card_addr, on=['card1', 'addr1'], how='left')
        df['card_addr_freq_log'] = np.log1p(df['card_addr_freq'].fillna(0))

    # Time since last transaction per card1
    if 'card1' in df.columns and 'TransactionDT' in df.columns:
        df = df.sort_values(['card1', 'TransactionDT'])
        df['card1_time_diff'] = df.groupby('card1')['TransactionDT'].diff()
        df['card1_time_diff_log'] = np.log1p(df['card1_time_diff'].fillna(0))
        # Restore original order
        df = df.sort_index()

    # C-column statistical features
    c_cols = [c for c in df.columns if c.startswith('C')]
    if c_cols:
        c_data = df[c_cols].fillna(0)
        df['c_mean'] = c_data.mean(axis=1)
        df['c_std'] = c_data.std(axis=1)
        df['c_sum'] = c_data.sum(axis=1)
        df['c_nonzero'] = (df[c_cols] != 0).sum(axis=1)

    # D-column statistical features (only numeric D columns from transaction data)
    d_cols = [c for c in df.columns if c.startswith('D') and df[c].dtype.kind in 'ifc']
    if d_cols:
        d_data = df[d_cols].fillna(0)
        df['d_mean'] = d_data.mean(axis=1)
        df['d_std'] = d_data.std(axis=1)
        df['d_sum'] = d_data.sum(axis=1)

    return df, encoders


def _add_advanced_features(df: pd.DataFrame, y: Optional[pd.Series] = None,
                            target_encoders: Optional[Dict] = None,
                            fit_encoders: bool = True) -> Tuple[pd.DataFrame, Dict]:
    """Dispatch to dataset-specific advanced feature engineering."""
    if 'TransactionDT' in df.columns:
        return _add_advanced_features_ieee(df, y, target_encoders, fit_encoders)
    else:
        return df, target_encoders or {}


def handle_class_imbalance(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    method: str = 'class_weight',
) -> Dict:
    """Return parameters for handling class imbalance.

    Returns dict with:
    - scale_pos_weight: float for LightGBM/XGBoost
    - class_weight: dict {0: 1.0, 1: scale_pos_weight} for sklearn/River compatibility
    """
    fraud_rate = y_train.mean()
    scale_pos_weight = (1 - fraud_rate) / fraud_rate
    class_weight_dict = {0: 1.0, 1: scale_pos_weight}
    if method == 'class_weight':
        return {'scale_pos_weight': scale_pos_weight, 'class_weight': class_weight_dict}
    elif method == 'smote':
        return {'scale_pos_weight': 1.0, 'class_weight': class_weight_dict}
    else:
        return {'scale_pos_weight': 1.0, 'class_weight': class_weight_dict}


def apply_fe(df: pd.DataFrame, dataset_name: str = 'ieee-cis') -> pd.DataFrame:
    """
    Apply feature engineering to raw dataframe.

    This is the public API used by dashboard and API for consistent feature engineering.
    Matches the logic in _add_engineered_features used during training.

    Args:
        df: Raw input dataframe
        dataset_name: 'ieee-cis' or 'paysim' to apply dataset-specific features

    Returns:
        DataFrame with engineered features added
    """
    df = df.copy()

    # Time features
    if 'TransactionDT' in df.columns:
        # IEEE-CIS: TransactionDT is in seconds
        df['hour'] = (df['TransactionDT'] // 3600) % 24
        df['day'] = (df['TransactionDT'] // 86400).astype(int)
        df['day_of_week'] = (df['day'] % 7).astype(int)
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    elif 'step' in df.columns:
        # PaySim: step is in hours
        df['hour'] = df['step'] % 24
        df['day'] = (df['step'] // 24).astype(int)
        df['day_of_week'] = (df['day'] % 7).astype(int)
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

    # Amount features
    amount_col = 'TransactionAmt' if 'TransactionAmt' in df.columns else 'amount'
    if amount_col in df.columns:
        df['amount_log'] = np.log1p(df[amount_col])
        df['amount_round'] = (df[amount_col] % 1 == 0).astype('int')
        # Amount percentile within hour (captures unusual amounts for time of day)
        if 'hour' in df.columns:
            df['amount_hour_rank'] = df.groupby('hour')[amount_col].rank(pct=True)
        else:
            df['amount_hour_rank'] = df[amount_col].rank(pct=True)

    # Balance-based features (PaySim specific)
    if 'oldbalanceOrg' in df.columns and 'newbalanceOrig' in df.columns:
        df['orig_balance_diff'] = df['oldbalanceOrg'] - df['newbalanceOrig']
        df['zero_balance_orig'] = (df['oldbalanceOrg'] == 0).astype('int')
    if 'oldbalanceDest' in df.columns and 'newbalanceDest' in df.columns:
        df['dest_balance_diff'] = df['newbalanceDest'] - df['oldbalanceDest']
        df['zero_balance_dest'] = (df['oldbalanceDest'] == 0).astype('int')

    # Card frequency feature (used by dashboard for ieee-cis)
    if dataset_name == 'ieee-cis' and 'card1' in df.columns:
        df['card1_freq'] = df.groupby('card1')['card1'].transform('count')

    return df


def prepare_xy(df: pd.DataFrame, target_col: str = 'isFraud') -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare X, y from dataframe for model scoring.

    Drops non-feature columns, encodes categoricals, fills missing values.
    Used by dashboard and API for consistent preprocessing.

    Args:
        df: DataFrame with features (and optionally target)
        target_col: Target column name

    Returns:
        (X, y) where X has encoded features, y is target or zeros for inference
    """
    X = df.copy()
    y = X[target_col].astype('int8') if target_col in X.columns else pd.Series(0, index=X.index)

    # Drop non-feature columns
    drop_cols = ['TransactionID', 'TransactionDT', target_col]
    X = X.drop(columns=[c for c in drop_cols if c in X.columns])

    # Encode categorical/object/string columns to integer codes so sklearn models can consume them.
    # Matches prepare_features_target encoding strategy.
    for col in X.select_dtypes(include=['category', 'object', 'string']).columns:
        X[col] = X[col].astype('category').cat.codes

    # Fill missing with sentinel
    X = X.fillna(MISSING_VALUE)

    return X, y


# Constant for missing value sentinel
MISSING_VALUE = -999


if __name__ == '__main__':
    import sys
    data_root = Path('/Users/pavanc/Downloads/UPI_Fraud_Detection_Project/data')
    print("Testing data loading...")
    try:
        df = load_ieee_cis(data_root / 'ieee-cis')
        print(f"IEEE-CIS loaded: {df.shape}")
    except FileNotFoundError as e:
        print(f"IEEE-CIS not found: {e}", file=sys.stderr)
    try:
        df = load_paysim(data_root / 'paysim')
        print(f"PaySim loaded: {df.shape}")
    except FileNotFoundError as e:
        print(f"PaySim not found: {e}", file=sys.stderr)
