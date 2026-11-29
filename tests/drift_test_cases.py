#!/usr/bin/env python
"""
DRIFT DETECTION TEST CASES
Tests for PSI/KS drift monitoring on features and model scores

Run: python drift_test_cases.py
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from src.drift_detection import DriftMonitor, population_stability_index, kolmogorov_smirnov_test, should_retrain_from_drift
from src.data_prep import prepare_features_target

print("=" * 70)
print("DRIFT DETECTION TEST CASES")
print("=" * 70)

# Load saved model
model = joblib.load('models/ieee_lightgbm.joblib')
print("\n✅ Loaded saved LightGBM model")
print(f"   Model expects {len(model.feature_names_in_)} features")

# Load train and test splits
print("\n📋 Loading train/test splits...")
train_df = pd.read_parquet('data/ieee-cis/splits/train.parquet')
test_df = pd.read_parquet('data/ieee-cis/splits/test.parquet')

print(f"   Train: {len(train_df):,} rows | Test: {len(test_df):,} rows")

# Feature engineering
for df in [train_df, test_df]:
    df['hour'] = (df['TransactionDT'] // 3600) % 24
    df['day_of_week'] = (df['TransactionDT'] // 86400) % 7
    df['amount_log'] = np.log1p(df['TransactionAmt'])
    df['amount_round'] = (df['TransactionAmt'] == df['TransactionAmt'].round()).astype(int)
    df['card1_freq'] = df.groupby('card1')['card1'].transform('count')

# Prepare features
X_train, y_train, _ = prepare_features_target(train_df)
X_test, y_test, _ = prepare_features_target(test_df)

print(f"   Train features: {X_train.shape[1]} | Test features: {X_test.shape[1]}")

# Get model scores
train_scores = model.predict_proba(X_train)[:, 1]
test_scores = model.predict_proba(X_test)[:, 1]

train_df['fraud_score'] = train_scores
test_df['fraud_score'] = test_scores

print(f"   Train score range: {train_scores.min():.4f} - {train_scores.max():.4f}")
print(f"   Test score range: {test_scores.min():.4f} - {test_scores.max():.4f}")

# TEST 1: PSI on Amount (Natural Drift)
print("\n" + "─" * 70)
print("TEST 1: PSI on TransactionAmt (Train vs Test - Natural Shift)")
print("─" * 70)
psi_amt, _ = population_stability_index(train_df['TransactionAmt'], test_df['TransactionAmt'], bins=10)
print(f"   PSI(TransactionAmt): {psi_amt:.4f}")
print(f"   Threshold: 0.2 | Status: {'🔴 DRIFT' if psi_amt > 0.2 else '🟢 STABLE'}")
print(f"   Train mean: {train_df['TransactionAmt'].mean():.2f} | Test mean: {test_df['TransactionAmt'].mean():.2f}")

# TEST 2: PSI on Hour (Should be Stable)
print("\n" + "─" * 70)
print("TEST 2: PSI on Hour (Cyclical Feature - Should Be Stable)")
print("─" * 70)
psi_hour, _ = population_stability_index(train_df['hour'], test_df['hour'], bins=24)
print(f"   PSI(hour): {psi_hour:.4f}")
print(f"   Threshold: 0.2 | Status: {'🔴 DRIFT' if psi_hour > 0.2 else '🟢 STABLE'}")

# TEST 3: KS on Model Scores
print("\n" + "─" * 70)
print("TEST 3: KS Test on Model Fraud Scores (Train vs Test)")
print("─" * 70)
ks_stat, p_value, _ = kolmogorov_smirnov_test(train_df['fraud_score'], test_df['fraud_score'])
print(f"   KS Statistic: {ks_stat:.4f} | p-value: {p_value:.4f}")
print(f"   Threshold: KS > 0.05 | Status: {'🔴 DRIFT' if ks_stat > 0.05 else '🟢 STABLE'}")

# TEST 4: Full DriftMonitor
print("\n" + "─" * 70)
print("TEST 4: Full DriftMonitor (Train=Reference, Test=Current)")
print("─" * 70)

numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
exclude_cols = ['TransactionID', 'TransactionDT', 'isFraud', 'fraud_score']
feature_cols = [c for c in numeric_cols if c not in exclude_cols]

monitor = DriftMonitor(psi_threshold=0.2, ks_threshold=0.05)
monitor.fit(train_df, feature_cols, score_col='fraud_score')
drift_result = monitor.check(test_df)
alerts = drift_result.get('alerts', [])

print(f"   Features monitored: {len(feature_cols)}")
print(f"   Total alerts: {len(alerts)}")

if alerts:
    print(f"\n   📋 Alert Details:")
    for alert in alerts[:12]:
        sev = "🔴" if alert['value'] > 0.3 else ("🟡" if alert['value'] > 0.2 else "🟢")
        print(f"      {sev} {alert['type']}: {alert['column']} ({alert['metric']}={alert['value']:.4f})")
    if len(alerts) > 12:
        print(f"      ... and {len(alerts) - 12} more")
else:
    print("   No drift detected ✅")

# TEST 5: Artificial Drift Injection
print("\n" + "─" * 70)
print("TEST 5: Artificial Drift Injection (Simulate Concept Drift)")
print("─" * 70)

test_drifted = test_df.copy()
test_drifted['TransactionAmt'] *= 3
test_drifted['amount_log'] = np.log1p(test_drifted['TransactionAmt'])
test_drifted['card1_freq'] = test_drifted['card1_freq'] * 0.5
test_drifted['fraud_score'] = np.clip(test_drifted['fraud_score'] + 0.15, 0, 1)

drift_result_drifted = monitor.check(test_drifted)
alerts_drifted = drift_result_drifted.get('alerts', [])
print(f"   Total alerts with artificial drift: {len(alerts_drifted)}")

for alert in alerts_drifted[:10]:
    sev = "🔴" if alert['value'] > 0.3 else ("🟡" if alert['value'] > 0.2 else "🟢")
    print(f"      {sev} {alert['type']}: {alert['column']} ({alert['metric']}={alert['value']:.4f})")

# TEST 6: Should Retrain Decision
print("\n" + "─" * 70)
print("TEST 6: Should Retrain Decision Logic")
print("─" * 70)

# Case 1: No drift
retrain, reason = should_retrain_from_drift(
    {"alerts": []}, psi_threshold=0.2, ks_threshold=0.05
)
print(f"   No alerts: Retrain={retrain} | {reason}")

# Case 2: PSI drift detected
retrain, reason = should_retrain_from_drift(
    {"alerts": [{"type": "feature_drift", "column": "TransactionAmt", "metric": "PSI", "value": 0.25, "threshold": 0.2}]},
    psi_threshold=0.2, ks_threshold=0.05
)
print(f"   PSI=0.25 alert: Retrain={retrain} | {reason}")

# Case 3: KS drift on scores
retrain, reason = should_retrain_from_drift(
    {"alerts": [{"type": "score_drift_ks", "column": "fraud_score", "metric": "KS", "value": 0.08, "threshold": 0.05}]},
    psi_threshold=0.2, ks_threshold=0.05
)
print(f"   KS=0.08 alert: Retrain={retrain} | {reason}")

# Case 4: Below thresholds
retrain, reason = should_retrain_from_drift(
    {"alerts": [{"type": "feature_drift", "column": "TransactionAmt", "metric": "PSI", "value": 0.15, "threshold": 0.2}]},
    psi_threshold=0.2, ks_threshold=0.05
)
print(f"   PSI=0.15 (below threshold): Retrain={retrain} | {reason}")

# Case 5: Real drift result from test
retrain, reason = should_retrain_from_drift(
    drift_result, psi_threshold=0.2, ks_threshold=0.05
)
print(f"   Real test drift result: Retrain={retrain} | {reason}")

print("\n" + "=" * 70)
print("ALL DRIFT DETECTION TESTS COMPLETED ✅")
print("=" * 70)