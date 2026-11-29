#!/usr/bin/env python
"""
SHAP EXPLANATION TEST CASES
Tests for per-instance and global SHAP explanations

Run: python shap_test_cases.py
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from src.shap_explainer import SHAPExplainer
from src.data_prep import prepare_features_target

print("=" * 70)
print("SHAP EXPLANATION TEST CASES")
print("=" * 70)

# Load saved model
model = joblib.load('models/ieee_lightgbm.joblib')
print("\n✅ Loaded saved LightGBM model")

# Load train and test splits
print("\n📋 Loading train/test splits...")
train_df = pd.read_parquet('data/ieee-cis/splits/train.parquet')
test_df = pd.read_parquet('data/ieee-cis/splits/test.parquet')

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
assert y_test is not None

print(f"   Train: {X_train.shape[0]:,} rows | Test: {X_test.shape[0]:,} rows")
print(f"   Features: {X_train.shape[1]}")

# Get predictions on test
test_scores = model.predict_proba(X_test)[:, 1]
test_df['fraud_score'] = test_scores

# Initialize SHAP Explainer
print("\n" + "─" * 70)
print("SETUP: Initializing SHAP TreeExplainer")
print("─" * 70)

background = X_train.sample(n=min(500, len(X_train)), random_state=42)

explainer = SHAPExplainer(
    model,
    background,
    feature_names=X_train.columns.tolist(),
    max_background=500
)
print("   ✅ SHAP Explainer initialized")

# TEST 1: Per-Instance Explanation (High-Risk Fraud)
print("\n" + "─" * 70)
print("TEST 1: Per-Instance SHAP - High-Risk Fraud Transaction")
print("─" * 70)

fraud_mask = y_test.eq(1)
if fraud_mask.any():
    fraud_indices = X_test[fraud_mask].index
    fraud_scores = test_scores[fraud_mask]
    top_fraud_idx = fraud_indices[np.argmax(fraud_scores)]

    x_fraud = X_test.loc[top_fraud_idx].to_frame().T
    explanation = explainer.explain_instance(x_fraud, max_display=15)

    print(f"   Transaction Index: {top_fraud_idx}")
    print(f"   True Label: FRAUD (1)")
    print(f"   Model Prediction: {explanation['prediction']:.4f}")
    print(f"   Base Value (E[f(x)]): {explanation['base_value']:.4f}")
    print(f"\n   Top 10 Feature Contributions:")
    for i, (feat, contrib) in enumerate(explanation['feature_contributions'][:10]):
        direction = "🔴 ↑" if contrib > 0 else "🟢 ↓"
        print(f"      {i+1:2d}. {feat:25s} {contrib:+.4f} {direction}")

# TEST 2: Per-Instance Explanation (High-Risk Legit - False Positive)
print("\n" + "─" * 70)
print("TEST 2: Per-Instance SHAP - High-Risk Legit (False Positive)")
print("─" * 70)

legit_mask = y_test.eq(0)
if legit_mask.any():
    legit_indices = X_test[legit_mask].index
    legit_scores = test_scores[legit_mask]
    top_fp_idx = legit_indices[np.argmax(legit_scores)]

    x_fp = X_test.loc[top_fp_idx].to_frame().T
    explanation = explainer.explain_instance(x_fp, max_display=15)

    print(f"   Transaction Index: {top_fp_idx}")
    print(f"   True Label: LEGIT (0)")
    print(f"   Model Prediction: {explanation['prediction']:.4f}")
    print(f"   Base Value (E[f(x)]): {explanation['base_value']:.4f}")
    print(f"\n   Top 10 Feature Contributions:")
    for i, (feat, contrib) in enumerate(explanation['feature_contributions'][:10]):
        direction = "🔴 ↑" if contrib > 0 else "🟢 ↓"
        print(f"      {i+1:2d}. {feat:25s} {contrib:+.4f} {direction}")

# TEST 3: Per-Instance Explanation (Low-Risk Legit - True Negative)
print("\n" + "─" * 70)
print("TEST 3: Per-Instance SHAP - Low-Risk Legit (True Negative)")
print("─" * 70)

if legit_mask.any():
    legit_scores_sorted = np.argsort(legit_scores)
    safe_idx = legit_indices[legit_scores_sorted[0]]

    x_safe = X_test.loc[safe_idx].to_frame().T
    explanation = explainer.explain_instance(x_safe, max_display=15)

    print(f"   Transaction Index: {safe_idx}")
    print(f"   True Label: LEGIT (0)")
    print(f"   Model Prediction: {explanation['prediction']:.4f}")
    print(f"   Base Value (E[f(x)]): {explanation['base_value']:.4f}")
    print(f"\n   Top 10 Feature Contributions:")
    for i, (feat, contrib) in enumerate(explanation['feature_contributions'][:10]):
        direction = "🔴 ↑" if contrib > 0 else "🟢 ↓"
        print(f"      {i+1:2d}. {feat:25s} {contrib:+.4f} {direction}")

# TEST 4: Global Feature Importance
print("\n" + "─" * 70)
print("TEST 4: Global Feature Importance (Mean |SHAP|)")
print("─" * 70)

sample_size = min(2000, len(X_test))
X_sample = X_test.sample(n=sample_size, random_state=42)

importance_df = explainer.global_importance(X_sample, max_samples=sample_size)

print(f"   Computed on {sample_size} test samples")
print(f"\n   Top 15 Features by Mean |SHAP|:")
for i, row in importance_df.head(15).iterrows():
    print(f"      {i+1:2d}. {row['feature']:25s} Mean={row['mean_abs_shap']:.4f}  Std={row['std_shap']:.4f}")

# TEST 5: Feature Importance Stability Over Time
print("\n" + "─" * 70)
print("TEST 5: Feature Importance Stability (CV over Time Windows)")
print("─" * 70)

test_df_with_features = test_df.copy()
test_df_with_features['X_index'] = test_df.index
test_df_with_features = test_df_with_features.sort_values('TransactionDT')

n_windows = 5
window_size = len(test_df_with_features) // n_windows
stability_results = []

for w in range(n_windows):
    start = w * window_size
    end = (w + 1) * window_size if w < n_windows - 1 else len(test_df_with_features)
    window_indices = test_df_with_features.iloc[start:end]['X_index'].values
    X_window = X_test.loc[window_indices]

    if len(X_window) > 100:
        imp = explainer.global_importance(X_window, max_samples=min(500, len(X_window)))
        stability_results.append(imp.set_index('feature')['mean_abs_shap'])

if stability_results:
    stability_df = pd.concat(stability_results, axis=1)
    stability_df.columns = [f'window_{i}' for i in range(len(stability_results))]
    stability_df['mean_importance'] = stability_df.mean(axis=1)
    stability_df['std_importance'] = stability_df.std(axis=1)
    stability_df['cv'] = stability_df['std_importance'] / (stability_df['mean_importance'] + 1e-8)
    stability_df = stability_df.sort_values('cv')

    print(f"   Computed across {len(stability_results)} time windows")
    print(f"\n   Most STABLE features (lowest CV):")
    for feat, row in stability_df.head(10).iterrows():
        status = "🟢 STABLE" if row['cv'] < 0.3 else ("🟡 MODERATE" if row['cv'] < 0.5 else "🔴 UNSTABLE")
        print(f"      {feat:25s} CV={row['cv']:.3f}  Mean={row['mean_importance']:.4f}  {status}")

    print(f"\n   Most UNSTABLE features (highest CV):")
    for feat, row in stability_df.tail(5).iterrows():
        status = "🟢 STABLE" if row['cv'] < 0.3 else ("🟡 MODERATE" if row['cv'] < 0.5 else "🔴 UNSTABLE")
        print(f"      {feat:25s} CV={row['cv']:.3f}  Mean={row['mean_importance']:.4f}  {status}")

# TEST 6: Waterfall Plot Data Structure
print("\n" + "─" * 70)
print("TEST 6: Waterfall Plot Data Structure")
print("─" * 70)

sample_idx = X_test.index[0]
x_sample = X_test.loc[sample_idx].to_frame().T
exp = explainer.explain_instance(x_sample, max_display=10)

print(f"   Instance: {sample_idx}")
print(f"   Prediction: {exp['prediction']:.4f}")
print(f"   Base Value: {exp['base_value']:.4f}")
print(f"   Contributions sum: {sum([c[1] for c in exp['feature_contributions']]):.4f}")
print(f"   Base + Sum = {exp['base_value'] + sum([c[1] for c in exp['feature_contributions']]):.4f}")
print(f"   Matches prediction: {abs(exp['base_value'] + sum([c[1] for c in exp['feature_contributions']]) - exp['prediction']) < 0.001}")

print(f"\n   Waterfall data (for plotting):")
for feat, contrib in exp['feature_contributions'][:8]:
    print(f"      {feat:25s} {contrib:+.4f}")

print("\n" + "=" * 70)
print("ALL SHAP EXPLANATION TESTS COMPLETED ✅")
print("=" * 70)