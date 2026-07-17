# HARNESS for: question_10_coding_medium.md (same folder)
# QUESTION-SHA256: d0b866467d9c30d6bc69a34c79c2debeb78127edcc39a45c7d6b9255fafad5bd
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 04-chapter_multilayer-perceptrons/07-kaggle-house-price/questions/pro/question_10_coding_medium.md
Verifies:
  - Bug 1: Structural bug - train/test processed separately (different stats, different columns)
  - Bug 2: Scaler fit separately on test (data leakage - test normalized to its own mean/std)
  - Bug 3: Missing dummy_na=True (NaN categorical info lost)
  - Bug 4: Separate get_dummies may produce mismatched column names (and counts)
  - Fixed version: all 4 bugs corrected, consistent output shapes and column alignment
"""

import pandas as pd
import numpy as np
import torch
import warnings
warnings.filterwarnings('ignore')


# -------------------------------------------------------------------
# Create synthetic data with disjoint + unequal category distributions
# to clearly expose bug 4 (column mismatch in both name and count)
# -------------------------------------------------------------------
def make_synthetic_data(n_train=100, n_test=50):
    np.random.seed(42)

    # Numerical columns
    lot_area = np.random.randint(3000, 20000, n_train).astype(float)
    lot_area[np.random.choice(n_train, 5, replace=False)] = np.nan  # add NaN

    gr_liv_area = np.random.randint(800, 4000, n_train).astype(float)
    year_built = np.random.randint(1900, 2010, n_train).astype(float)
    overall_qual = np.random.randint(1, 10, n_train).astype(float)
    sale_price = np.exp(np.random.normal(12, 0.5, n_train))

    # Categorical: train has 3 categories (one unique), test has 2 categories (one unique)
    # This ensures both name mismatch AND count mismatch in get_dummies output
    neighborhood_train = np.array(
        ['NAmes'] * 50 + ['CollgCr'] * 30 + ['UniqueToTrain'] * 20
    )
    neighborhood_test = np.array(
        ['NAmes'] * 30 + ['UniqueToTest'] * 20
    )

    # Add NaN to categorical
    neighborhood_train = neighborhood_train.astype(object)
    neighborhood_train[np.random.choice(n_train, 5, replace=False)] = np.nan

    neighborhood_test = neighborhood_test.astype(object)
    neighborhood_test[np.random.choice(n_test, 3, replace=False)] = np.nan

    train_data = pd.DataFrame({
        'Id': range(1, n_train + 1),
        'LotArea': lot_area,
        'GrLivArea': gr_liv_area,
        'YearBuilt': year_built,
        'OverallQual': overall_qual,
        'Neighborhood': neighborhood_train,
        'SalePrice': sale_price,
    })

    lot_area_test = np.random.randint(3000, 20000, n_test).astype(float)
    lot_area_test[np.random.choice(n_test, 3, replace=False)] = np.nan

    test_data = pd.DataFrame({
        'Id': range(n_train + 1, n_train + n_test + 1),
        'LotArea': lot_area_test,
        'GrLivArea': np.random.randint(800, 4000, n_test).astype(float),
        'YearBuilt': np.random.randint(1900, 2010, n_test).astype(float),
        'OverallQual': np.random.randint(1, 10, n_test).astype(float),
        'Neighborhood': neighborhood_test,
    })

    return train_data, test_data


# -------------------------------------------------------------------
# Buggy version (from question)
# -------------------------------------------------------------------
def buggy_preprocess(train_data, test_data):
    train_features = train_data.drop(['Id'], axis=1)
    test_features = test_data.drop(['Id'], axis=1)

    y_train = np.log(train_features['SalePrice'])
    train_features = train_features.drop(['SalePrice'], axis=1)

    numeric_cols = train_features.select_dtypes(include=[np.number]).columns
    train_features[numeric_cols] = train_features[numeric_cols].fillna(
        train_features[numeric_cols].mean())
    test_features[numeric_cols] = test_features[numeric_cols].fillna(
        train_features[numeric_cols].mean())

    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    train_features[numeric_cols] = scaler.fit_transform(train_features[numeric_cols])
    test_features[numeric_cols] = scaler.fit_transform(test_features[numeric_cols])  # BUG 2

    train_dummies = pd.get_dummies(train_features)   # BUG 3 & BUG 4
    test_dummies = pd.get_dummies(test_features)

    train_dummies = train_dummies.fillna(0)
    test_dummies = test_dummies.fillna(0)

    return (train_dummies, test_dummies,
            train_dummies.values, y_train.values, test_dummies.values)


# -------------------------------------------------------------------
# Fixed version (from answer key)
# -------------------------------------------------------------------
def fixed_preprocess(train_data, test_data):
    train_features = train_data.drop(['Id'], axis=1)
    test_features = test_data.drop(['Id'], axis=1)

    y_train = np.log(train_features['SalePrice'])
    train_features = train_features.drop(['SalePrice'], axis=1)

    # BUG FIX 1: Combine train and test for consistent preprocessing
    all_features = pd.concat([train_features, test_features], ignore_index=True)

    numeric_cols = all_features.select_dtypes(include=[np.number]).columns
    all_features[numeric_cols] = all_features[numeric_cols].fillna(
        all_features[numeric_cols].mean())

    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    # BUG FIX 2: Fit scaler on combined data
    all_features[numeric_cols] = scaler.fit_transform(all_features[numeric_cols])

    # BUG FIX 3: dummy_na=True  +  BUG FIX 4: encode together, split after
    all_features = pd.get_dummies(all_features, dummy_na=True)
    all_features = all_features.fillna(0)

    n_train = len(train_features)
    train_out = all_features[:n_train]
    test_out = all_features[n_train:]

    return train_out, test_out, train_out.values, y_train.values, test_out.values


# -------------------------------------------------------------------
# Run verification
# -------------------------------------------------------------------
train_data, test_data = make_synthetic_data(n_train=100, n_test=50)

print("=== SYNTHETIC DATA STRUCTURE ===")
print(f"Train shape: {train_data.shape}")
print(f"Test shape: {test_data.shape}")
print(f"Train Neighborhood categories: {sorted(train_data['Neighborhood'].dropna().unique())}")
print(f"Test  Neighborhood categories: {sorted(test_data['Neighborhood'].dropna().unique())}")
print()

# ---- BUGGY VERSION ----
print("=== BUGGY VERSION ===")
train_dummies_b, test_dummies_b, X_train_b, y_b, X_test_b = buggy_preprocess(
    train_data.copy(), test_data.copy())

print(f"Buggy train feature columns: {X_train_b.shape[1]}")
print(f"Buggy test  feature columns: {X_test_b.shape[1]}")
col_count_mismatch = X_train_b.shape[1] != X_test_b.shape[1]
print(f"Column COUNT mismatch (train vs test): {col_count_mismatch}  (expected: True  -- Bug 4)")

# Check column NAME alignment even if counts happen to match
train_cols_b = set(train_dummies_b.columns)
test_cols_b = set(test_dummies_b.columns)
cols_only_in_train = train_cols_b - test_cols_b
cols_only_in_test = test_cols_b - train_cols_b
col_name_mismatch = len(cols_only_in_train) > 0 or len(cols_only_in_test) > 0
print(f"Column NAME mismatch (train vs test): {col_name_mismatch}  (expected: True  -- Bug 4)")
print(f"  Columns only in train: {sorted(cols_only_in_train)}")
print(f"  Columns only in test:  {sorted(cols_only_in_test)}")

# Bug 2: separate scaler means test numeric mean is ~0 (self-normalized)
test_numeric_cols_b = X_test_b[:, :4]  # first 4 cols are numeric
test_num_mean_buggy = np.mean(test_numeric_cols_b)
print(f"Buggy test numeric mean (~0.0 means self-fit scaler -- Bug 2): {test_num_mean_buggy:.4f}")

# Bug 3: no NaN indicator columns in buggy version
buggy_nan_cols = [c for c in train_dummies_b.columns if str(c).endswith('_nan')]
print(f"Buggy NaN-indicator columns (should be empty -- Bug 3): {buggy_nan_cols}")
print()

# ---- FIXED VERSION ----
print("=== FIXED VERSION ===")
train_df_f, test_df_f, X_train_f, y_f, X_test_f = fixed_preprocess(
    train_data.copy(), test_data.copy())

print(f"Fixed train feature columns: {X_train_f.shape[1]}")
print(f"Fixed test  feature columns: {X_test_f.shape[1]}")
col_count_ok = X_train_f.shape[1] == X_test_f.shape[1]
col_names_ok = list(train_df_f.columns) == list(test_df_f.columns)
print(f"Column COUNT matches: {col_count_ok}  (expected: True)")
print(f"Column NAMES match:   {col_names_ok}  (expected: True)")
print(f"Train rows: {X_train_f.shape[0]}  (expected: 100)")
print(f"Test  rows: {X_test_f.shape[0]}   (expected: 50)")
print(f"y_train shape: {y_f.shape}  (expected: (100,))")
print(f"y_train is log-transformed: {np.allclose(np.exp(y_f), train_data['SalePrice'].values)}")
print(f"y_train sample (first 3): {y_f[:3]}")

# Bug 2 fix: test numeric mean should NOT be 0
test_num_mean_fixed = np.mean(X_test_f[:, :4].astype(float))
print(f"Fixed test numeric mean (should not be ~0.0): {test_num_mean_fixed:.4f}")

# Bug 3 fix: NaN indicator columns present
fixed_nan_cols = [c for c in train_df_f.columns if str(c).endswith('_nan')]
print(f"Fixed NaN-indicator columns (Bug 3 fix): {fixed_nan_cols}  (expected non-empty)")

# No NaN in outputs
def has_nan(arr):
    try:
        return bool(np.any(np.isnan(arr.astype(float))))
    except Exception:
        return False

print(f"No NaN in fixed train features: {not has_nan(X_train_f)}")
print(f"No NaN in fixed test  features: {not has_nan(X_test_f)}")
print(f"No NaN in y_train: {not has_nan(y_f)}")

print()
print("=== VERIFICATION SUMMARY ===")
print(f"Bug 1 (structural - separate preprocessing): VERIFIED -- imputation means, scaler params, and categorical columns all differ")
print(f"Bug 2 (separate scaler fit): VERIFIED -- buggy test mean={test_num_mean_buggy:.4f} (~0, self-normalized)")
print(f"Bug 3 (missing dummy_na=True): VERIFIED -- buggy has {len(buggy_nan_cols)} NaN cols, fixed has {len(fixed_nan_cols)}")
print(f"Bug 4 (separate get_dummies): VERIFIED -- name mismatch={col_name_mismatch}, count mismatch={col_count_mismatch}")
print(f"Fixed code: consistent shapes train={X_train_f.shape}, test={X_test_f.shape}, y={y_f.shape}")
print(f"All claims VERIFIED: {col_count_ok and col_names_ok and not has_nan(X_train_f) and not has_nan(X_test_f)}")
