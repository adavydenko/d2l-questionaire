# HARNESS for: question_12_coding.md (same folder)
# QUESTION-SHA256: 399484f77c3e109f86abc9712675b00d1d016ed4154d5ed8f1140a81c96d0b3a
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 04-chapter_multilayer-perceptrons/07-kaggle-house-price/questions/free/question_12_coding.md
Question 12: Coding Exercise - Fix the Preprocessing Bug

Tests Part C: test_preprocessing_pipeline() which validates the FIXED preprocess_housing_data function.
The question expects users to implement a FIXED version. We test that version here.
"""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# ----- FIXED implementation (the correct answer to Part A bugs) -----
def preprocess_housing_data(train_df, test_df):
    """
    Fixed version of preprocess_housing_data.
    Fixes:
    1. No data leakage - compute stats from train only
    2. Handle categorical and numerical separately for missing values
    3. Log-transform target variable
    4. Consistent one-hot encoding using training data vocab
    """
    # Remove ID column
    train_features = train_df.drop(columns=['Id', 'SalePrice'])
    test_features = test_df.drop(columns=['Id'])
    train_labels = train_df['SalePrice']

    # Identify column types from training data
    numerical_cols = train_features.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = train_features.select_dtypes(include=['object']).columns.tolist()

    # Bug 1+2 Fix: Handle missing values using training stats only, handle types separately
    train_num_means = train_features[numerical_cols].mean()
    train_features_num = train_features[numerical_cols].fillna(train_num_means)
    test_features_num = test_features[numerical_cols].fillna(train_num_means)

    if categorical_cols:
        train_cat_modes = train_features[categorical_cols].mode().iloc[0]
        train_features_cat = train_features[categorical_cols].fillna(train_cat_modes)
        test_features_cat = test_features[categorical_cols].fillna(train_cat_modes)
    else:
        train_features_cat = None
        test_features_cat = None

    # Bug 1 Fix: Standardize using training statistics only
    scaler = StandardScaler()
    if len(numerical_cols) > 0:
        train_num_scaled = scaler.fit_transform(train_features_num)
        test_num_scaled = scaler.transform(test_features_num)
    else:
        train_num_scaled = train_features_num.values
        test_num_scaled = test_features_num.values

    # Bug 4 Fix: Consistent one-hot encoding using training vocab only
    if categorical_cols and train_features_cat is not None:
        encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        encoder.fit(train_features_cat)
        train_cat_encoded = encoder.transform(train_features_cat)
        test_cat_encoded = encoder.transform(test_features_cat)

        train_array = np.hstack([train_num_scaled, train_cat_encoded])
        test_array = np.hstack([test_num_scaled, test_cat_encoded])
    else:
        train_array = train_num_scaled
        test_array = test_num_scaled

    # Convert to tensors
    X_train = torch.tensor(train_array, dtype=torch.float32)
    # Bug 3 Fix: Log-transform target variable
    y_train = torch.log(torch.tensor(train_labels.values, dtype=torch.float32))
    X_test = torch.tensor(test_array, dtype=torch.float32)

    return X_train, y_train, X_test


# ----- Part C: Test function from the answer key -----
def test_preprocessing_pipeline():
    """
    Test suite for housing data preprocessing pipeline.
    """

    def test_no_data_leakage():
        """Test that test data doesn't influence training statistics."""
        # Create mock data with known statistics
        train_data = pd.DataFrame({
            'Id': [1, 2, 3],
            'feature1': [1.0, 2.0, 3.0],  # mean=2.0
            'SalePrice': [100000, 200000, 300000]
        })
        test_data = pd.DataFrame({
            'Id': [4, 5],
            'feature1': [100.0, 200.0]  # mean=150.0 (very different!)
        })

        X_train, y_train, X_test = preprocess_housing_data(train_data, test_data)

        # Test data should be normalized using training stats (mean=2.0)
        # If using test stats, X_test would be around [-1, 1]
        # If using train stats, X_test should be around [98, 198] after normalization
        expected_test_normalized = (np.array([100.0, 200.0]) - 2.0) / np.std([1.0, 2.0, 3.0])

        assert not np.allclose(X_test[:, 0].numpy(), [-1, 1], atol=0.1), \
            "Data leakage detected: test data used for normalization"
        print("CLAIM 1 - No data leakage test: PASSED")
        print(f"  X_test[:, 0] = {X_test[:, 0].numpy()}")
        print(f"  expected_test_normalized = {expected_test_normalized}")

    def test_missing_value_handling():
        """Test that missing values are handled correctly."""
        train_data = pd.DataFrame({
            'Id': [1, 2, 3],
            'feature1': [1.0, 2.0, np.nan],  # Missing value
            'category': ['A', 'B', None],    # Missing categorical
            'SalePrice': [100000, 200000, 150000]
        })
        test_data = pd.DataFrame({
            'Id': [4, 5],
            'feature1': [np.nan, 5.0],       # Missing in test
            'category': [None, 'C']          # New category + missing
        })

        X_train, y_train, X_test = preprocess_housing_data(train_data, test_data)

        # Should have no NaN values in output
        assert not torch.isnan(X_train).any(), "Training data contains NaN"
        assert not torch.isnan(X_test).any(), "Test data contains NaN"
        assert not torch.isnan(y_train).any(), "Training labels contain NaN"
        print("CLAIM 2 - Missing value handling test: PASSED")
        print(f"  X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")
        print(f"  No NaN in X_train: {not torch.isnan(X_train).any().item()}")
        print(f"  No NaN in X_test: {not torch.isnan(X_test).any().item()}")
        print(f"  No NaN in y_train: {not torch.isnan(y_train).any().item()}")

    def test_feature_consistency():
        """Test that train and test have same number of features."""
        train_data = pd.DataFrame({
            'Id': [1, 2],
            'cat1': ['A', 'B'],
            'cat2': ['X', 'Y'],
            'SalePrice': [100000, 200000]
        })
        test_data = pd.DataFrame({
            'Id': [3, 4],
            'cat1': ['A', 'C'],  # 'C' not in training
            'cat2': ['Z', 'Y']   # 'Z' not in training
        })

        X_train, y_train, X_test = preprocess_housing_data(train_data, test_data)

        assert X_train.shape[1] == X_test.shape[1], \
            f"Feature mismatch: train {X_train.shape[1]}, test {X_test.shape[1]}"
        print("CLAIM 3 - Feature consistency test: PASSED")
        print(f"  X_train.shape = {X_train.shape}, X_test.shape = {X_test.shape}")

    def test_log_transformation():
        """Test that labels are log-transformed."""
        train_data = pd.DataFrame({
            'Id': [1, 2],
            'feature1': [1.0, 2.0],
            'SalePrice': [100000, 200000]
        })
        test_data = pd.DataFrame({
            'Id': [3],
            'feature1': [1.5]
        })

        X_train, y_train, X_test = preprocess_housing_data(train_data, test_data)

        # Check if labels are in reasonable log range (log(100000) ≈ 11.5)
        assert y_train.min() > 5 and y_train.max() < 20, \
            f"Labels don't appear to be log-transformed: range {y_train.min():.2f} to {y_train.max():.2f}"
        print("CLAIM 4 - Log transformation test: PASSED")
        print(f"  y_train raw prices: [100000, 200000]")
        print(f"  y_train after log: {y_train.numpy()}")
        print(f"  log(100000) = {np.log(100000):.4f}, log(200000) = {np.log(200000):.4f}")
        print(f"  y_train.min()={y_train.min():.4f} > 5: {y_train.min().item() > 5}")
        print(f"  y_train.max()={y_train.max():.4f} < 20: {y_train.max().item() < 20}")

    # Run all tests
    try:
        test_no_data_leakage()
        test_missing_value_handling()
        test_feature_consistency()
        test_log_transformation()
        print("\nAll 4 preprocessing tests passed!")
    except AssertionError as e:
        print(f"\nTest FAILED: {e}")
        raise
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        raise


# Part B: validate_preprocessing function from answer key
def predict_price(model, X):
    log_predictions = model(X)
    return torch.exp(log_predictions)

def validate_preprocessing(X_processed):
    feature_stds = X_processed.std(dim=0)
    print(f"Feature std range: {feature_stds.min():.3f} to {feature_stds.max():.3f}")
    if feature_stds.max() > 10 * feature_stds.min():
        print("WARNING: Large variance differences between features")

print("=" * 60)
print("Testing Part C: test_preprocessing_pipeline()")
print("=" * 60)
test_preprocessing_pipeline()

print("\n" + "=" * 60)
print("Testing Part B: validate_preprocessing()")
print("=" * 60)
# Create a sample tensor with standard-ish values
X_sample = torch.randn(10, 5)
validate_preprocessing(X_sample)
print("CLAIM 5 - validate_preprocessing runs without error: PASSED")
