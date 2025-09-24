# Question 12: Coding Exercise - Fix the Preprocessing Bug

## Difficulty Level: Medium (Coding)

## Learning Objective
Test practical coding skills and ability to identify and fix common preprocessing errors in machine learning pipelines.

## Question
A student implemented the house price preprocessing pipeline but introduced several bugs. The code runs without errors but produces poor model performance. Identify and fix the bugs in the following code:

```python
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def preprocess_housing_data(train_df, test_df):
    """
    Preprocess housing data for machine learning.
    This code has bugs - find and fix them!
    """
    # Remove ID column
    train_features = train_df.drop(columns=['Id', 'SalePrice'])
    test_features = test_df.drop(columns=['Id'])
    train_labels = train_df['SalePrice']
    
    # Combine datasets for preprocessing
    all_features = pd.concat([train_features, test_features])
    
    # Handle missing values
    all_features = all_features.fillna(all_features.mean())
    
    # Standardize numerical features
    numerical_cols = all_features.select_dtypes(include=['int64', 'float64']).columns
    scaler = StandardScaler()
    all_features[numerical_cols] = scaler.fit_transform(all_features[numerical_cols])
    
    # One-hot encode categorical features
    categorical_cols = all_features.select_dtypes(include=['object']).columns
    all_features = pd.get_dummies(all_features, columns=categorical_cols)
    
    # Split back into train and test
    train_processed = all_features[:len(train_features)]
    test_processed = all_features[len(train_features):]
    
    # Convert to tensors
    X_train = torch.tensor(train_processed.values, dtype=torch.float32)
    y_train = torch.tensor(train_labels.values, dtype=torch.float32)
    X_test = torch.tensor(test_processed.values, dtype=torch.float32)
    
    return X_train, y_train, X_test

# Usage
# X_train, y_train, X_test = preprocess_housing_data(train_df, test_df)
```

**Part A (5 points):** Identify at least 3 bugs in the code above. For each bug:
1. Describe the problem
2. Explain why it's incorrect
3. Show the corrected code

**Part B (5 points):** The student reports that their model predictions are all very similar values (e.g., all around 180,000). What might be causing this, and how would you modify the preprocessing to fix it?

**Part C (5 points):** Write a test function that validates the preprocessing pipeline works correctly. Include at least 3 different test cases.

## Correct Answers

## Part A: Bug Identification and Fixes

### Bug 1: Data Leakage in Preprocessing
**Problem:** Combining train and test data for preprocessing statistics
```python
# WRONG: Uses test data for computing statistics
all_features = pd.concat([train_features, test_features])
all_features = all_features.fillna(all_features.mean())  # Uses test data mean!
scaler.fit_transform(all_features[numerical_cols])       # Uses test data stats!
```

**Why incorrect:** This violates the fundamental ML principle that test data should be completely unseen during training. The model indirectly learns test set statistics.

**Fix:**
```python
# CORRECT: Compute statistics only from training data
# Handle missing values
train_means = train_features.select_dtypes(include=['int64', 'float64']).mean()
train_features_filled = train_features.fillna(train_means)
test_features_filled = test_features.fillna(train_means)  # Use training means

# Standardize using training statistics
scaler = StandardScaler()
scaler.fit(train_features_filled[numerical_cols])  # Fit only on training
train_features_filled[numerical_cols] = scaler.transform(train_features_filled[numerical_cols])
test_features_filled[numerical_cols] = scaler.transform(test_features_filled[numerical_cols])
```

### Bug 2: Incorrect Missing Value Handling for Categorical Features
**Problem:** Using `fillna(mean())` on entire dataset including categorical features
```python
# WRONG: mean() doesn't work for categorical features
all_features = all_features.fillna(all_features.mean())
```

**Why incorrect:** Categorical features (strings) don't have a meaningful "mean". This either throws an error or fills with NaN.

**Fix:**
```python
# CORRECT: Handle numerical and categorical separately
numerical_cols = train_features.select_dtypes(include=['int64', 'float64']).columns
categorical_cols = train_features.select_dtypes(include=['object']).columns

# Fill numerical with mean, categorical with mode or 'Unknown'
train_num_means = train_features[numerical_cols].mean()
train_cat_modes = train_features[categorical_cols].mode().iloc[0]

train_features[numerical_cols] = train_features[numerical_cols].fillna(train_num_means)
train_features[categorical_cols] = train_features[categorical_cols].fillna(train_cat_modes)

test_features[numerical_cols] = test_features[numerical_cols].fillna(train_num_means)
test_features[categorical_cols] = test_features[categorical_cols].fillna(train_cat_modes)
```

### Bug 3: Missing Log Transformation of Target Variable
**Problem:** No log transformation of house prices
```python
# WRONG: Uses raw prices
y_train = torch.tensor(train_labels.values, dtype=torch.float32)
```

**Why incorrect:** The chapter emphasizes using log-scale for house prices to focus on relative rather than absolute errors. Raw prices have huge variance and make training unstable.

**Fix:**
```python
# CORRECT: Apply log transformation
y_train = torch.log(torch.tensor(train_labels.values, dtype=torch.float32))
```

### Bug 4: Inconsistent One-Hot Encoding Between Train/Test
**Problem:** One-hot encoding train and test separately can create different feature sets
```python
# WRONG: May create different columns in train vs test
train_processed = pd.get_dummies(train_features)
test_processed = pd.get_dummies(test_features)
```

**Why incorrect:** If test set has categorical values not seen in training (or vice versa), the feature matrices will have different shapes.

**Fix:**
```python
# CORRECT: Ensure consistent encoding
from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder(sparse=False, handle_unknown='ignore')
encoder.fit(train_features[categorical_cols])

train_cat_encoded = encoder.transform(train_features[categorical_cols])
test_cat_encoded = encoder.transform(test_features[categorical_cols])

# Combine with numerical features
train_processed = np.hstack([train_features[numerical_cols].values, train_cat_encoded])
test_processed = np.hstack([test_features[numerical_cols].values, test_cat_encoded])
```

## Part B: Similar Predictions Diagnosis

**Likely Cause:** The model is predicting in log-space but the student is interpreting as raw prices, OR insufficient feature standardization is causing poor learning.

**Diagnosis Steps:**
1. **Check target transformation:** Are predictions in log-space? Need `torch.exp(predictions)` to convert back
2. **Verify feature scaling:** Poor standardization can cause gradient problems
3. **Examine feature variance:** Some features might dominate others

**Solution:**
```python
# Ensure proper target handling
def predict_price(model, X):
    log_predictions = model(X)
    return torch.exp(log_predictions)  # Convert back to price scale

# Add feature variance check
def validate_preprocessing(X_processed):
    feature_stds = X_processed.std(dim=0)
    print(f"Feature std range: {feature_stds.min():.3f} to {feature_stds.max():.3f}")
    if feature_stds.max() > 10 * feature_stds.min():
        print("WARNING: Large variance differences between features")
```

## Part C: Test Function

```python
import numpy as np
import pandas as pd
import torch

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
        print("✓ No data leakage test passed")
    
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
        print("✓ Missing value handling test passed")
    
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
        print("✓ Feature consistency test passed")
    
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
        print("✓ Log transformation test passed")
    
    # Run all tests
    try:
        test_no_data_leakage()
        test_missing_value_handling()
        test_feature_consistency()
        test_log_transformation()
        print("\n🎉 All preprocessing tests passed!")
    except AssertionError as e:
        print(f"\n❌ Test failed: {e}")
    except Exception as e:
        print(f"\n💥 Unexpected error: {e}")

# Run the tests
test_preprocessing_pipeline()
```

## Detailed Explanation

This coding exercise tests multiple critical concepts:

**Data Leakage Prevention:** The most serious bug - using test data for preprocessing statistics violates the fundamental principle of ML evaluation.

**Proper Missing Value Handling:** Different data types require different imputation strategies.

**Target Transformation:** Log scaling is crucial for house prices due to their wide range and the desire to focus on relative errors.

**Feature Engineering Consistency:** Train and test sets must have identical feature representations.

**Testing Best Practices:** Comprehensive test suites catch preprocessing bugs before they affect model performance.

## Estimated Time to Answer
25-30 minutes

## Related Concepts/Topics
- Data preprocessing pipelines
- Data leakage prevention
- Missing value imputation
- Feature scaling and normalization
- One-hot encoding
- Unit testing for ML pipelines