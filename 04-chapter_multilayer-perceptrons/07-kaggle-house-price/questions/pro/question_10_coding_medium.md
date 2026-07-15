# Question 10: Coding - Bug Fix Challenge

## Question Details
- **Question Number**: 10
- **Question Type**: Debug/Fix Code
- **Difficulty Level**: Medium
- **Learning Objective**: Identify and fix common preprocessing bugs
- **Estimated Time**: 12 minutes

## Question Text
The following code attempts to preprocess house price data but contains **exactly four bugs**. At least one bug is a **structural/design-level error** (i.e., the overall sequence of operations is wrong, not just a single API call). The remaining bugs are API-misuse or missing-argument errors. Identify and fix all four bugs:

```python
import pandas as pd
import numpy as np
import torch

def buggy_preprocess(train_data, test_data):
    # Remove ID column
    train_features = train_data.drop(['Id'], axis=1)
    test_features = test_data.drop(['Id'], axis=1)
    
    # Extract target and apply log transformation
    y_train = np.log(train_features['SalePrice'])
    train_features = train_features.drop(['SalePrice'], axis=1)
    
    # Handle missing values for numerical features
    numeric_cols = train_features.select_dtypes(include=[np.number]).columns
    train_features[numeric_cols] = train_features[numeric_cols].fillna(
        train_features[numeric_cols].mean())
    test_features[numeric_cols] = test_features[numeric_cols].fillna(
        train_features[numeric_cols].mean())
    
    # Standardize numerical features
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    train_features[numeric_cols] = scaler.fit_transform(train_features[numeric_cols])
    test_features[numeric_cols] = scaler.fit_transform(test_features[numeric_cols])
    
    # One-hot encode categorical features
    train_features = pd.get_dummies(train_features)
    test_features = pd.get_dummies(test_features)
    
    # Replace remaining NaN with 0
    train_features = train_features.fillna(0)
    test_features = test_features.fillna(0)
    
    return train_features.values, y_train.values, test_features.values
```

## Answer
**Bugs Identified and Fixed:**

```python
import pandas as pd
import numpy as np
import torch

def fixed_preprocess(train_data, test_data):
    # Remove ID column
    train_features = train_data.drop(['Id'], axis=1)
    test_features = test_data.drop(['Id'], axis=1)
    
    # Extract target and apply log transformation
    y_train = np.log(train_features['SalePrice'])
    train_features = train_features.drop(['SalePrice'], axis=1)
    
    # BUG FIX 1: Combine train and test for consistent preprocessing
    all_features = pd.concat([train_features, test_features], ignore_index=True)
    
    # Handle missing values for numerical features
    numeric_cols = all_features.select_dtypes(include=[np.number]).columns
    all_features[numeric_cols] = all_features[numeric_cols].fillna(
        all_features[numeric_cols].mean())
    
    # Standardize numerical features
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    # BUG FIX 2: Fit scaler on combined data, not separately
    all_features[numeric_cols] = scaler.fit_transform(all_features[numeric_cols])
    
    # BUG FIX 3: Handle categorical features before one-hot encoding
    # One-hot encode categorical features with dummy_na=True
    all_features = pd.get_dummies(all_features, dummy_na=True)
    
    # Replace remaining NaN with 0
    all_features = all_features.fillna(0)
    
    # BUG FIX 4: Split back into train and test sets
    n_train = len(train_features)
    train_features_processed = all_features[:n_train]
    test_features_processed = all_features[n_train:]
    
    return train_features_processed.values, y_train.values, test_features_processed.values
```

## Bugs Explained

### Bug 1: Inconsistent Preprocessing
**Problem**: Train and test sets processed separately
**Issue**: 
- Different feature means for imputation
- Different standardization parameters
- Different one-hot encoding columns

**Fix**: Combine datasets before preprocessing, split after

### Bug 2: Separate Scaler Fitting
**Problem**: `scaler.fit_transform()` called on both train and test
**Issue**: 
- Test set gets its own mean/std normalization
- Creates data leakage and inconsistent scaling

**Fix**: Fit scaler once on combined data

### Bug 3: Missing `dummy_na=True`
**Problem**: One-hot encoding doesn't handle missing categorical values
**Issue**: 
- Missing categorical values become NaN after encoding
- Information about "missingness" is lost

**Fix**: Use `pd.get_dummies(dummy_na=True)`

### Bug 4: Separate One-Hot Encoding Creates Feature Mismatch
**Problem**: `pd.get_dummies()` called independently on train and test features
**Issue**: 
- If train and test have different categorical values, they produce different column sets
- The model expects consistent feature counts; train might have columns that test lacks, or vice versa
- This causes runtime shape errors when the trained model is applied to test data

**Fix**: Combine datasets before one-hot encoding, then split back using the original train size to ensure both sets have identical columns

### Additional Considerations
- Order of operations matters: handle missing values before standardization
- Always validate that train and test feature shapes match after preprocessing
- Combining datasets before any encoding step is the safest way to guarantee feature alignment

## Related Concepts
- Data leakage prevention
- Consistent preprocessing pipelines
- Train/test data handling
- Feature engineering best practices
- Debugging machine learning pipelines