# Question 8: Coding - Data Preprocessing Implementation

## Question Details
- **Question Number**: 8
- **Question Type**: Code Implementation
- **Difficulty Level**: Easy
- **Learning Objective**: Implement basic data preprocessing steps
- **Estimated Time**: 10 minutes

## Question Text
Complete the following function that preprocesses house price data according to the chapter methodology. Fill in the missing code sections:

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def preprocess_house_data(train_data, test_data):
    """
    Preprocess house price data following the chapter approach.
    
    Args:
        train_data: pandas DataFrame with training data
        test_data: pandas DataFrame with test data
    
    Returns:
        X_train, y_train, X_test (all as numpy arrays)
    """
    # Combine train and test for consistent preprocessing
    all_features = pd.concat((train_data.iloc[:, 1:-1], test_data.iloc[:, 1:]))
    
    # Step 1: Handle missing numerical values
    numeric_features = all_features.select_dtypes(include=[np.number]).columns
    # TODO: Replace missing values with mean and standardize
    
    # Step 2: One-hot encode categorical features
    # TODO: Apply one-hot encoding with dummy_na=True
    
    # Step 3: Split back into train and test
    n_train = train_data.shape[0]
    # TODO: Split the processed features
    
    # Step 4: Extract and transform target
    # TODO: Apply log transformation to SalePrice
    
    return X_train, y_train, X_test
```

## Answer
**Complete Solution:**

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def preprocess_house_data(train_data, test_data):
    """
    Preprocess house price data following the chapter approach.
    
    Args:
        train_data: pandas DataFrame with training data
        test_data: pandas DataFrame with test data
    
    Returns:
        X_train, y_train, X_test (all as numpy arrays)
    """
    # Combine train and test for consistent preprocessing
    all_features = pd.concat((train_data.iloc[:, 1:-1], test_data.iloc[:, 1:]))
    
    # Step 1: Handle missing numerical values
    numeric_features = all_features.select_dtypes(include=[np.number]).columns
    all_features[numeric_features] = all_features[numeric_features].fillna(
        all_features[numeric_features].mean())
    
    # Standardize numerical features
    scaler = StandardScaler()
    all_features[numeric_features] = scaler.fit_transform(
        all_features[numeric_features])
    
    # Replace any remaining NaN with 0
    all_features[numeric_features] = all_features[numeric_features].fillna(0)
    
    # Step 2: One-hot encode categorical features
    all_features = pd.get_dummies(all_features, dummy_na=True)
    
    # Step 3: Split back into train and test
    n_train = train_data.shape[0]
    X_train = all_features[:n_train].values.astype(float)
    X_test = all_features[n_train:].values.astype(float)
    
    # Step 4: Extract and transform target
    y_train = np.log(train_data['SalePrice'].values)
    
    return X_train, y_train, X_test
```

## Explanation

### Key Implementation Points:

1. **Missing Value Handling**: Use `.fillna()` with mean for numerical features
2. **Standardization**: Apply StandardScaler to ensure zero mean and unit variance
3. **One-hot Encoding**: `pd.get_dummies(dummy_na=True)` handles categorical features and creates indicator for missing values
4. **Target Transformation**: `np.log()` converts absolute errors to relative errors
5. **Consistent Preprocessing**: Process train and test together to ensure same feature columns

### Common Mistakes to Avoid:
- Fitting scaler only on train data (causes train/test inconsistency)
- Forgetting to handle categorical missing values with `dummy_na=True`
- Not applying log transformation to target variable
- Incorrect indexing when splitting features back

## Related Concepts
- Data preprocessing pipeline
- Train/test consistency
- Feature standardization
- Categorical encoding
- Target variable transformation