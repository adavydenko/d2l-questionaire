# Question 9: Application - Data Leakage Detection

## Difficulty Level: Medium

## Learning Objective
Test ability to identify potential data leakage scenarios in preprocessing and model validation pipelines.

## Question
A student implements the house price prediction pipeline but makes several mistakes that could lead to data leakage. Identify which scenarios represent data leakage and explain the correct approach.

**Scenario A:** The student calculates feature means and standard deviations using the entire dataset (train + test), then applies standardization to both training and test sets.

**Scenario B:** For one-hot encoding, the student determines all possible categorical values from the combined dataset before creating dummy variables.

**Scenario C:** In cross-validation, the student applies feature selection by removing features with low correlation to target price using the entire training set before splitting into folds.

**Scenario D:** The student replaces missing values in the "LotFrontage" feature using the median calculated from only the current training fold.

**For each scenario:**
1. Is this data leakage? (Yes/No)
2. Why or why not?
3. What is the correct approach?

## Correct Answers

**Scenario A: YES - Data Leakage**

**Why:** Using test set statistics to normalize training data violates the fundamental principle that test data should be completely unseen during training.

**Problems:**
- Test set information "leaks" into training preprocessing
- Model indirectly learns test set characteristics
- Overly optimistic performance estimates

**Correct approach:** Calculate statistics (mean, std) only from training data, apply same transformation to test data.

```python
# Correct
X_train_scaled = (X_train - X_train.mean()) / X_train.std()
X_test_scaled = (X_test - X_train.mean()) / X_train.std()  # Use training stats
```

**Scenario B: YES - Data Leakage**

**Why:** Using test set to determine categorical levels means model preprocessing depends on unseen data.

**Problems:**
- Test set categories influence training feature space
- May create features that wouldn't exist in real deployment
- Unrealistic performance evaluation

**Correct approach:** Determine categorical levels only from training data, handle unseen test categories appropriately.

```python
# Correct
encoder.fit(X_train)  # Only fit on training data
X_train_encoded = encoder.transform(X_train)
X_test_encoded = encoder.transform(X_test)  # May have unknown categories
```

**Scenario C: YES - Data Leakage**

**Why:** Feature selection using entire training set before cross-validation allows information from validation folds to influence feature selection.

**Problems:**
- Validation data indirectly influences feature selection
- Overestimates model performance
- Features selected based on validation data they'll be tested on

**Correct approach:** Perform feature selection within each cross-validation fold.

```python
# Correct: Feature selection inside CV loop
for train_idx, val_idx in kfold.split(X):
    X_fold_train, X_fold_val = X[train_idx], X[val_idx]
    # Select features using only X_fold_train
    selected_features = select_features(X_fold_train, y[train_idx])
    # Apply to both train and validation
```

**Scenario D: NO - Not Data Leakage**

**Why:** Using only current training fold statistics for imputation is correct and prevents leakage.

**Explanation:**
- Validation fold data remains completely unseen during preprocessing
- Each fold's preprocessing is independent
- Mimics real-world scenario where only training data is available

**Note:** This is the correct approach, though it may lead to slight performance variations across folds due to different imputation values.

## Detailed Explanation

**Data leakage definition:** Any scenario where information from the validation/test set influences model training, preprocessing, or selection.

**Why it matters:**
- **Overoptimistic estimates:** Models appear better than they actually are
- **Poor generalization:** Performance drops significantly on truly unseen data
- **Invalid comparisons:** Can't trust model evaluation results

**General principle:** The test/validation set should be treated as completely unavailable until final evaluation.

## Estimated Time to Answer
15-18 minutes

## Related Concepts/Topics
- Data leakage prevention
- Proper cross-validation procedures
- Train/test data isolation
- Preprocessing pipeline design
- Feature selection timing