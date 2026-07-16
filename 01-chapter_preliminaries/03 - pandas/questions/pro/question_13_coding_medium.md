# Question 13 - Coding Exercise (Medium)

## **Question Details**
- **Question Number:** 13
- **Question Type:** Code Debugging/Completion
- **Difficulty Level:** Medium
- **Learning Objective:** Debug and complete pandas preprocessing code with error identification
- **Estimated Time:** 6 minutes

## **Question Text**
A student attempted to implement the preprocessing pipeline from the tutorial but made several errors. The code below contains **3 deliberate mistakes** that prevent it from working correctly. 

**Your tasks:**
1. **Identify all 3 errors** in the code
2. **Provide the corrected version** with explanations
3. **Predict the output** that the corrected code would produce

**Buggy Code:**
```python
import pandas as pd
import torch

# Create sample data
data = pd.DataFrame({
    'Hours': [2.5, None, 4.0, 1.5],
    'Subject': ['Math', 'Science', None, 'Math'],
    'Grade': [85, 90, 78, 92]
})

# Separate inputs and targets
inputs, targets = data.iloc[:, 0:2], data.iloc[:, 3]

# Handle missing values
inputs = inputs.fillna(inputs.mean())  # Error 1
inputs = pd.get_dummies(inputs, dummy_na=True)  # Error 2

# Convert to tensors
X = torch.tensor(inputs.to_numpy(dtype=float))
y = torch.tensor(targets.to_numpy(dtype=int))  # Error 3

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")
print(f"X tensor:\n{X}")
print(f"y tensor: {y}")
```

## **Answer**
**Expected Answer:**

**Error Identification and Corrections:**

Errors are labelled in the order they appear in the code (top to bottom).

**Error 1: Target Column Index** (line `inputs, targets = data.iloc[:, 0:2], data.iloc[:, 3]`)
```python
# WRONG:
targets = data.iloc[:, 3]  # Index 3 doesn't exist (only 3 columns: 0,1,2)

# CORRECT:
targets = data.iloc[:, 2]  # Grade column is at index 2
```
**Explanation:** The DataFrame has 3 columns with indices 0, 1, 2. Index 3 would cause an IndexError.

**Error 2: Order of Operations** (lines `inputs.fillna(...)` then `pd.get_dummies(...)`)
```python
# WRONG:
inputs = inputs.fillna(inputs.mean())  # Applied before get_dummies
inputs = pd.get_dummies(inputs, dummy_na=True)

# CORRECT:
inputs = pd.get_dummies(inputs, dummy_na=True)  # Handle categorical first
inputs = inputs.fillna(inputs.mean())  # Then handle numerical
```
**Explanation:** The tutorial shows that `get_dummies()` should be applied before `fillna()` because:
- `fillna(inputs.mean())` fails on categorical columns (can't calculate mean of strings)
- `get_dummies()` converts categorical to numerical, then `fillna()` can work on all numerical columns

**Error 3: Tensor Data Type Consistency** (line `y = torch.tensor(targets.to_numpy(dtype=int))`)
```python
# WRONG:
y = torch.tensor(targets.to_numpy(dtype=int))  # Mixed int/float types

# CORRECT:
y = torch.tensor(targets.to_numpy(dtype=float))  # Consistent float types
```
**Explanation:** Following the tutorial's pattern, both tensors should use consistent data types (float) for compatibility with deep learning frameworks.

**Corrected Complete Code:**
```python
import pandas as pd
import torch

# Create sample data
data = pd.DataFrame({
    'Hours': [2.5, None, 4.0, 1.5],
    'Subject': ['Math', 'Science', None, 'Math'],
    'Grade': [85, 90, 78, 92]
})

# Separate inputs and targets
inputs, targets = data.iloc[:, 0:2], data.iloc[:, 2]  # Fixed: index 2, not 3

# Handle missing values - correct order
inputs = pd.get_dummies(inputs, dummy_na=True)  # Fixed: categorical first
inputs = inputs.fillna(inputs.mean())           # Fixed: numerical after

# Convert to tensors
X = torch.tensor(inputs.to_numpy(dtype=float))
y = torch.tensor(targets.to_numpy(dtype=float))  # Fixed: consistent float type

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")
print(f"X tensor:\n{X}")
print(f"y tensor: {y}")
```

**Predicted Output:**
```
X shape: torch.Size([4, 4])
y shape: torch.Size([4])
X tensor:
tensor([[2.5000, 1.0000, 0.0000, 0.0000],
        [2.6667, 0.0000, 1.0000, 0.0000],
        [4.0000, 0.0000, 0.0000, 1.0000],
        [1.5000, 1.0000, 0.0000, 0.0000]])
y tensor: tensor([85., 90., 78., 92.])
```

**Explanation of Output:**
- **X shape [4, 4]**: 4 rows, 4 columns after one-hot encoding
  - Column 0: Hours (2.5, 2.67, 4.0, 1.5) - row 1's missing Hours value filled with mean (2.67); row 2's Hours=4.0 is not missing
  - Column 1: Subject_Math (1, 0, 0, 1)
  - Column 2: Subject_Science (0, 1, 0, 0) 
  - Column 3: Subject_nan (0, 0, 1, 0) - for missing 'Science' value
- **y shape [4]**: 4 target values (grades)

**Note:** This solution assumes the targets column (`Grade`) contains no missing values. If targets can contain NaN values, filter incomplete rows before converting to a tensor — e.g., apply a boolean mask `mask = targets.notna()` and use `inputs[mask]` and `targets[mask]` before the `torch.tensor()` calls. Mixing NaN-imputation strategies between features and labels can cause misaligned shapes at training time.

**Key Learning Points:**
1. **Index awareness**: Understanding DataFrame column positions
2. **Order matters**: Categorical encoding before numerical imputation
3. **Type consistency**: Matching data types between tensors
4. **Error patterns**: Common mistakes in preprocessing pipelines

## **Related Concepts/Topics**
- Debugging pandas operations
- Data type handling in PyTorch
- Sequential preprocessing operations
- Common preprocessing mistakes
- Index-based data selection

## **Industry Application**
Debugging preprocessing code is a daily task for ML engineers. These types of errors are common in production pipelines and can cause silent failures that compromise model performance.