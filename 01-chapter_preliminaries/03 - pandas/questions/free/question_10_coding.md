# Question 10: Practical Coding Implementation

**Question Type:** Coding Exercise  
**Difficulty Level:** Medium-Hard  
**Learning Objective:** Test practical implementation of complete data preprocessing pipeline  
**Estimated Time:** 15 minutes  

## Question:
You are given the following code that attempts to preprocess a dataset for machine learning. However, it contains **3 deliberate mistakes**. 

**Part A:** Identify and fix the 3 mistakes in the code.
**Part B:** Assuming all three fixes from Part A are applied, predict what the final tensor shapes will be (i.e., the shapes of `X` and `y` after the corrected code runs).
**Part C:** Add code to handle the case where the target variable also has missing values.

```python
import pandas as pd
import torch

# Create sample dataset
data = {
    'Size': [1200, None, 800, 1500, None],
    'Type': ['House', 'Apartment', None, 'House', 'Condo'], 
    'Price': [300000, 250000, 180000, 420000, 275000]
}
df = pd.DataFrame(data)

# Attempt to preprocess
inputs = df.iloc[:, 0:2]  # Size and Type columns
targets = df.iloc[:, 2]   # Price column

# Handle categorical data - MISTAKE 1 is here
inputs_encoded = pd.get_dummies(inputs)

# Handle numerical missing values - MISTAKE 2 is here
inputs_final = inputs_encoded.fillna(inputs.mean())

# Convert to tensors - MISTAKE 3 is here
X = torch.tensor(inputs_final)
y = torch.tensor(targets)

print(f"Input shape: {X.shape}")
print(f"Target shape: {y.shape}")
```

## Expected Answer:

**Part A: Identifying and fixing the 3 mistakes:**

**MISTAKE 1:** `pd.get_dummies(inputs)` doesn't handle NaN values in categorical columns properly
**Fix:** Use `pd.get_dummies(inputs, dummy_na=True)` to create a separate column for missing categorical values

**MISTAKE 2:** `inputs_encoded.fillna(inputs.mean())` tries to use mean of original inputs instead of encoded inputs
**Fix:** Use `inputs_encoded.fillna(inputs_encoded.mean())` to use the mean of the encoded DataFrame

**MISTAKE 3:** `torch.tensor()` requires explicit data type specification for proper conversion
**Fix:** Use `torch.tensor(inputs_final.to_numpy(dtype=float))` and `torch.tensor(targets.to_numpy(dtype=float))`

**Corrected code:**
```python
import pandas as pd
import torch

# Create sample dataset
data = {
    'Size': [1200, None, 800, 1500, None],
    'Type': ['House', 'Apartment', None, 'House', 'Condo'], 
    'Price': [300000, 250000, 180000, 420000, 275000]
}
df = pd.DataFrame(data)

# Preprocess
inputs = df.iloc[:, 0:2]  # Size and Type columns
targets = df.iloc[:, 2]   # Price column

# Handle categorical data with missing values
inputs_encoded = pd.get_dummies(inputs, dummy_na=True)  # FIX 1

# Handle numerical missing values
inputs_final = inputs_encoded.fillna(inputs_encoded.mean())  # FIX 2

# Convert to tensors
X = torch.tensor(inputs_final.to_numpy(dtype=float))  # FIX 3
y = torch.tensor(targets.to_numpy(dtype=float))       # FIX 3

print(f"Input shape: {X.shape}")
print(f"Target shape: {y.shape}")
```

**Part B: Final tensor shapes after correction:**
- **Input tensor (X) shape:** `torch.Size([5, 5])`
  - 5 samples (rows)
  - 5 features: Size, Type_Apartment, Type_Condo, Type_House, Type_nan
- **Target tensor (y) shape:** `torch.Size([5])`
  - 5 target values (one per sample)

**Part C: Handling missing target values:**
```python
# Additional code to handle missing target values
# Option 1: Remove rows with missing targets
mask = ~targets.isna()
inputs_final_clean = inputs_final[mask]
targets_clean = targets[mask]

# Convert cleaned data to tensors
X_clean = torch.tensor(inputs_final_clean.to_numpy(dtype=float))
y_clean = torch.tensor(targets_clean.to_numpy(dtype=float))

# Option 2: Impute missing target values (less common)
# targets_imputed = targets.fillna(targets.mean())
# y_imputed = torch.tensor(targets_imputed.to_numpy(dtype=float))

print(f"Clean input shape: {X_clean.shape}")
print(f"Clean target shape: {y_clean.shape}")
```

## Detailed Explanation:

**Understanding the mistakes:**
1. **Categorical NaN handling:** Without `dummy_na=True`, pandas drops rows with NaN in categorical columns during one-hot encoding, leading to misaligned data
2. **Mean calculation scope:** The mean should be calculated on the encoded DataFrame, not the original mixed-type DataFrame
3. **Tensor conversion:** PyTorch tensors require explicit NumPy conversion and data type specification for reliable conversion from pandas

**Key learning points:**
- Order of operations matters in preprocessing pipelines
- Different data types require different handling strategies
- Proper tensor conversion requires explicit type management
- Missing target values require special consideration (usually removal)

**Reference to Material:** This exercise combines all major concepts from Section 2.2.2 (missing value handling, one-hot encoding, imputation) and Section 2.2.3 (tensor conversion).

## Related Concepts/Topics:
- Debugging preprocessing pipelines
- Data shape consistency
- PyTorch tensor operations
- End-to-end ML data preparation
- Common preprocessing errors and solutions