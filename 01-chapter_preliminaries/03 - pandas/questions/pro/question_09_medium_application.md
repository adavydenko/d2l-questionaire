# Question 9 - Application (Medium)

## **Question Details**
- **Question Number:** 9
- **Question Type:** Practical Problem
- **Difficulty Level:** Medium
- **Learning Objective:** Apply the complete preprocessing pipeline from CSV to tensor format
- **Estimated Time:** 5 minutes

## **Question Text**
You're preparing data for a deep learning model to predict student performance. Your CSV file `student_data.csv` contains:

```
StudyHours,Subject,Previous_Grade,Final_Score
5.5,Math,A,92
NA,Science,B,78
7.2,Math,NA,85
3.1,English,C,71
NA,Science,NA,68
```

Using the preprocessing approach from the tutorial, write the complete pipeline to:
1. Load the data
2. Separate features from targets (Final_Score is the target)
3. Handle missing values appropriately
4. Convert to PyTorch tensors

Provide the code and explain the key decisions in your preprocessing choices.

## **Answer**
**Expected Answer:**

```python
# Step 1: Load the data
import pandas as pd
data = pd.read_csv('student_data.csv')
print("Original data:")
print(data)

# Step 2: Separate inputs and targets
inputs = data.iloc[:, 0:3]    # StudyHours, Subject, Previous_Grade
targets = data.iloc[:, 3]     # Final_Score

# Step 3: Handle categorical missing values first
inputs = pd.get_dummies(inputs, dummy_na=True)
print("\nAfter one-hot encoding:")
print(inputs)

# Step 4: Handle numerical missing values
inputs = inputs.fillna(inputs.mean())
print("\nAfter imputation:")
print(inputs)

# Step 5: Convert to PyTorch tensors
import torch
X = torch.tensor(inputs.to_numpy(dtype=float))
y = torch.tensor(targets.to_numpy(dtype=float))

print(f"\nTensor shapes: X={X.shape}, y={y.shape}")
print(f"X tensor:\n{X}")
print(f"y tensor: {y}")
```

**Key Preprocessing Decisions:**

1. **Categorical Handling:** Used `dummy_na=True` when calling `get_dummies()` because:
   - Previous_Grade has missing values (rows 2 and 4), so a `Previous_Grade_nan` indicator column is created (all ones indicate a missing grade)
   - Subject has no missing values, but `dummy_na=True` still creates a `Subject_nan` column (all zeros) for every categorical column — this is expected behavior in pandas 3.x
   - Preserving the missingness pattern for Previous_Grade may carry meaning (e.g., "new student" or "transferred student")

2. **Numerical Handling:** Used mean imputation for StudyHours:
   - Missing study hours likely represents random missingness (data entry issues)
   - Mean imputation (5.27 hours) provides reasonable estimate
   - Alternative could be median if distribution is skewed

3. **Order of Operations:** Applied `get_dummies()` before `fillna()` to ensure:
   - Categorical encoding happens first
   - Numerical imputation only applies to numerical columns
   - Avoids errors from trying to calculate means on categorical data

**Expected Output Structure:**

After `get_dummies(dummy_na=True)` there are 9 columns (note: pandas 3.x always adds a `_nan` indicator for every categorical column, even those with no missing values, so `Subject_nan` appears with all zeros):

```
StudyHours  Subject_English  Subject_Math  Subject_Science  Subject_nan  Previous_Grade_A  Previous_Grade_B  Previous_Grade_C  Previous_Grade_nan
     5.5              0             1                0             0                 1                 0                 0                   0
    5.27              0             0                1             0                 0                 1                 0                   0
     7.2              0             1                0             0                 0                 0                 0                   1
     3.1              1             0                0             0                 0                 0                 1                   0
    5.27              0             0                1             0                 0                 0                 0                   1
```

Tensor shape: `X=(5, 9)`, `y=(5,)`

## **Related Concepts/Topics**
- Complete preprocessing pipeline
- Sequential operation ordering
- Educational data characteristics
- PyTorch tensor conversion
- Missing data interpretation

## **Industry Application**
Educational technology companies use similar preprocessing pipelines for student performance prediction, learning analytics, and personalized education systems.