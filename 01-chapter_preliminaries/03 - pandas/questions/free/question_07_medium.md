# Question 7: Data Preprocessing Pipeline

**Question Type:** Practical Problem  
**Difficulty Level:** Medium  
**Learning Objective:** Test ability to design a complete preprocessing workflow  
**Estimated Time:** 6 minutes  

## Question:
You are given a CSV file with the following structure:
```
EmployeeID,Department,Salary,YearsExperience
001,Engineering,75000,5
002,NA,82000,NA
003,Marketing,NA,3
004,Engineering,95000,8
```

Design a step-by-step preprocessing pipeline to prepare this data for a machine learning model that predicts Salary. Your pipeline should handle missing values appropriately and prepare the data for tensor conversion.

## Expected Answer:
**Step-by-step preprocessing pipeline:**

1. **Load the data:**
   ```python
   import pandas as pd
   data = pd.read_csv('employee_data.csv')
   ```

2. **Separate inputs and targets:**
   ```python
   # Exclude EmployeeID (identifier) and Salary (target)
   inputs = data[['Department', 'YearsExperience']]  # or data.iloc[:, 1:3]
   targets = data['Salary']  # or data.iloc[:, 2]
   ```

3. **Handle missing values in inputs:**
   ```python
   # Treat NaN in categorical 'Department' as separate category
   inputs = pd.get_dummies(inputs, dummy_na=True)
   
   # Impute missing 'YearsExperience' with mean
   inputs = inputs.fillna(inputs.mean())
   ```

4. **Handle missing values in targets:**
   ```python
   # Option 1: Remove rows with missing target values
   mask = ~targets.isna()
   inputs = inputs[mask]
   targets = targets[mask]
   
   # Option 2: Impute target with mean (if appropriate)
   # targets = targets.fillna(targets.mean())
   ```

5. **Convert to tensors:**
   ```python
   import torch
   X = torch.tensor(inputs.to_numpy(dtype=float))
   y = torch.tensor(targets.to_numpy(dtype=float))
   ```

## Detailed Explanation:
**Key decisions in the pipeline:**

- **EmployeeID exclusion:** Identifiers don't provide predictive value
- **Department handling:** Use one-hot encoding with `dummy_na=True` to preserve missing information
- **YearsExperience handling:** Mean imputation for numerical missing values
- **Target missing values:** More critical decision - either remove samples or impute (removal often preferred)
- **Data type consistency:** Ensure float dtype for tensor conversion

**Reference to Material:** This combines techniques from sections 2.2.2 (data separation, missing value handling, one-hot encoding) and 2.2.3 (tensor conversion).

## Related Concepts/Topics:
- End-to-end preprocessing workflow
- Feature selection and engineering
- Missing value strategy decisions
- Target variable preprocessing considerations