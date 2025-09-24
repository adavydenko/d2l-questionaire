# Question 4: One-Hot Encoding Application

**Question Type:** Scenario-based Multiple Choice  
**Difficulty Level:** Medium  
**Learning Objective:** Test ability to apply one-hot encoding concepts to practical situations  
**Estimated Time:** 4 minutes  

## Question:
You have a dataset with a categorical column "Transportation" containing values: ["Car", "Bus", "Train", NaN, "Car", "Bus"]. If you apply `pd.get_dummies(df, dummy_na=True)` to this column, how many new columns will be created?

A) 2 columns  
B) 3 columns  
C) 4 columns  
D) 5 columns  

## Correct Answer:
C) 4 columns

## Detailed Explanation:
**Correct Answer (C):** The `pd.get_dummies()` function with `dummy_na=True` will create one binary column for each unique value in the original categorical column, including a column for missing values (NaN).

**Analysis of the data:**
- Unique non-missing values: "Car", "Bus", "Train" (3 columns)
- Missing values: NaN (1 additional column when `dummy_na=True`)
- **Total: 4 columns**

The resulting columns would be:
1. `Transportation_Bus`
2. `Transportation_Car` 
3. `Transportation_Train`
4. `Transportation_nan`

**Why other options are incorrect:**
- A) 2 columns - This would only account for 2 of the 3 unique values, ignoring NaN
- B) 3 columns - This accounts for unique values but ignores the NaN column created by `dummy_na=True`
- D) 5 columns - This overcounts the categories

**Reference to Material:** Section 2.2.2 shows how `pd.get_dummies(inputs, dummy_na=True)` creates columns for each category plus an additional column for NaN values when `dummy_na=True` is specified.

## Related Concepts/Topics:
- Categorical data encoding
- Feature engineering
- Missing value handling
- Machine learning data preparation
- Binary feature creation