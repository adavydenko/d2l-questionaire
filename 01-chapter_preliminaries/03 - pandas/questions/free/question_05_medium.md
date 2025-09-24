# Question 5: Missing Value Imputation Strategy

**Question Type:** Short Answer  
**Difficulty Level:** Medium  
**Learning Objective:** Test understanding of different imputation strategies and their appropriate use  
**Estimated Time:** 5 minutes  

## Question:
Consider a dataset with two columns: "Age" (numerical) and "Education Level" (categorical with values: "High School", "Bachelor", "Master", "PhD"). Both columns contain missing values. 

Explain the appropriate strategy for handling missing values in each column according to the preprocessing approach shown in the material, and justify why different strategies are used for numerical vs. categorical data.

## Expected Answer:
**For Age (numerical column):**
- Strategy: Mean imputation using `fillna(column.mean())`
- Fill missing values with the average age of all non-missing entries

**For Education Level (categorical column):**
- Strategy: Treat NaN as a separate category using `pd.get_dummies(dummy_na=True)`
- Create a binary column representing "missing education level" rather than imputing

**Justification for Different Strategies:**

1. **Numerical data (Age):** Mean imputation preserves the overall distribution and provides a reasonable estimate. Age has a natural ordering and central tendency, making the mean a sensible replacement value.

2. **Categorical data (Education Level):** Missing values might represent meaningful information (e.g., "prefer not to say" or "no formal education"). Treating NaN as a separate category preserves this potential signal rather than forcing an arbitrary assignment to existing categories.

## Detailed Explanation:
The material demonstrates this dual approach because:

- **Numerical missing values** often result from measurement errors or omissions where the true value exists on a continuous scale
- **Categorical missing values** may represent a distinct state or category that should be preserved in the analysis
- Different strategies acknowledge the fundamental difference in data types and their semantic meaning

**Reference to Material:** Section 2.2.2 explicitly shows `inputs = inputs.fillna(inputs.mean())` for numerical data and `pd.get_dummies(inputs, dummy_na=True)` for categorical data with missing values.

## Related Concepts/Topics:
- Data imputation strategies
- Data types and their properties
- Feature engineering decisions
- Information preservation in preprocessing