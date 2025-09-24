# Question 2: Foundational - Data Preprocessing Concepts

## Question Details
- **Question Number**: 2
- **Question Type**: Multiple Choice
- **Difficulty Level**: Easy
- **Learning Objective**: Understand basic data preprocessing techniques
- **Estimated Time**: 4 minutes

## Question Text
Which of the following preprocessing steps is typically applied to the target variable (SalePrice) in house price prediction to improve model performance?

A) Min-max normalization
B) Z-score standardization
C) Logarithmic transformation
D) One-hot encoding

## Answer
**Correct Answer**: C) Logarithmic transformation

## Explanation
Logarithmic transformation is applied to the SalePrice (target variable) because:

1. **Relative vs Absolute Errors**: House prices naturally have a wide range (e.g., $50,000 to $500,000). Without transformation, a $10,000 error on a $50,000 house (20% error) is treated the same as a $10,000 error on a $500,000 house (2% error).

2. **Log Transformation Benefits**: When we apply log transformation and use RMSE on log prices, we're essentially measuring relative percentage errors rather than absolute dollar errors.

3. **Competition Metric**: The Kaggle competition specifically uses RMSE on the logarithm of prices as the evaluation metric.

**Why other options are incorrect:**
- A) Min-max normalization scales values to [0,1] but doesn't address the relative error problem
- B) Z-score standardization centers around mean=0, std=1 but doesn't handle the relative error issue
- D) One-hot encoding is for categorical variables, not continuous target variables

## Related Concepts
- Target variable transformation
- Relative vs absolute error metrics
- RMSE on log prices
- Competition evaluation metrics
- Data distribution and skewness