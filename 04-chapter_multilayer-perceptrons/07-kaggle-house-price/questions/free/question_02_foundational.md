# Question 2: Foundational - Data Preprocessing Steps

## Difficulty Level: Easy

## Learning Objective
Test understanding of basic data preprocessing techniques for machine learning.

## Question
In the house price prediction example, what preprocessing steps are applied to numerical features?

**Multiple Choice:**
A) Only standardization to zero mean and unit variance
B) Only replacement of missing values with median
C) Replacement of missing values with mean, then standardization to zero mean and unit variance
D) Normalization to [0,1] range, then log transformation

## Correct Answer
C) Replacement of missing values with mean, then standardization to zero mean and unit variance

## Detailed Explanation
**Correct Answer (C):** The chapter describes a two-step process for numerical features:
1. **Missing value imputation:** "replacing all missing values by the corresponding feature's mean"
2. **Standardization:** "rescaling features to zero mean and unit variance" using the formula x ← (x - μ)/σ

**Why other answers are incorrect:**
- A) Missing the crucial step of handling missing values before standardization
- B) Uses median instead of mean, and missing the standardization step
- D) The chapter doesn't use normalization to [0,1] or log transformation for features (log is only applied to the target variable)

**Mathematical Formula:** The standardization formula is given as: x ← (x - μ)/σ, where μ is the mean and σ is the standard deviation.

**Rationale:** Standardization serves two purposes: (1) optimization convenience, and (2) ensuring no feature is penalized more than others since we don't know a priori which features are relevant.

## Estimated Time to Answer
2-3 minutes

## Related Concepts/Topics
- Data preprocessing pipeline
- Missing value imputation strategies
- Feature standardization/normalization
- Statistical preprocessing techniques