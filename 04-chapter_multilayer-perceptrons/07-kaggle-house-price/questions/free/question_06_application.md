# Question 6: Application - Feature Engineering Impact

## Difficulty Level: Medium

## Learning Objective
Test understanding of feature engineering decisions and their impact on model performance and computational requirements.

## Question
You are working with a modified version of the housing dataset where you need to make preprocessing decisions. Consider the following scenario:

**Scenario:** You have a categorical feature "Neighborhood" with 25 unique values, and 15% of the values are missing. You have three preprocessing options:

**Option A:** One-hot encode all values, create a separate indicator for missing values
**Option B:** Group rare neighborhoods (< 2% frequency) into "Other", then one-hot encode
**Option C:** Use target encoding (replace each neighborhood with average price)

**Questions:**
1. How many new features would Option A create?
2. What are the main advantages and disadvantages of each approach?
3. Which option would you recommend for this specific case and why?

## Correct Answers

**1. Option A creates:** 26 new features
- 25 features for each neighborhood value
- 1 additional feature for missing value indicator (due to `dummy_na=True`)
- Total: 26 features (replacing the original 1 categorical feature)

**2. Advantages and Disadvantages:**

**Option A (One-hot with missing indicator):**
- *Advantages:* Preserves all information, no data loss, handles missing values explicitly
- *Disadvantages:* High dimensionality (25+ features), potential overfitting, sparse representation

**Option B (Grouping + One-hot):**
- *Advantages:* Reduces dimensionality, handles rare categories, still interpretable
- *Disadvantages:* Information loss for rare neighborhoods, arbitrary grouping threshold

**Option C (Target encoding):**
- *Advantages:* Creates only 1 feature, captures neighborhood-price relationship directly
- *Disadvantages:* Risk of target leakage, requires careful cross-validation, less interpretable

**3. Recommendation:** **Option B** is most appropriate
- **Reasoning:** Balances information preservation with dimensionality control
- **Justification:** With 25 neighborhoods and limited data (1460 examples), rare neighborhoods likely have insufficient data for reliable estimates
- **Implementation:** Group neighborhoods with < 2% frequency (~30 examples) into "Other", reducing features to ~10-15
- **Missing values:** Handle with mean imputation or separate "Unknown" category

## Detailed Explanation

This question tests practical feature engineering decisions that go beyond the basic techniques shown in the chapter. The chapter demonstrates basic one-hot encoding but doesn't cover advanced strategies for high-cardinality categorical features.

**Key considerations:**
- **Curse of dimensionality:** Adding 25+ features to an already 331-feature space
- **Data sufficiency:** 1460 examples spread across 25 neighborhoods means some neighborhoods have very few examples
- **Generalization:** Rare categories in training may not appear in test data

## Estimated Time to Answer
12-15 minutes

## Related Concepts/Topics
- High-cardinality categorical features
- Feature engineering strategies
- Dimensionality reduction
- Target encoding and data leakage
- Practical preprocessing decisions