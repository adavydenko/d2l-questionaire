# Question 8: Application - K-fold Cross-Validation Implementation

## Question Details
- **Question Number:** 8
- **Type:** Practical Problem Solving
- **Difficulty Level:** Medium
- **Estimated Time:** 10 minutes

## Learning Objective
Test understanding of K-fold cross-validation implementation, when to use it, and how to interpret results.

## Question Text
You have a dataset with only 500 samples for a medical diagnosis problem (classifying a rare disease). You want to compare three different models but are concerned about having insufficient data for a reliable train/validation/test split.

**Given information:**
- Dataset: 500 samples total
- Task: Binary classification (disease/no disease)
- You want to use 5-fold cross-validation
- After cross-validation, you'll still need to reserve some data for final testing

---

**Answer all three parts below:**

1. **Explain why K-fold cross-validation is appropriate for this scenario.** (3 points)

2. **Describe the complete procedure:** How would you split the 500 samples and execute the 5-fold cross-validation across all three models? Include fold sizes and what is computed at each step. (4 points)

3. **How would you interpret the results** to select the best model, and what do you do with the reserved test set? (3 points)

## Correct Answer

### 1. Why K-fold cross-validation is appropriate (3 points):
- **Limited data:** With only 500 samples, a traditional 60/20/20 split would give only 100 samples for validation, which may be unreliable for medical applications
- **Better utilization:** K-fold uses all training data for both training and validation across multiple folds
- **More robust estimates:** Multiple train/validation experiments provide better statistical estimates of model performance

### 2. Complete procedure (4 points):
- **Step 1:** Reserve 100 samples (20%) as a held-out test set → 400 samples for cross-validation
- **Step 2:** Split the 400 samples into 5 folds of 80 samples each
- **Step 3:** For each of the 3 models, perform 5-fold CV:
  - Iteration 1: Train on folds 1,2,3,4 (320 samples), validate on fold 5 (80 samples)
  - Iteration 2: Train on folds 1,2,3,5 (320 samples), validate on fold 4 (80 samples)
  - Continue for all 5 iterations
- **Step 4:** Calculate mean and standard deviation of validation scores across the 5 folds for each model

### 3. Interpreting results for model selection (3 points):
- **Compare mean performance:** Select model with highest average validation accuracy across folds
- **Consider variance:** Look at standard deviation - prefer models with both high mean and low variance
- **Statistical significance:** Consider whether performance differences are meaningful given the standard deviations
- **Final evaluation:** Test the selected model once on the reserved 100-sample test set

## Detailed Explanation
**Why not traditional split?**
- 500 → 300/100/100 split gives very small validation set
- Medical applications need reliable performance estimates
- Rare disease classification is particularly challenging with limited data

**K-fold advantages:**
- Each sample serves as validation data exactly once
- All samples contribute to training in 4 out of 5 folds
- Provides confidence intervals on performance estimates

**Practical considerations:**
- Ensure stratified sampling to maintain class balance in each fold
- For medical applications, consider patient-level splits to avoid data leakage
- May need even higher K (like 10-fold) for very limited data

## Related Concepts
- Stratified cross-validation
- Statistical significance testing
- Medical ML validation requirements
- Leave-one-out cross-validation

## Reference to Source Material
From d2l.ai Chapter: "K-fold cross-validation used when training data is scarce... split into K non-overlapping subsets."