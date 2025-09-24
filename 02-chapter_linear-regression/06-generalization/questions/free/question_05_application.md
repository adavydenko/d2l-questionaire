# Question 5: Cross-Validation Application

**Question Type:** Problem-Solving  
**Difficulty Level:** Medium  
**Learning Objective:** Test understanding of cross-validation methodology
**Estimated Time:** 5-6 minutes

## Question:
You have a dataset with only 500 training examples for a medical diagnosis problem. You want to compare three different models (linear regression, polynomial degree-5, and polynomial degree-15) to select the best one.

1. Why would standard train/validation split be problematic here?
2. Describe how you would use 5-fold cross-validation to solve this problem.
3. What metrics would you report and how would you make the final model selection?

## Correct Answer:

### 1. Problems with standard train/validation split:
- **Limited data:** With only 500 examples, splitting reduces training data significantly (e.g., 400 train, 100 validation)
- **High variance:** Small validation set leads to unreliable estimates of generalization performance
- **Medical context:** Every data point is valuable; can't afford to "waste" data
- **Statistical significance:** Results may not be statistically reliable with small validation sets

### 2. 5-fold cross-validation procedure:
1. **Split data:** Divide 500 examples into 5 folds of 100 examples each
2. **For each model type (linear, degree-5, degree-15):**
   - **Iteration 1:** Train on folds 1-4 (400 examples), validate on fold 5
   - **Iteration 2:** Train on folds 1-3,5 (400 examples), validate on fold 4
   - **Continue** for all 5 iterations
3. **Average results:** Compute mean validation error across all 5 folds
4. **Use all data:** Each example is used for validation exactly once

### 3. Metrics and selection:
**Report:**
- **Mean validation error** ± standard deviation across folds
- **Mean training error** ± standard deviation
- **Generalization gap** (validation - training error)

**Selection criteria:**
- Choose model with **lowest mean validation error**
- Consider **stability** (low standard deviation)
- Prefer **simpler model** if performance is similar (Occam's razor)

## Related Concepts:
- Small dataset challenges
- Model selection techniques
- Statistical reliability
- Bias-variance tradeoff in evaluation