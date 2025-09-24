# Question 8: Application - Hyperparameter Selection Process

## Difficulty Level: Medium

## Learning Objective
Test understanding of systematic hyperparameter tuning using cross-validation and interpretation of validation curves.

## Question
You are tasked with improving upon the baseline linear regression model from the chapter. You decide to experiment with different learning rates and regularization strengths.

**Scenario:** You run 5-fold cross-validation for different hyperparameter combinations and obtain the following average validation log MSE results:

| Learning Rate | L2 Regularization | Avg Val Log MSE | Std Dev |
|---------------|-------------------|-----------------|----------|
| 0.001         | 0.0              | 0.195          | 0.023    |
| 0.01          | 0.0              | 0.173          | 0.018    |
| 0.1           | 0.0              | 0.221          | 0.045    |
| 0.01          | 0.001            | 0.171          | 0.015    |
| 0.01          | 0.01             | 0.168          | 0.012    |
| 0.01          | 0.1              | 0.185          | 0.019    |

**Questions:**

**Part A (3 points):** Which hyperparameter combination gives the best performance? Justify your choice considering both mean performance and stability.

**Part B (4 points):** Describe what each result suggests about the model behavior:
- Why does LR=0.001 perform worse than LR=0.01?
- Why does LR=0.1 have high variance?
- What does the L2 regularization pattern tell you?

**Part C (3 points):** What additional experiments would you run to further optimize performance?

## Correct Answers

**Part A:** **LR=0.01, L2=0.01** is the best choice

**Justification:**
- **Lowest mean error:** 0.168 (best performance)
- **Lowest standard deviation:** 0.012 (most stable across folds)
- **Significant improvement:** 0.173 → 0.168 (3% improvement) with better stability
- **Goldilocks principle:** Not too aggressive, not too conservative

**Part B:** Model behavior analysis

**LR=0.001 (too conservative):**
- **Issue:** Learning rate too small, model underfitting
- **Evidence:** Higher error (0.195) suggests model hasn't converged in 10 epochs
- **Solution:** More epochs or higher learning rate needed

**LR=0.1 (too aggressive):**
- **Issue:** Learning rate too high, causing training instability
- **Evidence:** High variance (0.045) indicates inconsistent convergence across folds
- **Problem:** May overshoot optimal parameters, causing oscillations

**L2 Regularization pattern:**
- **0.0 → 0.001:** Slight improvement, minimal overfitting
- **0.001 → 0.01:** Continued improvement, moderate regularization beneficial
- **0.01 → 0.1:** Performance degradation, over-regularization
- **Conclusion:** Sweet spot around 0.01, balancing bias-variance tradeoff

**Part C:** Additional experiments

1. **Finer L2 grid search:** Test values around 0.01 (e.g., 0.005, 0.015, 0.02)
2. **Learning rate scheduling:** Start higher, decay during training
3. **More epochs:** Test if 0.001 LR improves with longer training
4. **Different architectures:** Add hidden layers, try different activation functions
5. **Feature selection:** Remove low-importance features to reduce overfitting
6. **Dropout regularization:** Compare with L2 regularization

## Detailed Explanation

This question builds on the chapter's brief mention of hyperparameter selection. The chapter states: "Finding a good choice can take time, depending on how many variables one optimizes over" and shows basic cross-validation for model evaluation.

**Key insights:**
- **Validation stability:** Low standard deviation indicates consistent performance across different data splits
- **Bias-variance tradeoff:** Regularization reduces variance (overfitting) but may increase bias
- **Learning rate effects:** Too low = slow convergence, too high = instability

## Estimated Time to Answer
12-15 minutes

## Related Concepts/Topics
- Hyperparameter optimization
- Cross-validation for model selection
- Learning rate scheduling
- Regularization techniques
- Bias-variance tradeoff