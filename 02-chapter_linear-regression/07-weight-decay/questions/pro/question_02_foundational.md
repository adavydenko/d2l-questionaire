# Question 2: Regularization Constant Lambda

## Question Details
- **Question Number:** 2
- **Question Type:** Fill-in-the-blank
- **Difficulty Level:** Easy
- **Learning Objective:** Test understanding of the regularization constant and its effect on weight decay
- **Estimated Time:** 3 minutes

## Question

The regularization constant λ (lambda) in weight decay is a __________ hyperparameter that controls the __________ between minimizing prediction loss and minimizing the weight norm. __________ values of λ constrain weights more considerably.

**Fill in the blanks:**
1. __________
2. __________
3. __________

## Answer

**Correct Answers:**
1. **nonnegative** (or "non-negative")
2. **trade-off** (or "balance")
3. **Larger** (or "Higher", "Greater")

## Detailed Explanation

1. **Nonnegative:** The regularization constant λ must be nonnegative (λ ≥ 0) because:
   - λ = 0 means no regularization
   - λ > 0 provides increasing levels of regularization
   - Negative values would encourage larger weights, which is counterproductive

2. **Trade-off:** Lambda controls the balance between two competing objectives:
   - Minimizing the original prediction loss (model accuracy)
   - Minimizing the weight norm (model simplicity)
   - This is a fundamental bias-variance trade-off in machine learning

3. **Larger:** Higher values of λ result in:
   - Stronger penalty on large weights
   - More constraint on parameter values
   - Simpler models with potentially higher bias but lower variance
   - Greater regularization effect

## Related Concepts/Topics
- Hyperparameter tuning
- Bias-variance trade-off
- Model selection
- Cross-validation for λ selection
- Regularization strength

## Reference
Based on content from "Dive into Deep Learning" Chapter 3.7: Weight Decay