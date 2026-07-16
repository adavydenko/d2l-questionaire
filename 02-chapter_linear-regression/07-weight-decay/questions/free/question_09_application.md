# Question 9: Diagnosing a Flawed Regularization Strategy

**Question Type**: Error Diagnosis and Correction  
**Difficulty Level**: Medium  
**Learning Objective**: Identify and correct incorrect applications of weight decay in a medical AI context

## Question Text

A colleague at a medical AI company has built a logistic regression model to predict patient treatment outcomes. The dataset has:

- **Training data**: 500 patient records
- **Features**: 2,000 genetic markers, lab values, and clinical measurements
- **Target**: Binary outcome (treatment success/failure)

Your colleague reports: "I applied weight decay with λ = 0.001 and the model improved — training accuracy dropped from 99% to 85%, and test accuracy rose from 60% to 74%. The model is now ready for regulatory submission."

However, a senior engineer flags three potential problems with this conclusion.

**Answer all three parts below:**

**Part A**: Training accuracy fell from 99% to 85% and test accuracy rose from 60% to 74%. Is closing this training-test gap sufficient to conclude that overfitting has been resolved? What would you check instead?

**Part B**: The colleague chose λ = 0.001 because "it was the first value that showed improvement." Describe what is wrong with this selection process and how it should be done correctly.

**Part C**: The colleague used L2 weight decay (ridge). A reviewer argues that for a model destined for regulatory approval, L1 regularization (lasso) would have been a better first choice. Evaluate this argument — when is the reviewer right, and when might L2 still be preferred?

*(This question has three required parts: A, B, and C. All three must be answered.)*

## Correct Answers

**Part A**: The gap has narrowed but that alone is not sufficient evidence:

1. **Absolute gap still large**: Training 85% vs test 74% is an 11-point gap; a well-regularized model on this data should show a much smaller gap (ideally < 5 points)
2. **What to check instead**:
   - Plot validation error across a range of λ values — has the validation error actually reached its minimum, or is it still decreasing?
   - Use cross-validation (not a single train/test split) to confirm the improvement is stable and not due to a lucky split
   - Examine whether the model's confidence (predicted probabilities) is well-calibrated, not just its accuracy
3. **Risk in medical contexts**: Declaring a model "ready" based on a single improved metric can lead to dangerous over-confidence in clinical deployment

**Part B**: Problems with the "first value that showed improvement" approach:

- **No systematic search**: λ = 0.001 may be far from optimal; a higher λ might reduce the gap further while a much lower λ might perform equivalently with less bias
- **Correct approach**:
  - Define a logarithmic grid, e.g., λ ∈ {1e-4, 1e-3, 1e-2, 1e-1, 1.0}
  - Evaluate each value using stratified k-fold cross-validation (k = 5) to maintain class balance
  - Select the λ that minimizes validation error, then confirm on a held-out test set that was never used during search
  - Never use the test set to select λ — this constitutes data leakage and inflates reported performance

**Part C**: Evaluating L1 vs L2 for regulatory contexts:

**When the reviewer is right (L1 preferred)**:
- **Interpretability**: L1 drives many weights exactly to zero, producing a sparse model with a small subset of active features — far easier to explain to regulators than a dense model using all 2,000 features
- **Feature selection**: Regulators often want to know which specific genetic markers or lab values drive the prediction; L1 surfaces this directly
- **Audit trail**: A model with 50 active features is more auditable than one using all 2,000

**When L2 might still be preferred**:
- **Correlated features**: If genetic markers are highly correlated (common in genomic data), L1 arbitrarily picks one from each correlated group and discards the rest, which can be misleading; L2 spreads weight across the group more stably
- **Predictive performance**: L2 often achieves better predictive accuracy when many features have small but genuine effects
- **Compromise**: Elastic Net (combining L1 and L2) is frequently the best choice — it provides sparsity for interpretability while handling correlated features more robustly

## Estimated Time
15-18 minutes

## Related Concepts
- Bias-variance tradeoff
- Hyperparameter selection via cross-validation
- L1 vs L2 regularization (lasso vs ridge)
- Elastic Net regularization
- Model interpretability and regulatory compliance
- Calibration vs accuracy
- Data leakage in model selection
- Medical AI evaluation standards