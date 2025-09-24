# Question 7: Hyperparameter Selection Scenario

**Question Type**: Scenario-based Problem Solving  
**Difficulty Level**: Medium  
**Learning Objective**: Apply weight decay concepts to practical hyperparameter selection

## Question Text

You're training a linear regression model on a dataset with 50 training examples and 1000 features. You observe the following results for different λ values:

| λ | Training Error | Validation Error |
|-----|----------------|------------------|
| 0.0 | 0.05 | 0.85 |
| 0.001 | 0.08 | 0.45 |
| 0.01 | 0.15 | 0.32 |
| 0.1 | 0.35 | 0.38 |
| 1.0 | 0.55 | 0.58 |

Based on this data, answer the following:

**Part A**: Which λ value would you choose and why?

**Part B**: Explain what's happening at λ = 0.0 and λ = 1.0 from a bias-variance perspective.

## Correct Answers

**Part A**: λ = 0.01

**Reasoning**: This value gives the lowest validation error (0.32), which is the best indicator of generalization performance. While the training error is higher than smaller λ values, this indicates the model is not overfitting as severely.

**Part B**: 

**λ = 0.0 (No regularization)**:
- **High variance, low bias**: Model overfits severely (training error 0.05 vs validation error 0.85)
- **Problem**: With 1000 features and only 50 training examples, the model has too much capacity
- **Result**: Memorizes training data but generalizes poorly

**λ = 1.0 (Strong regularization)**:
- **High bias, low variance**: Model underfits (training and validation errors both high)
- **Problem**: Regularization is too strong, model can't capture even the basic patterns
- **Result**: Poor performance on both training and validation data

## Key Insights

1. **Sweet spot**: λ = 0.01 achieves the best bias-variance balance
2. **High-dimensional data**: When features >> examples, regularization is crucial
3. **Validation-based selection**: Always use validation error, not training error, for hyperparameter selection

## Estimated Time
8-10 minutes

## Related Concepts
- Bias-variance tradeoff
- Hyperparameter tuning
- Cross-validation
- High-dimensional data challenges
- Model selection criteria
- Overfitting vs underfitting