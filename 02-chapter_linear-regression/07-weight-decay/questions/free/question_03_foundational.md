# Question 3: Ridge vs Lasso Regression

**Question Type**: True/False with Explanation  
**Difficulty Level**: Easy  
**Learning Objective**: Distinguish between L1 and L2 regularization effects

## Question Text

**True or False**: L2 regularization (Ridge regression) tends to drive some weights exactly to zero, making it useful for feature selection.

## Correct Answer
**False**

## Detailed Explanation

**Why False**: L2 regularization (Ridge regression) does NOT typically drive weights to exactly zero. Instead, it tends to:
- Shrink weights toward zero
- Distribute weights more evenly across features
- Keep all features in the model with small but non-zero weights

**What DOES drive weights to zero**: L1 regularization (Lasso regression) is the technique that drives weights exactly to zero, making it effective for feature selection. L1 regularization uses the penalty term Σᵢ|wᵢ| instead of Σᵢwᵢ².

## Key Differences

| Aspect | L2 (Ridge) | L1 (Lasso) |
|--------|------------|------------|
| Penalty | ‖w‖² = Σwᵢ² | ‖w‖₁ = Σ\|wᵢ\| |
| Weight behavior | Shrinks toward zero | Sets some to exactly zero |
| Feature selection | No | Yes |
| Solution shape | Smooth shrinkage | Sparse solutions |

## Estimated Time
3-4 minutes

## Related Concepts
- Ridge regression
- Lasso regression
- Feature selection
- Sparsity in machine learning
- L1 vs L2 norms