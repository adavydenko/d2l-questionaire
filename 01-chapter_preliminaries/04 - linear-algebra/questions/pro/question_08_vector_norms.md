# Question 8: Vector Norms Comparison

## Question Details
- **Question Number**: 8
- **Difficulty Level**: Medium
- **Question Type**: Calculation and Analysis
- **Learning Objective**: Test ability to calculate different vector norms and understand their practical implications
- **Estimated Time**: 6 minutes
- **Related Concepts**: L1 norm, L2 norm, Lp norms, regularization, outlier sensitivity

## Question

Consider the vector $\mathbf{x} = [4, -3, 0, 12, -5]$ representing residual errors in a machine learning model.

**Tasks:**
a) Calculate the L₁ norm (Manhattan distance): $\|\mathbf{x}\|_1$
b) Calculate the L₂ norm (Euclidean distance): $\|\mathbf{x}\|_2$
c) Calculate the L∞ norm (Maximum norm): $\|\mathbf{x}\|_∞$
d) Which norm is most sensitive to the outlier value (12)? Explain why.
e) In the context of regularization, when would you prefer L₁ vs L₂ norm?

## Correct Answer

**Part a**: L₁ norm = 24
$\|\mathbf{x}\|_1 = |4| + |-3| + |0| + |12| + |-5| = 4 + 3 + 0 + 12 + 5 = 24$

**Part b**: L₂ norm ≈ 13.93
$\|\mathbf{x}\|_2 = \sqrt{4^2 + (-3)^2 + 0^2 + 12^2 + (-5)^2} = \sqrt{16 + 9 + 0 + 144 + 25} = \sqrt{194} ≈ 13.93$

**Part c**: L∞ norm = 12
$\|\mathbf{x}\|_∞ = \max(|4|, |-3|, |0|, |12|, |-5|) = 12$

**Part d**: **L₂ norm is most sensitive to outliers**
- L₁ norm: outlier contributes linearly (12 out of 24 = 50%)
- L₂ norm: outlier contributes quadratically (144 out of 194 = 74%)
- L∞ norm: completely dominated by outlier (equals the maximum value)

The squaring in L₂ norm amplifies large values disproportionately.

**Part e**: **Regularization preferences:**
- **L₁ regularization**: Promotes sparsity (drives small weights to exactly zero), good for feature selection
- **L₂ regularization**: Promotes small weights (shrinks all weights), good for preventing overfitting without eliminating features

## Detailed Explanation

**Mathematical Definitions**:
- **L₁ norm**: $\|\mathbf{x}\|_1 = \sum_{i=1}^{n} |x_i|$ (sum of absolute values)
- **L₂ norm**: $\|\mathbf{x}\|_2 = \sqrt{\sum_{i=1}^{n} x_i^2}$ (Euclidean length)
- **L∞ norm**: $\|\mathbf{x}\|_∞ = \max_i |x_i|$ (maximum absolute value)

**Sensitivity Analysis**:
- **L₁**: Linear relationship with outliers
- **L₂**: Quadratic relationship with outliers (more sensitive)
- **L∞**: Completely determined by largest element

**Practical Implications in ML**:
1. **Loss Functions**: L₁ loss vs L₂ loss for regression
2. **Regularization**: Ridge (L₂) vs Lasso (L₁) regression
3. **Distance Metrics**: Different norms measure "distance" differently
4. **Optimization**: Different convergence properties

**Deep Learning Applications**:
- **L₂ regularization**: Weight decay in neural networks
- **L₁ regularization**: Sparse neural networks, automatic feature selection
- **Gradient clipping**: Often uses L₂ norm to prevent exploding gradients

## Reference to Material
This builds on the norm definitions from D2L.ai, demonstrating the practical implications of different ways to measure vector "bigness" or magnitude.