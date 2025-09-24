# Question 17: Importance Weighting Limitations

**Type:** Critical Analysis  
**Difficulty:** Medium  
**Learning Objective:** Understand limitations and assumptions of correction methods  
**Estimated Time:** 5 minutes

## Question

Consider the importance weighting formula for covariate shift correction: β_i = p(x_i)/q(x_i).

1. What happens when q(x_i) = 0 but p(x_i) > 0?
2. Why is this problematic for the correction method?
3. What assumptions must hold for importance weighting to work?
4. Suggest practical solutions to handle these limitations

## Answer

**Correct Answer:**

**1. When q(x_i) = 0 but p(x_i) > 0:**
- The importance weight β_i = p(x_i)/q(x_i) becomes infinite
- Mathematically undefined division by zero
- Indicates points in target distribution never seen during training

**2. Why This Is Problematic:**
- Infinite weights break optimization algorithms
- Represents fundamental limitation: cannot correct for completely unseen regions
- Model has no information about how to behave in these regions
- Violates the "common support" assumption

**3. Required Assumptions:**
- **Common Support:** Every point with p(x) > 0 must have q(x) > 0
- **Bounded Importance Ratios:** p(x)/q(x) should not be too large
- **Accurate Density Estimation:** Need good estimates of p(x) and q(x)
- **Sufficient Sample Size:** Need enough data to estimate ratios reliably

**4. Practical Solutions:**

**Weight Clipping:**
- Cap weights: β_i = min(p(x_i)/q(x_i), C) for constant C
- Prevents extreme weights from dominating

**Smoothing:**
- Add small constant: β_i = p(x_i)/(q(x_i) + ε)
- Prevents division by zero

**Support Detection:**
- Identify regions where q(x) ≈ 0
- Either collect more training data or exclude from target domain

**Alternative Methods:**
- Use domain adaptation techniques that don't require density ratios
- Consider adversarial domain adaptation

## Explanation

This highlights that distribution shift correction has fundamental limitations. No method can extrapolate perfectly to completely unseen data regions. Understanding these limitations is crucial for responsible deployment.

## Related Concepts
- Common Support Assumption
- Density Ratio Estimation
- Extrapolation vs Interpolation
- Domain Adaptation Limitations