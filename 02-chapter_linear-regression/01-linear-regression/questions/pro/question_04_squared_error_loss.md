# Question 4: Squared Error Loss Function

**Question Type**: Multiple Choice  
**Difficulty Level**: Easy  
**Learning Objective**: Test understanding of the most common loss function in linear regression  
**Estimated Time**: 3 minutes  
**Related Concepts**: Loss Function, Squared Error, Optimization Objective

## Question:

As defined in d2l.ai, which expression gives the squared error loss for a single training example i in linear regression? (d2l.ai includes a conventional scaling factor in its definition to simplify gradient computation.)

A) l^(i)(w, b) = |ŷ^(i) - y^(i)|  
B) l^(i)(w, b) = (ŷ^(i) - y^(i))^2  
C) l^(i)(w, b) = 1/2 * (ŷ^(i) - y^(i))^2  
D) l^(i)(w, b) = log(ŷ^(i) - y^(i))^2  

## Correct Answer:
C) l^(i)(w, b) = 1/2 * (ŷ^(i) - y^(i))^2

## Explanation:

**Correct Answer (C)**: The squared error loss includes the factor of 1/2, which simplifies the derivative during optimization. The loss measures the squared difference between predicted (ŷ^(i)) and actual (y^(i)) values.

**Why Other Options Are Incorrect**:
- **A**: This is the absolute error (L1 loss), not squared error. It's not differentiable at zero.
- **B**: While this represents squared difference, the conventional form includes the 1/2 factor for mathematical convenience during differentiation.
- **D**: This uses logarithm, which is not appropriate for regression and could be undefined for negative differences.

**Key Properties of Squared Loss**:
1. **Always non-negative**: Since it's a squared term
2. **Differentiable everywhere**: Unlike absolute loss, enabling gradient-based optimization
3. **Penalizes large errors more**: Quadratic penalty means large mistakes are heavily penalized
4. **Mathematical convenience**: The 1/2 factor cancels out when taking derivatives

**Real-world Impact**: Squared loss is sensitive to outliers because large errors are squared. This can be both an advantage (forcing attention to large mistakes) and disadvantage (vulnerable to extreme values).
