# Question 5: Application - Gradient Descent Implementation

**Difficulty Level:** Medium  
**Question Type:** Short Answer  
**Learning Objective:** Test understanding of gradient descent parameter update process  
**Estimated Time:** 5 minutes

## Question

Consider a linear regression model with parameters w (weights) and b (bias). You're using gradient descent with learning rate η = 0.01. After computing gradients ∂L/∂w = [2, -1, 3] and ∂L/∂b = 0.5, what would be the parameter updates?

Current parameters:
- w = [0.5, 1.2, -0.3]
- b = 0.8

Show the calculation and new parameter values after one gradient descent step.

## Correct Answer

**Parameter Update Calculations:**
- w_new = w_old - η × (∂L/∂w)
- b_new = b_old - η × (∂L/∂b)

**Step-by-step:**
1. w_new = [0.5, 1.2, -0.3] - 0.01 × [2, -1, 3]
2. w_new = [0.5, 1.2, -0.3] - [0.02, -0.01, 0.03]
3. w_new = [0.48, 1.21, -0.33]

4. b_new = 0.8 - 0.01 × 0.5 = 0.8 - 0.005 = 0.795

**Final Answer:**
- New weights: w = [0.48, 1.21, -0.33]
- New bias: b = 0.795

## Related Concepts
- Gradient descent optimization
- Learning rate effects
- Parameter update mechanics

## Reference
D2L Chapter: Linear Regression - Gradient descent algorithm