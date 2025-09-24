# Question 3: Foundational - Partial Derivative Notation

**Question Type:** True/False with explanation  
**Difficulty Level:** Easy  
**Learning Objective:** Test understanding of partial derivative notation and meaning  
**Estimated Time:** 3 minutes

## Question:
**True or False:** When computing the partial derivative $\frac{\partial f(x,y)}{\partial x}$, we treat the variable $y$ as a constant.

## Correct Answer:
**True**

## Detailed Explanation:

**Why True:** When computing a partial derivative with respect to one variable, all other variables are treated as constants. This is the fundamental concept of partial differentiation.

For example, if $f(x,y) = 3x^2 + 5xy + 2y^3$:
- $\frac{\partial f}{\partial x} = 6x + 5y$ (treating y as constant)
- $\frac{\partial f}{\partial y} = 5x + 6y^2$ (treating x as constant)

**Mathematical Definition:**
$\frac{\partial f}{\partial x_i} = \lim_{h \to 0} \frac{f(x_1, \ldots, x_{i-1}, x_i+h, x_{i+1}, \ldots, x_n) - f(x_1, \ldots, x_i, \ldots, x_n)}{h}$

Only the i-th variable changes in the limit definition.

## Related Concepts:
- Multivariate functions
- Gradient computation
- Loss functions with multiple parameters
- Parameter updates in neural networks

## Reference Material:
Partial derivatives are essential for computing gradients of loss functions with respect to individual model parameters in deep learning.