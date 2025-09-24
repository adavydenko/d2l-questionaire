# Question 4: Foundational - Gradient Definition

**Question Type:** Multiple Choice  
**Difficulty Level:** Easy  
**Learning Objective:** Test understanding of gradient as a vector of partial derivatives  
**Estimated Time:** 4 minutes

## Question:
For a function $f(x_1, x_2, x_3)$, what is the correct representation of its gradient $\nabla f$?

A) $\nabla f = \frac{\partial f}{\partial x_1} + \frac{\partial f}{\partial x_2} + \frac{\partial f}{\partial x_3}$

B) $\nabla f = \left[\frac{\partial f}{\partial x_1}, \frac{\partial f}{\partial x_2}, \frac{\partial f}{\partial x_3}\right]^T$

C) $\nabla f = \frac{\partial f}{\partial x_1} \cdot \frac{\partial f}{\partial x_2} \cdot \frac{\partial f}{\partial x_3}$

D) $\nabla f = \left|\frac{\partial f}{\partial x_1}\right| + \left|\frac{\partial f}{\partial x_2}\right| + \left|\frac{\partial f}{\partial x_3}\right|$

## Correct Answer:
**B) $\nabla f = \left[\frac{\partial f}{\partial x_1}, \frac{\partial f}{\partial x_2}, \frac{\partial f}{\partial x_3}\right]^T$**

## Detailed Explanation:

**Correct Answer (B):** The gradient is a vector (column vector, hence the transpose notation) containing all partial derivatives of the function with respect to each variable. The general form is:
$$\nabla_{\mathbf{x}}f(\mathbf{x}) = \left[\frac{\partial f}{\partial x_1}, \frac{\partial f}{\partial x_2}, \ldots, \frac{\partial f}{\partial x_n}\right]^T$$

**Incorrect Answers:**
- **A)** This is a scalar sum of partial derivatives, not a vector
- **C)** This is a product of partial derivatives, not a vector
- **D)** This is a sum of absolute values, not the gradient vector

**Example:**
For $f(x_1, x_2) = x_1^2 + 3x_1x_2 + x_2^2$:
$$\nabla f = \begin{bmatrix} 2x_1 + 3x_2 \\ 3x_1 + 2x_2 \end{bmatrix}$$

## Related Concepts:
- Vector calculus
- Direction of steepest ascent/descent
- Gradient descent optimization
- Parameter updates in neural networks

## Reference Material:
The gradient vector points in the direction of steepest increase of the function, making it fundamental for optimization algorithms in machine learning.