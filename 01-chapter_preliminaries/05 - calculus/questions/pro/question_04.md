# Question 4: Foundational - Gradient Vector Definition

**Question Number:** 4  
**Question Type:** Foundational  
**Difficulty Level:** Easy  
**Learning Objective:** Students will understand the definition and construction of gradient vectors

## Question Text

For a function $f: \mathbb{R}^n \to \mathbb{R}$ with input vector $\mathbf{x} = [x_1, x_2, \dots, x_n]^\top$, what is the gradient $\nabla_{\mathbf{x}}f(\mathbf{x})$?

**A)** A scalar value representing the maximum rate of increase

**B)** A vector formed by concatenating all partial derivatives: $\left[\frac{\partial f}{\partial x_1}, \frac{\partial f}{\partial x_2}, \dots, \frac{\partial f}{\partial x_n}\right]^\top$

**C)** The sum of all partial derivatives: $\frac{\partial f}{\partial x_1} + \frac{\partial f}{\partial x_2} + \dots + \frac{\partial f}{\partial x_n}$

**D)** The product of all partial derivatives: $\frac{\partial f}{\partial x_1} \times \frac{\partial f}{\partial x_2} \times \dots \times \frac{\partial f}{\partial x_n}$

## Correct Answer
**B)** A vector formed by concatenating all partial derivatives: $\left[\frac{\partial f}{\partial x_1}, \frac{\partial f}{\partial x_2}, \dots, \frac{\partial f}{\partial x_n}\right]^\top$

## Detailed Explanation

**Correct Answer (B):** According to the d2l.ai material, the gradient is "a vector formed by concatenating the partial derivatives of a multivariate function with respect to all its variables." The mathematical formulation is:

$${\nabla}_{\mathbf{x}}f(\mathbf{x}) = \left[\frac{\partial f}{\partial x_1}, \frac{\partial f}{\partial x_2}, \dots, \frac{\partial f}{\partial x_n}\right]^\top$$

**Key Properties:**
- The gradient is a **vector**, not a scalar
- It has the same dimensionality as the input space (n dimensions)
- Each component is a partial derivative with respect to one input variable
- It points in the direction of steepest increase of the function

**Why Other Options Are Incorrect:**
- **Option A:** While the gradient points toward maximum rate of increase, it's not a scalar but a vector
- **Option C:** This would be the divergence or trace-like operation, not the gradient
- **Option D:** Taking products of partial derivatives has no standard meaning in this context

**Deep Learning Significance:** 
- **Gradient Descent:** We use $-\nabla_{\mathbf{x}}f(\mathbf{x})$ to move in the direction of steepest decrease
- **Parameter Updates:** $\mathbf{x}_{new} = \mathbf{x}_{old} - \alpha \nabla_{\mathbf{x}}f(\mathbf{x})$
- **Backpropagation:** Gradients flow backward through the network, computed as vectors
- **Multi-dimensional optimization:** Each component tells us how to adjust each parameter

**Notation:** Often shortened to $\nabla f(\mathbf{x})$ when the variable is clear from context.

## Estimated Time to Answer
2-3 minutes

## Related Concepts/Topics
- Vector calculus
- Gradient descent optimization
- Steepest descent direction
- Multi-dimensional parameter spaces
- Backpropagation algorithms
- Loss function minimization