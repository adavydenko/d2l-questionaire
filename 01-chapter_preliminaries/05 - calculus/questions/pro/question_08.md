# Question 8: Application - Gradient Computation for Optimization

**Question Number:** 8  
**Question Type:** Application  
**Difficulty Level:** Medium  
**Learning Objective:** Students will compute gradients and understand their role in optimization scenarios

## Question Text

Consider the function $f(\mathbf{x}) = \mathbf{x}^T\mathbf{A}\mathbf{x} + \mathbf{b}^T\mathbf{x} + c$ where:
- $\mathbf{x} = [x_1, x_2]^T$ (parameter vector)
- $\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 1 & 3 \end{bmatrix}$ (positive definite matrix)
- $\mathbf{b} = [4, -2]^T$ (linear coefficient vector)
- $c = 5$ (constant)

**Part A:** Compute the gradient $\nabla_\mathbf{x} f(\mathbf{x})$ using the matrix differentiation rules from the d2l.ai material.

**Part B:** If this represents a loss function, in which direction should we move to minimize it at the point $\mathbf{x}_0 = [1, 0]^T$?

## Correct Answer

**Part A:** $\nabla_\mathbf{x} f(\mathbf{x}) = (\mathbf{A} + \mathbf{A}^T)\mathbf{x} + \mathbf{b} = \begin{bmatrix} 4 & 2 \\ 2 & 6 \end{bmatrix}\mathbf{x} + \begin{bmatrix} 4 \\ -2 \end{bmatrix}$

**Part B:** Move in direction $-\nabla_\mathbf{x} f(\mathbf{x}_0) = -[8, 0]^T = [-8, 0]^T$

## Detailed Explanation

**Part A - Gradient Calculation:**

Using the differentiation rules from d2l.ai material:

For $f(\mathbf{x}) = \mathbf{x}^T\mathbf{A}\mathbf{x} + \mathbf{b}^T\mathbf{x} + c$

**Term 1: $\mathbf{x}^T\mathbf{A}\mathbf{x}$**
- Apply rule: $\nabla_{\mathbf{x}}{\mathbf{x}}^{\mathrm{\top }}\mathbf{A}\mathbf{x}=(\mathbf{A}+{\mathbf{A}}^{\mathrm{\top }})\mathbf{x}$
- $\nabla_\mathbf{x}(\mathbf{x}^T\mathbf{A}\mathbf{x}) = (\mathbf{A} + \mathbf{A}^T)\mathbf{x}$
- $\mathbf{A} + \mathbf{A}^T = \begin{bmatrix} 2 & 1 \\ 1 & 3 \end{bmatrix} + \begin{bmatrix} 2 & 1 \\ 1 & 3 \end{bmatrix} = \begin{bmatrix} 4 & 2 \\ 2 & 6 \end{bmatrix}$

**Term 2: $\mathbf{b}^T\mathbf{x}$**
- Apply rule: $\nabla_{\mathbf{x}}{\mathbf{x}}^{\mathrm{\top }}\mathbf{A}=\mathbf{A}$ (where $\mathbf{A} = \mathbf{b}^T$ is 1×2)
- This gives us: $\nabla_\mathbf{x}(\mathbf{b}^T\mathbf{x}) = \mathbf{b}$

**Term 3: $c$**
- $\nabla_\mathbf{x}(c) = \mathbf{0}$ (constant rule)

**Final Gradient:**
$$\nabla_\mathbf{x} f(\mathbf{x}) = \begin{bmatrix} 4 & 2 \\ 2 & 6 \end{bmatrix}\mathbf{x} + \begin{bmatrix} 4 \\ -2 \end{bmatrix}$$

**Part B - Optimization Direction:**

At $\mathbf{x}_0 = [1, 0]^T$:
$$\nabla_\mathbf{x} f(\mathbf{x}_0) = \begin{bmatrix} 4 & 2 \\ 2 & 6 \end{bmatrix}\begin{bmatrix} 1 \\ 0 \end{bmatrix} + \begin{bmatrix} 4 \\ -2 \end{bmatrix} = \begin{bmatrix} 4 \\ 2 \end{bmatrix} + \begin{bmatrix} 4 \\ -2 \end{bmatrix} = \begin{bmatrix} 8 \\ 0 \end{bmatrix}$$

**Minimization Direction:** Since the gradient points toward steepest **increase**, we move in the **opposite direction** for minimization:
$$\text{Direction} = -\nabla_\mathbf{x} f(\mathbf{x}_0) = -\begin{bmatrix} 8 \\ 0 \end{bmatrix} = \begin{bmatrix} -8 \\ 0 \end{bmatrix}$$

This means: decrease $x_1$ rapidly, while $x_2$ can remain unchanged at this point.

**Deep Learning Connection:**
- This quadratic form appears in regularized loss functions
- The matrix $\mathbf{A}$ represents curvature information (Hessian-like)
- Gradient descent would update: $\mathbf{x}_{new} = \mathbf{x}_{old} - \alpha \nabla_\mathbf{x} f(\mathbf{x}_{old})$
- Positive definiteness of $\mathbf{A}$ ensures convergence to a unique minimum

## Estimated Time to Answer
6-7 minutes

## Related Concepts/Topics
- Matrix calculus
- Quadratic optimization
- Gradient descent
- Loss function minimization
- Regularization terms
- Convex optimization