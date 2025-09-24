# Question 8: Application - Matrix-Vector Gradient Rules

**Question Type:** Problem Solving with Multiple Parts  
**Difficulty Level:** Medium  
**Learning Objective:** Apply gradient rules for matrix-vector operations  
**Estimated Time:** 10 minutes

## Question:
Using the gradient rules from the chapter, compute the gradients for the following expressions:

**Part A:** For $\mathbf{A} \in \mathbb{R}^{3 \times 2}$ and $\mathbf{x} \in \mathbb{R}^{2}$, find $\nabla_{\mathbf{x}}(\mathbf{A}\mathbf{x})$.

**Part B:** For $\mathbf{x} \in \mathbb{R}^{n}$, find $\nabla_{\mathbf{x}}(\|\mathbf{x}\|^2)$.

**Part C:** For a square matrix $\mathbf{A} \in \mathbb{R}^{n \times n}$ and vector $\mathbf{x} \in \mathbb{R}^{n}$, find $\nabla_{\mathbf{x}}(\mathbf{x}^T\mathbf{A}\mathbf{x})$.

## Correct Answers:

**Part A:** $\nabla_{\mathbf{x}}(\mathbf{A}\mathbf{x}) = \mathbf{A}^T$

**Part B:** $\nabla_{\mathbf{x}}(\|\mathbf{x}\|^2) = 2\mathbf{x}$

**Part C:** $\nabla_{\mathbf{x}}(\mathbf{x}^T\mathbf{A}\mathbf{x}) = (\mathbf{A} + \mathbf{A}^T)\mathbf{x}$

## Detailed Explanation:

**Part A Solution:**
Using the matrix-vector gradient rule from the chapter:
- For $\mathbf{A} \in \mathbb{R}^{m \times n}$ and $\mathbf{x} \in \mathbb{R}^{n}$: $\nabla_{\mathbf{x}}\mathbf{A}\mathbf{x} = \mathbf{A}^T$
- The result $\mathbf{A}^T$ has dimensions $2 \times 3$, but the gradient should have the same dimensions as $\mathbf{x}$
- Actually, this creates a vector in $\mathbb{R}^{2}$, so $\nabla_{\mathbf{x}}(\mathbf{A}\mathbf{x}) = \mathbf{A}^T$

**Verification:** 
If $\mathbf{y} = \mathbf{A}\mathbf{x}$, then $y_i = \sum_j A_{ij}x_j$, so $\frac{\partial y_i}{\partial x_k} = A_{ik}$, giving us the transpose.

**Part B Solution:**
Using the squared L2 norm rule:
- $\|\mathbf{x}\|^2 = \mathbf{x}^T\mathbf{x} = \sum_i x_i^2$
- $\frac{\partial}{\partial x_j}(\sum_i x_i^2) = 2x_j$
- Therefore: $\nabla_{\mathbf{x}}\|\mathbf{x}\|^2 = 2\mathbf{x}$

**Part C Solution:**
Using the quadratic form gradient rule:
- For a square matrix $\mathbf{A}$: $\nabla_{\mathbf{x}}(\mathbf{x}^T\mathbf{A}\mathbf{x}) = (\mathbf{A} + \mathbf{A}^T)\mathbf{x}$
- If $\mathbf{A}$ is symmetric, this simplifies to $2\mathbf{A}\mathbf{x}$

**Verification:**
Expanding $\mathbf{x}^T\mathbf{A}\mathbf{x} = \sum_i \sum_j x_i A_{ij} x_j$:
$\frac{\partial}{\partial x_k}(\sum_i \sum_j x_i A_{ij} x_j) = \sum_j A_{kj}x_j + \sum_i A_{ik}x_i = [\mathbf{A}\mathbf{x}]_k + [\mathbf{A}^T\mathbf{x}]_k$

## Related Concepts:
- Linear algebra operations
- Quadratic forms in optimization
- Regularization terms (L2 penalty)
- Loss functions involving matrix operations
- Least squares regression

## Reference Material:
These gradient rules are essential for computing derivatives of common expressions in machine learning, particularly for linear models and regularized loss functions.