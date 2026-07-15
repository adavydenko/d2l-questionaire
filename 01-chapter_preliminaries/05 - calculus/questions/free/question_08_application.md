# Question 8: Application - Matrix-Vector Gradient Rules

**Question Type:** Problem Solving with Multiple Parts  
**Difficulty Level:** Medium  
**Learning Objective:** Apply gradient rules for matrix-vector operations  
**Estimated Time:** 10 minutes

## Question:
Using the gradient rules from the chapter, compute the gradients for the following expressions:

**Part A:** For $\mathbf{A} \in \mathbb{R}^{3 \times 2}$ and $\mathbf{x} \in \mathbb{R}^{2}$, let $s = \sum_i (\mathbf{A}\mathbf{x})_i$ be the scalar sum of the entries of $\mathbf{A}\mathbf{x}$. Find $\nabla_{\mathbf{x}} s$ (i.e., the gradient of this scalar with respect to $\mathbf{x}$). Express your answer in terms of $\mathbf{A}$.

**Part B:** For $\mathbf{x} \in \mathbb{R}^{n}$, find $\nabla_{\mathbf{x}}(\|\mathbf{x}\|^2)$.

**Part C:** For a square matrix $\mathbf{A} \in \mathbb{R}^{n \times n}$ and vector $\mathbf{x} \in \mathbb{R}^{n}$, find $\nabla_{\mathbf{x}}(\mathbf{x}^T\mathbf{A}\mathbf{x})$.

## Correct Answers:

**Part A:** $\nabla_{\mathbf{x}} s = \mathbf{A}^T \mathbf{1}$ (the vector of column sums of $\mathbf{A}$; equivalently written $\mathbf{A}^T$ when using the d2l.ai scalar-sum convention)

**Part B:** $\nabla_{\mathbf{x}}(\|\mathbf{x}\|^2) = 2\mathbf{x}$

**Part C:** $\nabla_{\mathbf{x}}(\mathbf{x}^T\mathbf{A}\mathbf{x}) = (\mathbf{A} + \mathbf{A}^T)\mathbf{x}$

## Detailed Explanation:

**Part A Solution:**
Let $s = \sum_i (\mathbf{A}\mathbf{x})_i = \mathbf{1}^T \mathbf{A} \mathbf{x}$, where $\mathbf{1} \in \mathbb{R}^{3}$ is the all-ones vector. Since $s$ is a scalar, $\nabla_{\mathbf{x}} s$ is a well-defined vector in $\mathbb{R}^{2}$.

Using the chain rule: $\nabla_{\mathbf{x}} s = \nabla_{\mathbf{x}}(\mathbf{1}^T \mathbf{A} \mathbf{x}) = \mathbf{A}^T \mathbf{1}$, which is the vector of column sums of $\mathbf{A}$.

This follows the convention in d2l.ai where the "gradient of $\mathbf{A}\mathbf{x}$" refers to the gradient of the scalar formed by summing all entries of $\mathbf{A}\mathbf{x}$, yielding $\mathbf{A}^T \mathbf{1} \in \mathbb{R}^{2}$.

**Verification:** 
$s = \sum_i \sum_j A_{ij} x_j$, so $\frac{\partial s}{\partial x_k} = \sum_i A_{ik} = [\mathbf{A}^T \mathbf{1}]_k$.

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