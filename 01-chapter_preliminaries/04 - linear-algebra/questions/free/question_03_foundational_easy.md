# Question 3 - Foundational (Easy)

## Question Details
- **Question Number:** 3
- **Difficulty Level:** Easy
- **Question Type:** Fill-in-the-blank
- **Learning Objective:** Test knowledge of vector norms and their mathematical definitions
- **Estimated Time:** 2 minutes

## Question

Complete the following mathematical definitions for vector norms:

Given a vector $\mathbf{x} = [x_1, x_2, ..., x_n] \in \mathbb{R}^n$:

1. The **L₂ norm** (Euclidean norm) is defined as: $\|\mathbf{x}\|_2 = $ _______________

2. The **L₁ norm** (Manhattan distance) is defined as: $\|\mathbf{x}\|_1 = $ _______________

3. The **general Lₚ norm** is defined as: $\|\mathbf{x}\|_p = $ _______________

4. For matrices, the **Frobenius norm** is defined as: $\|\mathbf{X}\|_F = $ _______________

## Correct Answer

1. $\|\mathbf{x}\|_2 = \sqrt{\sum_{i=1}^{n} x_i^2}$

2. $\|\mathbf{x}\|_1 = \sum_{i=1}^{n} |x_i|$

3. $\|\mathbf{x}\|_p = \left(\sum_{i=1}^{n} |x_i|^p\right)^{1/p}$

4. $\|\mathbf{X}\|_F = \sqrt{\sum_{i=1}^{m} \sum_{j=1}^{n} x_{ij}^2}$

## Detailed Explanation

### 1. L₂ Norm (Euclidean Norm)
**Formula**: $\|\mathbf{x}\|_2 = \sqrt{\sum_{i=1}^{n} x_i^2}$

- **Geometric interpretation**: Length of the vector in Euclidean space
- **Example**: For $\mathbf{x} = [3, -4]$, $\|\mathbf{x}\|_2 = \sqrt{3^2 + (-4)^2} = \sqrt{9 + 16} = 5$
- **Usage**: Most common norm in machine learning, used in regularization and distance calculations

### 2. L₁ Norm (Manhattan Distance)
**Formula**: $\|\mathbf{x}\|_1 = \sum_{i=1}^{n} |x_i|$

- **Geometric interpretation**: Sum of absolute values, like walking city blocks
- **Example**: For $\mathbf{x} = [3, -4]$, $\|\mathbf{x}\|_1 = |3| + |-4| = 3 + 4 = 7$
- **Properties**: Less sensitive to outliers than L₂ norm
- **Usage**: Sparse regularization (L₁ regularization encourages sparsity)

### 3. General Lₚ Norm
**Formula**: $\|\mathbf{x}\|_p = \left(\sum_{i=1}^{n} |x_i|^p\right)^{1/p}$

- **Special cases**: 
  - $p = 1$: L₁ norm
  - $p = 2$: L₂ norm
  - $p \to \infty$: L∞ norm (maximum absolute value)
- **Example**: For $\mathbf{x} = [3, -4]$ and $p = 3$: $\|\mathbf{x}\|_3 = (3^3 + 4^3)^{1/3} = (27 + 64)^{1/3} = 91^{1/3} \approx 4.5$

### 4. Frobenius Norm (Matrix)
**Formula**: $\|\mathbf{X}\|_F = \sqrt{\sum_{i=1}^{m} \sum_{j=1}^{n} x_{ij}^2}$

- **Interpretation**: L₂ norm applied to a matrix viewed as a vector
- **Example**: For matrix $\mathbf{X} = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$: $\|\mathbf{X}\|_F = \sqrt{1^2 + 2^2 + 3^2 + 4^2} = \sqrt{30}$
- **Usage**: Matrix regularization, measuring matrix "size"

## Norm Properties
All norms satisfy three fundamental properties:
1. **Scaling**: $\|\alpha \mathbf{x}\| = |\alpha| \|\mathbf{x}\|$
2. **Triangle inequality**: $\|\mathbf{x} + \mathbf{y}\| \leq \|\mathbf{x}\| + \|\mathbf{y}\|$
3. **Non-negativity**: $\|\mathbf{x}\| > 0$ for $\mathbf{x} \neq \mathbf{0}$, and $\|\mathbf{0}\| = 0$

## Related Concepts
- **Distance metrics**: Norms define distances between vectors
- **Regularization**: L₁ and L₂ regularization in machine learning
- **Optimization**: Gradient descent often minimizes norm-based objective functions
- **Unit vectors**: Vectors with norm equal to 1