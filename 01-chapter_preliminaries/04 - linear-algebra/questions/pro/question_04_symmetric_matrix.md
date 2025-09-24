# Question 4: Symmetric Matrix Identification

## Question Details
- **Question Number**: 4
- **Difficulty Level**: Easy
- **Question Type**: Multiple Choice
- **Learning Objective**: Test understanding of symmetric matrix definition and identification
- **Estimated Time**: 3 minutes
- **Related Concepts**: Symmetric matrices, transpose, matrix properties

## Question

Which of the following matrices is symmetric?

A) $\mathbf{A} = \begin{bmatrix} 1 & 2 \\\ 3 & 4 \end{bmatrix}$

B) $\mathbf{B} = \begin{bmatrix} 2 & -1 & 0 \\\ -1 & 3 & 2 \\\ 0 & 2 & -1 \end{bmatrix}$

C) $\mathbf{C} = \begin{bmatrix} 1 & 2 & 3 \\\ 4 & 5 & 6 \end{bmatrix}$

D) $\mathbf{D} = \begin{bmatrix} 1 & 0 \\\ 2 & 1 \end{bmatrix}$

## Answer Options
- A) Matrix A
- B) Matrix B 
- C) Matrix C
- D) Matrix D

## Correct Answer
**B) Matrix B**

## Detailed Explanation

**Definition**: A matrix is symmetric if **A** = **A**ᵀ, meaning aᵢⱼ = aⱼᵢ for all i, j.

**Analysis of each option**:

**Option A**: $\mathbf{A} = \begin{bmatrix} 1 & 2 \\\ 3 & 4 \end{bmatrix}$
- a₁₂ = 2, but a₂₁ = 3
- Since 2 ≠ 3, this matrix is **not symmetric**

**Option B**: $\mathbf{B} = \begin{bmatrix} 2 & -1 & 0 \\\ -1 & 3 & 2 \\\ 0 & 2 & -1 \end{bmatrix}$
- b₁₂ = -1 and b₂₁ = -1 ✓
- b₁₃ = 0 and b₃₁ = 0 ✓  
- b₂₃ = 2 and b₃₂ = 2 ✓
- All off-diagonal elements satisfy the symmetry condition, so this matrix **is symmetric**

**Option C**: $\mathbf{C} = \begin{bmatrix} 1 & 2 & 3 \\\ 4 & 5 & 6 \end{bmatrix}$
- This is a 2×3 matrix, which cannot be symmetric (symmetric matrices must be square)

**Option D**: $\mathbf{D} = \begin{bmatrix} 1 & 0 \\\ 2 & 1 \end{bmatrix}$
- d₁₂ = 0, but d₂₁ = 2
- Since 0 ≠ 2, this matrix is **not symmetric**

**Key insight**: Only square matrices can be symmetric, and symmetry requires that elements are mirrored across the main diagonal.

## Reference to Material
Symmetric matrices are introduced in the D2L.ai chapter as matrices where **A** = **A**ᵀ, representing an important class of matrices in linear algebra.