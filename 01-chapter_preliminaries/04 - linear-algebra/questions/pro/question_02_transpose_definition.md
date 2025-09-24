# Question 2: Matrix Transpose Definition

## Question Details
- **Question Number**: 2
- **Difficulty Level**: Easy
- **Question Type**: True/False with Explanation
- **Learning Objective**: Test understanding of matrix transpose definition and properties
- **Estimated Time**: 3 minutes
- **Related Concepts**: Matrix operations, transpose, matrix dimensions

## Question

**True or False**: If matrix **A** has dimensions 3×4, then its transpose **A**ᵀ has dimensions 4×3, and if **B** = **A**ᵀ, then b₂₁ = a₁₂.

## Answer Options
- True
- False

## Correct Answer
**True**

## Detailed Explanation

**The statement is TRUE** for both parts:

**Part 1 - Dimensions**: When we transpose a matrix, we exchange rows and columns. Therefore:
- If **A** is 3×4 (3 rows, 4 columns)
- Then **A**ᵀ is 4×3 (4 rows, 3 columns)
- The general rule: if **A** is m×n, then **A**ᵀ is n×m

**Part 2 - Element relationships**: By definition of transpose, if **B** = **A**ᵀ, then:
- bᵢⱼ = aⱼᵢ for all valid indices
- Therefore: b₂₁ = a₁₂ ✓
- This means the element in row 2, column 1 of **B** equals the element in row 1, column 2 of **A**

**Key insight**: Transpose operation "flips" a matrix along its diagonal, converting rows to columns and vice versa.

## Reference to Material
This directly applies the transpose definition from the D2L.ai chapter: "If **B** = **A**ᵀ, then bᵢⱼ = aⱼᵢ".