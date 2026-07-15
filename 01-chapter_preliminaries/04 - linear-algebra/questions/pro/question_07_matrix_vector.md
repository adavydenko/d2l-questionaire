# Question 7: Matrix-Vector Multiplication Application

## Question Details
- **Question Number**: 7
- **Difficulty Level**: Medium
- **Question Type**: Scenario-based Problem Solving
- **Learning Objective**: Test understanding of matrix-vector multiplication in practical context and dimensional analysis
- **Estimated Time**: 5 minutes
- **Related Concepts**: Matrix-vector multiplication, linear transformations, dimensional analysis, deep learning applications

## Question

A simple neural network layer transforms input features using matrix multiplication. Given:

- Input vector: $\mathbf{x} = [2, -1, 3]$ (representing 3 features)
- Weight matrix: $\mathbf{W} = \begin{bmatrix} 1 & 0 & -2 \\\ 2 & 1 & 1 \\\ 0 & -1 & 3 \end{bmatrix}$

**Tasks:**
a) Calculate the output vector $\mathbf{y} = \mathbf{W}\mathbf{x}$
b) What are the dimensions of the input, weight matrix, and output?
c) If we wanted to transform this 3-feature input to a 5-feature output, what dimensions should the weight matrix have?
d) Explain how each row of the weight matrix contributes to the transformation.

## Correct Answer

**Part a**: $\mathbf{y} = [-4, 6, 10]$

**Step-by-step calculation**:
$\mathbf{y} = \mathbf{W}\mathbf{x} = \begin{bmatrix} 1 & 0 & -2 \\\ 2 & 1 & 1 \\\ 0 & -1 & 3 \end{bmatrix} \begin{bmatrix} 2 \\\ -1 \\\ 3 \end{bmatrix}$

- $y_1 = (1)(2) + (0)(-1) + (-2)(3) = 2 + 0 - 6 = -4$
- $y_2 = (2)(2) + (1)(-1) + (1)(3) = 4 - 1 + 3 = 6$
- $y_3 = (0)(2) + (-1)(-1) + (3)(3) = 0 + 1 + 9 = 10$

So $\mathbf{y} = [-4, 6, 10]$

**Part b**: 
- Input $\mathbf{x}$: dimension $3 \times 1$ (or $\mathbb{R}^3$)
- Weight matrix $\mathbf{W}$: dimension $3 \times 3$
- Output $\mathbf{y}$: dimension $3 \times 1$ (or $\mathbb{R}^3$)

**Part c**: For 3-feature input → 5-feature output, the weight matrix should be $5 \times 3$

**Part d**: Each row of $\mathbf{W}$ represents a linear combination of the input features:
- Row 1: $[1, 0, -2]$ creates output feature 1 by taking input₁ - 2×input₃
- Row 2: $[2, 1, 1]$ creates output feature 2 by taking 2×input₁ + input₂ + input₃  
- Row 3: $[0, -1, 3]$ creates output feature 3 by taking -input₂ + 3×input₃

## Detailed Explanation

**Matrix-Vector Multiplication Mechanics**:
- Each element of output = dot product of corresponding row with input vector
- Formula: $y_i = \mathbf{w}_i^{\top} \mathbf{x}$ where $\mathbf{w}_i$ is the i-th row of $\mathbf{W}$

**Dimensional Analysis Rules**:
- For $\mathbf{A}\mathbf{x}$ to be valid: columns of $\mathbf{A}$ = rows of $\mathbf{x}$
- Result dimension: (rows of $\mathbf{A}$) × (columns of $\mathbf{x}$)
- In neural networks: (output_features) × (input_features) weight matrix

**Deep Learning Context**:
- This operation is fundamental to fully connected layers
- Each row learns to extract specific patterns from input
- Enables transformation between feature spaces of different dimensions

**Key Insight**: Matrix-vector multiplication transforms vectors from one dimensional space to another, which is core to how neural networks process information.

## Reference to Material
This applies the matrix-vector multiplication formula from D2L.ai and demonstrates how it "transforms vectors from one dimensional space to another."